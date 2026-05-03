"""
Task Complexity Predictor (TCP) - Innovation 1

任务复杂度感知的自适应剪枝预算分配

Based on the findings from ATP-LLaVA [CVPR 2025]:
- Fine-grained tasks (counting, spatial relations, OCR) require more visual tokens
- Coarse-grained tasks (scene understanding, emotion recognition) can use aggressive pruning

This module predicts task complexity from text prompts and dynamically adjusts the
visual token retention budget.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict
from dataclasses import dataclass


@dataclass
class TCPConfig:
    """Configuration for Task Complexity Predictor."""
    hidden_dim: int = 4096  # LLM hidden dimension
    intermediate_dim: int = 512  # MLP intermediate dimension
    dropout: float = 0.1
    r_min: int = 128  # Minimum retained tokens (~22% of 576)
    r_max: int = 384  # Maximum retained tokens (~67% of 576)
    num_visual_tokens: int = 576  # Original visual token count (LLaVA-1.5)
    use_layer_norm: bool = True
    temperature: float = 1.0  # Temperature for sigmoid scaling


class TaskComplexityPredictor(nn.Module):
    """
    Task Complexity Predictor (TCP)

    Predicts task complexity score c ∈ [0, 1] from text prompt embeddings.

    Architecture:
        c = σ(W₂ · ReLU(W₁ · AvgPool(X_q) + b₁) + b₂)

    where:
        - c → 1: High complexity task (fine-grained, needs more visual details)
        - c → 0: Low complexity task (coarse-grained, can prune aggressively)

    Complexity-Guided Budget Allocation:
        R_target = R_min + c × (R_max - R_min)

    Example (R_min=128, R_max=384, M=576):
        - "What is the overall mood?" → c=0.2 → R=179 tokens → 68.9% pruning
        - "How many red apples?" → c=0.8 → R=333 tokens → 42.2% pruning
    """

    def __init__(self, config: Optional[TCPConfig] = None):
        super().__init__()
        self.config = config or TCPConfig()

        # Main prediction network
        self.fc1 = nn.Linear(self.config.hidden_dim, self.config.intermediate_dim)
        self.fc2 = nn.Linear(self.config.intermediate_dim, 1)

        # Optional layer normalization
        if self.config.use_layer_norm:
            self.layer_norm = nn.LayerNorm(self.config.hidden_dim)
        else:
            self.layer_norm = nn.Identity()

        self.dropout = nn.Dropout(self.config.dropout)

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize weights with Xavier initialization."""
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.bias)

    def forward(
        self,
        text_embeddings: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        return_budget: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass to predict task complexity.

        Args:
            text_embeddings: Text prompt embeddings [B, N, d]
            attention_mask: Optional attention mask [B, N]
            return_budget: Whether to compute target token budget

        Returns:
            Dictionary containing:
                - complexity: Predicted complexity scores [B]
                - target_tokens: Target number of tokens to retain [B] (if return_budget)
                - pruning_ratio: Pruning ratio [B] (if return_budget)
        """
        # Average pooling over sequence dimension
        if attention_mask is not None:
            # Masked average pooling
            mask_expanded = attention_mask.unsqueeze(-1).float()
            sum_embeddings = (text_embeddings * mask_expanded).sum(dim=1)
            count = mask_expanded.sum(dim=1).clamp(min=1)
            pooled = sum_embeddings / count  # [B, d]
        else:
            pooled = text_embeddings.mean(dim=1)  # [B, d]

        # Layer normalization
        pooled = self.layer_norm(pooled)

        # MLP: d -> intermediate -> 1
        hidden = F.relu(self.fc1(pooled))
        hidden = self.dropout(hidden)
        logits = self.fc2(hidden)  # [B, 1]

        # Sigmoid with temperature
        complexity = torch.sigmoid(logits / self.config.temperature).squeeze(-1)  # [B]

        result = {"complexity": complexity}

        if return_budget:
            # Compute target token count
            r_min = self.config.r_min
            r_max = self.config.r_max
            target_tokens = r_min + complexity * (r_max - r_min)
            target_tokens = target_tokens.round().long()

            # Compute pruning ratio
            pruning_ratio = 1 - target_tokens.float() / self.config.num_visual_tokens

            result["target_tokens"] = target_tokens
            result["pruning_ratio"] = pruning_ratio

        return result

    def compute_budget_per_layer(
        self,
        complexity: torch.Tensor,
        num_layers: int,
        prune_start_layer: int = 2,
        progressive: bool = True,
    ) -> torch.Tensor:
        """
        Compute per-layer token budget based on complexity.

        Args:
            complexity: Complexity scores [B]
            num_layers: Total number of LLM layers
            prune_start_layer: Layer to start pruning
            progressive: Whether to use progressive pruning

        Returns:
            Per-layer token budgets [B, L]
        """
        batch_size = complexity.shape[0]
        r_min = self.config.r_min
        r_max = self.config.r_max
        M = self.config.num_visual_tokens

        # Target tokens at final layer
        R_target = r_min + complexity * (r_max - r_min)  # [B]

        if progressive:
            # Progressive pruning: gradually reduce tokens across layers
            layer_budgets = torch.zeros(batch_size, num_layers, device=complexity.device)

            for l in range(num_layers):
                if l < prune_start_layer:
                    # Keep all tokens before pruning starts
                    layer_budgets[:, l] = M
                else:
                    # Linear interpolation from M to R_target
                    progress = (l - prune_start_layer) / (num_layers - prune_start_layer)
                    layer_budgets[:, l] = M - progress * (M - R_target)
        else:
            # Single-shot pruning at prune_start_layer
            layer_budgets = torch.ones(batch_size, num_layers, device=complexity.device) * M
            layer_budgets[:, prune_start_layer:] = R_target.unsqueeze(-1)

        return layer_budgets.long()


class TaskComplexityLoss(nn.Module):
    """
    Loss function for training TCP module.

    Uses weak supervision from:
    1. Task type labels (if available)
    2. Performance under different pruning ratios (self-supervised)
    """

    def __init__(self, margin: float = 0.2):
        super().__init__()
        self.margin = margin
        self.bce = nn.BCELoss()

    def forward(
        self,
        predicted_complexity: torch.Tensor,
        task_type_labels: Optional[torch.Tensor] = None,
        fine_grained_mask: Optional[torch.Tensor] = None,
        coarse_grained_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute TCP loss.

        Args:
            predicted_complexity: Predicted complexity [B]
            task_type_labels: Optional binary labels (1=fine-grained, 0=coarse) [B]
            fine_grained_mask: Boolean mask for fine-grained samples [B]
            coarse_grained_mask: Boolean mask for coarse-grained samples [B]

        Returns:
            Total loss scalar
        """
        loss = 0.0

        # Supervised loss with task type labels
        if task_type_labels is not None:
            loss = loss + self.bce(predicted_complexity, task_type_labels.float())

        # Contrastive loss: fine-grained should have higher complexity
        if fine_grained_mask is not None and coarse_grained_mask is not None:
            fine_complexity = predicted_complexity[fine_grained_mask]
            coarse_complexity = predicted_complexity[coarse_grained_mask]

            if len(fine_complexity) > 0 and len(coarse_complexity) > 0:
                # Margin loss: fine - coarse > margin
                diff = coarse_complexity.mean() - fine_complexity.mean() + self.margin
                contrastive_loss = F.relu(diff)
                loss = loss + contrastive_loss

        return loss


# Task type keywords for rule-based baseline
FINE_GRAINED_KEYWORDS = [
    "how many", "count", "number of",
    "where is", "location", "position",
    "left", "right", "above", "below", "between",
    "what text", "read", "ocr", "word",
    "small", "detail", "specific",
]

COARSE_GRAINED_KEYWORDS = [
    "what is", "describe", "overall",
    "mood", "feeling", "atmosphere",
    "scene", "type", "category",
    "general", "main", "primarily",
]


def rule_based_complexity(prompt: str) -> float:
    """
    Rule-based complexity estimation (baseline for comparison).

    Args:
        prompt: Text prompt string

    Returns:
        Complexity score in [0, 1]
    """
    prompt_lower = prompt.lower()

    fine_count = sum(1 for kw in FINE_GRAINED_KEYWORDS if kw in prompt_lower)
    coarse_count = sum(1 for kw in COARSE_GRAINED_KEYWORDS if kw in prompt_lower)

    if fine_count + coarse_count == 0:
        return 0.5  # Default to medium complexity

    return fine_count / (fine_count + coarse_count)
