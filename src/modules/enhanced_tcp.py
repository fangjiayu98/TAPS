"""
Enhanced Task Complexity Predictor

Improvements over basic TCP:
1. Multi-head attention pooling (captures richer prompt semantics)
2. Contrastive complexity learning with hard negatives
3. Auxiliary keyword-based warm-start
4. Gradient-based budget allocation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, List, Tuple
from dataclasses import dataclass


@dataclass
class EnhancedTCPConfig:
    hidden_dim: int = 4096
    intermediate_dim: int = 512
    num_attention_heads: int = 4
    dropout: float = 0.1
    r_min: int = 64
    r_max: int = 192
    num_visual_tokens: int = 576
    temperature: float = 1.0
    use_attention_pooling: bool = True
    contrastive_margin: float = 0.3
    warmstart_epochs: int = 1


class AttentionPooling(nn.Module):
    """Multi-head attention pooling for text embeddings."""

    def __init__(self, hidden_dim: int, num_heads: int = 4):
        super().__init__()
        self.num_heads = num_heads
        self.query = nn.Parameter(torch.randn(1, num_heads, hidden_dim // num_heads))
        self.key_proj = nn.Linear(hidden_dim, hidden_dim)
        self.value_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.scale = (hidden_dim // num_heads) ** -0.5

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: [B, N, d]
            mask: [B, N] (optional)
        Returns:
            pooled: [B, d]
        """
        B, N, d = x.shape
        h = self.num_heads
        head_dim = d // h

        # Project
        K = self.key_proj(x).view(B, N, h, head_dim).transpose(1, 2)  # [B, h, N, hd]
        V = self.value_proj(x).view(B, N, h, head_dim).transpose(1, 2)
        Q = self.query.expand(B, -1, -1).unsqueeze(2)  # [B, h, 1, hd]

        # Attention
        attn = torch.matmul(Q, K.transpose(-2, -1)) * self.scale  # [B, h, 1, N]
        if mask is not None:
            attn = attn.masked_fill(~mask.bool().unsqueeze(1).unsqueeze(2), float("-inf"))
        attn = F.softmax(attn, dim=-1)

        out = torch.matmul(attn, V)  # [B, h, 1, hd]
        out = out.squeeze(2).reshape(B, d)  # [B, d]

        return self.out_proj(out)


class EnhancedTCP(nn.Module):
    """
    Enhanced Task Complexity Predictor.

    Architecture:
        AttentionPooling(X_q) → MLP → complexity c ∈ [0, 1]

    Training:
        1. Warm-start with keyword-based pseudo-labels
        2. Contrastive learning between fine-grained and coarse-grained prompts
        3. Joint training with downstream task loss
    """

    def __init__(self, config: Optional[EnhancedTCPConfig] = None):
        super().__init__()
        self.config = config or EnhancedTCPConfig()

        # Pooling
        if self.config.use_attention_pooling:
            self.pooling = AttentionPooling(
                self.config.hidden_dim, self.config.num_attention_heads,
            )
        else:
            self.pooling = None

        # Prediction MLP
        self.predictor = nn.Sequential(
            nn.LayerNorm(self.config.hidden_dim),
            nn.Linear(self.config.hidden_dim, self.config.intermediate_dim),
            nn.GELU(),
            nn.Dropout(self.config.dropout),
            nn.Linear(self.config.intermediate_dim, self.config.intermediate_dim // 2),
            nn.GELU(),
            nn.Linear(self.config.intermediate_dim // 2, 1),
        )

        self._init_weights()

    def _init_weights(self):
        for module in self.predictor:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(
        self,
        text_embeddings: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        return_budget: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            text_embeddings: [B, N, d]
            attention_mask: [B, N]
            return_budget: compute token budget

        Returns:
            complexity, target_tokens, pruning_ratio
        """
        # Pooling
        if self.pooling is not None:
            pooled = self.pooling(text_embeddings, attention_mask)  # [B, d]
        else:
            if attention_mask is not None:
                mask_f = attention_mask.unsqueeze(-1).float()
                pooled = (text_embeddings * mask_f).sum(1) / mask_f.sum(1).clamp(min=1)
            else:
                pooled = text_embeddings.mean(dim=1)

        logits = self.predictor(pooled).squeeze(-1)  # [B]
        complexity = torch.sigmoid(logits / self.config.temperature)

        result = {"complexity": complexity}

        if return_budget:
            r_min = self.config.r_min
            r_max = self.config.r_max
            target_tokens = (r_min + complexity * (r_max - r_min)).round().long()
            pruning_ratio = 1 - target_tokens.float() / self.config.num_visual_tokens
            result["target_tokens"] = target_tokens
            result["pruning_ratio"] = pruning_ratio

        return result


class EnhancedTCPLoss(nn.Module):
    """
    Enhanced TCP loss with:
    1. BCE with pseudo-labels
    2. Contrastive loss (fine-grained vs coarse-grained)
    3. Consistency regularization
    """

    def __init__(self, margin: float = 0.3, lambda_contrast: float = 0.5):
        super().__init__()
        self.margin = margin
        self.lambda_contrast = lambda_contrast
        self.bce = nn.BCELoss()

    def forward(
        self,
        complexity: torch.Tensor,
        pseudo_labels: Optional[torch.Tensor] = None,
        fine_mask: Optional[torch.Tensor] = None,
        coarse_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        losses = {}

        # BCE loss (compute in float32 for autocast safety)
        if pseudo_labels is not None:
            c_f32 = complexity.float().clamp(1e-7, 1 - 1e-7)
            l_f32 = pseudo_labels.float()
            losses["bce"] = F.binary_cross_entropy(c_f32, l_f32)

        # Contrastive: fine-grained should predict HIGHER complexity
        if fine_mask is not None and coarse_mask is not None:
            fine_c = complexity.float()[fine_mask]
            coarse_c = complexity.float()[coarse_mask]
            if len(fine_c) > 0 and len(coarse_c) > 0:
                # All pairs contrastive
                diff = coarse_c.unsqueeze(0) - fine_c.unsqueeze(1) + self.margin  # [F, C]
                losses["contrastive"] = self.lambda_contrast * F.relu(diff).mean()

        # Total
        total = sum(v for v in losses.values() if isinstance(v, torch.Tensor))
        losses["total"] = total if isinstance(total, torch.Tensor) else torch.tensor(0.0)

        return losses


# ==================== Task Complexity Labeler ====================

TASK_PATTERNS = {
    # Fine-grained patterns (high complexity → c ≈ 1.0)
    "counting": {
        "keywords": ["how many", "count", "number of", "total"],
        "complexity": 0.9,
    },
    "spatial": {
        "keywords": ["where is", "left of", "right of", "above", "below",
                     "between", "next to", "in front of", "behind"],
        "complexity": 0.85,
    },
    "ocr": {
        "keywords": ["what text", "what does it say", "read", "written",
                     "word", "letter", "sign says"],
        "complexity": 0.9,
    },
    "attribute_detail": {
        "keywords": ["what color is the small", "what shape", "what material",
                     "what size is the", "what brand"],
        "complexity": 0.8,
    },
    # Coarse-grained patterns (low complexity → c ≈ 0.0)
    "scene": {
        "keywords": ["what type of scene", "describe the scene", "what is this place",
                     "where was this taken"],
        "complexity": 0.15,
    },
    "emotion": {
        "keywords": ["mood", "feeling", "emotion", "atmosphere", "vibe"],
        "complexity": 0.1,
    },
    "general": {
        "keywords": ["what is in the image", "describe", "what do you see",
                     "what is happening", "overall"],
        "complexity": 0.2,
    },
    "yes_no": {
        "keywords": ["is there", "is this", "are there", "does the"],
        "complexity": 0.3,
    },
}


def auto_label_complexity(prompt: str) -> float:
    """
    Automatically assign complexity labels to prompts.

    Used for:
    1. Warm-start TCP training with pseudo-labels
    2. Creating fine/coarse masks for contrastive learning

    Returns:
        Complexity score in [0, 1]
    """
    prompt_lower = prompt.lower().strip()
    matched_scores = []

    for pattern_name, pattern_info in TASK_PATTERNS.items():
        for kw in pattern_info["keywords"]:
            if kw in prompt_lower:
                matched_scores.append(pattern_info["complexity"])
                break

    if not matched_scores:
        return 0.5  # Unknown → medium complexity

    return max(matched_scores)  # Take highest matching complexity


def create_complexity_labels_batch(prompts: List[str]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Create complexity pseudo-labels for a batch of prompts.

    Returns:
        labels: [B] complexity labels
        fine_mask: [B] bool
        coarse_mask: [B] bool
    """
    labels = []
    fine_mask = []
    coarse_mask = []

    for prompt in prompts:
        c = auto_label_complexity(prompt)
        labels.append(c)
        fine_mask.append(c > 0.6)
        coarse_mask.append(c < 0.4)

    return (
        torch.tensor(labels, dtype=torch.float),
        torch.tensor(fine_mask, dtype=torch.bool),
        torch.tensor(coarse_mask, dtype=torch.bool),
    )
