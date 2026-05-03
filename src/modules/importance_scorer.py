"""
Importance Scorer Module

计算视觉token的综合重要性分数，沿用ATP-LLaVA的设计并扩展。

Importance score computation:
    Self-modal importance (visual token mutual attention):
        S_n^self = (1/M) × Σ_{m=1}^{M} A_logits(v_n, v_m)

    Cross-modal importance (text attention to visual tokens):
        S_n^cross = (1/N) × Σ_{m=1}^{N} A(v_n, q_m)

    Combined importance:
        S_n = α × S_n^self + (1-α) × S_n^cross
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict
from dataclasses import dataclass


@dataclass
class ImportanceScorerConfig:
    """Configuration for Importance Scorer."""
    alpha: float = 0.5  # Weight for self-modal importance
    num_heads: int = 32  # Number of attention heads
    use_logits: bool = True  # Use attention logits (pre-softmax) for self-modal
    head_aggregation: str = "mean"  # "mean", "max", or "learned"
    hidden_dim: int = 4096
    normalize: bool = True  # Whether to normalize scores to [0, 1]


class ImportanceScorer(nn.Module):
    """
    Visual Token Importance Scorer

    Computes importance scores for visual tokens using both
    self-modal and cross-modal attention signals.
    """

    def __init__(self, config: Optional[ImportanceScorerConfig] = None):
        super().__init__()
        self.config = config or ImportanceScorerConfig()

        # Learned head aggregation weights
        if self.config.head_aggregation == "learned":
            self.head_weights = nn.Parameter(
                torch.ones(self.config.num_heads) / self.config.num_heads
            )
        else:
            self.head_weights = None

        # Learnable alpha (optional)
        self.alpha = nn.Parameter(torch.tensor(self.config.alpha))

        # Learnable gate for deep importance fusion
        # Initialize to -2.0 so sigmoid → ~0.12, conservative start for untrained signal
        self.deep_gate = nn.Parameter(torch.tensor(-2.0))

    def compute_self_modal_importance(
        self,
        attention: torch.Tensor,
        num_visual_tokens: int,
        use_logits: bool = True,
    ) -> torch.Tensor:
        """
        Compute self-modal importance (visual tokens attending to each other).

        Args:
            attention: Attention weights or logits [B, H, S, S]
            num_visual_tokens: Number of visual tokens M
            use_logits: Whether attention is pre-softmax logits

        Returns:
            Self-modal importance [B, M]
        """
        B, H, S, _ = attention.shape
        M = num_visual_tokens

        # Extract visual-to-visual attention
        # visual tokens are assumed to be the first M tokens
        v2v_attention = attention[:, :, :M, :M]  # [B, H, M, M]

        if use_logits:
            # Use raw logits (pre-softmax) for self-modal importance
            self_importance = v2v_attention.mean(dim=-1)  # [B, H, M]
        else:
            # Use attention weights (post-softmax)
            self_importance = v2v_attention.sum(dim=-1)  # [B, H, M]

        # Aggregate across heads
        self_importance = self._aggregate_heads(self_importance)  # [B, M]

        return self_importance

    def compute_cross_modal_importance(
        self,
        attention: torch.Tensor,
        num_visual_tokens: int,
    ) -> torch.Tensor:
        """
        Compute cross-modal importance (text tokens attending to visual tokens).

        Args:
            attention: Attention weights [B, H, S, S]
            num_visual_tokens: Number of visual tokens M

        Returns:
            Cross-modal importance [B, M]
        """
        B, H, S, _ = attention.shape
        M = num_visual_tokens

        # Extract text-to-visual attention
        # Text tokens are from position M onwards
        t2v_attention = attention[:, :, M:, :M]  # [B, H, N, M]

        # Average over text tokens
        cross_importance = t2v_attention.mean(dim=2)  # [B, H, M]

        # Aggregate across heads
        cross_importance = self._aggregate_heads(cross_importance)  # [B, M]

        return cross_importance

    def _aggregate_heads(self, per_head_scores: torch.Tensor) -> torch.Tensor:
        """
        Aggregate scores across attention heads.

        Args:
            per_head_scores: Scores per head [B, H, M]

        Returns:
            Aggregated scores [B, M]
        """
        if self.config.head_aggregation == "mean":
            return per_head_scores.mean(dim=1)
        elif self.config.head_aggregation == "max":
            return per_head_scores.max(dim=1)[0]
        elif self.config.head_aggregation == "learned" and self.head_weights is not None:
            weights = F.softmax(self.head_weights, dim=0)  # [H]
            return torch.einsum("bhm,h->bm", per_head_scores, weights)
        else:
            return per_head_scores.mean(dim=1)

    def forward(
        self,
        attention: torch.Tensor,
        num_visual_tokens: int,
        attention_logits: Optional[torch.Tensor] = None,
        deep_importance: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute combined importance scores.

        Args:
            attention: Attention weights (post-softmax) [B, H, S, S]
            num_visual_tokens: Number of visual tokens M
            attention_logits: Optional pre-softmax attention logits [B, H, S, S]
            deep_importance: Optional importance from deep semantic guide [B, M]

        Returns:
            Dictionary with:
                - combined: Combined importance scores [B, M]
                - self_modal: Self-modal importance [B, M]
                - cross_modal: Cross-modal importance [B, M]
        """
        # Self-modal importance
        attn_for_self = attention_logits if (attention_logits is not None and self.config.use_logits) else attention
        self_importance = self.compute_self_modal_importance(
            attn_for_self,
            num_visual_tokens,
            use_logits=(attention_logits is not None and self.config.use_logits),
        )

        # Cross-modal importance
        cross_importance = self.compute_cross_modal_importance(
            attention,
            num_visual_tokens,
        )

        # Combine with learnable alpha
        alpha = torch.sigmoid(self.alpha)
        combined = alpha * self_importance + (1 - alpha) * cross_importance

        # Incorporate deep semantic guide signal with learnable gate (additive blending)
        if deep_importance is not None:
            gate = torch.sigmoid(self.deep_gate)
            combined = (1 - gate) * combined + gate * deep_importance

        # Normalize to [0, 1]
        if self.config.normalize:
            combined = self._normalize(combined)

        return {
            "combined": combined,
            "self_modal": self_importance,
            "cross_modal": cross_importance,
        }

    def _normalize(self, scores: torch.Tensor) -> torch.Tensor:
        """Normalize scores to [0, 1] per batch."""
        min_val = scores.min(dim=-1, keepdim=True)[0]
        max_val = scores.max(dim=-1, keepdim=True)[0]
        return (scores - min_val) / (max_val - min_val + 1e-8)
