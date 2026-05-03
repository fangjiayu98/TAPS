"""
ATP-LLaVA [CVPR 2025]
"Adaptive Token Pruning for Large Vision Language Models"

Adaptive threshold-based pruning with:
- Instance-wise adaptivity
- Layer-wise adaptivity
- Learnable thresholds

Key limitation (what we improve on):
- Task-AGNOSTIC: treats counting and scene understanding identically
- Binary decision only (Keep/Prune): no merge → information loss
- No deep-layer signal guidance
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict
from .base_pruner import BasePruner, PrunerOutput


class ATPThresholdPredictor(nn.Module):
    """Learnable threshold predictor from ATP-LLaVA."""

    def __init__(self, hidden_dim: int = 64, num_layers_pred: int = 1):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, num_layers_pred),
            nn.Sigmoid(),
        )

    def forward(self, score_features: torch.Tensor) -> torch.Tensor:
        return self.mlp(score_features)


class ATPLLaVAPruner(BasePruner):
    """
    ATP-LLaVA: Adaptive Token Pruning.

    Algorithm:
        1. Compute self-modal importance: S^self_n = mean_m A_logits(v_n, v_m)
        2. Compute cross-modal importance: S^cross_n = mean_m A(v_n, q_m)
        3. Combined: S_n = α·S^self + (1-α)·S^cross
        4. Predict threshold θ via MLP from score statistics
        5. Binary decision: S_n > θ → Keep, else → Prune (DISCARD)

    vs TAPS-VLM:
        - ATP-LLaVA: Keep or Prune (binary)
        - TAPS-VLM: Keep, Merge, or Prune (tri-classification, preserves more info)
        - ATP-LLaVA: task-agnostic
        - TAPS-VLM: task-aware via TCP
    """

    def __init__(
        self,
        alpha: float = 0.5,
        hidden_dim: int = 4096,
        num_heads: int = 32,
        num_visual_tokens: int = 576,
        default_keep_ratio: float = 0.3,
        learnable_threshold: bool = True,
    ):
        super().__init__(name="ATP-LLaVA", num_visual_tokens=num_visual_tokens)
        self.alpha = alpha
        self.num_heads = num_heads
        self.default_keep_ratio = default_keep_ratio

        if learnable_threshold:
            self.threshold_predictor = ATPThresholdPredictor(hidden_dim=64)
        else:
            self.threshold_predictor = None

    def _compute_importance(
        self,
        attention: torch.Tensor,
        num_visual: int,
    ) -> torch.Tensor:
        """
        Compute combined importance score (ATP-LLaVA style).

        Self-modal: average attention logits among visual tokens
        Cross-modal: average attention from text tokens to visual tokens
        """
        B, H, S, _ = attention.shape
        M = num_visual

        # Self-modal importance
        v2v = attention[:, :, :M, :M]
        self_importance = v2v.mean(dim=(1, -1))  # [B, M]

        # Cross-modal importance
        t2v = attention[:, :, M:, :M]
        cross_importance = t2v.mean(dim=(1, 2))  # [B, M]

        # Normalize
        self_importance = (self_importance - self_importance.min(dim=-1, keepdim=True)[0]) / (
            self_importance.max(dim=-1, keepdim=True)[0] - self_importance.min(dim=-1, keepdim=True)[0] + 1e-8
        )
        cross_importance = (cross_importance - cross_importance.min(dim=-1, keepdim=True)[0]) / (
            cross_importance.max(dim=-1, keepdim=True)[0] - cross_importance.min(dim=-1, keepdim=True)[0] + 1e-8
        )

        combined = self.alpha * self_importance + (1 - self.alpha) * cross_importance
        return combined

    def prune(
        self,
        visual_tokens: torch.Tensor,
        attention: torch.Tensor,
        text_tokens: Optional[torch.Tensor] = None,
        layer_idx: int = 2,
        **kwargs,
    ) -> PrunerOutput:
        B, M, d = visual_tokens.shape

        importance = self._compute_importance(attention, M)  # [B, M]

        # Adaptive threshold
        if self.threshold_predictor is not None:
            score_stats = torch.stack([
                importance.mean(dim=-1),
                importance.std(dim=-1),
                importance.min(dim=-1)[0],
                importance.max(dim=-1)[0],
            ], dim=-1)  # [B, 4]
            # Pad to match hidden_dim
            if score_stats.shape[-1] < 64:
                score_stats = F.pad(score_stats, (0, 64 - score_stats.shape[-1]))
            threshold = self.threshold_predictor(score_stats).squeeze(-1)  # [B]
        else:
            # Fixed: keep top-k based on ratio
            R = max(1, int(M * self.default_keep_ratio))
            threshold = importance.kthvalue(M - R, dim=-1)[0]  # [B]

        # Binary decision: Keep or Prune
        keep_mask = importance > threshold.unsqueeze(-1)  # [B, M]

        # Gather kept tokens
        results = []
        kept_counts = []
        for b in range(B):
            kept_idx = torch.where(keep_mask[b])[0]
            if len(kept_idx) == 0:
                # Keep at least one token
                kept_idx = importance[b].argmax(dim=-1, keepdim=True)
            results.append(visual_tokens[b, kept_idx])
            kept_counts.append(len(kept_idx))

        max_kept = max(kept_counts)
        compressed = torch.zeros(B, max_kept, d, device=visual_tokens.device)
        mask = torch.zeros(B, max_kept, dtype=torch.bool, device=visual_tokens.device)
        for b in range(B):
            compressed[b, :kept_counts[b]] = results[b]
            mask[b, :kept_counts[b]] = True

        decisions = keep_mask.long() * 2  # 0=prune, 2=keep

        keep_ratio = keep_mask.float().mean(dim=-1)

        return PrunerOutput(
            compressed_tokens=compressed,
            token_mask=mask,
            num_kept=torch.tensor(kept_counts, device=visual_tokens.device),
            decisions=decisions,
            keep_ratio=keep_ratio,
            merge_ratio=torch.zeros(B, device=visual_tokens.device),
            prune_ratio=1 - keep_ratio,
        )

    def get_method_info(self) -> Dict:
        return {
            "name": "ATP-LLaVA [CVPR 2025]",
            "extra_params": self.get_extra_params(),
            "adaptive": True,
            "instance_wise": True,
            "layer_wise": True,
            "task_aware": False,
            "deep_signal": False,
            "uses_merge": False,
            "training_free": False,
        }
