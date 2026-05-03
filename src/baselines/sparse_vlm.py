"""
SparseVLM [arXiv 2024]
"SparseVLM: Visual Token Sparsification for Efficient VLM Inference"

Progressive layer-wise sparsification:
- Gradually reduces tokens across layers
- Uses attention to determine token importance
- Training-free approach

Limitations:
- No instance-level adaptivity
- Task-agnostic
- No merging mechanism
"""

import torch
import torch.nn as nn
from typing import Optional, Dict
from .base_pruner import BasePruner, PrunerOutput


class SparseVLMPruner(BasePruner):
    """
    SparseVLM: Progressive layer-wise token sparsification.

    Algorithm:
        1. Define a per-layer token budget schedule
        2. At each pruning layer, compute importance from attention
        3. Keep top-K tokens at that layer
        4. Gradually reduce K across layers

    Token budget schedule:
        R(l) = M * (1 - (l - K_start) / (L - K_start) * (1 - keep_ratio))
    """

    def __init__(
        self,
        keep_ratio: float = 0.3,
        start_layer: int = 2,
        end_layer: int = 32,
        num_prune_layers: int = 4,
        num_visual_tokens: int = 576,
    ):
        super().__init__(name="SparseVLM", num_visual_tokens=num_visual_tokens)
        self.keep_ratio = keep_ratio
        self.start_layer = start_layer
        self.end_layer = end_layer
        self.num_prune_layers = num_prune_layers

        # Compute pruning layer schedule
        total_range = end_layer - start_layer
        step = total_range // (num_prune_layers + 1)
        self.prune_layers = [start_layer + step * (i + 1) for i in range(num_prune_layers)]

    def _get_budget_at_layer(self, layer_idx: int, M: int) -> int:
        """Compute token budget at a given layer."""
        if layer_idx < self.start_layer:
            return M

        # Find which pruning stage we're at
        stage = sum(1 for pl in self.prune_layers if layer_idx >= pl)
        ratio = 1 - stage / self.num_prune_layers * (1 - self.keep_ratio)
        return max(1, int(M * ratio))

    def prune(
        self,
        visual_tokens: torch.Tensor,
        attention: torch.Tensor,
        text_tokens: Optional[torch.Tensor] = None,
        layer_idx: int = 2,
        **kwargs,
    ) -> PrunerOutput:
        B, M, d = visual_tokens.shape

        # Only prune at designated layers
        if layer_idx not in self.prune_layers:
            return PrunerOutput(
                compressed_tokens=visual_tokens,
                token_mask=torch.ones(B, M, dtype=torch.bool, device=visual_tokens.device),
                num_kept=torch.full((B,), M, device=visual_tokens.device),
            )

        R = self._get_budget_at_layer(layer_idx, self.num_visual_tokens)
        R = min(R, M)  # Can't keep more than we have

        # Importance from text-to-visual attention
        if attention.shape[2] > M:
            t2v = attention[:, :, M:, :M]
            importance = t2v.mean(dim=(1, 2))  # [B, M]
        else:
            importance = attention[:, :, :M, :M].mean(dim=(1, -1))

        # Select top-R tokens
        _, top_indices = importance.topk(R, dim=-1)
        top_indices_sorted = top_indices.sort(dim=-1)[0]

        compressed = torch.gather(
            visual_tokens, 1, top_indices_sorted.unsqueeze(-1).expand(-1, -1, d)
        )

        decisions = torch.zeros(B, M, dtype=torch.long, device=visual_tokens.device)
        decisions.scatter_(1, top_indices_sorted, 2)

        mask = torch.ones(B, R, dtype=torch.bool, device=visual_tokens.device)
        actual_ratio = R / self.num_visual_tokens

        return PrunerOutput(
            compressed_tokens=compressed,
            token_mask=mask,
            num_kept=torch.full((B,), R, device=visual_tokens.device),
            decisions=decisions,
            keep_ratio=torch.full((B,), actual_ratio, device=visual_tokens.device),
            merge_ratio=torch.zeros(B, device=visual_tokens.device),
            prune_ratio=torch.full((B,), 1 - actual_ratio, device=visual_tokens.device),
        )

    def get_method_info(self) -> Dict:
        return {
            "name": "SparseVLM [arXiv 2024]",
            "extra_params": 0,
            "adaptive": False,
            "instance_wise": False,
            "layer_wise": True,
            "task_aware": False,
            "deep_signal": False,
            "uses_merge": False,
            "training_free": True,
        }
