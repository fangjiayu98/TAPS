"""
FastV [ECCV 2024]
"An Image is Worth 1/2 Tokens After Layer 2"

Fixed-ratio pruning at layer 2 based on attention scores.
Training-free, no extra parameters.

Limitations:
- No adaptive capability, fixed pruning ratio
- Uses only early-layer (layer 2) attention → inaccurate
- Task-agnostic: same pruning for counting vs scene understanding
"""

import torch
import torch.nn as nn
from typing import Optional, Dict
from .base_pruner import BasePruner, PrunerOutput


class FastVPruner(BasePruner):
    """
    FastV: Fixed-ratio attention-based pruning at a fixed layer.

    Algorithm:
        1. At layer K (default=2), compute text-to-visual attention
        2. Average across heads and text tokens
        3. Keep top-R tokens by attention score
        4. Discard the rest

    This is the simplest baseline with no adaptivity.
    """

    def __init__(
        self,
        keep_ratio: float = 0.5,
        prune_layer: int = 2,
        num_visual_tokens: int = 576,
    ):
        super().__init__(name="FastV", num_visual_tokens=num_visual_tokens)
        self.keep_ratio = keep_ratio
        self.prune_layer = prune_layer

    def prune(
        self,
        visual_tokens: torch.Tensor,
        attention: torch.Tensor,
        text_tokens: Optional[torch.Tensor] = None,
        layer_idx: int = 2,
        **kwargs,
    ) -> PrunerOutput:
        """
        Fixed-ratio pruning based on attention scores.
        """
        B, M, d = visual_tokens.shape
        H = attention.shape[1]

        # Only prune at the designated layer
        if layer_idx != self.prune_layer:
            return PrunerOutput(
                compressed_tokens=visual_tokens,
                token_mask=torch.ones(B, M, dtype=torch.bool, device=visual_tokens.device),
                num_kept=torch.full((B,), M, device=visual_tokens.device),
            )

        # Number of tokens to keep
        R = max(1, int(M * self.keep_ratio))

        # Compute importance: average text-to-visual attention
        # text tokens are after visual tokens in the sequence
        t2v_attention = attention[:, :, M:, :M]  # [B, H, N, M]
        importance = t2v_attention.mean(dim=(1, 2))  # [B, M]

        # Select top-R tokens
        _, top_indices = importance.topk(R, dim=-1)  # [B, R]
        top_indices_sorted = top_indices.sort(dim=-1)[0]

        # Gather tokens
        compressed = torch.gather(
            visual_tokens, 1, top_indices_sorted.unsqueeze(-1).expand(-1, -1, d)
        )

        # Create decisions
        decisions = torch.zeros(B, M, dtype=torch.long, device=visual_tokens.device)
        decisions.scatter_(1, top_indices_sorted, 2)  # 2=KEEP

        mask = torch.ones(B, R, dtype=torch.bool, device=visual_tokens.device)

        return PrunerOutput(
            compressed_tokens=compressed,
            token_mask=mask,
            num_kept=torch.full((B,), R, device=visual_tokens.device),
            decisions=decisions,
            keep_ratio=torch.full((B,), self.keep_ratio, device=visual_tokens.device),
            merge_ratio=torch.zeros(B, device=visual_tokens.device),
            prune_ratio=torch.full((B,), 1 - self.keep_ratio, device=visual_tokens.device),
        )

    def get_method_info(self) -> Dict:
        return {
            "name": "FastV [ECCV 2024]",
            "extra_params": 0,
            "adaptive": False,
            "instance_wise": False,
            "layer_wise": False,
            "task_aware": False,
            "deep_signal": False,
            "uses_merge": False,
            "training_free": True,
        }
