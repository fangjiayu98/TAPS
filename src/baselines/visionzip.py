"""
VisionZip [arXiv 2024]
"VisionZip: Longer is Better but Not Necessary in Vision Language Models"

Vision encoder-side compression:
- Compresses tokens before feeding to LLM
- Uses CLS-attention from vision encoder
- Cannot leverage text information for compression

Limitations:
- Compression happens at vision encoder (before text is available)
- Cannot use text information to guide compression
- No task awareness possible
"""

import torch
import torch.nn as nn
from typing import Optional, Dict
from .base_pruner import BasePruner, PrunerOutput


class VisionZipPruner(BasePruner):
    """
    VisionZip: Vision encoder-side token compression.

    Algorithm:
        1. Use CLS token attention from vision encoder to rank patches
        2. Select top-K patches as dominant tokens
        3. Merge remaining patches into dominant tokens by similarity
        4. Output compressed visual tokens to LLM

    Key difference from LLM-side methods:
        - Compression at vision encoder output → no text guidance
        - Simpler but less informative ranking
    """

    def __init__(
        self,
        keep_ratio: float = 0.3,
        use_cls_attention: bool = True,
        num_visual_tokens: int = 576,
    ):
        super().__init__(name="VisionZip", num_visual_tokens=num_visual_tokens)
        self.keep_ratio = keep_ratio
        self.use_cls_attention = use_cls_attention

    def prune(
        self,
        visual_tokens: torch.Tensor,
        attention: torch.Tensor,
        text_tokens: Optional[torch.Tensor] = None,
        layer_idx: int = 0,
        vision_cls_attention: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> PrunerOutput:
        """
        VisionZip pruning - uses vision encoder attention only.
        Does NOT use text information (key limitation).
        """
        B, M, d = visual_tokens.shape
        R = max(1, int(M * self.keep_ratio))

        if vision_cls_attention is not None and self.use_cls_attention:
            # Use CLS token attention from vision encoder
            importance = vision_cls_attention  # [B, M]
        else:
            # Fallback: use visual self-attention (no text info)
            v2v = attention[:, :, :M, :M]
            importance = v2v.mean(dim=(1, -1))  # [B, M]

        # Select top-R dominant tokens
        _, top_indices = importance.topk(R, dim=-1)
        top_indices_sorted = top_indices.sort(dim=-1)[0]

        # Gather dominant tokens
        dominant = torch.gather(
            visual_tokens, 1, top_indices_sorted.unsqueeze(-1).expand(-1, -1, d)
        )

        # Merge remaining tokens into nearest dominant token
        all_indices = torch.arange(M, device=visual_tokens.device)
        for b in range(B):
            kept_set = set(top_indices_sorted[b].tolist())
            remaining_idx = [i for i in range(M) if i not in kept_set]

            if remaining_idx:
                remaining_tokens = visual_tokens[b, remaining_idx]  # [R', d]
                # Similarity to dominant tokens
                dom_norm = nn.functional.normalize(dominant[b], dim=-1)
                rem_norm = nn.functional.normalize(remaining_tokens, dim=-1)
                sim = torch.mm(rem_norm, dom_norm.t())  # [R', R]
                assignments = sim.argmax(dim=-1)  # [R']

                # Merge (simple average, VisionZip style)
                for j, rem_tok in enumerate(remaining_tokens):
                    target = assignments[j]
                    dominant[b, target] = (dominant[b, target] + rem_tok * 0.1) / 1.1

        mask = torch.ones(B, R, dtype=torch.bool, device=visual_tokens.device)

        return PrunerOutput(
            compressed_tokens=dominant,
            token_mask=mask,
            num_kept=torch.full((B,), R, device=visual_tokens.device),
            keep_ratio=torch.full((B,), self.keep_ratio, device=visual_tokens.device),
            merge_ratio=torch.zeros(B, device=visual_tokens.device),
            prune_ratio=torch.full((B,), 1 - self.keep_ratio, device=visual_tokens.device),
        )

    def get_method_info(self) -> Dict:
        return {
            "name": "VisionZip [arXiv 2024]",
            "extra_params": 0,
            "adaptive": False,
            "instance_wise": False,
            "layer_wise": False,
            "task_aware": False,
            "deep_signal": False,
            "uses_merge": False,
            "training_free": True,
        }
