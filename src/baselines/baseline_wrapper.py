"""
Baseline Wrapper - Unified interface for SOTA comparison.

Wraps all baselines + TAPS-VLM under the same API for fair evaluation.
"""

import torch
import torch.nn as nn
from typing import Dict, Optional, Any, List
from .base_pruner import BasePruner, PrunerOutput
from .fastv import FastVPruner
from .atp_llava import ATPLLaVAPruner
from .sparse_vlm import SparseVLMPruner
from .prumerge import PruMergePruner
from .visionzip import VisionZipPruner


BASELINE_REGISTRY: Dict[str, type] = {
    "fastv": FastVPruner,
    "atp_llava": ATPLLaVAPruner,
    "sparse_vlm": SparseVLMPruner,
    "prumerge": PruMergePruner,
    "visionzip": VisionZipPruner,
}


class TAPSVLMPrunerAdapter(BasePruner):
    """
    Adapter that wraps TAPS-VLM modules into BasePruner interface
    for fair comparison with baselines.
    """

    def __init__(self, taps_vlm_model):
        super().__init__(name="TAPS-VLM (Ours)", num_visual_tokens=taps_vlm_model.config.num_visual_tokens)
        self.model = taps_vlm_model

    def prune(
        self,
        visual_tokens: torch.Tensor,
        attention: torch.Tensor,
        text_tokens: Optional[torch.Tensor] = None,
        layer_idx: int = 2,
        **kwargs,
    ) -> PrunerOutput:
        B, M, d = visual_tokens.shape

        # TCP
        if self.model.tcp is not None and text_tokens is not None:
            tcp_out = self.model.tcp(text_tokens)
            complexity = tcp_out["complexity"]
        else:
            complexity = torch.full((B,), 0.5, device=visual_tokens.device)

        # Deep guide
        deep_importance = None
        if self.model.deep_guide is not None:
            guide_out = self.model.deep_guide(
                attention, visual_tokens, text_tokens if text_tokens is not None else visual_tokens[:, :1, :].expand(-1, 1, -1),
            )
            deep_importance = guide_out["importance_signal"]

        # Importance scorer
        score_out = self.model.importance_scorer(
            attention, M, deep_importance=deep_importance,
        )

        # PMS
        if self.model.pms is not None:
            pms_out = self.model.pms(
                visual_tokens, score_out["combined"], complexity, return_decisions=True,
            )
            return PrunerOutput(
                compressed_tokens=pms_out["compressed_tokens"],
                token_mask=pms_out["token_mask"],
                num_kept=pms_out["num_kept"],
                decisions=pms_out.get("decisions"),
                keep_ratio=pms_out.get("keep_ratio"),
                merge_ratio=pms_out.get("merge_ratio"),
                prune_ratio=pms_out.get("prune_ratio"),
            )

        return PrunerOutput(
            compressed_tokens=visual_tokens,
            token_mask=torch.ones(B, M, dtype=torch.bool, device=visual_tokens.device),
            num_kept=torch.full((B,), M, device=visual_tokens.device),
        )

    def get_method_info(self) -> Dict:
        return {
            "name": "TAPS-VLM (Ours)",
            "extra_params": self.model.get_trainable_params().get("total_trainable", 0),
            "adaptive": True,
            "instance_wise": True,
            "layer_wise": True,
            "task_aware": True,
            "deep_signal": True,
            "uses_merge": True,
            "training_free": False,
        }


class BaselineWrapper:
    """
    Unified wrapper for running all baselines under the same conditions.

    Usage:
        wrapper = BaselineWrapper(num_visual_tokens=576, keep_ratio=0.22)
        results = wrapper.compare_all(visual_tokens, attention, text_tokens)
    """

    def __init__(
        self,
        num_visual_tokens: int = 576,
        keep_ratio: float = 0.22,
        taps_vlm_model: Optional[Any] = None,
    ):
        self.num_visual_tokens = num_visual_tokens
        self.keep_ratio = keep_ratio

        # Initialize all baselines with the SAME keep ratio for fairness
        self.methods: Dict[str, BasePruner] = {
            "FastV": FastVPruner(
                keep_ratio=keep_ratio, num_visual_tokens=num_visual_tokens,
            ),
            "ATP-LLaVA": ATPLLaVAPruner(
                default_keep_ratio=keep_ratio, num_visual_tokens=num_visual_tokens,
                hidden_dim=4096, learnable_threshold=False,
            ),
            "SparseVLM": SparseVLMPruner(
                keep_ratio=keep_ratio, num_visual_tokens=num_visual_tokens,
            ),
            "LLaVA-PruMerge": PruMergePruner(
                keep_ratio=keep_ratio, merge_ratio=0.15,
                num_visual_tokens=num_visual_tokens,
            ),
            "VisionZip": VisionZipPruner(
                keep_ratio=keep_ratio, num_visual_tokens=num_visual_tokens,
            ),
        }

        if taps_vlm_model is not None:
            self.methods["TAPS-VLM (Ours)"] = TAPSVLMPrunerAdapter(taps_vlm_model)

    @torch.no_grad()
    def compare_all(
        self,
        visual_tokens: torch.Tensor,
        attention: torch.Tensor,
        text_tokens: Optional[torch.Tensor] = None,
        layer_idx: int = 2,
    ) -> Dict[str, PrunerOutput]:
        """Run all methods on the same input for comparison."""
        results = {}
        for name, method in self.methods.items():
            method.eval()
            output = method.prune(
                visual_tokens, attention, text_tokens, layer_idx,
            )
            results[name] = output
        return results

    def get_comparison_table(self) -> List[Dict]:
        """Generate method feature comparison table."""
        table = []
        for name, method in self.methods.items():
            info = method.get_method_info()
            table.append(info)
        return table

    def print_comparison_table(self):
        """Print method feature comparison."""
        table = self.get_comparison_table()

        header = f"{'Method':<25} {'Params':>8} {'Adapt':>6} {'Inst':>5} " \
                 f"{'Layer':>6} {'Task':>5} {'Deep':>5} {'Merge':>6} {'TrFree':>7}"
        print("=" * len(header))
        print("TAPS-VLM vs SOTA: Feature Comparison")
        print("=" * len(header))
        print(header)
        print("-" * len(header))

        for info in table:
            row = (
                f"{info['name']:<25} "
                f"{info['extra_params']:>8} "
                f"{'Y' if info['adaptive'] else 'N':>6} "
                f"{'Y' if info.get('instance_wise') else 'N':>5} "
                f"{'Y' if info.get('layer_wise') else 'N':>6} "
                f"{'Y' if info['task_aware'] else 'N':>5} "
                f"{'Y' if info.get('deep_signal') else 'N':>5} "
                f"{'Y' if info['uses_merge'] else 'N':>6} "
                f"{'Y' if info['training_free'] else 'N':>7}"
            )
            print(row)
        print("=" * len(header))
