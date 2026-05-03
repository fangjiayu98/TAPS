"""
LLaVA-PruMerge [arXiv 2024]
"LLaVA-PruMerge: Adaptive Token Reduction for Efficient Large Multimodal Models"

Combines pruning and merging with FIXED ratios:
- Prune low-importance tokens
- Merge similar tokens via clustering
- No adaptivity (fixed ratios)

Limitations:
- Fixed pruning and merging ratios
- No task awareness
- No deep-layer guidance
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict
from .base_pruner import BasePruner, PrunerOutput


class PruMergePruner(BasePruner):
    """
    LLaVA-PruMerge: Fixed-ratio prune then merge.

    Algorithm:
        1. Compute importance via CLS-token attention
        2. Select top-K tokens as "important" (fixed ratio)
        3. Among remaining tokens, cluster by similarity
        4. Merge each cluster into a single token via average
        5. Final tokens = important tokens + merged cluster centroids

    vs TAPS-VLM:
        - PruMerge: Fixed ratio, no task awareness, simple average merge
        - TAPS-VLM: Adaptive ratio, task-aware, importance-weighted merge
    """

    def __init__(
        self,
        keep_ratio: float = 0.3,
        merge_ratio: float = 0.2,
        num_visual_tokens: int = 576,
        num_clusters: int = 10,
    ):
        super().__init__(name="LLaVA-PruMerge", num_visual_tokens=num_visual_tokens)
        self.keep_ratio = keep_ratio
        self.merge_ratio = merge_ratio
        self.num_clusters = num_clusters

    def _cluster_merge(
        self,
        tokens: torch.Tensor,
        num_clusters: int,
    ) -> torch.Tensor:
        """
        Merge tokens via cosine similarity-based clustering.

        Args:
            tokens: Tokens to merge [K, d]
            num_clusters: Number of output clusters

        Returns:
            Merged tokens [num_clusters, d]
        """
        K, d = tokens.shape
        if K <= num_clusters:
            return tokens

        # Cosine similarity based greedy clustering
        normalized = F.normalize(tokens, dim=-1)
        similarity = torch.mm(normalized, normalized.t())  # [K, K]

        # Greedy assignment: assign to most similar existing centroid
        assignments = torch.zeros(K, dtype=torch.long, device=tokens.device)
        centroids = [tokens[0]]
        assignments[0] = 0

        for i in range(1, K):
            if len(centroids) < num_clusters:
                # Check if this token is similar enough to existing centroids
                centroid_stack = torch.stack(centroids)
                sims = F.cosine_similarity(
                    tokens[i].unsqueeze(0), centroid_stack, dim=-1
                )
                max_sim = sims.max()

                if max_sim < 0.8:  # New cluster
                    assignments[i] = len(centroids)
                    centroids.append(tokens[i])
                else:
                    assignments[i] = sims.argmax()
            else:
                centroid_stack = torch.stack(centroids)
                sims = F.cosine_similarity(
                    tokens[i].unsqueeze(0), centroid_stack, dim=-1
                )
                assignments[i] = sims.argmax()

        # Average within clusters
        merged = []
        for c in range(len(centroids)):
            cluster_mask = assignments == c
            if cluster_mask.any():
                merged.append(tokens[cluster_mask].mean(dim=0))

        result = torch.stack(merged)

        # Pad if fewer clusters
        if result.shape[0] < num_clusters:
            padding = torch.zeros(
                num_clusters - result.shape[0], d, device=tokens.device
            )
            result = torch.cat([result, padding], dim=0)

        return result[:num_clusters]

    def prune(
        self,
        visual_tokens: torch.Tensor,
        attention: torch.Tensor,
        text_tokens: Optional[torch.Tensor] = None,
        layer_idx: int = 2,
        **kwargs,
    ) -> PrunerOutput:
        B, M, d = visual_tokens.shape

        # Step 1: Compute importance
        if attention.shape[2] > M:
            t2v = attention[:, :, M:, :M]
            importance = t2v.mean(dim=(1, 2))
        else:
            importance = attention[:, :, :M, :M].mean(dim=(1, -1))

        # Step 2: Fixed-ratio pruning
        R_keep = max(1, int(M * self.keep_ratio))
        R_merge = max(0, int(M * self.merge_ratio))
        num_clusters = min(R_merge, self.num_clusters)

        _, sorted_indices = importance.sort(dim=-1, descending=True)

        results = []
        for b in range(B):
            keep_idx = sorted_indices[b, :R_keep]
            merge_idx = sorted_indices[b, R_keep:R_keep + R_merge * 3]

            keep_tokens = visual_tokens[b, keep_idx]

            if num_clusters > 0 and len(merge_idx) > 0:
                merge_tokens = visual_tokens[b, merge_idx]
                merged = self._cluster_merge(merge_tokens, num_clusters)
                result = torch.cat([keep_tokens, merged], dim=0)
            else:
                result = keep_tokens

            results.append(result)

        max_len = max(r.shape[0] for r in results)
        compressed = torch.zeros(B, max_len, d, device=visual_tokens.device)
        mask = torch.zeros(B, max_len, dtype=torch.bool, device=visual_tokens.device)

        for b in range(B):
            compressed[b, :results[b].shape[0]] = results[b]
            mask[b, :results[b].shape[0]] = True

        num_kept = mask.sum(dim=-1)

        return PrunerOutput(
            compressed_tokens=compressed,
            token_mask=mask,
            num_kept=num_kept,
            keep_ratio=torch.full((B,), self.keep_ratio, device=visual_tokens.device),
            merge_ratio=torch.full((B,), self.merge_ratio, device=visual_tokens.device),
            prune_ratio=torch.full((B,), 1 - self.keep_ratio - self.merge_ratio, device=visual_tokens.device),
        )

    def get_method_info(self) -> Dict:
        return {
            "name": "LLaVA-PruMerge [arXiv 2024]",
            "extra_params": 0,
            "adaptive": False,
            "instance_wise": False,
            "layer_wise": False,
            "task_aware": False,
            "deep_signal": False,
            "uses_merge": True,  # Fixed merging
            "training_free": True,
        }
