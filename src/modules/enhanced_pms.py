"""
Enhanced Prune-Merge Synergy Module

Performance-optimized version with:
1. Straight-Through Estimator (STE) for differentiable hard decisions
2. Batch-efficient merging (vectorized, no Python loops)
3. Gumbel-Softmax for smooth tri-classification training
4. Multi-scale similarity for better merge targets
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Tuple
from dataclasses import dataclass


@dataclass
class EnhancedPMSConfig:
    hidden_dim: int = 4096
    score_dim: int = 64
    threshold_hidden_dim: int = 128
    min_similarity: float = 0.5
    alpha: float = 0.5
    default_keep_ratio: float = 0.22
    default_merge_ratio: float = 0.15
    gumbel_temperature: float = 1.0
    gumbel_hard: bool = True
    use_multi_scale_sim: bool = True


class GumbelTriClassifier(nn.Module):
    """
    Differentiable tri-classification using Gumbel-Softmax.

    Produces soft assignments during training (gradient flow),
    hard assignments during inference (discrete decisions).
    """

    def __init__(self, score_dim: int = 64, hidden_dim: int = 128):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(score_dim + 1, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 3),  # 3 classes: Prune, Merge, Keep
        )

    def forward(
        self,
        score_features: torch.Tensor,
        complexity: torch.Tensor,
        temperature: float = 1.0,
        hard: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            score_features: Per-token features [B, M, score_dim]
            complexity: Task complexity [B]
            temperature: Gumbel-Softmax temperature
            hard: Whether to use hard decisions with STE

        Returns:
            decisions_soft: Soft probabilities [B, M, 3]
            decisions_hard: Hard decisions [B, M] (0=Prune, 1=Merge, 2=Keep)
        """
        B, M, _ = score_features.shape

        # Expand complexity and concatenate
        c_expanded = complexity.unsqueeze(1).unsqueeze(2).expand(B, M, 1)
        inputs = torch.cat([score_features, c_expanded], dim=-1)  # [B, M, score_dim+1]

        logits = self.classifier(inputs)  # [B, M, 3]

        if self.training:
            # Gumbel-Softmax for differentiable training
            decisions_soft = F.gumbel_softmax(logits, tau=temperature, hard=hard, dim=-1)
        else:
            decisions_soft = F.softmax(logits / temperature, dim=-1)

        decisions_hard = decisions_soft.argmax(dim=-1)  # [B, M]

        return decisions_soft, decisions_hard


class BatchedSemanticMerger(nn.Module):
    """
    Vectorized semantic merging - no Python loops.
    Much faster than the loop-based version for large batch sizes.
    """

    def __init__(self, hidden_dim: int, min_similarity: float = 0.5, use_multi_scale: bool = True):
        super().__init__()
        self.min_similarity = min_similarity
        self.use_multi_scale = use_multi_scale

        if use_multi_scale:
            # Multi-scale projection for better similarity
            self.proj_fine = nn.Linear(hidden_dim, hidden_dim // 4, bias=False)
            self.proj_coarse = nn.Linear(hidden_dim, hidden_dim // 4, bias=False)
        else:
            self.proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
            nn.init.eye_(self.proj.weight)

    def compute_similarity(
        self, merge_tokens: torch.Tensor, keep_tokens: torch.Tensor,
    ) -> torch.Tensor:
        """Compute similarity between merge and keep tokens."""
        if self.use_multi_scale:
            # Fine-grained similarity
            fine_m = F.normalize(self.proj_fine(merge_tokens), dim=-1)
            fine_k = F.normalize(self.proj_fine(keep_tokens), dim=-1)
            sim_fine = torch.bmm(fine_m, fine_k.transpose(1, 2))

            # Coarse similarity
            coarse_m = F.normalize(self.proj_coarse(merge_tokens), dim=-1)
            coarse_k = F.normalize(self.proj_coarse(keep_tokens), dim=-1)
            sim_coarse = torch.bmm(coarse_m, coarse_k.transpose(1, 2))

            return 0.5 * sim_fine + 0.5 * sim_coarse
        else:
            proj_m = F.normalize(self.proj(merge_tokens), dim=-1)
            proj_k = F.normalize(self.proj(keep_tokens), dim=-1)
            return torch.bmm(proj_m, proj_k.transpose(1, 2))

    def forward(
        self,
        all_tokens: torch.Tensor,
        decisions_soft: torch.Tensor,
        importance_scores: torch.Tensor,
    ) -> torch.Tensor:
        """
        Batched differentiable merging using soft decisions.

        Args:
            all_tokens: All visual tokens [B, M, d]
            decisions_soft: Soft decision probabilities [B, M, 3]
            importance_scores: Token importance [B, M]

        Returns:
            Output tokens [B, M, d] (with merged information)
        """
        B, M, d = all_tokens.shape

        # Soft weights for each category
        prune_weight = decisions_soft[:, :, 0]  # [B, M]
        merge_weight = decisions_soft[:, :, 1]  # [B, M]
        keep_weight = decisions_soft[:, :, 2]   # [B, M]

        # Compute pairwise similarity
        tok_norm = F.normalize(all_tokens, dim=-1)
        similarity = torch.bmm(tok_norm, tok_norm.transpose(1, 2))  # [B, M, M]

        # Merge contribution: each token receives weighted contribution from merge tokens
        # Weight = merge_weight * similarity * importance
        merge_contribution_weight = (
            merge_weight.unsqueeze(1) *    # [B, 1, M] - source merge prob
            similarity *                    # [B, M, M] - pairwise similarity
            importance_scores.unsqueeze(1)  # [B, 1, M] - source importance
        )  # [B, M, M]

        # Only keep tokens should receive merge contributions
        merge_contribution_weight = merge_contribution_weight * keep_weight.unsqueeze(2)  # [B, M, M]

        # Normalize
        weight_sum = merge_contribution_weight.sum(dim=-1, keepdim=True) + 1e-8
        merge_contribution_weight = merge_contribution_weight / weight_sum

        # Compute merged tokens
        merged_contribution = torch.bmm(merge_contribution_weight, all_tokens)  # [B, M, d]

        # Final tokens = original * keep_weight + merged_contribution
        output = all_tokens * keep_weight.unsqueeze(-1) + merged_contribution

        # Zero out pruned tokens
        output = output * (1 - prune_weight.unsqueeze(-1))

        return output


class EnhancedPMS(nn.Module):
    """
    Enhanced Prune-Merge Synergy Module.

    Key improvements over basic PMS:
    1. Gumbel-Softmax tri-classification (differentiable)
    2. Vectorized batched merging (fast)
    3. Multi-scale similarity (accurate merge targets)
    4. STE for hard decisions during training (stable gradients)
    """

    def __init__(self, config: Optional[EnhancedPMSConfig] = None):
        super().__init__()
        self.config = config or EnhancedPMSConfig()

        # Score feature extractor
        self.score_projector = nn.Sequential(
            nn.Linear(1, self.config.score_dim),
            nn.ReLU(),
            nn.LayerNorm(self.config.score_dim),
        )

        # Gumbel tri-classifier
        self.classifier = GumbelTriClassifier(
            score_dim=self.config.score_dim,
            hidden_dim=self.config.threshold_hidden_dim,
        )

        # Batched merger
        self.merger = BatchedSemanticMerger(
            hidden_dim=self.config.hidden_dim,
            min_similarity=self.config.min_similarity,
            use_multi_scale=self.config.use_multi_scale_sim,
        )

        self.temperature = self.config.gumbel_temperature

    def forward(
        self,
        visual_tokens: torch.Tensor,
        importance_scores: torch.Tensor,
        complexity: torch.Tensor,
        return_decisions: bool = False,
    ) -> Dict[str, torch.Tensor]:
        B, M, d = visual_tokens.shape

        # Normalize scores
        scores_norm = (importance_scores - importance_scores.min(dim=-1, keepdim=True)[0]) / (
            importance_scores.max(dim=-1, keepdim=True)[0]
            - importance_scores.min(dim=-1, keepdim=True)[0] + 1e-8
        )

        # Project scores to features
        score_features = self.score_projector(scores_norm.unsqueeze(-1))  # [B, M, score_dim]

        # Gumbel tri-classification
        decisions_soft, decisions_hard = self.classifier(
            score_features, complexity,
            temperature=self.temperature,
            hard=self.config.gumbel_hard,
        )

        # Batched differentiable merging
        merged_tokens = self.merger(visual_tokens, decisions_soft, scores_norm)

        # Extract kept tokens (hard decision for output)
        keep_mask = decisions_hard >= 1  # Keep both KEEP and MERGE-target tokens

        results = []
        for b in range(B):
            kept_idx = torch.where(decisions_hard[b] == 2)[0]  # Only KEEP tokens
            if len(kept_idx) == 0:
                kept_idx = scores_norm[b].topk(max(1, M // 5))[1]
            results.append(merged_tokens[b, kept_idx])

        max_len = max(r.shape[0] for r in results)
        compressed = torch.zeros(B, max_len, d, device=visual_tokens.device)
        token_mask = torch.zeros(B, max_len, dtype=torch.bool, device=visual_tokens.device)

        for b, r in enumerate(results):
            compressed[b, :r.shape[0]] = r
            token_mask[b, :r.shape[0]] = True

        output = {
            "compressed_tokens": compressed,
            "token_mask": token_mask,
            "num_kept": token_mask.sum(dim=-1),
            "decisions_soft": decisions_soft,
        }

        if return_decisions:
            output["decisions"] = decisions_hard
            output["keep_ratio"] = (decisions_hard == 2).float().mean(dim=-1)
            output["merge_ratio"] = (decisions_hard == 1).float().mean(dim=-1)
            output["prune_ratio"] = (decisions_hard == 0).float().mean(dim=-1)

        return output
