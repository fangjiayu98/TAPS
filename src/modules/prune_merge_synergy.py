"""
Prune-Merge Synergy Module (PMS) - Innovation 3

渐进式剪枝-合并协同框架

Key insight: Binary pruning (Keep/Prune) loses information unnecessarily.
Our approach: Tri-classification (Keep/Merge/Prune) preserves more information.

Traditional method (binary):
    Score > θ  → Keep (retain)
    Score ≤ θ  → Prune (discard) ← Information completely lost!

Our method (tri-classification):
    Score > θ_keep           → Keep (retain)
    θ_prune < Score ≤ θ_keep → Merge (combine) ← Information partially preserved!
    Score ≤ θ_prune          → Prune (discard)

Based on Information Bottleneck theory [Tishby et al., 2000]:
- Prune low-importance tokens → reduce I(X; Z)
- Merge medium-importance tokens → reduce token count while preserving I(Z; Y)
- Keep high-importance tokens → maintain I(Z; Y)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict, List
from dataclasses import dataclass
from enum import IntEnum


class TokenDecision(IntEnum):
    """Token decision categories."""
    PRUNE = 0
    MERGE = 1
    KEEP = 2


@dataclass
class PMSConfig:
    """Configuration for Prune-Merge Synergy module."""
    hidden_dim: int = 4096
    score_dim: int = 64  # Dimension for score statistics input
    threshold_hidden_dim: int = 128  # MLP hidden dim for threshold prediction
    min_similarity: float = 0.5  # Minimum similarity for merging
    alpha: float = 0.5  # Weight for self-modal importance
    default_keep_ratio: float = 0.2  # Default keep ratio
    default_merge_ratio: float = 0.15  # Default merge ratio
    use_learnable_thresholds: bool = True
    temperature: float = 1.0  # For soft decisions during training


class ThresholdPredictor(nn.Module):
    """
    Adaptive Threshold Predictor

    Predicts dual thresholds [θ_prune, θ_keep] based on:
    - Importance score distribution
    - Task complexity from TCP

    Constraint: θ_prune < θ_keep
    """

    def __init__(self, config: PMSConfig):
        super().__init__()
        self.config = config

        # Input: score statistics + complexity
        # score_dim features: mean, std, min, max, percentiles
        input_dim = config.score_dim + 1  # +1 for complexity

        self.mlp = nn.Sequential(
            nn.Linear(input_dim, config.threshold_hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(config.threshold_hidden_dim),
            nn.Linear(config.threshold_hidden_dim, config.threshold_hidden_dim),
            nn.ReLU(),
            nn.Linear(config.threshold_hidden_dim, 2),  # Output: [θ_prune, θ_keep]
        )

        self._init_weights()

    def _init_weights(self):
        for module in self.mlp:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def compute_score_statistics(self, scores: torch.Tensor) -> torch.Tensor:
        """
        Compute statistics from importance scores.

        Args:
            scores: Importance scores [B, M]

        Returns:
            Score statistics [B, score_dim]
        """
        B, M = scores.shape

        # Basic statistics
        mean = scores.mean(dim=-1, keepdim=True)
        std = scores.std(dim=-1, keepdim=True)
        min_val = scores.min(dim=-1, keepdim=True)[0]
        max_val = scores.max(dim=-1, keepdim=True)[0]

        # Percentiles
        sorted_scores = torch.sort(scores, dim=-1)[0]
        percentiles = []
        for p in [0.1, 0.25, 0.5, 0.75, 0.9]:
            idx = int(p * M)
            percentiles.append(sorted_scores[:, idx : idx + 1])

        # Combine all statistics
        stats = torch.cat([mean, std, min_val, max_val] + percentiles, dim=-1)

        # Pad or truncate to score_dim
        if stats.shape[-1] < self.config.score_dim:
            padding = torch.zeros(B, self.config.score_dim - stats.shape[-1], device=scores.device)
            stats = torch.cat([stats, padding], dim=-1)
        else:
            stats = stats[:, : self.config.score_dim]

        return stats

    def forward(
        self,
        scores: torch.Tensor,
        complexity: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Predict adaptive thresholds.

        Args:
            scores: Importance scores [B, M]
            complexity: Task complexity from TCP [B]

        Returns:
            theta_prune: Pruning threshold [B]
            theta_keep: Keep threshold [B]
        """
        # Compute score statistics
        stats = self.compute_score_statistics(scores)  # [B, score_dim]

        # Concatenate with complexity
        inputs = torch.cat([stats, complexity.unsqueeze(-1)], dim=-1)  # [B, score_dim+1]

        # Predict thresholds
        thresholds = self.mlp(inputs)  # [B, 2]

        # Apply sigmoid to get values in [0, 1]
        thresholds = torch.sigmoid(thresholds)

        # Ensure θ_prune < θ_keep
        theta_prune = thresholds[:, 0] * 0.5  # [0, 0.5]
        theta_keep = 0.5 + thresholds[:, 1] * 0.5  # [0.5, 1.0]

        return theta_prune, theta_keep


class SemanticMerger(nn.Module):
    """
    Semantic-Aware Token Merger

    Merges medium-importance tokens into high-importance tokens
    based on semantic similarity and importance-weighted averaging.
    """

    def __init__(self, config: PMSConfig):
        super().__init__()
        self.config = config

        # Optional: learned merge projection
        self.merge_proj = nn.Linear(config.hidden_dim, config.hidden_dim, bias=False)
        nn.init.eye_(self.merge_proj.weight)

    def forward(
        self,
        keep_tokens: torch.Tensor,
        merge_tokens: torch.Tensor,
        keep_scores: torch.Tensor,
        merge_scores: torch.Tensor,
        keep_indices: torch.Tensor,
        merge_indices: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Merge tokens based on semantic similarity.

        Args:
            keep_tokens: Tokens to keep [B, K, d]
            merge_tokens: Tokens to merge [B, M', d]
            keep_scores: Importance scores for keep tokens [B, K]
            merge_scores: Importance scores for merge tokens [B, M']
            keep_indices: Original indices of keep tokens [B, K]
            merge_indices: Original indices of merge tokens [B, M']

        Returns:
            merged_tokens: Updated keep tokens after merging [B, K, d]
            merge_assignments: Which keep token each merge token was assigned to [B, M']
        """
        B, K, d = keep_tokens.shape
        M_merge = merge_tokens.shape[1]

        if M_merge == 0:
            return keep_tokens, torch.empty(B, 0, dtype=torch.long, device=keep_tokens.device)

        # Project for similarity computation
        keep_proj = self.merge_proj(keep_tokens)  # [B, K, d]
        merge_proj = self.merge_proj(merge_tokens)  # [B, M', d]

        # Compute cosine similarity
        keep_norm = F.normalize(keep_proj, dim=-1)
        merge_norm = F.normalize(merge_proj, dim=-1)
        similarities = torch.bmm(merge_norm, keep_norm.transpose(1, 2))  # [B, M', K]

        # Find best match for each merge token
        best_sim, best_idx = similarities.max(dim=-1)  # [B, M']

        # Apply similarity threshold
        valid_merge = best_sim > self.config.min_similarity  # [B, M']

        # Vectorized weighted merging using scatter_add
        # Mask invalid merges
        valid_merge_expanded = valid_merge.unsqueeze(-1)  # [B, M', 1]

        # Compute merge weights
        merge_w = merge_scores.unsqueeze(-1)  # [B, M', 1]
        merge_w = merge_w * valid_merge_expanded.float()  # zero out invalid

        # Compute keep weights
        keep_w = keep_scores.unsqueeze(-1)  # [B, K, 1]

        # Start with weighted keep tokens
        merged_tokens = keep_tokens * keep_w  # [B, K, d]

        # Expand assignments for scatter: [B, M', d]
        assign_expanded = best_idx.unsqueeze(-1).expand(-1, -1, d)  # [B, M', d]

        # Accumulate weighted merge tokens
        merged_tokens.scatter_add_(1, assign_expanded, merge_tokens * merge_w)

        # Track weight accumulation for normalization
        weight_sum = keep_w.clone()  # [B, K, 1] - start with keep weights
        weight_sum.scatter_add_(
            1,
            best_idx.unsqueeze(-1),  # [B, M', 1]
            merge_w[..., :1],
        )

        # Normalize by total weight
        merged_tokens = merged_tokens / (weight_sum + 1e-8)

        return merged_tokens, best_idx


class PruneMergeSynergyModule(nn.Module):
    """
    Prune-Merge Synergy Module (PMS)

    Implements tri-classification decision for visual tokens:
    - Keep: High importance tokens (Score > θ_keep)
    - Merge: Medium importance tokens (θ_prune < Score ≤ θ_keep)
    - Prune: Low importance tokens (Score ≤ θ_prune)

    vs ATP-LLaVA:
        - ATP-LLaVA: Keep or Prune (binary)
        - Ours: Keep, Merge or Prune (tri-classification, less information loss)

    vs LLaVA-PruMerge:
        - LLaVA-PruMerge: Fixed ratio merging
        - Ours: Adaptive merging (based on importance scores and task complexity)

    vs ToMe:
        - ToMe: Pure vision scenario, fixed merging
        - Ours: Multimodal scenario, uses cross-modal information, adaptive merging
    """

    def __init__(self, config: Optional[PMSConfig] = None):
        super().__init__()
        self.config = config or PMSConfig()

        # Threshold predictor
        if self.config.use_learnable_thresholds:
            self.threshold_predictor = ThresholdPredictor(self.config)
        else:
            self.threshold_predictor = None

        # Semantic merger
        self.merger = SemanticMerger(self.config)

        # Default thresholds (used when not learnable or during inference)
        self.register_buffer(
            "default_theta_prune",
            torch.tensor(1 - self.config.default_keep_ratio - self.config.default_merge_ratio),
        )
        self.register_buffer(
            "default_theta_keep",
            torch.tensor(1 - self.config.default_keep_ratio),
        )

    def compute_decisions(
        self,
        scores: torch.Tensor,
        theta_prune: torch.Tensor,
        theta_keep: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute tri-classification decisions for each token.

        Args:
            scores: Normalized importance scores [B, M] in [0, 1]
            theta_prune: Pruning threshold [B]
            theta_keep: Keep threshold [B]

        Returns:
            decisions: Token decisions [B, M] (0=PRUNE, 1=MERGE, 2=KEEP)
        """
        B, M = scores.shape

        # Expand thresholds
        theta_prune = theta_prune.unsqueeze(-1)  # [B, 1]
        theta_keep = theta_keep.unsqueeze(-1)  # [B, 1]

        # Tri-classification
        decisions = torch.zeros(B, M, dtype=torch.long, device=scores.device)
        decisions[scores > theta_keep.expand_as(scores)] = TokenDecision.KEEP
        decisions[
            (scores > theta_prune.expand_as(scores)) & (scores <= theta_keep.expand_as(scores))
        ] = TokenDecision.MERGE
        # PRUNE is default (0)

        return decisions

    def forward(
        self,
        visual_tokens: torch.Tensor,
        importance_scores: torch.Tensor,
        complexity: torch.Tensor,
        return_decisions: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Apply prune-merge synergy to visual tokens.

        Args:
            visual_tokens: Visual token embeddings [B, M, d]
            importance_scores: Per-token importance scores [B, M]
            complexity: Task complexity from TCP [B]
            return_decisions: Whether to return decision details

        Returns:
            Dictionary with:
                - compressed_tokens: Tokens after compression [B, K', d]
                - token_mask: Mask indicating valid tokens [B, K']
                - decisions: Per-token decisions [B, M] (if return_decisions)
                - thresholds: (theta_prune, theta_keep) (if return_decisions)
        """
        B, M, d = visual_tokens.shape

        # Normalize importance scores to [0, 1]
        scores_norm = (importance_scores - importance_scores.min(dim=-1, keepdim=True)[0]) / (
            importance_scores.max(dim=-1, keepdim=True)[0]
            - importance_scores.min(dim=-1, keepdim=True)[0]
            + 1e-8
        )

        # Get thresholds
        if self.threshold_predictor is not None:
            theta_prune, theta_keep = self.threshold_predictor(scores_norm, complexity)
        else:
            # Use complexity-adjusted default thresholds
            # Higher complexity → lower thresholds → more tokens kept
            theta_prune = self.default_theta_prune * (1 - 0.3 * complexity)
            theta_keep = self.default_theta_keep * (1 - 0.3 * complexity)

        # Compute decisions
        decisions = self.compute_decisions(scores_norm, theta_prune, theta_keep)

        # Vectorized separation by decision using importance-sorted indices
        # Sort by importance descending, then use decisions to separate
        sorted_imp, sorted_idx = importance_scores.sort(dim=-1, descending=True)  # [B, M]

        # Gather decisions in sorted order
        sorted_decisions = torch.gather(decisions, 1, sorted_idx)  # [B, M]

        # Count per-batch keep and merge tokens
        keep_counts = (decisions == TokenDecision.KEEP).sum(dim=-1)  # [B]
        merge_counts = (decisions == TokenDecision.MERGE).sum(dim=-1)  # [B]
        max_keep = keep_counts.max().item()
        max_merge = merge_counts.max().item()

        if max_keep == 0:
            # Edge case: nothing kept, return zeros
            compressed_tokens = torch.zeros(B, 1, d, device=visual_tokens.device)
            token_mask = torch.zeros(B, 1, dtype=torch.bool, device=visual_tokens.device)
        else:
            # Build padded keep/merge tensors per batch
            results = []
            for b in range(B):
                keep_mask_b = decisions[b] == TokenDecision.KEEP
                merge_mask_b = decisions[b] == TokenDecision.MERGE

                keep_tokens_b = visual_tokens[b, keep_mask_b]  # [K_b, d]
                merge_tokens_b = visual_tokens[b, merge_mask_b]  # [M'_b, d]

                keep_scores_b = importance_scores[b, keep_mask_b]
                merge_scores_b = importance_scores[b, merge_mask_b]

                keep_indices_b = torch.where(keep_mask_b)[0]
                merge_indices_b = torch.where(merge_mask_b)[0]

                if merge_tokens_b.shape[0] > 0 and keep_tokens_b.shape[0] > 0:
                    merged_tokens_b, _ = self.merger(
                        keep_tokens_b.unsqueeze(0),
                        merge_tokens_b.unsqueeze(0),
                        keep_scores_b.unsqueeze(0),
                        merge_scores_b.unsqueeze(0),
                        keep_indices_b.unsqueeze(0),
                        merge_indices_b.unsqueeze(0),
                    )
                    results.append(merged_tokens_b.squeeze(0))
                else:
                    results.append(keep_tokens_b)

            # Pad to same length
            max_len = max(r.shape[0] for r in results) if results else 1
            compressed_tokens = torch.zeros(B, max_len, d, device=visual_tokens.device)
            token_mask = torch.zeros(B, max_len, dtype=torch.bool, device=visual_tokens.device)

            for b, r in enumerate(results):
                compressed_tokens[b, :r.shape[0]] = r
                token_mask[b, :r.shape[0]] = True

        output = {
            "compressed_tokens": compressed_tokens,
            "token_mask": token_mask,
            "num_kept": token_mask.sum(dim=-1),
        }

        if return_decisions:
            output["decisions"] = decisions
            output["thresholds"] = (theta_prune, theta_keep)
            output["keep_ratio"] = (decisions == TokenDecision.KEEP).float().mean(dim=-1)
            output["merge_ratio"] = (decisions == TokenDecision.MERGE).float().mean(dim=-1)
            output["prune_ratio"] = (decisions == TokenDecision.PRUNE).float().mean(dim=-1)

        return output


class PMSLoss(nn.Module):
    """
    Loss function for training PMS module.

    Components:
    1. Performance preservation loss (from downstream task)
    2. Compression efficiency loss
    3. Information bottleneck regularization
    """

    def __init__(
        self,
        lambda_compress: float = 0.1,
        lambda_ib: float = 0.01,
        target_keep_ratio: float = 0.2,
    ):
        super().__init__()
        self.lambda_compress = lambda_compress
        self.lambda_ib = lambda_ib
        self.target_keep_ratio = target_keep_ratio

    def forward(
        self,
        task_loss: torch.Tensor,
        keep_ratio: torch.Tensor,
        merge_ratio: torch.Tensor,
        compressed_tokens: torch.Tensor,
        original_tokens: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute total PMS loss.

        Args:
            task_loss: Loss from downstream task
            keep_ratio: Ratio of kept tokens [B]
            merge_ratio: Ratio of merged tokens [B]
            compressed_tokens: Tokens after compression [B, K, d]
            original_tokens: Original visual tokens [B, M, d]

        Returns:
            Dictionary with loss components
        """
        # Compression efficiency loss
        # Encourage keeping close to target ratio
        compress_loss = F.mse_loss(keep_ratio, torch.full_like(keep_ratio, self.target_keep_ratio))

        # Information bottleneck regularization
        # Encourage compact representation
        compressed_norm = compressed_tokens.norm(dim=-1).mean()
        ib_loss = compressed_norm

        # Total loss
        total_loss = task_loss + self.lambda_compress * compress_loss + self.lambda_ib * ib_loss

        return {
            "total": total_loss,
            "task": task_loss,
            "compress": compress_loss,
            "ib": ib_loss,
        }
