"""
Tests for Prune-Merge Synergy Module (Innovation 3).
"""

import torch
import pytest
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.modules.prune_merge_synergy import (
    PruneMergeSynergyModule,
    PMSConfig,
    ThresholdPredictor,
    SemanticMerger,
    TokenDecision,
)


class TestThresholdPredictor:
    @pytest.fixture
    def predictor(self):
        config = PMSConfig(hidden_dim=256, score_dim=16, threshold_hidden_dim=32)
        return ThresholdPredictor(config)

    def test_forward(self, predictor):
        B, M = 2, 100
        scores = torch.rand(B, M)
        complexity = torch.tensor([0.3, 0.8])

        theta_prune, theta_keep = predictor(scores, complexity)

        assert theta_prune.shape == (B,)
        assert theta_keep.shape == (B,)
        # theta_prune < theta_keep
        assert (theta_prune < theta_keep).all()

    def test_score_statistics(self, predictor):
        scores = torch.rand(2, 100)
        stats = predictor.compute_score_statistics(scores)
        assert stats.shape == (2, predictor.config.score_dim)


class TestSemanticMerger:
    @pytest.fixture
    def merger(self):
        config = PMSConfig(hidden_dim=64, min_similarity=0.3)
        return SemanticMerger(config)

    def test_merge(self, merger):
        B, K, M_merge, d = 1, 5, 3, 64
        keep_tokens = torch.randn(B, K, d)
        merge_tokens = torch.randn(B, M_merge, d)
        keep_scores = torch.rand(B, K)
        merge_scores = torch.rand(B, M_merge)
        keep_indices = torch.arange(K).unsqueeze(0)
        merge_indices = torch.arange(M_merge).unsqueeze(0) + K

        merged, assignments = merger(
            keep_tokens, merge_tokens,
            keep_scores, merge_scores,
            keep_indices, merge_indices,
        )

        assert merged.shape == (B, K, d)

    def test_empty_merge(self, merger):
        B, K, d = 1, 5, 64
        keep_tokens = torch.randn(B, K, d)
        merge_tokens = torch.randn(B, 0, d)
        keep_scores = torch.rand(B, K)
        merge_scores = torch.rand(B, 0)

        merged, _ = merger(
            keep_tokens, merge_tokens,
            keep_scores, merge_scores,
            torch.arange(K).unsqueeze(0),
            torch.empty(1, 0, dtype=torch.long),
        )

        assert merged.shape == (B, K, d)


class TestPMS:
    @pytest.fixture
    def pms(self):
        config = PMSConfig(hidden_dim=64, score_dim=16, threshold_hidden_dim=32)
        return PruneMergeSynergyModule(config)

    def test_forward(self, pms):
        B, M, d = 2, 50, 64
        visual_tokens = torch.randn(B, M, d)
        importance_scores = torch.rand(B, M)
        complexity = torch.tensor([0.3, 0.8])

        output = pms(visual_tokens, importance_scores, complexity, return_decisions=True)

        assert "compressed_tokens" in output
        assert "token_mask" in output
        assert "decisions" in output

        # Compressed tokens should have fewer tokens
        assert output["compressed_tokens"].shape[1] <= M

        # All decisions should be 0, 1, or 2
        assert (output["decisions"] >= 0).all()
        assert (output["decisions"] <= 2).all()

    def test_decisions_cover_all(self, pms):
        """Verify that all tokens get a decision."""
        B, M, d = 1, 100, 64
        visual_tokens = torch.randn(B, M, d)
        importance_scores = torch.rand(B, M)
        complexity = torch.tensor([0.5])

        output = pms(visual_tokens, importance_scores, complexity, return_decisions=True)
        decisions = output["decisions"]

        # Sum of all ratios should be ~1
        total = (
            (decisions == TokenDecision.KEEP).sum()
            + (decisions == TokenDecision.MERGE).sum()
            + (decisions == TokenDecision.PRUNE).sum()
        )
        assert total == B * M

    def test_higher_complexity_keeps_more(self, pms):
        """Higher complexity should result in more tokens kept (in eval mode with default thresholds)."""
        pms.eval()  # Use default thresholds, not learnable ones
        B, M, d = 1, 100, 64
        visual_tokens = torch.randn(B, M, d)
        importance_scores = torch.rand(B, M)

        # Low complexity
        out_low = pms(visual_tokens, importance_scores, torch.tensor([0.1]), return_decisions=True)
        # High complexity
        out_high = pms(visual_tokens, importance_scores, torch.tensor([0.9]), return_decisions=True)

        kept_low = out_low["num_kept"].item()
        kept_high = out_high["num_kept"].item()

        # High complexity should keep more tokens (or equal)
        assert kept_high >= kept_low

    def test_gradient_flow(self, pms):
        pms.train()
        visual_tokens = torch.randn(2, 50, 64, requires_grad=True)
        importance_scores = torch.rand(2, 50)
        complexity = torch.tensor([0.5, 0.5])

        output = pms(visual_tokens, importance_scores, complexity)
        output["compressed_tokens"].sum().backward()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
