"""
Tests for Deep Semantic Guide (Innovation 2).
"""

import torch
import pytest
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.modules.deep_semantic_guide import (
    DeepSemanticGuide,
    DeepSemanticGuideConfig,
    AttentionDistillationModule,
    AttentionCache,
)


class TestAttentionCache:
    def test_add_and_retrieve(self):
        cache = AttentionCache(max_size=10, similarity_threshold=0.0)

        early = torch.randn(4, 50, 60)
        deep = torch.randn(4, 50, 60)
        cache.add(early, deep)

        # Retrieve with same attention should match
        result = cache.retrieve(early)
        assert result is not None

    def test_max_size(self):
        cache = AttentionCache(max_size=3)

        for i in range(5):
            cache.add(torch.randn(4, 10, 10), torch.randn(4, 10, 10))

        assert len(cache.cache) == 3

    def test_clear(self):
        cache = AttentionCache()
        cache.add(torch.randn(4, 10, 10), torch.randn(4, 10, 10))
        cache.clear()
        assert len(cache.cache) == 0


class TestAttentionDistillation:
    @pytest.fixture
    def distill_module(self):
        config = DeepSemanticGuideConfig(hidden_dim=64, num_heads=4, distill_hidden_dim=32)
        return AttentionDistillationModule(config)

    def test_forward(self, distill_module):
        B, H, S = 2, 4, 20
        M, N = 10, 10
        d = 64

        early_attention = torch.randn(B, H, S, S)
        visual_tokens = torch.randn(B, M, d)
        text_tokens = torch.randn(B, N, d)

        predicted = distill_module(early_attention, visual_tokens, text_tokens)

        assert predicted.shape[0] == B
        assert predicted.shape[1] == H
        assert predicted.shape[2] == M

        # Should be valid probability distribution (softmax applied)
        assert (predicted >= 0).all()
        assert torch.allclose(predicted.sum(dim=-1), torch.ones_like(predicted.sum(dim=-1)), atol=1e-5)


class TestDeepSemanticGuide:
    @pytest.fixture
    def guide(self):
        config = DeepSemanticGuideConfig(
            hidden_dim=64, num_heads=4, distill_hidden_dim=32,
            use_distillation=True,
        )
        return DeepSemanticGuide(config)

    def test_forward_training(self, guide):
        guide.train()
        B, H, S = 2, 4, 20
        M, N = 10, 10
        d = 64

        early_attention = torch.randn(B, H, S, S)
        deep_attention = torch.randn(B, H, S, S)
        visual_tokens = torch.randn(B, M, d)
        text_tokens = torch.randn(B, N, d)

        output = guide(early_attention, visual_tokens, text_tokens, deep_attention=deep_attention)

        assert "guided_attention" in output
        assert "importance_signal" in output
        assert output["importance_signal"].shape == (B, M)

    def test_forward_inference(self, guide):
        guide.eval()
        B, H, S = 2, 4, 20
        M, N = 10, 10
        d = 64

        early_attention = torch.randn(B, H, S, S)
        visual_tokens = torch.randn(B, M, d)
        text_tokens = torch.randn(B, N, d)

        output = guide(early_attention, visual_tokens, text_tokens)
        assert output["importance_signal"].shape == (B, M)

    def test_distillation_loss(self, guide):
        B, H, S = 2, 4, 20
        M, N = 10, 10
        d = 64

        early_attention = torch.randn(B, H, S, S)
        deep_attention = torch.randn(B, H, S, S)
        visual_tokens = torch.randn(B, M, d)
        text_tokens = torch.randn(B, N, d)

        loss = guide.compute_distillation_loss(
            early_attention, deep_attention, visual_tokens, text_tokens,
        )
        assert loss.item() >= 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
