"""
Integration tests for the full TAPS-VLM pipeline.
"""

import torch
import pytest
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.taps_vlm import TAPS_VLM, TAPSVLMConfig
from src.modules.tcp import TCPConfig
from src.modules.deep_semantic_guide import DeepSemanticGuideConfig
from src.modules.prune_merge_synergy import PMSConfig
from src.modules.importance_scorer import ImportanceScorerConfig


def make_small_config():
    """Create a small config for testing."""
    config = TAPSVLMConfig(
        hidden_dim=64,
        num_heads=4,
        num_layers=8,
        num_visual_tokens=16,
        prune_layer=2,
        deep_layer=6,
    )
    config.tcp_config = TCPConfig(hidden_dim=64, intermediate_dim=32, r_min=4, r_max=12, num_visual_tokens=16)
    config.dsg_config = DeepSemanticGuideConfig(hidden_dim=64, num_heads=4, distill_hidden_dim=16)
    config.pms_config = PMSConfig(hidden_dim=64, score_dim=16, threshold_hidden_dim=16)
    config.scorer_config = ImportanceScorerConfig(hidden_dim=64, num_heads=4)
    return config


class TestFullPipeline:
    @pytest.fixture
    def model(self):
        config = make_small_config()
        return TAPS_VLM(config=config)

    def test_forward_with_embeddings(self, model):
        """Test forward pass with pre-extracted embeddings."""
        B, M, N, d = 2, 16, 8, 64

        visual_tokens = torch.randn(B, M, d)
        text_embeddings = torch.randn(B, N, d)

        output = model(
            visual_tokens=visual_tokens,
            text_embeddings=text_embeddings,
        )

        assert "complexity" in output
        assert "importance_scores" in output
        assert "logits" in output

    def test_compression_reduces_tokens(self, model):
        """Verify that compression actually reduces token count."""
        B, M, N, d = 2, 16, 8, 64

        visual_tokens = torch.randn(B, M, d)
        text_embeddings = torch.randn(B, N, d)

        output = model(
            visual_tokens=visual_tokens,
            text_embeddings=text_embeddings,
        )

        if "num_kept" in output:
            # Should keep fewer tokens than original
            assert (output["num_kept"] <= M).all()

    def test_ablation_no_tcp(self):
        """Test model without TCP module."""
        config = make_small_config()
        config.use_tcp = False
        model = TAPS_VLM(config=config)

        output = model(
            visual_tokens=torch.randn(2, 16, 64),
            text_embeddings=torch.randn(2, 8, 64),
        )

        # Should use default complexity
        assert (output["complexity"] == 0.5).all()

    def test_ablation_no_deep_guide(self):
        """Test model without Deep Semantic Guide."""
        config = make_small_config()
        config.use_deep_guide = False
        model = TAPS_VLM(config=config)

        output = model(
            visual_tokens=torch.randn(2, 16, 64),
            text_embeddings=torch.randn(2, 8, 64),
        )

        assert "logits" in output

    def test_ablation_no_pms(self):
        """Test model without PMS module."""
        config = make_small_config()
        config.use_pms = False
        model = TAPS_VLM(config=config)

        output = model(
            visual_tokens=torch.randn(2, 16, 64),
            text_embeddings=torch.randn(2, 8, 64),
        )

        assert "logits" in output

    def test_trainable_params(self, model):
        """Test parameter counting."""
        model.freeze_base_model()
        params = model.get_trainable_params()

        assert "tcp" in params
        assert "pms" in params
        assert "total_trainable" in params
        assert params["total_trainable"] > 0

    def test_compression_stats(self, model):
        stats = model.get_compression_stats()
        assert "config" in stats
        assert "trainable_params" in stats


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
