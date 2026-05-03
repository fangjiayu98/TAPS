"""
Tests for Task Complexity Predictor (Innovation 1).
"""

import torch
import pytest
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.modules.tcp import TaskComplexityPredictor, TCPConfig, TaskComplexityLoss, rule_based_complexity


class TestTCPConfig:
    def test_default_config(self):
        config = TCPConfig()
        assert config.hidden_dim == 4096
        assert config.r_min == 64
        assert config.r_max == 192
        assert config.num_visual_tokens == 576

    def test_custom_config(self):
        config = TCPConfig(hidden_dim=2048, r_min=32, r_max=128)
        assert config.hidden_dim == 2048
        assert config.r_min == 32


class TestTCP:
    @pytest.fixture
    def tcp(self):
        config = TCPConfig(hidden_dim=256, intermediate_dim=64)
        return TaskComplexityPredictor(config)

    def test_forward_shape(self, tcp):
        B, N, d = 2, 10, 256
        text_embeddings = torch.randn(B, N, d)
        output = tcp(text_embeddings)

        assert "complexity" in output
        assert output["complexity"].shape == (B,)
        assert "target_tokens" in output
        assert "pruning_ratio" in output

    def test_complexity_range(self, tcp):
        text_embeddings = torch.randn(4, 10, 256)
        output = tcp(text_embeddings)

        # Complexity should be in [0, 1]
        assert (output["complexity"] >= 0).all()
        assert (output["complexity"] <= 1).all()

    def test_target_tokens_range(self, tcp):
        text_embeddings = torch.randn(4, 10, 256)
        output = tcp(text_embeddings)

        assert (output["target_tokens"] >= tcp.config.r_min).all()
        assert (output["target_tokens"] <= tcp.config.r_max).all()

    def test_with_attention_mask(self, tcp):
        B, N, d = 2, 10, 256
        text_embeddings = torch.randn(B, N, d)
        attention_mask = torch.ones(B, N)
        attention_mask[0, 7:] = 0  # Mask some tokens

        output = tcp(text_embeddings, attention_mask=attention_mask)
        assert output["complexity"].shape == (B,)

    def test_budget_per_layer(self, tcp):
        complexity = torch.tensor([0.2, 0.8])
        budgets = tcp.compute_budget_per_layer(complexity, num_layers=32, prune_start_layer=2)

        assert budgets.shape == (2, 32)
        # Before prune layer, should keep all tokens
        assert (budgets[:, :2] == tcp.config.num_visual_tokens).all()

    def test_gradient_flow(self, tcp):
        text_embeddings = torch.randn(2, 10, 256, requires_grad=True)
        output = tcp(text_embeddings)
        output["complexity"].sum().backward()
        assert text_embeddings.grad is not None


class TestTCPLoss:
    def test_supervised_loss(self):
        loss_fn = TaskComplexityLoss()
        predicted = torch.tensor([0.8, 0.2, 0.5])
        labels = torch.tensor([1.0, 0.0, 0.5])
        loss = loss_fn(predicted, task_type_labels=labels)
        assert loss.item() >= 0

    def test_contrastive_loss(self):
        loss_fn = TaskComplexityLoss(margin=0.2)
        predicted = torch.tensor([0.3, 0.8, 0.2, 0.9])
        fine_mask = torch.tensor([False, True, False, True])
        coarse_mask = torch.tensor([True, False, True, False])

        loss = loss_fn(predicted, fine_grained_mask=fine_mask, coarse_grained_mask=coarse_mask)
        assert loss.item() >= 0


class TestRuleBasedComplexity:
    def test_fine_grained(self):
        c = rule_based_complexity("How many apples are on the table?")
        assert c > 0.5

    def test_coarse_grained(self):
        c = rule_based_complexity("What is the overall mood of this scene?")
        assert c < 0.5

    def test_unknown(self):
        c = rule_based_complexity("xyz abc")
        assert c == 0.5


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
