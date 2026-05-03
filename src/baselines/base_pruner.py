"""
Base class for all visual token pruning methods.
Provides unified interface for fair comparison.
"""

import torch
import torch.nn as nn
from typing import Dict, Optional, Tuple
from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class PrunerOutput:
    """Unified output for all pruning methods."""
    compressed_tokens: torch.Tensor  # [B, K', d]
    token_mask: torch.Tensor         # [B, K'] bool
    num_kept: torch.Tensor           # [B] int
    decisions: Optional[torch.Tensor] = None  # [B, M] (0=prune, 1=merge, 2=keep)
    keep_ratio: Optional[torch.Tensor] = None
    merge_ratio: Optional[torch.Tensor] = None
    prune_ratio: Optional[torch.Tensor] = None
    extra: Optional[Dict] = None     # Method-specific outputs


class BasePruner(ABC, nn.Module):
    """
    Abstract base class for visual token pruning methods.

    All baselines and TAPS-VLM implement this interface for fair comparison.
    """

    def __init__(self, name: str, num_visual_tokens: int = 576):
        super().__init__()
        self.name = name
        self.num_visual_tokens = num_visual_tokens

    @abstractmethod
    def prune(
        self,
        visual_tokens: torch.Tensor,
        attention: torch.Tensor,
        text_tokens: Optional[torch.Tensor] = None,
        layer_idx: int = 2,
        **kwargs,
    ) -> PrunerOutput:
        """
        Prune visual tokens.

        Args:
            visual_tokens: Visual token embeddings [B, M, d]
            attention: Attention matrix [B, H, S, S]
            text_tokens: Text token embeddings [B, N, d] (optional)
            layer_idx: Current layer index

        Returns:
            PrunerOutput with compressed tokens
        """
        pass

    def get_extra_params(self) -> int:
        """Return number of extra parameters added by this method."""
        return sum(p.numel() for p in self.parameters())

    def get_method_info(self) -> Dict:
        """Return method information for comparison table."""
        return {
            "name": self.name,
            "extra_params": self.get_extra_params(),
            "adaptive": False,
            "task_aware": False,
            "uses_merge": False,
            "training_free": True,
        }
