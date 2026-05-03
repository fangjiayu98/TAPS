"""
SOTA Baseline Implementations for Comparison

Implements the following methods:
- FastV [ECCV 2024]: Fixed-ratio early-layer pruning
- ATP-LLaVA [CVPR 2025]: Adaptive threshold pruning
- SparseVLM [arXiv 2024]: Progressive layer-wise sparsification
- LLaVA-PruMerge [arXiv 2024]: Fixed-ratio prune + merge
- VisionZip [arXiv 2024]: Vision encoder-side compression
"""

from .fastv import FastVPruner
from .atp_llava import ATPLLaVAPruner
from .sparse_vlm import SparseVLMPruner
from .prumerge import PruMergePruner
from .visionzip import VisionZipPruner
from .baseline_wrapper import BaselineWrapper, BASELINE_REGISTRY

__all__ = [
    "FastVPruner",
    "ATPLLaVAPruner",
    "SparseVLMPruner",
    "PruMergePruner",
    "VisionZipPruner",
    "BaselineWrapper",
    "BASELINE_REGISTRY",
]
