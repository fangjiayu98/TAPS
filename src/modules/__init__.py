"""
TAPS-VLM Core Modules

This module contains the three key innovations:
1. TaskComplexityPredictor (TCP) - Innovation 1
2. DeepSemanticGuide - Innovation 2
3. PruneMergeSynergyModule (PMS) - Innovation 3
"""

from .tcp import TaskComplexityPredictor
from .deep_semantic_guide import DeepSemanticGuide, AttentionDistillationModule
from .prune_merge_synergy import PruneMergeSynergyModule
from .importance_scorer import ImportanceScorer
from .attention_utils import (
    extract_visual_text_attention,
    compute_self_modal_importance,
    compute_cross_modal_importance,
)

__all__ = [
    "TaskComplexityPredictor",
    "DeepSemanticGuide",
    "AttentionDistillationModule",
    "PruneMergeSynergyModule",
    "ImportanceScorer",
    "extract_visual_text_attention",
    "compute_self_modal_importance",
    "compute_cross_modal_importance",
]
