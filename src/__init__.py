"""
TAPS-VLM: Task-Aware Prune-Merge Synergy for Efficient Large Vision-Language Models

This package implements the TAPS-VLM framework for efficient visual token compression
in large vision-language models.

Core Components:
    - TCP (Task Complexity Predictor): Innovation 1 - Task-aware adaptive pruning budget
    - Deep Semantic Guide: Innovation 2 - Deep-layer guided lightweight early pruning
    - PMS (Prune-Merge Synergy): Innovation 3 - Progressive prune-merge synergy framework
"""

__version__ = "0.1.0"
__author__ = "TAPS-VLM Team"
__email__ = "taps-vlm@example.com"

from .models import TAPS_VLM
from .modules import (
    TaskComplexityPredictor,
    DeepSemanticGuide,
    PruneMergeSynergyModule,
    ImportanceScorer,
)
