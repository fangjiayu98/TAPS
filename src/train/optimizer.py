"""
Optimizer and Scheduler utilities for TAPS-VLM training.
"""

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    LinearLR,
    SequentialLR,
)
from typing import Optional, Dict, List, Any
import logging

logger = logging.getLogger(__name__)


def build_optimizer(
    model: nn.Module,
    config: Any,
    no_decay_keywords: List[str] = None,
) -> torch.optim.Optimizer:
    """
    Build optimizer with weight decay groups.

    Args:
        model: Model to optimize
        config: Training config with lr, weight_decay
        no_decay_keywords: Parameters matching these keywords skip weight decay

    Returns:
        Optimizer instance
    """
    if no_decay_keywords is None:
        no_decay_keywords = ["bias", "LayerNorm", "layer_norm", "layernorm"]

    # Separate parameters into decay and no-decay groups
    decay_params = []
    no_decay_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        if any(kw in name for kw in no_decay_keywords):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": config.weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]

    optimizer = AdamW(
        param_groups,
        lr=config.learning_rate,
        betas=(0.9, 0.999),
        eps=1e-8,
    )

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Optimizer: AdamW | LR: {config.learning_rate} | Trainable params: {trainable:,}")

    return optimizer


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    num_training_steps: int,
    warmup_ratio: float = 0.1,
    scheduler_type: str = "cosine",
) -> torch.optim.lr_scheduler.LRScheduler:
    """
    Build learning rate scheduler with warmup.

    Args:
        optimizer: Optimizer instance
        num_training_steps: Total number of training steps
        warmup_ratio: Fraction of steps for warmup
        scheduler_type: Type of scheduler ("cosine", "linear")

    Returns:
        LR scheduler
    """
    warmup_steps = int(num_training_steps * warmup_ratio)

    # Warmup phase
    warmup_scheduler = LinearLR(
        optimizer,
        start_factor=0.01,
        end_factor=1.0,
        total_iters=warmup_steps,
    )

    # Main phase
    if scheduler_type == "cosine":
        main_scheduler = CosineAnnealingLR(
            optimizer,
            T_max=num_training_steps - warmup_steps,
            eta_min=1e-6,
        )
    elif scheduler_type == "linear":
        main_scheduler = LinearLR(
            optimizer,
            start_factor=1.0,
            end_factor=0.01,
            total_iters=num_training_steps - warmup_steps,
        )
    else:
        raise ValueError(f"Unknown scheduler type: {scheduler_type}")

    # Combined
    scheduler = SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, main_scheduler],
        milestones=[warmup_steps],
    )

    logger.info(
        f"Scheduler: {scheduler_type} | "
        f"Warmup: {warmup_steps} steps | "
        f"Total: {num_training_steps} steps"
    )

    return scheduler


def get_param_groups_with_layer_decay(
    model: nn.Module,
    base_lr: float = 2e-4,
    layer_decay: float = 0.9,
    weight_decay: float = 0.01,
) -> List[Dict]:
    """
    Create parameter groups with layer-wise learning rate decay.

    Useful for fine-tuning when deeper layers should have smaller learning rates.

    Args:
        model: Model
        base_lr: Base learning rate (for the last layer)
        layer_decay: Decay factor per layer
        weight_decay: Weight decay

    Returns:
        List of parameter group dictionaries
    """
    param_groups = {}

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        # Determine layer depth
        depth = 0
        if "layers." in name or "layer." in name:
            parts = name.split(".")
            for p in parts:
                if p.isdigit():
                    depth = int(p)
                    break

        lr = base_lr * (layer_decay ** depth)

        if depth not in param_groups:
            param_groups[depth] = {
                "params": [],
                "lr": lr,
                "weight_decay": weight_decay,
            }

        param_groups[depth]["params"].append(param)

    return list(param_groups.values())
