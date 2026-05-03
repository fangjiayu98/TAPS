"""
Checkpoint utilities for TAPS-VLM.
"""

import os
import torch
import torch.nn as nn
from typing import Dict, Optional, Any
import logging

logger = logging.getLogger(__name__)


def save_checkpoint(
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    epoch: int = 0,
    global_step: int = 0,
    best_metric: float = 0.0,
    output_dir: str = "./checkpoints",
    name: str = "checkpoint",
    save_base_model: bool = False,
):
    """
    Save model checkpoint.

    Only saves TAPS-VLM specific modules by default (not the base VLM).

    Args:
        model: TAPS-VLM model
        optimizer: Optimizer state
        scheduler: Scheduler state
        epoch: Current epoch
        global_step: Current global step
        best_metric: Best metric value
        output_dir: Save directory
        name: Checkpoint name
        save_base_model: Whether to save base VLM weights
    """
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, f"{name}.pt")

    # Save TAPS-VLM modules
    taps_modules = {}
    for module_name in ["tcp", "deep_guide", "pms", "importance_scorer"]:
        module = getattr(model, module_name, None)
        if module is not None:
            taps_modules[module_name] = module.state_dict()

    checkpoint = {
        "taps_modules": taps_modules,
        "epoch": epoch,
        "global_step": global_step,
        "best_metric": best_metric,
    }

    if optimizer is not None:
        checkpoint["optimizer"] = optimizer.state_dict()

    if scheduler is not None:
        checkpoint["scheduler"] = scheduler.state_dict()

    # Optionally save base model config
    if hasattr(model, "config"):
        checkpoint["taps_config"] = {
            "prune_layer": model.config.prune_layer,
            "deep_layer": model.config.deep_layer,
            "num_visual_tokens": model.config.num_visual_tokens,
            "use_tcp": model.config.use_tcp,
            "use_deep_guide": model.config.use_deep_guide,
            "use_pms": model.config.use_pms,
        }

    torch.save(checkpoint, save_path)
    logger.info(f"Checkpoint saved: {save_path}")

    return save_path


def load_checkpoint(
    model: nn.Module,
    checkpoint_path: str,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    strict: bool = False,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """
    Load model checkpoint.

    Args:
        model: TAPS-VLM model
        checkpoint_path: Path to checkpoint
        optimizer: Optimizer to restore
        scheduler: Scheduler to restore
        strict: Whether to require strict key matching
        device: Device to load to

    Returns:
        Checkpoint metadata (epoch, global_step, etc.)
    """
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    map_location = device or ("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=map_location)

    # Load TAPS-VLM modules
    taps_modules = checkpoint.get("taps_modules", {})
    for module_name, state_dict in taps_modules.items():
        module = getattr(model, module_name, None)
        if module is not None:
            module.load_state_dict(state_dict, strict=strict)
            logger.info(f"Loaded module: {module_name}")
        else:
            logger.warning(f"Module {module_name} not found in model")

    # Restore optimizer
    if optimizer is not None and "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])

    # Restore scheduler
    if scheduler is not None and "scheduler" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler"])

    metadata = {
        "epoch": checkpoint.get("epoch", 0),
        "global_step": checkpoint.get("global_step", 0),
        "best_metric": checkpoint.get("best_metric", 0.0),
    }

    logger.info(
        f"Loaded checkpoint from {checkpoint_path} | "
        f"Epoch: {metadata['epoch']} | Step: {metadata['global_step']}"
    )

    return metadata
