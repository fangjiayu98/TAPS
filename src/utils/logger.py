"""
Logging utilities for TAPS-VLM.
"""

import os
import sys
import logging
from typing import Optional
from datetime import datetime


def setup_logger(
    name: str = "taps_vlm",
    output_dir: Optional[str] = None,
    log_level: int = logging.INFO,
    distributed_rank: int = 0,
) -> logging.Logger:
    """
    Setup logger with file and console handlers.

    Args:
        name: Logger name
        output_dir: Directory to save log file
        log_level: Logging level
        distributed_rank: Rank for distributed training (only rank 0 logs)

    Returns:
        Logger instance
    """
    logger = logging.getLogger(name)
    logger.setLevel(log_level)
    logger.propagate = False

    # Remove existing handlers
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)

    # Console handler (only for rank 0)
    if distributed_rank == 0:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(log_level)
        formatter = logging.Formatter(
            "[%(asctime)s] [%(levelname)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    # File handler
    if output_dir is not None and distributed_rank == 0:
        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = os.path.join(output_dir, f"train_{timestamp}.log")

        file_handler = logging.FileHandler(log_file, mode="a")
        file_handler.setLevel(log_level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger
