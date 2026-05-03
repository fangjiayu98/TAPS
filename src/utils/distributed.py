"""
Distributed training utilities.
"""

import os
import torch
import torch.distributed as dist
from typing import Optional
import logging

logger = logging.getLogger(__name__)


def setup_distributed(
    backend: str = "nccl",
    init_method: str = "env://",
) -> int:
    """
    Setup distributed training.

    Args:
        backend: Communication backend
        init_method: Initialization method

    Returns:
        Local rank
    """
    local_rank = int(os.environ.get("LOCAL_RANK", -1))

    if local_rank == -1:
        logger.info("Not using distributed training")
        return 0

    torch.cuda.set_device(local_rank)

    dist.init_process_group(
        backend=backend,
        init_method=init_method,
    )

    world_size = dist.get_world_size()
    rank = dist.get_rank()

    logger.info(f"Distributed: rank={rank}, world_size={world_size}, local_rank={local_rank}")

    return local_rank


def is_main_process() -> bool:
    """Check if current process is the main process."""
    if not dist.is_initialized():
        return True
    return dist.get_rank() == 0


def get_world_size() -> int:
    """Get world size."""
    if not dist.is_initialized():
        return 1
    return dist.get_world_size()


def barrier():
    """Synchronization barrier."""
    if dist.is_initialized():
        dist.barrier()


def reduce_tensor(tensor: torch.Tensor, op: str = "mean") -> torch.Tensor:
    """
    Reduce tensor across all processes.

    Args:
        tensor: Tensor to reduce
        op: Reduction operation ("mean", "sum")

    Returns:
        Reduced tensor
    """
    if not dist.is_initialized() or get_world_size() == 1:
        return tensor

    rt = tensor.clone()
    dist.all_reduce(rt, op=dist.ReduceOp.SUM)

    if op == "mean":
        rt /= get_world_size()

    return rt
