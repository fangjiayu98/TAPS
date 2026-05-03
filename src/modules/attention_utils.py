"""
Attention Utilities

Helper functions for attention extraction and manipulation in VLMs.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List, Dict


def extract_visual_text_attention(
    attention: torch.Tensor,
    num_visual_tokens: int,
    num_text_tokens: int,
) -> Dict[str, torch.Tensor]:
    """
    Extract attention sub-matrices for visual and text tokens.

    Args:
        attention: Full attention matrix [B, H, S, S]
        num_visual_tokens: Number of visual tokens M
        num_text_tokens: Number of text tokens N

    Returns:
        Dictionary with attention sub-matrices
    """
    M = num_visual_tokens
    N = num_text_tokens

    return {
        "v2v": attention[:, :, :M, :M],     # Visual-to-Visual [B, H, M, M]
        "v2t": attention[:, :, :M, M:M+N],  # Visual-to-Text [B, H, M, N]
        "t2v": attention[:, :, M:M+N, :M],  # Text-to-Visual [B, H, N, M]
        "t2t": attention[:, :, M:M+N, M:M+N],  # Text-to-Text [B, H, N, N]
    }


def compute_self_modal_importance(
    attention: torch.Tensor,
    num_visual_tokens: int,
) -> torch.Tensor:
    """
    Standalone function for self-modal importance computation.

    S_n^self = (1/M) × Σ_{m=1}^{M} A_logits(v_n, v_m)

    Args:
        attention: Attention [B, H, S, S]
        num_visual_tokens: M

    Returns:
        Self-modal importance [B, M]
    """
    M = num_visual_tokens
    v2v = attention[:, :, :M, :M]  # [B, H, M, M]
    importance = v2v.mean(dim=-1).mean(dim=1)  # [B, M]
    return importance


def compute_cross_modal_importance(
    attention: torch.Tensor,
    num_visual_tokens: int,
) -> torch.Tensor:
    """
    Standalone function for cross-modal importance computation.

    S_n^cross = (1/N) × Σ_{m=1}^{N} A(v_n, q_m)

    Args:
        attention: Attention [B, H, S, S]
        num_visual_tokens: M

    Returns:
        Cross-modal importance [B, M]
    """
    M = num_visual_tokens
    t2v = attention[:, :, M:, :M]  # [B, H, N, M]
    importance = t2v.mean(dim=2).mean(dim=1)  # [B, M]
    return importance


def aggregate_multi_layer_attention(
    layer_attentions: List[torch.Tensor],
    weights: Optional[torch.Tensor] = None,
    method: str = "weighted_mean",
) -> torch.Tensor:
    """
    Aggregate attention across multiple layers.

    Args:
        layer_attentions: List of attention matrices [B, H, S, S] per layer
        weights: Optional weights for each layer
        method: Aggregation method ("weighted_mean", "last", "attention_rollout")

    Returns:
        Aggregated attention [B, H, S, S]
    """
    if method == "last":
        return layer_attentions[-1]

    elif method == "weighted_mean":
        stacked = torch.stack(layer_attentions, dim=0)  # [L, B, H, S, S]
        if weights is None:
            # Default: later layers get higher weight
            L = len(layer_attentions)
            weights = torch.arange(1, L + 1, dtype=torch.float, device=stacked.device)
            weights = weights / weights.sum()
        weights = weights.view(-1, 1, 1, 1, 1)
        return (stacked * weights).sum(dim=0)

    elif method == "attention_rollout":
        # Attention rollout: multiply attention matrices across layers
        result = layer_attentions[0]
        for attn in layer_attentions[1:]:
            # Add identity (residual connections)
            I = torch.eye(attn.shape[-1], device=attn.device).unsqueeze(0).unsqueeze(0)
            attn_with_residual = 0.5 * attn + 0.5 * I
            result = torch.matmul(attn_with_residual, result)
            # Renormalize
            result = result / result.sum(dim=-1, keepdim=True)
        return result

    else:
        raise ValueError(f"Unknown aggregation method: {method}")


def create_token_mask(
    decisions: torch.Tensor,
    keep_value: int = 2,
    merge_value: int = 1,
) -> Dict[str, torch.Tensor]:
    """
    Create boolean masks from decision tensor.

    Args:
        decisions: Token decisions [B, M]
        keep_value: Decision value for keep
        merge_value: Decision value for merge

    Returns:
        Dictionary with keep_mask, merge_mask, prune_mask
    """
    return {
        "keep": decisions == keep_value,
        "merge": decisions == merge_value,
        "prune": decisions == 0,
    }


def gather_tokens_by_mask(
    tokens: torch.Tensor,
    mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Gather tokens according to boolean mask with padding.

    Args:
        tokens: Token embeddings [B, M, d]
        mask: Boolean mask [B, M]

    Returns:
        gathered: Gathered tokens with padding [B, max_count, d]
        lengths: Actual number of tokens per batch [B]
    """
    B, M, d = tokens.shape
    lengths = mask.sum(dim=-1)  # [B]
    max_len = lengths.max().item()

    gathered = torch.zeros(B, max_len, d, device=tokens.device, dtype=tokens.dtype)

    for b in range(B):
        indices = torch.where(mask[b])[0]
        gathered[b, : len(indices)] = tokens[b, indices]

    return gathered, lengths


def compute_compression_stats(
    decisions: torch.Tensor,
    num_visual_tokens: int,
) -> Dict[str, float]:
    """
    Compute compression statistics from decisions.

    Args:
        decisions: Token decisions [B, M]
        num_visual_tokens: Original number of visual tokens

    Returns:
        Dictionary with compression statistics
    """
    B, M = decisions.shape

    keep_count = (decisions == 2).float().sum(dim=-1).mean().item()
    merge_count = (decisions == 1).float().sum(dim=-1).mean().item()
    prune_count = (decisions == 0).float().sum(dim=-1).mean().item()

    return {
        "avg_keep_tokens": keep_count,
        "avg_merge_tokens": merge_count,
        "avg_prune_tokens": prune_count,
        "keep_ratio": keep_count / M,
        "merge_ratio": merge_count / M,
        "prune_ratio": prune_count / M,
        "compression_ratio": 1 - keep_count / M,
        "effective_tokens": keep_count,  # After merge, only keep tokens remain
    }
