"""
TAPS-VLM Loss Functions

Combined loss for joint training of all modules.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional
from dataclasses import dataclass


@dataclass
class LossConfig:
    """Loss function configuration."""
    lambda_task: float = 1.0  # Language modeling loss weight
    lambda_tcp: float = 0.1  # TCP loss weight
    lambda_distill: float = 0.05  # Distillation loss weight
    lambda_compress: float = 0.1  # Compression efficiency loss weight
    lambda_ib: float = 0.01  # Information bottleneck regularization
    target_keep_ratio: float = 0.22  # Target token keep ratio
    tcp_margin: float = 0.2  # Margin for TCP contrastive loss


class TAPSVLMLoss(nn.Module):
    """
    Combined loss function for TAPS-VLM.

    Components:
    1. L_task: Language modeling loss (cross-entropy)
    2. L_tcp: Task complexity prediction loss (BCE + contrastive)
    3. L_distill: Attention distillation loss (MSE)
    4. L_compress: Compression efficiency loss
    5. L_ib: Information bottleneck regularization

    Total: L = λ₁·L_task + λ₂·L_tcp + λ₃·L_distill + λ₄·L_compress + λ₅·L_ib
    """

    def __init__(self, config: Optional[LossConfig] = None):
        super().__init__()
        self.config = config or LossConfig()

    def forward(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        complexity: Optional[torch.Tensor] = None,
        task_type_labels: Optional[torch.Tensor] = None,
        predicted_attention: Optional[torch.Tensor] = None,
        target_attention: Optional[torch.Tensor] = None,
        keep_ratio: Optional[torch.Tensor] = None,
        merge_ratio: Optional[torch.Tensor] = None,
        compressed_tokens: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute all losses.

        Returns:
            Dictionary with individual and total losses.
        """
        losses = {}
        device = logits.device

        # 1. Task loss (language modeling)
        if logits.dim() == 3 and labels.dim() == 2:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()

            min_len = min(shift_logits.shape[1], shift_labels.shape[1])
            shift_logits = shift_logits[:, :min_len, :]
            shift_labels = shift_labels[:, :min_len]

            task_loss = F.cross_entropy(
                shift_logits.reshape(-1, shift_logits.size(-1)),
                shift_labels.reshape(-1),
                ignore_index=-100,
            )
        else:
            task_loss = torch.tensor(0.0, device=device)
        losses["task_loss"] = task_loss

        # 2. TCP loss
        if complexity is not None and task_type_labels is not None:
            tcp_loss = F.binary_cross_entropy(
                complexity.clamp(0, 1),
                task_type_labels.float().clamp(0, 1),
            )
            losses["tcp_loss"] = tcp_loss
        else:
            losses["tcp_loss"] = torch.tensor(0.0, device=device)

        # 3. Distillation loss
        if predicted_attention is not None and target_attention is not None:
            # Match shapes
            min_s = min(predicted_attention.shape[-1], target_attention.shape[-1])
            pred = predicted_attention[..., :min_s]
            tgt = target_attention[..., :min_s]
            distill_loss = F.mse_loss(pred, tgt)
            losses["distill_loss"] = distill_loss
        else:
            losses["distill_loss"] = torch.tensor(0.0, device=device)

        # 4. Compression efficiency loss
        if keep_ratio is not None:
            target = torch.full_like(keep_ratio, self.config.target_keep_ratio)
            compress_loss = F.mse_loss(keep_ratio, target)
            losses["compress_loss"] = compress_loss
        else:
            losses["compress_loss"] = torch.tensor(0.0, device=device)

        # 5. Information bottleneck regularization
        if compressed_tokens is not None:
            ib_loss = compressed_tokens.norm(dim=-1).mean()
            losses["ib_loss"] = ib_loss
        else:
            losses["ib_loss"] = torch.tensor(0.0, device=device)

        # Total loss
        total = (
            self.config.lambda_task * losses["task_loss"]
            + self.config.lambda_tcp * losses["tcp_loss"]
            + self.config.lambda_distill * losses["distill_loss"]
            + self.config.lambda_compress * losses["compress_loss"]
            + self.config.lambda_ib * losses["ib_loss"]
        )
        losses["total_loss"] = total

        return losses
