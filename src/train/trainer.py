"""
TAPS-VLM Trainer

Handles the training loop for TAPS-VLM modules.
Supports:
- Phase-based training (TCP → Deep Guide → PMS → Joint)
- Gradient accumulation
- Mixed precision training
- Distributed training
- Checkpoint management
"""

import os
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Optional, Dict, Any, List
from dataclasses import dataclass, field
import logging

logger = logging.getLogger(__name__)


@dataclass
class TrainerConfig:
    """Training configuration."""
    # General
    output_dir: str = "./experiments"
    seed: int = 42
    num_epochs: int = 3
    max_steps: int = -1  # -1 for epoch-based

    # Optimization
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    gradient_accumulation_steps: int = 1

    # Batch size
    per_device_train_batch_size: int = 4
    per_device_eval_batch_size: int = 8

    # Mixed precision
    fp16: bool = True
    bf16: bool = False

    # Logging
    logging_steps: int = 10
    eval_steps: int = 500
    save_steps: int = 1000
    log_dir: str = "logs"

    # Training phases
    train_tcp_first: bool = True
    tcp_epochs: int = 1
    train_deep_guide_epochs: int = 1
    joint_epochs: int = 2

    # Distributed
    local_rank: int = -1
    ddp: bool = False


class TAPSVLMTrainer:
    """
    Trainer for TAPS-VLM.

    Training Strategy:
    1. Phase 1: Train TCP module with task complexity labels
    2. Phase 2: Train Deep Semantic Guide (distillation)
    3. Phase 3: Train PMS module
    4. Phase 4: Joint fine-tuning of all modules
    """

    def __init__(
        self,
        model: nn.Module,
        config: TrainerConfig,
        train_dataloader: Optional[DataLoader] = None,
        eval_dataloader: Optional[DataLoader] = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
    ):
        self.model = model
        self.config = config
        self.train_dataloader = train_dataloader
        self.eval_dataloader = eval_dataloader
        self.optimizer = optimizer
        self.scheduler = scheduler

        # Setup
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.global_step = 0
        self.current_epoch = 0
        self.best_metric = 0.0

        # Mixed precision
        self.scaler = None
        if config.fp16:
            self.scaler = torch.amp.GradScaler("cuda")

        # Setup directories
        os.makedirs(config.output_dir, exist_ok=True)
        os.makedirs(os.path.join(config.output_dir, config.log_dir), exist_ok=True)
        os.makedirs(os.path.join(config.output_dir, "checkpoints"), exist_ok=True)

        # Logging
        self.train_losses: List[float] = []

    def train(self):
        """Run the full training pipeline."""
        logger.info("Starting TAPS-VLM training pipeline")
        logger.info(f"Config: {self.config}")
        logger.info(f"Device: {self.device}")
        logger.info(f"Trainable params: {self._count_params()}")

        self.model.to(self.device)

        if self.config.train_tcp_first:
            # Phase 1: Train TCP
            logger.info("=" * 50)
            logger.info("Phase 1: Training TCP module")
            self._train_phase(
                phase_name="tcp",
                num_epochs=self.config.tcp_epochs,
                modules_to_train=["tcp"],
            )

            # Phase 2: Train Deep Guide
            logger.info("=" * 50)
            logger.info("Phase 2: Training Deep Semantic Guide")
            self._train_phase(
                phase_name="deep_guide",
                num_epochs=self.config.train_deep_guide_epochs,
                modules_to_train=["deep_guide"],
            )

        # Phase 3/4: Joint training
        logger.info("=" * 50)
        logger.info("Phase 3: Joint training of all modules")
        self._train_phase(
            phase_name="joint",
            num_epochs=self.config.joint_epochs,
            modules_to_train=["tcp", "deep_guide", "pms", "importance_scorer"],
        )

        logger.info("Training complete!")

    def _train_phase(
        self,
        phase_name: str,
        num_epochs: int,
        modules_to_train: List[str],
    ):
        """Train a specific phase."""
        # Set requires_grad for specific modules
        self._set_trainable_modules(modules_to_train)

        # Setup optimizer for this phase
        if self.optimizer is None:
            from .optimizer import build_optimizer
            self.optimizer = build_optimizer(self.model, self.config)

        for epoch in range(num_epochs):
            self.current_epoch = epoch
            train_loss = self._train_epoch(phase_name)
            logger.info(f"Phase {phase_name} | Epoch {epoch+1}/{num_epochs} | Loss: {train_loss:.4f}")

            # Evaluate
            if self.eval_dataloader is not None:
                eval_metrics = self._evaluate()
                logger.info(f"Eval metrics: {eval_metrics}")

                # Save best model
                metric = eval_metrics.get("accuracy", 0)
                if metric > self.best_metric:
                    self.best_metric = metric
                    self._save_checkpoint(f"best_{phase_name}")

            # Save periodic checkpoint
            self._save_checkpoint(f"{phase_name}_epoch{epoch+1}")

    def _train_epoch(self, phase_name: str) -> float:
        """Train one epoch."""
        self.model.train()
        total_loss = 0.0
        num_steps = 0

        if self.train_dataloader is None:
            logger.warning("No training dataloader provided")
            return 0.0

        for step, batch in enumerate(self.train_dataloader):
            # Move to device
            batch = self._to_device(batch)

            # Forward
            use_amp = self.config.fp16 or self.config.bf16
            dtype = torch.float16 if self.config.fp16 else torch.bfloat16

            if use_amp:
                with torch.amp.autocast("cuda", dtype=dtype):
                    outputs = self.model(**batch)
                    loss = outputs.get("total_loss", outputs.get("task_loss", torch.tensor(0.0)))
            else:
                outputs = self.model(**batch)
                loss = outputs.get("total_loss", outputs.get("task_loss", torch.tensor(0.0)))

            # Scale loss for gradient accumulation
            loss = loss / self.config.gradient_accumulation_steps

            # Backward
            if self.scaler is not None:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()

            # Update weights
            if (step + 1) % self.config.gradient_accumulation_steps == 0:
                if self.scaler is not None:
                    self.scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
                    self.optimizer.step()

                if self.scheduler is not None:
                    self.scheduler.step()

                self.optimizer.zero_grad()
                self.global_step += 1

            total_loss += loss.item() * self.config.gradient_accumulation_steps
            num_steps += 1

            # Logging
            if (step + 1) % self.config.logging_steps == 0:
                avg_loss = total_loss / num_steps
                lr = self.optimizer.param_groups[0]["lr"]
                logger.info(
                    f"[{phase_name}] Step {self.global_step} | "
                    f"Loss: {avg_loss:.4f} | LR: {lr:.2e}"
                )

                # Log compression stats
                if "keep_ratio" in outputs:
                    logger.info(
                        f"  Keep: {outputs['keep_ratio'].mean():.2%} | "
                        f"Merge: {outputs['merge_ratio'].mean():.2%} | "
                        f"Prune: {outputs['prune_ratio'].mean():.2%}"
                    )

            # Max steps check
            if 0 < self.config.max_steps <= self.global_step:
                break

        return total_loss / max(num_steps, 1)

    @torch.no_grad()
    def _evaluate(self) -> Dict[str, float]:
        """Evaluate the model."""
        self.model.eval()
        total_correct = 0
        total_samples = 0
        total_loss = 0.0
        compression_stats = {"keep": 0, "merge": 0, "prune": 0, "count": 0}

        for batch in self.eval_dataloader:
            batch = self._to_device(batch)
            outputs = self.model(**batch)

            loss = outputs.get("total_loss", torch.tensor(0.0))
            total_loss += loss.item()

            # Track compression stats
            if "keep_ratio" in outputs:
                compression_stats["keep"] += outputs["keep_ratio"].sum().item()
                compression_stats["merge"] += outputs["merge_ratio"].sum().item()
                compression_stats["prune"] += outputs["prune_ratio"].sum().item()
                compression_stats["count"] += outputs["keep_ratio"].shape[0]

            total_samples += 1

        metrics = {
            "eval_loss": total_loss / max(total_samples, 1),
        }

        if compression_stats["count"] > 0:
            n = compression_stats["count"]
            metrics.update({
                "avg_keep_ratio": compression_stats["keep"] / n,
                "avg_merge_ratio": compression_stats["merge"] / n,
                "avg_prune_ratio": compression_stats["prune"] / n,
            })

        return metrics

    def _set_trainable_modules(self, module_names: List[str]):
        """Set which modules are trainable."""
        # Freeze everything first
        for param in self.model.parameters():
            param.requires_grad = False

        # Unfreeze specified modules
        for name in module_names:
            module = getattr(self.model, name, None)
            if module is not None:
                for param in module.parameters():
                    param.requires_grad = True
                logger.info(f"Unfroze module: {name}")

    def _to_device(self, batch: Dict) -> Dict:
        """Move batch to device."""
        result = {}
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                result[k] = v.to(self.device)
            else:
                result[k] = v
        return result

    def _save_checkpoint(self, name: str):
        """Save model checkpoint."""
        save_dir = os.path.join(self.config.output_dir, "checkpoints", name)
        os.makedirs(save_dir, exist_ok=True)

        # Save only TAPS-VLM modules (not base model)
        state_dict = {}
        for module_name in ["tcp", "deep_guide", "pms", "importance_scorer"]:
            module = getattr(self.model, module_name, None)
            if module is not None:
                state_dict[module_name] = module.state_dict()

        torch.save(state_dict, os.path.join(save_dir, "taps_vlm_modules.pt"))
        logger.info(f"Saved checkpoint: {save_dir}")

    def load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint."""
        state_dict = torch.load(checkpoint_path, map_location=self.device)

        for module_name, module_state in state_dict.items():
            module = getattr(self.model, module_name, None)
            if module is not None:
                module.load_state_dict(module_state)
                logger.info(f"Loaded module: {module_name}")

    def _count_params(self) -> Dict[str, int]:
        """Count trainable parameters."""
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.model.parameters())
        return {"trainable": trainable, "total": total}
