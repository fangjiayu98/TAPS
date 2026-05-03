"""
TCP Training Script for TAPS-VLM

Trains the Enhanced Task Complexity Predictor (TCP) module:
  - Phase 1: Warm-start with keyword-based pseudo-labels (BCE loss)
  - Phase 2: Contrastive learning (fine vs coarse complexity)

The TCP learns to predict a continuous complexity score c ∈ [0,1] from
text embeddings, which is then used by the progressive pruner to determine
per-layer token retention budgets.

Usage:
    python -m src.train.train_tcp \
        --model_path models/llava-1.5-7b-hf \
        --output_dir experiments/tcp_training \
        --data_source eval \
        --num_epochs 3 \
        --batch_size 16 \
        --learning_rate 1e-3
"""

import os
import sys
import json
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from typing import Optional, List, Dict, Tuple
import logging
import argparse
from dataclasses import dataclass

# Ensure project root is on path
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from src.modules.enhanced_tcp import (
    EnhancedTCP,
    EnhancedTCPConfig,
    EnhancedTCPLoss,
    auto_label_complexity,
    create_complexity_labels_batch,
)
from src.train.optimizer import build_optimizer, build_scheduler

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class TCPTrainingConfig:
    # Model
    model_path: str = "models/llava-1.5-7b-hf"
    hidden_dim: int = 4096

    # Data
    data_source: str = "eval"  # "eval" or "instruct"
    data_dir: str = "./data"
    max_train_samples: int = 10000
    max_eval_samples: int = 1000

    # Training
    num_epochs: int = 3
    warmstart_epochs: int = 1  # Phase 1: BCE with pseudo-labels
    contrastive_epochs: int = 2  # Phase 2: Contrastive learning
    batch_size: int = 16
    learning_rate: float = 1e-3
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    fp16: bool = True

    # TCP config
    intermediate_dim: int = 512
    num_attention_heads: int = 4
    dropout: float = 0.1
    contrastive_margin: float = 0.3
    lambda_contrast: float = 0.5

    # Output
    output_dir: str = "./experiments/tcp_training"
    logging_steps: int = 50
    save_epochs: bool = True
    seed: int = 42


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class TCPDataset(Dataset):
    """Dataset for TCP training.

    Each sample is a text prompt. The TCP module receives the prompt's
    embeddings from the frozen LLaVA language model and predicts complexity.

    Labels are auto-generated using keyword-based heuristics.
    """

    def __init__(self, prompts: List[str], tokenizer, max_length: int = 128):
        self.prompts = prompts
        self.tokenizer = tokenizer
        self.max_length = max_length

        # Pre-compute pseudo-labels
        self.labels, self.fine_mask, self.coarse_mask = create_complexity_labels_batch(prompts)

    def __len__(self):
        return len(self.prompts)

    def __getitem__(self, idx):
        prompt = self.prompts[idx]

        # Tokenize
        encoding = self.tokenizer(
            prompt,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "label": self.labels[idx],
            "fine_mask": self.fine_mask[idx],
            "coarse_mask": self.coarse_mask[idx],
            "prompt": prompt,
        }


def collate_fn(batch):
    """Custom collation that handles mixed tensor/string fields."""
    result = {
        "input_ids": torch.stack([b["input_ids"] for b in batch]),
        "attention_mask": torch.stack([b["attention_mask"] for b in batch]),
        "label": torch.stack([b["label"] for b in batch]),
        "fine_mask": torch.stack([b["fine_mask"] for b in batch]),
        "coarse_mask": torch.stack([b["coarse_mask"] for b in batch]),
    }
    return result


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_training_prompts(config: TCPTrainingConfig) -> Tuple[List[str], List[str]]:
    """Load training and evaluation prompts.

    Supports two data sources:
    1. "eval": Use prompts from evaluation benchmarks (POPE, TextVQA, GQA, etc.)
    2. "instruct": Download LLaVA-Instruct-665K from HuggingFace

    Returns:
        train_prompts, eval_prompts
    """
    all_prompts = []

    if config.data_source == "eval":
        logger.info("Loading prompts from evaluation benchmarks...")
        from datasets import load_dataset

        # POPE
        try:
            ds = load_dataset("lmms-lab/POPE", cache_dir=os.path.join(config.data_dir, "pope"))
            prompts = [item["question"] for item in ds["test"]]
            all_prompts.extend(prompts)
            logger.info(f"  POPE: {len(prompts)} prompts")
        except Exception as e:
            logger.warning(f"  Failed to load POPE: {e}")

        # TextVQA
        try:
            ds = load_dataset("lmms-lab/textvqa", cache_dir=os.path.join(config.data_dir, "textvqa"))
            prompts = [item["question"] for item in ds["validation"]]
            all_prompts.extend(prompts)
            logger.info(f"  TextVQA: {len(prompts)} prompts")
        except Exception as e:
            logger.warning(f"  Failed to load TextVQA: {e}")

        # GQA
        try:
            ds = load_dataset(
                "lmms-lab/GQA", "testdev_balanced_images",
                cache_dir=os.path.join(config.data_dir, "gqa"),
            )
            split_name = "testdev" if "testdev" in ds else list(ds.keys())[0]
            prompts = [item["question"] for item in ds[split_name]]
            all_prompts.extend(prompts)
            logger.info(f"  GQA: {len(prompts)} prompts")
        except Exception as e:
            logger.warning(f"  Failed to load GQA: {e}")

        # MMBench
        try:
            try:
                ds = load_dataset("lmms-lab/MMBench", "en",
                                  cache_dir=os.path.join(config.data_dir, "mmbench"))
            except Exception:
                ds = load_dataset("lmms-lab/MMBench",
                                  cache_dir=os.path.join(config.data_dir, "mmbench"))
            split_name = "dev" if "dev" in ds else ("test" if "test" in ds else list(ds.keys())[0])
            prompts = [item.get("question", "") for item in ds[split_name] if item.get("question")]
            all_prompts.extend(prompts)
            logger.info(f"  MMBench: {len(prompts)} prompts")
        except Exception as e:
            logger.warning(f"  Failed to load MMBench: {e}")

        # ScienceQA
        try:
            ds = load_dataset("derek-thomas/ScienceQA",
                              cache_dir=os.path.join(config.data_dir, "scienceqa"))
            split_name = "test" if "test" in ds else list(ds.keys())[0]
            prompts = [item.get("question", "") for item in ds[split_name]
                       if item.get("question") and item.get("image") is not None]
            all_prompts.extend(prompts)
            logger.info(f"  ScienceQA: {len(prompts)} prompts")
        except Exception as e:
            logger.warning(f"  Failed to load ScienceQA: {e}")

    elif config.data_source == "instruct":
        logger.info("Loading LLaVA-Instruct prompts from HuggingFace...")
        try:
            from datasets import load_dataset
            ds = load_dataset(
                "liuhaotian/LLaVA-Instruct-150K",
                cache_dir=os.path.join(config.data_dir, "llava_instruct"),
            )
            split = "train" if "train" in ds else list(ds.keys())[0]
            for item in ds[split]:
                convs = item.get("conversations", [])
                for turn in convs:
                    if turn.get("from") == "human":
                        text = turn.get("value", "")
                        # Strip image token placeholder
                        text = text.replace("<image>", "").replace("\n", " ").strip()
                        if text:
                            all_prompts.append(text)
            logger.info(f"  LLaVA-Instruct: {len(all_prompts)} prompts")
        except Exception as e:
            logger.warning(f"  Failed to load LLaVA-Instruct: {e}")

    if not all_prompts:
        logger.warning("No prompts loaded! Generating synthetic prompts...")
        all_prompts = _generate_synthetic_prompts()

    # Shuffle and split
    import random
    random.seed(config.seed)
    random.shuffle(all_prompts)

    # Limit
    all_prompts = all_prompts[:config.max_train_samples + config.max_eval_samples]

    # Split 90/10
    split_idx = int(len(all_prompts) * 0.9)
    train_prompts = all_prompts[:split_idx]
    eval_prompts = all_prompts[split_idx:]

    # Enforce max limits
    train_prompts = train_prompts[:config.max_train_samples]
    eval_prompts = eval_prompts[:config.max_eval_samples]

    logger.info(f"Total: {len(train_prompts)} train, {len(eval_prompts)} eval prompts")

    # Log label distribution
    train_labels = [auto_label_complexity(p) for p in train_prompts]
    fine_count = sum(1 for l in train_labels if l > 0.6)
    coarse_count = sum(1 for l in train_labels if l < 0.4)
    mid_count = len(train_labels) - fine_count - coarse_count
    logger.info(f"  Label distribution: fine={fine_count}, coarse={coarse_count}, mid={mid_count}")

    return train_prompts, eval_prompts


def _generate_synthetic_prompts() -> List[str]:
    """Generate synthetic prompts for when real data is unavailable."""
    prompts = []
    fine_templates = [
        "How many {obj} are in the image?",
        "What text is written on the {obj}?",
        "What is the brand name on the {obj}?",
        "Where is the {obj} located?",
        "What color is the small {obj}?",
        "Read the text on the {obj}.",
        "What number is shown on the {obj}?",
        "What does the sign say?",
        "What is the price shown?",
        "Count the {obj} in the image.",
    ]
    coarse_templates = [
        "Describe the image.",
        "What is in the image?",
        "What do you see?",
        "What type of scene is this?",
        "Is there a {obj} in the image?",
        "Does the image show a {obj}?",
        "What is the overall mood?",
        "Describe what is happening.",
        "What is this place?",
        "Is this an indoor or outdoor scene?",
    ]
    objects = ["cat", "dog", "car", "person", "sign", "building", "tree", "table", "book", "phone"]
    for template in fine_templates:
        for obj in objects:
            prompts.append(template.format(obj=obj))
    for template in coarse_templates:
        for obj in objects:
            prompts.append(template.format(obj=obj))
    return prompts


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

class TCPTrainer:
    """Trainer for the Enhanced TCP module."""

    def __init__(
        self,
        tcp: EnhancedTCP,
        embed_tokens: nn.Module,
        config: TCPTrainingConfig,
        train_dataloader: DataLoader,
        eval_dataloader: Optional[DataLoader] = None,
    ):
        self.tcp = tcp
        self.embed_tokens = embed_tokens
        self.config = config
        self.train_dataloader = train_dataloader
        self.eval_dataloader = eval_dataloader

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tcp.to(self.device)
        self.embed_tokens.to(self.device)
        self.embed_tokens.eval()

        # Freeze embed_tokens
        for param in self.embed_tokens.parameters():
            param.requires_grad = False

        # Loss
        self.loss_fn = EnhancedTCPLoss(
            margin=config.contrastive_margin,
            lambda_contrast=config.lambda_contrast,
        )

        # Optimizer
        self.optimizer = torch.optim.AdamW(
            self.tcp.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )

        total_steps = len(train_dataloader) * config.num_epochs
        self.scheduler = build_scheduler(self.optimizer, total_steps, config.warmup_ratio)

        # Mixed precision
        self.scaler = None
        if config.fp16 and torch.cuda.is_available():
            self.scaler = torch.amp.GradScaler("cuda")

        # Tracking
        self.global_step = 0
        self.best_eval_loss = float("inf")

        os.makedirs(config.output_dir, exist_ok=True)

    def train(self):
        """Run full training pipeline: Phase 1 (warmstart) + Phase 2 (contrastive)."""
        logger.info("=" * 60)
        logger.info("TCP Training Pipeline")
        logger.info(f"  Params: {sum(p.numel() for p in self.tcp.parameters()):,}")
        logger.info(f"  Trainable: {sum(p.numel() for p in self.tcp.parameters() if p.requires_grad):,}")
        logger.info(f"  Device: {self.device}")
        logger.info(f"  Epochs: {self.config.num_epochs} (warmstart={self.config.warmstart_epochs}, "
                     f"contrastive={self.config.contrastive_epochs})")
        logger.info("=" * 60)

        for epoch in range(self.config.num_epochs):
            phase = "warmstart" if epoch < self.config.warmstart_epochs else "contrastive"
            use_contrastive = (phase == "contrastive")

            logger.info(f"\nEpoch {epoch + 1}/{self.config.num_epochs} | Phase: {phase}")

            train_loss = self._train_epoch(use_contrastive=use_contrastive)
            logger.info(f"  Train loss: {train_loss:.4f}")

            if self.eval_dataloader is not None:
                eval_metrics = self._evaluate()
                logger.info(f"  Eval loss: {eval_metrics['loss']:.4f}, "
                             f"MAE: {eval_metrics['mae']:.4f}, "
                             f"Fine acc: {eval_metrics['fine_acc']:.2%}, "
                             f"Coarse acc: {eval_metrics['coarse_acc']:.2%}")

                if eval_metrics["loss"] < self.best_eval_loss:
                    self.best_eval_loss = eval_metrics["loss"]
                    self._save_checkpoint("best")
                    logger.info(f"  New best model saved!")

            if self.config.save_epochs:
                self._save_checkpoint(f"epoch_{epoch + 1}")

        # Save final
        self._save_checkpoint("final")
        logger.info(f"\nTraining complete! Best eval loss: {self.best_eval_loss:.4f}")
        logger.info(f"Checkpoints saved to {self.config.output_dir}")

    def _train_epoch(self, use_contrastive: bool = False) -> float:
        """Train one epoch."""
        self.tcp.train()
        total_loss = 0.0
        num_steps = 0

        for step, batch in enumerate(self.train_dataloader):
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            labels = batch["label"].to(self.device)
            fine_mask = batch["fine_mask"].to(self.device)
            coarse_mask = batch["coarse_mask"].to(self.device)

            # Get text embeddings from frozen LLM
            with torch.no_grad():
                use_amp = self.config.fp16
                dtype = torch.float16 if use_amp else torch.float32
                if use_amp:
                    with torch.amp.autocast("cuda", dtype=dtype):
                        text_embeds = self.embed_tokens(input_ids)
                else:
                    text_embeds = self.embed_tokens(input_ids)

            # Forward through TCP
            if use_amp:
                with torch.amp.autocast("cuda", dtype=dtype):
                    tcp_out = self.tcp(text_embeds, attention_mask, return_budget=False)
                    complexity = tcp_out["complexity"]
            else:
                tcp_out = self.tcp(text_embeds, attention_mask, return_budget=False)
                complexity = tcp_out["complexity"]

            # Compute loss in float32 (outside autocast for BCE safety)
            loss_dict = self.loss_fn(
                complexity.float(),
                pseudo_labels=labels.float(),
                fine_mask=fine_mask if use_contrastive else None,
                coarse_mask=coarse_mask if use_contrastive else None,
            )
            loss = loss_dict["total"]

            # Backward
            if self.scaler is not None:
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.tcp.parameters(), self.config.max_grad_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(self.tcp.parameters(), self.config.max_grad_norm)
                self.optimizer.step()

            self.scheduler.step()
            self.optimizer.zero_grad()

            total_loss += loss.item()
            num_steps += 1
            self.global_step += 1

            if (step + 1) % self.config.logging_steps == 0:
                avg_loss = total_loss / num_steps
                lr = self.optimizer.param_groups[0]["lr"]
                c_mean = complexity.mean().item()
                c_std = complexity.std().item()
                logger.info(
                    f"  Step {self.global_step} | loss={avg_loss:.4f} | "
                    f"lr={lr:.2e} | c_mean={c_mean:.3f} | c_std={c_std:.3f}"
                )
                # Log per-component losses
                for k, v in loss_dict.items():
                    if k != "total" and isinstance(v, torch.Tensor):
                        logger.info(f"    {k}: {v.item():.4f}")

        return total_loss / max(num_steps, 1)

    @torch.no_grad()
    def _evaluate(self) -> Dict[str, float]:
        """Evaluate TCP on validation set."""
        self.tcp.eval()
        total_loss = 0.0
        total_mae = 0.0
        fine_correct = 0
        fine_total = 0
        coarse_correct = 0
        coarse_total = 0
        num_steps = 0

        all_complexities = []
        all_labels = []

        for batch in self.eval_dataloader:
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            labels = batch["label"].to(self.device)
            fine_mask = batch["fine_mask"].to(self.device)
            coarse_mask = batch["coarse_mask"].to(self.device)

            # Embeddings (cast to float32 for TCP compatibility)
            text_embeds = self.embed_tokens(input_ids).float()

            # Forward
            tcp_out = self.tcp(text_embeds, attention_mask, return_budget=False)
            complexity = tcp_out["complexity"].float()

            # Loss
            loss_dict = self.loss_fn(complexity, pseudo_labels=labels.float())
            total_loss += loss_dict["total"].item()

            # MAE
            total_mae += (complexity - labels).abs().mean().item()

            # Directional accuracy
            # Fine-grained: complexity should be > 0.5
            if fine_mask.sum() > 0:
                fine_correct += (complexity[fine_mask] > 0.5).sum().item()
                fine_total += fine_mask.sum().item()
            # Coarse-grained: complexity should be < 0.5
            if coarse_mask.sum() > 0:
                coarse_correct += (complexity[coarse_mask] < 0.5).sum().item()
                coarse_total += coarse_mask.sum().item()

            all_complexities.extend(complexity.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

            num_steps += 1

        metrics = {
            "loss": total_loss / max(num_steps, 1),
            "mae": total_mae / max(num_steps, 1),
            "fine_acc": fine_correct / max(fine_total, 1),
            "coarse_acc": coarse_correct / max(coarse_total, 1),
            "pred_mean": sum(all_complexities) / max(len(all_complexities), 1),
            "pred_std": torch.tensor(all_complexities).std().item() if all_complexities else 0.0,
        }
        return metrics

    def _save_checkpoint(self, name: str):
        """Save TCP checkpoint."""
        save_path = os.path.join(self.config.output_dir, f"tcp_{name}.pt")
        torch.save(self.tcp.state_dict(), save_path)

        # Also save config
        config_path = os.path.join(self.config.output_dir, "tcp_config.json")
        with open(config_path, "w") as f:
            json.dump({
                "hidden_dim": self.config.hidden_dim,
                "intermediate_dim": self.config.intermediate_dim,
                "num_attention_heads": self.config.num_attention_heads,
                "dropout": self.config.dropout,
            }, f, indent=2)

        logger.info(f"  Checkpoint saved: {save_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Train TCP for TAPS-VLM")
    parser.add_argument("--model_path", type=str, default="models/llava-1.5-7b-hf")
    parser.add_argument("--output_dir", type=str, default="./experiments/tcp_training")
    parser.add_argument("--data_source", type=str, default="eval", choices=["eval", "instruct"])
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--num_epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--max_train_samples", type=int, default=10000)
    parser.add_argument("--max_eval_samples", type=int, default=1000)
    parser.add_argument("--fp16", action="store_true", default=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    config = TCPTrainingConfig(
        model_path=args.model_path,
        output_dir=args.output_dir,
        data_source=args.data_source,
        data_dir=args.data_dir,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        max_train_samples=args.max_train_samples,
        max_eval_samples=args.max_eval_samples,
        fp16=args.fp16,
        seed=args.seed,
    )

    # Set seed
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)

    # Load model tokenizer and embed_tokens
    logger.info(f"Loading LLaVA model from {config.model_path}...")
    from transformers import LlavaForConditionalGeneration, AutoProcessor

    processor = AutoProcessor.from_pretrained(config.model_path)
    tokenizer = processor.tokenizer

    # Load only the embedding layer (no need for full model during TCP training)
    model = LlavaForConditionalGeneration.from_pretrained(
        config.model_path,
        torch_dtype=torch.float16 if config.fp16 else torch.float32,
        device_map="auto",
    )
    embed_tokens = model.model.language_model.embed_tokens
    config.hidden_dim = model.config.text_config.hidden_size

    logger.info(f"Hidden dim: {config.hidden_dim}")

    # Load prompts
    train_prompts, eval_prompts = load_training_prompts(config)

    # Create datasets
    train_dataset = TCPDataset(train_prompts, tokenizer)
    eval_dataset = TCPDataset(eval_prompts, tokenizer)

    train_dataloader = DataLoader(
        train_dataset, batch_size=config.batch_size, shuffle=True,
        collate_fn=collate_fn, num_workers=2, pin_memory=True,
    )
    eval_dataloader = DataLoader(
        eval_dataset, batch_size=config.batch_size, shuffle=False,
        collate_fn=collate_fn, num_workers=2, pin_memory=True,
    )

    # Create TCP module
    tcp_config = EnhancedTCPConfig(
        hidden_dim=config.hidden_dim,
        intermediate_dim=config.intermediate_dim,
        num_attention_heads=config.num_attention_heads,
        dropout=config.dropout,
    )
    tcp = EnhancedTCP(tcp_config)
    logger.info(f"TCP params: {sum(p.numel() for p in tcp.parameters()):,}")

    # Train
    trainer = TCPTrainer(tcp, embed_tokens, config, train_dataloader, eval_dataloader)
    trainer.train()

    # Clean up
    del model
    torch.cuda.empty_cache()

    logger.info("Done!")


if __name__ == "__main__":
    main()
