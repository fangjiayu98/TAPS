"""
TAPS-VLM Main Training Entry Point

Usage:
    python main_train.py --config configs/base.yaml
    python main_train.py --config configs/model/llava_7b.yaml --output_dir ./experiments/llava7b
"""

import os
import sys
import argparse
import yaml
import torch
import logging

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.models import TAPS_VLM, TAPSVLMConfig
from src.modules.tcp import TCPConfig
from src.modules.deep_semantic_guide import DeepSemanticGuideConfig
from src.modules.prune_merge_synergy import PMSConfig
from src.modules.importance_scorer import ImportanceScorerConfig
from src.train.trainer import TAPSVLMTrainer, TrainerConfig
from src.train.optimizer import build_optimizer, build_scheduler
from src.data import build_dataset, build_dataloader, VLMCollator
from src.utils.logger import setup_logger
from src.utils.misc import set_seed, count_parameters
from src.utils.distributed import setup_distributed, is_main_process


def parse_args():
    parser = argparse.ArgumentParser(description="TAPS-VLM Training")
    parser.add_argument("--config", type=str, default="configs/base.yaml", help="Config file path")
    parser.add_argument("--output_dir", type=str, default=None, help="Output directory")
    parser.add_argument("--resume", type=str, default=None, help="Resume from checkpoint")
    parser.add_argument("--ddp", action="store_true", help="Enable distributed training")
    parser.add_argument("--local_rank", type=int, default=-1, help="Local rank for DDP")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    return parser.parse_args()


def load_config(config_path: str) -> dict:
    """Load YAML configuration."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    # Handle base config inheritance
    if "_base_" in config:
        base_path = os.path.join(os.path.dirname(config_path), config["_base_"])
        base_config = load_config(base_path)
        # Deep merge
        for key, value in config.items():
            if key == "_base_":
                continue
            if isinstance(value, dict) and key in base_config and isinstance(base_config[key], dict):
                base_config[key].update(value)
            else:
                base_config[key] = value
        config = base_config

    return config


def build_model_config(cfg: dict) -> TAPSVLMConfig:
    """Build TAPSVLMConfig from yaml config dict."""
    model_cfg = cfg.get("model", {})
    tcp_cfg = cfg.get("tcp", {})
    dsg_cfg = cfg.get("deep_guide", {})
    pms_cfg = cfg.get("pms", {})
    scorer_cfg = cfg.get("scorer", {})

    config = TAPSVLMConfig(
        base_model_name=model_cfg.get("base_model_name", "liuhaotian/llava-v1.5-7b"),
        hidden_dim=model_cfg.get("hidden_dim", 4096),
        num_heads=model_cfg.get("num_heads", 32),
        num_layers=model_cfg.get("num_layers", 32),
        num_visual_tokens=model_cfg.get("num_visual_tokens", 576),
        prune_layer=model_cfg.get("prune_layer", 2),
        deep_layer=model_cfg.get("deep_layer", 18),
        freeze_base_model=model_cfg.get("freeze_base_model", True),
        use_tcp=tcp_cfg.get("enabled", True),
        use_deep_guide=dsg_cfg.get("enabled", True),
        use_pms=pms_cfg.get("enabled", True),
    )

    # TCP config
    config.tcp_config = TCPConfig(
        hidden_dim=config.hidden_dim,
        intermediate_dim=tcp_cfg.get("intermediate_dim", 512),
        dropout=tcp_cfg.get("dropout", 0.1),
        r_min=tcp_cfg.get("r_min", 64),
        r_max=tcp_cfg.get("r_max", 192),
        num_visual_tokens=config.num_visual_tokens,
        temperature=tcp_cfg.get("temperature", 1.0),
    )

    # Deep guide config
    config.dsg_config = DeepSemanticGuideConfig(
        hidden_dim=config.hidden_dim,
        num_heads=config.num_heads,
        early_layer=config.prune_layer,
        deep_layer=config.deep_layer,
        distill_hidden_dim=dsg_cfg.get("distill_hidden_dim", 256),
        use_distillation=dsg_cfg.get("use_distillation", True),
        cache_size=dsg_cfg.get("cache_size", 100),
    )

    # PMS config
    config.pms_config = PMSConfig(
        hidden_dim=config.hidden_dim,
        score_dim=pms_cfg.get("score_dim", 64),
        threshold_hidden_dim=pms_cfg.get("threshold_hidden_dim", 128),
        min_similarity=pms_cfg.get("min_similarity", 0.5),
        alpha=pms_cfg.get("alpha", 0.5),
        default_keep_ratio=pms_cfg.get("default_keep_ratio", 0.22),
        default_merge_ratio=pms_cfg.get("default_merge_ratio", 0.15),
        use_learnable_thresholds=pms_cfg.get("use_learnable_thresholds", True),
    )

    # Scorer config
    config.scorer_config = ImportanceScorerConfig(
        alpha=scorer_cfg.get("alpha", 0.5),
        num_heads=config.num_heads,
        use_logits=scorer_cfg.get("use_logits", True),
        head_aggregation=scorer_cfg.get("head_aggregation", "mean"),
        hidden_dim=config.hidden_dim,
    )

    return config


def main():
    args = parse_args()

    # Load configuration
    cfg = load_config(args.config)

    # Override with CLI arguments
    if args.output_dir:
        cfg["output_dir"] = args.output_dir
    if args.seed:
        cfg.setdefault("training", {})["seed"] = args.seed

    output_dir = cfg.get("output_dir", "./experiments")

    # Setup distributed
    local_rank = 0
    if args.ddp:
        local_rank = setup_distributed()

    # Setup logger
    logger = setup_logger(
        name="taps_vlm",
        output_dir=os.path.join(output_dir, "logs"),
        distributed_rank=local_rank,
    )

    # Set seed
    seed = cfg.get("training", {}).get("seed", 42)
    set_seed(seed)
    logger.info(f"Seed: {seed}")

    # Build model
    logger.info("Building TAPS-VLM model...")
    model_config = build_model_config(cfg)

    try:
        model = TAPS_VLM.from_pretrained(
            base_model_name=model_config.base_model_name,
            config=model_config,
        )
    except Exception as e:
        logger.warning(f"Could not load pretrained model: {e}")
        logger.info("Creating model without pretrained weights (placeholder mode)")
        model = TAPS_VLM(config=model_config)

    # Log model info
    param_info = count_parameters(model)
    logger.info(f"Model parameters: {param_info}")

    if hasattr(model, "get_trainable_params"):
        logger.info(f"Trainable params breakdown: {model.get_trainable_params()}")

    # Build datasets
    train_cfg = cfg.get("training", {})
    data_cfg = cfg.get("data", {})

    train_dataloader = None
    eval_dataloader = None

    try:
        train_dataset = build_dataset(
            dataset_name=data_cfg.get("train_dataset", "llava_instruct"),
            data_root=os.path.join(data_cfg.get("data_root", "./data"), "llava-instruct-665k"),
        )
        collator = VLMCollator()
        train_dataloader = build_dataloader(
            train_dataset,
            batch_size=train_cfg.get("per_device_train_batch_size", 4),
            num_workers=data_cfg.get("num_workers", 4),
            shuffle=True,
            collator=collator,
        )
        logger.info(f"Training dataset: {len(train_dataset)} samples")
    except Exception as e:
        logger.warning(f"Could not load training dataset: {e}")

    # Build trainer
    trainer_config = TrainerConfig(
        output_dir=output_dir,
        seed=seed,
        num_epochs=train_cfg.get("num_epochs", 3),
        learning_rate=train_cfg.get("learning_rate", 2e-4),
        weight_decay=train_cfg.get("weight_decay", 0.01),
        warmup_ratio=train_cfg.get("warmup_ratio", 0.1),
        max_grad_norm=train_cfg.get("max_grad_norm", 1.0),
        gradient_accumulation_steps=train_cfg.get("gradient_accumulation_steps", 4),
        per_device_train_batch_size=train_cfg.get("per_device_train_batch_size", 4),
        per_device_eval_batch_size=train_cfg.get("per_device_eval_batch_size", 8),
        fp16=train_cfg.get("fp16", True),
        logging_steps=train_cfg.get("logging_steps", 10),
        eval_steps=train_cfg.get("eval_steps", 500),
        save_steps=train_cfg.get("save_steps", 1000),
        train_tcp_first=train_cfg.get("train_tcp_first", True),
        tcp_epochs=train_cfg.get("tcp_epochs", 1),
        train_deep_guide_epochs=train_cfg.get("deep_guide_epochs", 1),
        joint_epochs=train_cfg.get("joint_epochs", 2),
        local_rank=local_rank,
        ddp=args.ddp,
    )

    optimizer = build_optimizer(model, trainer_config)

    trainer = TAPSVLMTrainer(
        model=model,
        config=trainer_config,
        train_dataloader=train_dataloader,
        eval_dataloader=eval_dataloader,
        optimizer=optimizer,
    )

    # Resume from checkpoint
    if args.resume:
        trainer.load_checkpoint(args.resume)

    # Train
    trainer.train()

    logger.info("Done!")


if __name__ == "__main__":
    main()
