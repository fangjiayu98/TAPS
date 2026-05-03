"""
Train the Enhanced Task Complexity Predictor (TCP) module.

Uses pseudo-labels from keyword-based heuristics + contrastive learning
to train a lightweight MLP that predicts task complexity from text embeddings.

The trained TCP replaces the keyword heuristic at inference time for more
accurate and generalizable complexity prediction.

Usage:
    python scripts/train_tcp.py --data_dir ./data --model_path ./models/llava-hf/llava-1.5-7b-hf
"""

import os
import sys
import json
import argparse
import random
import logging
from typing import List, Tuple, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.modules.enhanced_tcp import (
    EnhancedTCP,
    EnhancedTCPConfig,
    EnhancedTCPLoss,
    auto_label_complexity,
    create_complexity_labels_batch,
)
from src.models.llava_taps_integration import keyword_predict_complexity

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class PromptComplexityDataset(Dataset):
    """Dataset of (prompt_text, complexity_label) pairs."""

    def __init__(self, prompts: List[str], labels: List[float]):
        assert len(prompts) == len(labels)
        self.prompts = prompts
        self.labels = labels

    def __len__(self):
        return len(self.prompts)

    def __getitem__(self, idx):
        return self.prompts[idx], self.labels[idx]


def collate_fn(batch, tokenizer, embed_layer, device, max_length=128):
    """Tokenize prompts and get frozen embeddings."""
    prompts, labels = zip(*batch)
    labels = torch.tensor(labels, dtype=torch.float32)

    # Tokenize
    encoded = tokenizer(
        list(prompts),
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)

    # Get frozen embeddings
    with torch.no_grad():
        embeddings = embed_layer(input_ids).float()  # [B, N, 4096] in fp32

    return embeddings, attention_mask, labels


# ---------------------------------------------------------------------------
# Data collection from cached benchmarks
# ---------------------------------------------------------------------------

def collect_prompts_from_benchmarks(data_dir: str) -> List[Tuple[str, float]]:
    """Collect (prompt, complexity_label) pairs from all cached benchmarks."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from datasets import load_dataset

    all_pairs = []

    # POPE
    try:
        ds = load_dataset("lmms-lab/POPE", cache_dir=os.path.join(data_dir, "pope"))
        for item in ds["test"]:
            q = item["question"]
            c = keyword_predict_complexity(q)
            all_pairs.append((q, c))
        logger.info(f"POPE: {len(ds['test'])} prompts")
    except Exception as e:
        logger.warning(f"Failed to load POPE: {e}")

    # TextVQA
    try:
        ds = load_dataset("lmms-lab/textvqa", cache_dir=os.path.join(data_dir, "textvqa"))
        for item in ds["validation"]:
            q = item["question"]
            c = keyword_predict_complexity(q)
            all_pairs.append((q, c))
        logger.info(f"TextVQA: {len(ds['validation'])} prompts")
    except Exception as e:
        logger.warning(f"Failed to load TextVQA: {e}")

    # MMBench
    try:
        try:
            ds = load_dataset("lmms-lab/MMBench", "en",
                              cache_dir=os.path.join(data_dir, "mmbench"))
        except Exception:
            ds = load_dataset("lmms-lab/MMBench",
                              cache_dir=os.path.join(data_dir, "mmbench"))
        split_name = "dev" if "dev" in ds else ("test" if "test" in ds else list(ds.keys())[0])
        for item in ds[split_name]:
            choices = []
            for letter in ["A", "B", "C", "D"]:
                val = item.get(letter, None)
                if val is not None and str(val).strip():
                    choices.append(str(val).strip())
            q = item.get("question", "")
            if choices:
                choice_str = " ".join(f"({chr(65 + i)}) {c}" for i, c in enumerate(choices))
                q = f"{q}\n{choice_str}\nAnswer with the option letter."
            c = keyword_predict_complexity(q)
            all_pairs.append((q, c))
        logger.info(f"MMBench: {len(ds[split_name])} prompts")
    except Exception as e:
        logger.warning(f"Failed to load MMBench: {e}")

    # ScienceQA
    try:
        ds = load_dataset("derek-thomas/ScienceQA",
                          cache_dir=os.path.join(data_dir, "scienceqa"))
        split_name = "test" if "test" in ds else list(ds.keys())[0]
        count = 0
        for item in ds[split_name]:
            if item.get("image", None) is None:
                continue
            choices = item.get("choices", [])
            q = item.get("question", "")
            if choices:
                choice_str = " ".join(f"({chr(65 + i)}) {c}" for i, c in enumerate(choices))
                q = f"{q}\n{choice_str}\nAnswer with the option letter."
            c = keyword_predict_complexity(q)
            all_pairs.append((q, c))
            count += 1
        logger.info(f"ScienceQA: {count} prompts (with image)")
    except Exception as e:
        logger.warning(f"Failed to load ScienceQA: {e}")

    # MME
    try:
        try:
            ds = load_dataset("lmms-lab/MME",
                              cache_dir=os.path.join(data_dir, "mme"))
        except Exception:
            ds = load_dataset("parquet",
                              data_files=os.path.join(data_dir, "mme", "*.parquet"),
                              cache_dir=os.path.join(data_dir, "mme"))
        split_name = "test" if "test" in ds else list(ds.keys())[0]
        count = 0
        for item in ds[split_name]:
            if item.get("image", None) is None:
                continue
            q = item.get("question", "")
            c = keyword_predict_complexity(q)
            all_pairs.append((q, c))
            count += 1
        logger.info(f"MME: {count} prompts")
    except Exception as e:
        logger.warning(f"Failed to load MME: {e}")

    logger.info(f"Total: {len(all_pairs)} prompt-label pairs")
    return all_pairs


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train_tcp(
    tcp: EnhancedTCP,
    train_loader: DataLoader,
    val_loader: DataLoader,
    loss_fn: EnhancedTCPLoss,
    epochs: int = 5,
    lr: float = 1e-3,
    device: str = "cuda",
    save_path: str = "checkpoints/tcp_trained.pt",
) -> Dict[str, List[float]]:
    """Train the TCP module."""
    tcp = tcp.to(device).float()
    optimizer = torch.optim.AdamW(tcp.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = {"train_loss": [], "val_loss": [], "val_mae": []}

    for epoch in range(epochs):
        # --- Train ---
        tcp.train()
        epoch_loss = 0.0
        n_batches = 0
        for embeddings, attention_mask, labels in train_loader:
            labels = labels.to(device)
            attention_mask = attention_mask.to(device)
            embeddings = embeddings.to(device)

            out = tcp(embeddings, attention_mask, return_budget=False)
            complexity = out["complexity"]

            # Create fine/coarse masks for contrastive learning
            fine_mask = labels > 0.6
            coarse_mask = labels < 0.4

            losses = loss_fn(
                complexity,
                pseudo_labels=labels,
                fine_mask=fine_mask if fine_mask.any() else None,
                coarse_mask=coarse_mask if coarse_mask.any() else None,
            )

            optimizer.zero_grad()
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(tcp.parameters(), 1.0)
            optimizer.step()

            epoch_loss += losses["total"].item()
            n_batches += 1

        scheduler.step()
        avg_train_loss = epoch_loss / max(n_batches, 1)

        # --- Validate ---
        tcp.eval()
        val_loss = 0.0
        val_mae = 0.0
        n_val = 0
        with torch.no_grad():
            for embeddings, attention_mask, labels in val_loader:
                labels = labels.to(device)
                attention_mask = attention_mask.to(device)
                embeddings = embeddings.to(device)

                out = tcp(embeddings, attention_mask, return_budget=False)
                complexity = out["complexity"]

                fine_mask = labels > 0.6
                coarse_mask = labels < 0.4
                losses = loss_fn(
                    complexity,
                    pseudo_labels=labels,
                    fine_mask=fine_mask if fine_mask.any() else None,
                    coarse_mask=coarse_mask if coarse_mask.any() else None,
                )
                val_loss += losses["total"].item()
                val_mae += (complexity - labels).abs().mean().item()
                n_val += 1

        avg_val_loss = val_loss / max(n_val, 1)
        avg_val_mae = val_mae / max(n_val, 1)

        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(avg_val_loss)
        history["val_mae"].append(avg_val_mae)

        logger.info(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Train Loss: {avg_train_loss:.4f} | "
            f"Val Loss: {avg_val_loss:.4f} | "
            f"Val MAE: {avg_val_mae:.4f} | "
            f"LR: {scheduler.get_last_lr()[0]:.6f}"
        )

    # Save
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(tcp.state_dict(), save_path)
    logger.info(f"Saved TCP checkpoint to {save_path}")

    # Also save training history
    hist_path = save_path.replace(".pt", "_history.json")
    with open(hist_path, "w") as f:
        json.dump(history, f, indent=2)

    return history


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Train Enhanced TCP module")
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--model_path", type=str, default="./models/llava-hf/llava-1.5-7b-hf")
    parser.add_argument("--save_path", type=str, default="./checkpoints/tcp_trained.pt")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--light", action="store_true",
                        help="Use lightweight TCP (mean pooling, 1M params) instead of full (52M)")
    parser.add_argument("--intermediate_dim", type=int, default=None,
                        help="Override intermediate MLP dimension")
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    torch.manual_seed(args.seed)
    random.seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. Collect prompts and pseudo-labels from benchmarks
    logger.info("Collecting prompts from cached benchmarks...")
    pairs = collect_prompts_from_benchmarks(args.data_dir)
    if len(pairs) == 0:
        logger.error("No prompts collected! Check data_dir.")
        return

    # Shuffle and split
    random.shuffle(pairs)
    val_size = max(1, int(len(pairs) * args.val_ratio))
    train_pairs = pairs[val_size:]
    val_pairs = pairs[:val_size]

    train_prompts, train_labels = zip(*train_pairs)
    val_prompts, val_labels = zip(*val_pairs)

    train_dataset = PromptComplexityDataset(list(train_prompts), list(train_labels))
    val_dataset = PromptComplexityDataset(list(val_prompts), list(val_labels))

    # Label distribution
    labels_t = torch.tensor(train_labels)
    logger.info(f"Label stats - mean: {labels_t.mean():.3f}, std: {labels_t.std():.3f}, "
                f"min: {labels_t.min():.3f}, max: {labels_t.max():.3f}")
    logger.info(f"Fine (>0.6): {(labels_t > 0.6).sum()}, "
                f"Medium: {((labels_t >= 0.4) & (labels_t <= 0.6)).sum()}, "
                f"Coarse (<0.4): {(labels_t < 0.4).sum()}")

    # 2. Load tokenizer + embedding layer (lightweight — no full model needed)
    logger.info(f"Loading tokenizer and embedding layer from {args.model_path}...")
    from transformers import AutoTokenizer, AutoConfig, LlavaForConditionalGeneration

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load just the embedding layer to save memory
    config = AutoConfig.from_pretrained(args.model_path)
    hidden_dim = config.text_config.hidden_size
    vocab_size = config.text_config.vocab_size
    logger.info(f"Hidden dim: {hidden_dim}, Vocab size: {vocab_size}")

    # Extract embedding weights from the full model checkpoint
    # Load only the embedding layer weights
    import glob
    safetensors_files = sorted(glob.glob(os.path.join(args.model_path, "*.safetensors")))
    embed_layer = nn.Embedding(vocab_size, hidden_dim)

    if safetensors_files:
        from safetensors import safe_open
        for sf_path in safetensors_files:
            with safe_open(sf_path, framework="pt") as f:
                for key in f.keys():
                    if "embed_tokens" in key:
                        embed_layer.weight.data = f.get_tensor(key)
                        logger.info(f"Loaded embedding weights from {os.path.basename(sf_path)} key={key}")
                        break
                else:
                    continue
                break
    else:
        # Fallback: load full model and extract
        logger.info("No safetensors found, loading full model for embedding extraction...")
        full_model = LlavaForConditionalGeneration.from_pretrained(
            args.model_path, torch_dtype=torch.float16
        )
        embed_layer.weight.data = full_model.language_model.model.embed_tokens.weight.data.clone()
        del full_model
        torch.cuda.empty_cache()

    embed_layer = embed_layer.to(device).half()
    embed_layer.eval()
    for p in embed_layer.parameters():
        p.requires_grad = False

    logger.info("Embedding layer loaded and frozen")

    # 3. Create data loaders with custom collate
    def make_collate(tok, emb, dev, max_len):
        def _collate(batch):
            return collate_fn(batch, tok, emb, dev, max_len)
        return _collate

    my_collate = make_collate(tokenizer, embed_layer, device, args.max_length)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                              collate_fn=my_collate, drop_last=False)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False,
                            collate_fn=my_collate, drop_last=False)

    logger.info(f"Train: {len(train_dataset)} samples, {len(train_loader)} batches")
    logger.info(f"Val: {len(val_dataset)} samples, {len(val_loader)} batches")

    # 4. Initialize TCP
    use_attn = not args.light
    inter_dim = args.intermediate_dim or (256 if args.light else 512)
    tcp_config = EnhancedTCPConfig(
        hidden_dim=hidden_dim,
        intermediate_dim=inter_dim,
        num_attention_heads=4,
        dropout=0.1,
        temperature=1.0,
        use_attention_pooling=use_attn,
    )
    tcp = EnhancedTCP(tcp_config)
    param_count = sum(p.numel() for p in tcp.parameters() if p.requires_grad)
    logger.info(f"TCP parameters: {param_count:,} ({param_count / 1e6:.2f}M)")

    # 5. Train
    loss_fn = EnhancedTCPLoss(margin=0.3, lambda_contrast=0.3)
    history = train_tcp(
        tcp, train_loader, val_loader, loss_fn,
        epochs=args.epochs, lr=args.lr, device=device,
        save_path=args.save_path,
    )

    # 6. Quick evaluation: compare learned TCP vs keyword TCP
    logger.info("\n=== Learned TCP vs Keyword TCP comparison ===")
    tcp.eval()
    total_mae_learned = 0.0
    total_mae_keyword = 0.0
    n_samples = 0
    with torch.no_grad():
        for embeddings, attention_mask, labels in val_loader:
            labels = labels.to(device)
            attention_mask = attention_mask.to(device)
            embeddings = embeddings.to(device)

            out = tcp(embeddings, attention_mask, return_budget=False)
            learned_c = out["complexity"]

            total_mae_learned += (learned_c - labels).abs().sum().item()
            n_samples += labels.shape[0]

    # Keyword MAE (labels are themselves from keyword, so MAE should be ~0)
    logger.info(f"Learned TCP MAE on val: {total_mae_learned / n_samples:.4f}")
    logger.info(f"(Keyword TCP MAE is ~0 since labels come from keywords)")

    # Distribution comparison on sample prompts
    sample_prompts = [
        "Is there a dog in the image?",               # yes/no → coarse
        "How many people are in the image?",            # counting → fine
        "What text is written on the sign?",            # OCR → fine
        "Describe the scene.",                          # general → coarse
        "What color is the car on the left?",           # attribute → medium-fine
    ]
    logger.info("\nSample predictions:")
    for sp in sample_prompts:
        kw_c = keyword_predict_complexity(sp)
        enc = tokenizer([sp], return_tensors="pt", padding=True, truncation=True, max_length=args.max_length)
        with torch.no_grad():
            emb = embed_layer(enc["input_ids"].to(device)).float()
            tcp_out = tcp(emb, enc["attention_mask"].to(device), return_budget=False)
            learned_c = tcp_out["complexity"].item()
        logger.info(f"  '{sp[:50]}...' → keyword={kw_c:.3f}, learned={learned_c:.3f}")

    logger.info(f"\nDone! Checkpoint saved to {args.save_path}")


if __name__ == "__main__":
    main()
