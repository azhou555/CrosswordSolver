# src/ccross/encoder/train.py
import os
import random
from pathlib import Path

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from ccross.encoder.dataset import ClueDataset, load_splits
from ccross.encoder.model import ClueEncoder


def train(
    tsv_path: str,
    output_dir: str,
    model_name: str = "t5-small",
    epochs: int = 3,
    batch_size: int = 32,
    lr: float = 3e-4,
    warmup_steps: int = 1000,
    save_every: int = 5000,
    device: str | None = None,
) -> None:
    """Fine-tune T5 on crossword clue-answer pairs.

    Saves checkpoints to output_dir/step-{N}/ and final model to output_dir/final/.

    Args:
        tsv_path: Path to xd-clues.tsv.
        output_dir: Directory to save checkpoints and final model.
        model_name: HuggingFace model name to fine-tune (default: t5-small).
        epochs: Number of training epochs.
        batch_size: Per-device batch size.
        lr: Peak learning rate for AdamW.
        warmup_steps: Linear warmup steps before peak LR.
        save_every: Save a checkpoint every N global steps.
        device: 'cuda', 'cpu', or None (auto-detect).
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    print(f"Device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    train_rows, val_rows, _ = load_splits(tsv_path)
    print(f"Split sizes — train: {len(train_rows):,}  val: {len(val_rows):,}")

    train_ds = ClueDataset(train_rows, tokenizer)
    val_ds = ClueDataset(val_rows, tokenizer)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=(device == "cuda")
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size, num_workers=2)

    encoder = ClueEncoder(model_name, device=device)
    optimizer = AdamW(encoder.model.parameters(), lr=lr)

    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    global_step = 0
    for epoch in range(epochs):
        encoder.model.train()
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = encoder.model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(encoder.model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            global_step += 1

            if global_step % 100 == 0:
                print(f"step {global_step:>6}  loss {loss.item():.4f}")

            if global_step % save_every == 0:
                ckpt_path = os.path.join(output_dir, f"step-{global_step}")
                encoder.save(ckpt_path)
                print(f"Checkpoint saved to {ckpt_path}")

        val_loss = _eval_loss(encoder, val_loader, device)
        print(f"Epoch {epoch + 1}/{epochs}  val_loss {val_loss:.4f}")

    final_path = os.path.join(output_dir, "final")
    encoder.save(final_path)
    print(f"Training complete. Final model at {final_path}/")


def _eval_loss(encoder: ClueEncoder, loader: DataLoader, device: str) -> float:
    """Compute mean cross-entropy loss over a DataLoader without gradient updates."""
    encoder.model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = encoder.model(**batch).loss
            total += loss.item()
            n += 1
    return total / n if n > 0 else 0.0


def top_k_accuracy(
    encoder: ClueEncoder,
    rows: list[dict],
    k_values: tuple[int, ...] = (1, 5, 10),
    num_samples: int | None = None,
) -> dict[int, float]:
    """Compute top-K accuracy of an encoder on a list of (clue, answer) rows.

    Args:
        encoder: Any object with a predict(clue, length, top_k) method.
        rows: List of {'clue': str, 'answer': str} dicts.
        k_values: Which K values to evaluate.
        num_samples: If given, evaluate on a random subset (reproducible via seed=0).

    Returns:
        Dict mapping K to fraction of rows where the correct answer appeared
        in the top-K predictions (0.0–1.0).
    """
    if num_samples is not None and num_samples < len(rows):
        rng = random.Random(0)
        rows = rng.sample(rows, num_samples)

    correct = {k: 0 for k in k_values}
    for row in rows:
        candidates = encoder.predict(row["clue"], len(row["answer"]), top_k=max(k_values))
        predicted = [ans for ans, _ in candidates]
        for k in k_values:
            if row["answer"] in predicted[:k]:
                correct[k] += 1

    return {k: correct[k] / len(rows) for k in k_values}
