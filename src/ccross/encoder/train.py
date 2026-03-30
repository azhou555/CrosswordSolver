# src/ccross/encoder/train.py
import json
import os
import random
from pathlib import Path

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, Subset
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from ccross.encoder.dataset import ClueDataset, load_splits
from ccross.encoder.model import ClueEncoder

_TRAIN_STATE_FILE = "train_state.json"


def _save_train_state(
    ckpt_path: str,
    global_step: int,
    epoch: int,
    steps_per_epoch: int,
    optimizer: AdamW,
    scheduler,
) -> None:
    state = {
        "global_step": global_step,
        "epoch": epoch,
        "steps_per_epoch": steps_per_epoch,
    }
    with open(os.path.join(ckpt_path, _TRAIN_STATE_FILE), "w") as f:
        json.dump(state, f)
    torch.save(optimizer.state_dict(), os.path.join(ckpt_path, "optimizer.pt"))
    torch.save(scheduler.state_dict(), os.path.join(ckpt_path, "scheduler.pt"))


def _load_train_state(ckpt_path: str) -> dict:
    with open(os.path.join(ckpt_path, _TRAIN_STATE_FILE)) as f:
        return json.load(f)


def train(
    tsv_path: str,
    output_dir: str,
    model_name: str = "t5-small",
    epochs: int = 3,
    batch_size: int = 32,
    lr: float = 3e-4,
    warmup_steps: int = 1000,
    save_every: int = 5000,
    resume_from: str | None = None,
    device: str | None = None,
) -> None:
    """Fine-tune T5 on crossword clue-answer pairs.

    Saves checkpoints to output_dir/step-{N}/ and final model to output_dir/final/.
    Pass resume_from=<checkpoint_dir> to continue from a saved checkpoint.

    Args:
        tsv_path: Path to xd-clues.tsv.
        output_dir: Directory to save checkpoints and final model.
        model_name: HuggingFace model name or checkpoint path to fine-tune.
        epochs: Total number of training epochs (including already-completed ones).
        batch_size: Per-device batch size.
        lr: Peak learning rate for AdamW.
        warmup_steps: Linear warmup steps before peak LR.
        save_every: Save a checkpoint every N global steps.
        resume_from: Path to a checkpoint directory to resume from.
        device: 'cuda', 'mps', 'cpu', or None (auto-detect).
    """
    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    print(f"Device: {device}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    train_rows, val_rows, _ = load_splits(tsv_path)
    print(f"Split sizes — train: {len(train_rows):,}  val: {len(val_rows):,}", flush=True)

    train_ds = ClueDataset(train_rows, tokenizer)
    val_ds = ClueDataset(val_rows, tokenizer)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=(device == "cuda")
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size, num_workers=0)

    # Determine starting state
    start_epoch = 0
    global_step = 0

    model_source = resume_from if resume_from else model_name
    encoder = ClueEncoder(model_source, device=device)
    optimizer = AdamW(encoder.model.parameters(), lr=lr)

    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    if resume_from:
        state_file = os.path.join(resume_from, _TRAIN_STATE_FILE)
        if not os.path.exists(state_file):
            print(
                f"[warning] No train_state.json in {resume_from}; starting optimizer/scheduler fresh.",
                flush=True,
            )
        else:
            state = _load_train_state(resume_from)
            global_step = state["global_step"]
            start_epoch = state["epoch"]
            optimizer.load_state_dict(
                torch.load(os.path.join(resume_from, "optimizer.pt"), map_location=device)
            )
            scheduler.load_state_dict(
                torch.load(os.path.join(resume_from, "scheduler.pt"), map_location=device)
            )
            steps_in_epoch = state["steps_per_epoch"]
            steps_done_in_epoch = global_step - start_epoch * steps_in_epoch
            print(
                f"Resuming from step {global_step} (epoch {start_epoch + 1}, "
                f"{steps_done_in_epoch} steps into epoch).",
                flush=True,
            )

    for epoch in range(start_epoch, epochs):
        encoder.model.train()

        # When resuming mid-epoch, skip already-processed batches
        steps_in_epoch = len(train_loader)
        steps_done_in_epoch = global_step - epoch * steps_in_epoch
        skip_batches = max(0, steps_done_in_epoch) if epoch == start_epoch and resume_from else 0
        if skip_batches:
            print(f"Skipping {skip_batches} batches already processed in epoch {epoch + 1}.", flush=True)

        for batch_idx, batch in enumerate(train_loader):
            if batch_idx < skip_batches:
                continue

            batch = {k: v.to(device) for k, v in batch.items()}
            loss = encoder.model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(encoder.model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            global_step += 1

            if global_step % 100 == 0:
                print(f"step {global_step:>6}  loss {loss.item():.4f}", flush=True)

            if global_step % save_every == 0:
                ckpt_path = os.path.join(output_dir, f"step-{global_step}")
                encoder.save(ckpt_path)
                _save_train_state(ckpt_path, global_step, epoch, steps_in_epoch, optimizer, scheduler)
                print(f"Checkpoint saved to {ckpt_path}", flush=True)

        val_loss = _eval_loss(encoder, val_loader, device)
        print(f"Epoch {epoch + 1}/{epochs}  val_loss {val_loss:.4f}", flush=True)

    final_path = os.path.join(output_dir, "final")
    encoder.save(final_path)
    print(f"Training complete. Final model at {final_path}/", flush=True)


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
