# src/ccross/encoder/dataset.py
import csv
import random

import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer


def _load_and_filter(tsv_path: str) -> list[dict]:
    """Load xd-clues.tsv and return valid (clue, answer) rows.

    Filters out:
    - Answers with non-alpha characters (numerics, spaces, hyphens)
    - Answers shorter than 3 or longer than 21 characters
    - Rows with empty clues
    """
    csv.field_size_limit(10_000_000)
    rows = []
    with open(tsv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            answer = row.get("answer", "").strip().upper()
            clue = row.get("clue", "").strip()
            if not clue:
                continue
            if not answer.isalpha():
                continue
            if not (3 <= len(answer) <= 21):
                continue
            rows.append({"clue": clue, "answer": answer})
    return rows


def load_splits(
    tsv_path: str,
    val_frac: float = 0.01,
    test_frac: float = 0.01,
    seed: int = 42,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Return (train, val, test) row lists from xd-clues.tsv.

    Args:
        tsv_path: Path to xd-clues.tsv.
        val_frac: Fraction of data to use for validation.
        test_frac: Fraction of data to use for testing.
        seed: Random seed for reproducible splits.

    Returns:
        Tuple of (train_rows, val_rows, test_rows).
    """
    rows = _load_and_filter(tsv_path)
    rng = random.Random(seed)
    rng.shuffle(rows)
    n = len(rows)
    n_test = int(n * test_frac)
    n_val = int(n * val_frac)
    test = rows[:n_test]
    val = rows[n_test : n_test + n_val]
    train = rows[n_test + n_val :]
    return train, val, test


class ClueDataset(Dataset):
    """PyTorch Dataset of (clue, answer) pairs for T5 seq2seq fine-tuning.

    Input format:  "clue: {clue_text} length: {answer_length}"
    Target format: "{answer}"

    The length hint in the input lets the model learn to predict answers of
    the right length, which makes beam-search filtering more efficient.
    """

    def __init__(
        self,
        rows: list[dict],
        tokenizer: AutoTokenizer,
        max_input_len: int = 128,
        max_target_len: int = 32,
    ) -> None:
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_input_len = max_input_len
        self.max_target_len = max_target_len

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        row = self.rows[idx]
        clue, answer = row["clue"], row["answer"]

        input_text = f"clue: {clue} length: {len(answer)}"

        enc = self.tokenizer(
            input_text,
            max_length=self.max_input_len,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )

        label_enc = self.tokenizer(
            answer,
            max_length=self.max_target_len,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )

        labels = label_enc.input_ids.squeeze()
        # T5 expects padding positions to be -100 (ignored in loss)
        labels[labels == self.tokenizer.pad_token_id] = -100

        return {
            "input_ids": enc.input_ids.squeeze(),
            "attention_mask": enc.attention_mask.squeeze(),
            "labels": labels,
        }
