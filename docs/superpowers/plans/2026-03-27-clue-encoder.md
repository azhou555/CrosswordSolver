# Clue Encoder Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fine-tune T5-small on 7.5M crossword clue-answer pairs to produce ranked candidate answers for each puzzle slot, delivering the interface `predict(clue, length, top_k) -> list[tuple[str, float]]` consumed by the GNN in Plan 3.

**Architecture:** A `ClueDataset` loads and filters `xd-clues.tsv` and tokenizes clue+length pairs as T5 seq2seq input/target. A `ClueEncoder` wraps `T5ForConditionalGeneration` and uses beam search to return top-K length-filtered candidates with softmax-normalized confidence scores. Training is a standard AdamW loop with linear warmup.

**Tech Stack:** Python 3.10+, PyTorch, HuggingFace Transformers (T5-small), sentencepiece, pytest

---

> **Scope:** This is Plan 2 of 4. It depends on Plan 1 (data pipeline) being complete. Plan 3 (GNN) will consume `ClueEncoder.predict()` as its candidate generator.
>
> **Prerequisites:** `data/raw/xd-clues.tsv` must exist (run `python scripts/download_data.py --clues-only`).

## Data Note

`xd-clues.tsv` columns: `pubid`, `year`, `answer`, `clue` (tab-separated, 7.5M rows). Many `answer` values are numeric (e.g. `1138`, `125243`) from puzzle trivia entries — these must be filtered. Only keep rows where `answer.isalpha()` and `3 <= len(answer) <= 21`.

## File Structure

```
ccross/
├── src/ccross/encoder/
│   ├── __init__.py
│   ├── dataset.py     # _load_and_filter(), load_splits(), ClueDataset
│   ├── model.py       # ClueEncoder (wraps T5, exposes predict())
│   └── train.py       # train(), _eval_loss(), top_k_accuracy()
├── scripts/
│   └── train_encoder.py   # CLI entry point for training and evaluation
├── tests/
│   ├── test_encoder_dataset.py
│   ├── test_encoder_model.py
│   └── test_encoder_train.py
└── pyproject.toml          # add transformers, sentencepiece deps
```

---

### Task 1: Dependencies + ClueDataset

**Files:**
- Modify: `pyproject.toml`
- Create: `src/ccross/encoder/__init__.py`
- Create: `src/ccross/encoder/dataset.py`
- Create: `tests/test_encoder_dataset.py`

- [ ] **Step 1: Update pyproject.toml**

```toml
[build-system]
requires = ["setuptools>=68", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "ccross"
version = "0.1.0"
requires-python = ">=3.10"
dependencies = [
    "puzpy>=0.6",
    "torch>=2.0",
    "numpy>=1.24",
    "transformers>=4.35",
    "sentencepiece>=0.1.99",
    "accelerate>=0.24",
]

[project.optional-dependencies]
dev = ["pytest>=7.4", "pytest-cov"]

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
testpaths = ["tests"]
```

- [ ] **Step 2: Install and create encoder package**

```bash
cd /Users/azhou/Coding/ccross
pip install -e ".[dev]"
mkdir -p src/ccross/encoder
touch src/ccross/encoder/__init__.py
```

Also add `checkpoints/` to `.gitignore` (model checkpoints are too large for git):

```
data/
checkpoints/
__pycache__/
*.pyc
.pytest_cache/
*.egg-info/
dist/
build/
.venv/
```

- [ ] **Step 3: Write the failing tests**

```python
# tests/test_encoder_dataset.py
import csv
import pytest
from transformers import AutoTokenizer
from ccross.encoder.dataset import ClueDataset, _load_and_filter, load_splits


@pytest.fixture(scope="session")
def tiny_tsv(tmp_path_factory):
    """A minimal xd-clues.tsv with 12 rows, 2 invalid (numeric answer, empty clue)."""
    tmp = tmp_path_factory.mktemp("enc_data")
    path = str(tmp / "clues.tsv")
    rows = [
        # valid
        {"pubid": "nyt", "year": "2000", "answer": "DAVIS", "clue": "Jazz legend Miles"},
        {"pubid": "nyt", "year": "2000", "answer": "CAT",   "clue": "Feline"},
        {"pubid": "nyt", "year": "2000", "answer": "DOG",   "clue": "Man's best friend"},
        {"pubid": "lat", "year": "2001", "answer": "APPLE", "clue": "Tech giant"},
        {"pubid": "lat", "year": "2001", "answer": "BREAD", "clue": "Loaf item"},
        {"pubid": "lat", "year": "2001", "answer": "CHESS", "clue": "Board game"},
        {"pubid": "nyt", "year": "2002", "answer": "DELTA", "clue": "Greek letter"},
        {"pubid": "nyt", "year": "2002", "answer": "EAGLE", "clue": "Bald bird"},
        {"pubid": "nyt", "year": "2002", "answer": "FLAME", "clue": "Fire element"},
        {"pubid": "wsj", "year": "2003", "answer": "GRAPE", "clue": "Vineyard fruit"},
        # invalid: numeric answer
        {"pubid": "7xw", "year": "2021", "answer": "1138",  "clue": "THX film"},
        # invalid: empty clue
        {"pubid": "nyt", "year": "2003", "answer": "HOTEL", "clue": ""},
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["pubid", "year", "answer", "clue"], delimiter="\t"
        )
        writer.writeheader()
        writer.writerows(rows)
    return path


@pytest.fixture(scope="session")
def tokenizer():
    return AutoTokenizer.from_pretrained("t5-small")


def test_load_and_filter_count(tiny_tsv):
    rows = _load_and_filter(tiny_tsv)
    # 12 rows, 2 invalid → 10 valid
    assert len(rows) == 10


def test_load_and_filter_rejects_numeric_answers(tiny_tsv):
    rows = _load_and_filter(tiny_tsv)
    answers = [r["answer"] for r in rows]
    assert "1138" not in answers


def test_load_and_filter_rejects_empty_clues(tiny_tsv):
    rows = _load_and_filter(tiny_tsv)
    assert all(len(r["clue"]) > 0 for r in rows)


def test_load_and_filter_answers_uppercase(tiny_tsv):
    rows = _load_and_filter(tiny_tsv)
    assert all(r["answer"].isupper() for r in rows)


def test_load_splits_sum_to_total(tiny_tsv):
    train, val, test = load_splits(tiny_tsv, val_frac=0.2, test_frac=0.2)
    assert len(train) + len(val) + len(test) == 10


def test_load_splits_disjoint(tiny_tsv):
    train, val, test = load_splits(tiny_tsv, val_frac=0.2, test_frac=0.2)
    train_clues = {r["clue"] for r in train}
    val_clues = {r["clue"] for r in val}
    test_clues = {r["clue"] for r in test}
    assert train_clues.isdisjoint(val_clues)
    assert train_clues.isdisjoint(test_clues)
    assert val_clues.isdisjoint(test_clues)


def test_dataset_len(tiny_tsv, tokenizer):
    rows = _load_and_filter(tiny_tsv)
    ds = ClueDataset(rows, tokenizer)
    assert len(ds) == 10


def test_dataset_getitem_keys(tiny_tsv, tokenizer):
    rows = _load_and_filter(tiny_tsv)
    ds = ClueDataset(rows, tokenizer)
    item = ds[0]
    assert set(item.keys()) == {"input_ids", "attention_mask", "labels"}


def test_dataset_getitem_shapes(tiny_tsv, tokenizer):
    rows = _load_and_filter(tiny_tsv)
    ds = ClueDataset(rows, tokenizer)
    item = ds[0]
    assert item["input_ids"].shape == (128,)
    assert item["attention_mask"].shape == (128,)
    assert item["labels"].shape == (32,)


def test_dataset_input_contains_length(tiny_tsv, tokenizer):
    """The tokenized input should encode a string containing 'length: N'."""
    rows = _load_and_filter(tiny_tsv)
    ds = ClueDataset(rows, tokenizer)
    item = ds[0]
    decoded = tokenizer.decode(item["input_ids"], skip_special_tokens=True)
    assert "length:" in decoded


def test_dataset_labels_not_all_negative(tiny_tsv, tokenizer):
    """Labels should have real token ids (not all -100)."""
    rows = _load_and_filter(tiny_tsv)
    ds = ClueDataset(rows, tokenizer)
    item = ds[0]
    assert (item["labels"] != -100).any()
```

- [ ] **Step 4: Run to confirm failure**

```bash
cd /Users/azhou/Coding/ccross && pytest tests/test_encoder_dataset.py -v
```

Expected: `ModuleNotFoundError: No module named 'ccross.encoder.dataset'`

- [ ] **Step 5: Implement dataset.py**

```python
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
```

- [ ] **Step 6: Run to confirm pass**

```bash
cd /Users/azhou/Coding/ccross && pytest tests/test_encoder_dataset.py -v
```

Expected: 11 tests PASSED. (First run downloads t5-small tokenizer, ~1 MB, cached after.)

- [ ] **Step 7: Commit**

```bash
cd /Users/azhou/Coding/ccross
git add pyproject.toml .gitignore src/ccross/encoder/ tests/test_encoder_dataset.py
git commit -m "feat: ClueDataset — load, filter, split, tokenize xd-clues.tsv"
```

---

### Task 2: ClueEncoder Model

**Files:**
- Create: `src/ccross/encoder/model.py`
- Create: `tests/test_encoder_model.py`

The encoder wraps `AutoModelForSeq2SeqLM` (T5) and exposes a `predict()` method that runs beam search and returns length-filtered candidates. Note: tests in this task download t5-small model weights (~240 MB, cached by HuggingFace after first run).

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_encoder_model.py
import pytest
from ccross.encoder.model import ClueEncoder


@pytest.fixture(scope="session")
def encoder():
    """Loads t5-small once for the whole test session (~240 MB, cached)."""
    return ClueEncoder("t5-small", device="cpu")


def test_predict_returns_list(encoder):
    result = encoder.predict("Jazz legend Miles", length=5)
    assert isinstance(result, list)


def test_predict_items_are_str_float_tuples(encoder):
    result = encoder.predict("Jazz legend Miles", length=5, top_k=5, num_beams=10)
    for item in result:
        assert isinstance(item, tuple) and len(item) == 2
        assert isinstance(item[0], str)
        assert isinstance(item[1], float)


def test_predict_all_answers_correct_length(encoder):
    for length in [3, 5, 8]:
        result = encoder.predict("crossword test clue", length=length, top_k=5, num_beams=10)
        for answer, _ in result:
            assert len(answer) == length, (
                f"Expected length {length}, got '{answer}' (len {len(answer)})"
            )


def test_predict_all_answers_alphabetic(encoder):
    result = encoder.predict("crossword test clue", length=5, top_k=10, num_beams=20)
    for answer, _ in result:
        assert answer.isalpha(), f"Non-alpha chars in answer: '{answer}'"
        assert answer.isupper(), f"Answer not uppercase: '{answer}'"


def test_predict_sorted_by_score_descending(encoder):
    result = encoder.predict("test clue", length=4, top_k=10, num_beams=20)
    if len(result) >= 2:
        scores = [s for _, s in result]
        assert scores == sorted(scores, reverse=True)


def test_predict_no_duplicate_answers(encoder):
    result = encoder.predict("test clue", length=5, top_k=20, num_beams=30)
    answers = [a for a, _ in result]
    assert len(answers) == len(set(answers))


def test_predict_scores_positive(encoder):
    result = encoder.predict("test clue", length=4, top_k=5, num_beams=10)
    for _, score in result:
        assert score > 0


def test_save_and_load_roundtrip(encoder, tmp_path):
    save_path = str(tmp_path / "test_encoder")
    encoder.save(save_path)
    loaded = ClueEncoder.load(save_path, device="cpu")
    result = loaded.predict("test clue", length=4, top_k=5, num_beams=10)
    assert isinstance(result, list)
    for answer, score in result:
        assert len(answer) == 4
        assert score > 0
```

- [ ] **Step 2: Run to confirm failure**

```bash
cd /Users/azhou/Coding/ccross && pytest tests/test_encoder_model.py -v
```

Expected: `ModuleNotFoundError: No module named 'ccross.encoder.model'`

- [ ] **Step 3: Implement model.py**

```python
# src/ccross/encoder/model.py
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


class ClueEncoder:
    """Fine-tuned T5 encoder that predicts crossword answers from clues.

    Usage:
        encoder = ClueEncoder("t5-small")
        candidates = encoder.predict("Jazz legend Miles", length=5, top_k=20)
        # → [("DAVIS", 0.42), ("AHEAD", 0.08), ...]

    After fine-tuning, load the saved model:
        encoder = ClueEncoder.load("checkpoints/encoder/final")
    """

    def __init__(
        self,
        model_name_or_path: str = "t5-small",
        device: str | None = None,
    ) -> None:
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name_or_path)
        self.model.to(self.device)
        self.model.eval()

    def predict(
        self,
        clue: str,
        length: int,
        top_k: int = 20,
        num_beams: int = 50,
    ) -> list[tuple[str, float]]:
        """Return top-K (answer, confidence) candidates for a clue.

        Args:
            clue: The crossword clue text.
            length: Expected answer length in letters.
            top_k: Maximum candidates to return.
            num_beams: Beam width. Must be >= number of candidates requested.
                       Higher values improve recall but are slower.

        Returns:
            List of (answer, confidence) pairs sorted by confidence descending.
            Only candidates with exactly `length` uppercase letters are included.
            Confidence values are softmax-normalized over returned sequences.
        """
        input_text = f"clue: {clue} length: {length}"
        inputs = self.tokenizer(
            input_text,
            return_tensors="pt",
            max_length=128,
            truncation=True,
        ).to(self.device)

        # Oversample beams to compensate for length filtering dropping some
        n_return = min(num_beams, max(num_beams, top_k * 3))

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                num_beams=num_beams,
                num_return_sequences=n_return,
                max_new_tokens=length + 4,
                return_dict_in_generate=True,
                output_scores=True,
            )

        # sequences_scores: sum of token log-probs for each beam (shape: n_return)
        probs = torch.softmax(outputs.sequences_scores, dim=0)

        seen: dict[str, float] = {}
        for seq, prob in zip(outputs.sequences, probs):
            text = self.tokenizer.decode(seq, skip_special_tokens=True)
            text = "".join(c for c in text.upper() if c.isalpha())
            if len(text) != length:
                continue
            score = float(prob)
            if text not in seen or score > seen[text]:
                seen[text] = score

        result = sorted(seen.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return result

    def save(self, path: str) -> None:
        """Save model and tokenizer to a directory."""
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)

    @classmethod
    def load(cls, path: str, device: str | None = None) -> "ClueEncoder":
        """Load a ClueEncoder from a saved directory (e.g. after fine-tuning)."""
        return cls(model_name_or_path=path, device=device)
```

- [ ] **Step 4: Run to confirm pass**

```bash
cd /Users/azhou/Coding/ccross && pytest tests/test_encoder_model.py -v
```

Expected: 8 tests PASSED. (First run downloads t5-small model weights ~240 MB, then cached. Tests take ~30s on CPU.)

- [ ] **Step 5: Commit**

```bash
cd /Users/azhou/Coding/ccross
git add src/ccross/encoder/model.py tests/test_encoder_model.py
git commit -m "feat: ClueEncoder — T5 wrapper with beam-search predict()"
```

---

### Task 3: Training and Evaluation Functions

**Files:**
- Create: `src/ccross/encoder/train.py`
- Create: `tests/test_encoder_train.py`

`train.py` contains the training loop (`train()`) and accuracy metric (`top_k_accuracy()`). Tests cover the metric logic with mock encoders (no GPU needed) and one real forward pass to verify the training setup compiles.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_encoder_train.py
import pytest
import torch
from transformers import AutoTokenizer

from ccross.encoder.dataset import ClueDataset
from ccross.encoder.model import ClueEncoder
from ccross.encoder.train import _eval_loss, top_k_accuracy


@pytest.fixture(scope="session")
def tokenizer():
    return AutoTokenizer.from_pretrained("t5-small")


@pytest.fixture(scope="session")
def tiny_rows():
    return [
        {"clue": "Jazz legend Miles", "answer": "DAVIS"},
        {"clue": "Feline pet", "answer": "CAT"},
        {"clue": "Man's best friend", "answer": "DOG"},
    ]


@pytest.fixture(scope="session")
def tiny_encoder():
    return ClueEncoder("t5-small", device="cpu")


def test_dataset_getitem_shapes(tokenizer, tiny_rows):
    ds = ClueDataset(tiny_rows, tokenizer)
    item = ds[0]
    assert item["input_ids"].shape == (128,)
    assert item["attention_mask"].shape == (128,)
    assert item["labels"].shape == (32,)


def test_single_forward_pass_produces_loss(tokenizer, tiny_rows, tiny_encoder):
    ds = ClueDataset(tiny_rows, tokenizer)
    item = ds[0]
    batch = {k: v.unsqueeze(0) for k, v in item.items()}
    tiny_encoder.model.train()
    loss = tiny_encoder.model(**batch).loss
    tiny_encoder.model.eval()
    assert loss.item() > 0


def test_eval_loss_returns_float(tokenizer, tiny_rows, tiny_encoder):
    from torch.utils.data import DataLoader
    ds = ClueDataset(tiny_rows, tokenizer)
    loader = DataLoader(ds, batch_size=2)
    val_loss = _eval_loss(tiny_encoder, loader, "cpu")
    assert isinstance(val_loss, float)
    assert val_loss > 0


def test_top_k_accuracy_perfect(tiny_rows):
    """An encoder that always returns the correct answer gets 100% top-1."""
    class PerfectEncoder:
        def predict(self, clue, length, top_k=20):
            for row in tiny_rows:
                if row["clue"] == clue:
                    return [(row["answer"], 1.0)]
            return []

    acc = top_k_accuracy(PerfectEncoder(), tiny_rows, k_values=(1, 5))
    assert acc[1] == 1.0
    assert acc[5] == 1.0


def test_top_k_accuracy_zero(tiny_rows):
    """An encoder that never returns correct answers gets 0% for all K."""
    class WrongEncoder:
        def predict(self, clue, length, top_k=20):
            return [("XXXXX", 1.0)]

    acc = top_k_accuracy(WrongEncoder(), tiny_rows, k_values=(1, 5, 10))
    assert acc[1] == 0.0
    assert acc[5] == 0.0
    assert acc[10] == 0.0


def test_top_k_accuracy_at_rank(tiny_rows):
    """Correct answer at rank 3 → not in top-1, but in top-5."""
    row = tiny_rows[0]

    class Rank3Encoder:
        def predict(self, clue, length, top_k=20):
            return [("WRONG1", 0.5), ("WRONG2", 0.3), (row["answer"], 0.1)]

    acc = top_k_accuracy(Rank3Encoder(), [row], k_values=(1, 5))
    assert acc[1] == 0.0
    assert acc[5] == 1.0


def test_top_k_accuracy_num_samples(tiny_rows):
    """num_samples limits evaluation to a subset without error."""
    class PerfectEncoder:
        def predict(self, clue, length, top_k=20):
            for r in tiny_rows:
                if r["clue"] == clue:
                    return [(r["answer"], 1.0)]
            return []

    acc = top_k_accuracy(PerfectEncoder(), tiny_rows, k_values=(1,), num_samples=2)
    # Only evaluated on 2 of 3 rows, but should still be 1.0 (perfect encoder)
    assert acc[1] == 1.0
```

- [ ] **Step 2: Run to confirm failure**

```bash
cd /Users/azhou/Coding/ccross && pytest tests/test_encoder_train.py -v
```

Expected: `ModuleNotFoundError: No module named 'ccross.encoder.train'`

- [ ] **Step 3: Implement train.py**

```python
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
```

- [ ] **Step 4: Run to confirm pass**

```bash
cd /Users/azhou/Coding/ccross && pytest tests/test_encoder_train.py -v
```

Expected: 8 tests PASSED.

- [ ] **Step 5: Run full test suite**

```bash
cd /Users/azhou/Coding/ccross && pytest -v
```

Expected: all tests in all files PASSED (dataset, parser, graph, torch dataset, encoder dataset, encoder model, encoder train).

- [ ] **Step 6: Commit**

```bash
cd /Users/azhou/Coding/ccross
git add src/ccross/encoder/train.py tests/test_encoder_train.py
git commit -m "feat: training loop and top_k_accuracy evaluation"
```

---

### Task 4: Training CLI Script

**Files:**
- Create: `scripts/train_encoder.py`

CLI entry point for training and evaluation. No automated tests — smoke-test with `--help` and `--dry-run`.

- [ ] **Step 1: Write the script**

```python
#!/usr/bin/env python3
"""Train or evaluate the crossword clue encoder (T5-small fine-tuned on xd-clues.tsv).

Training (fine-tunes T5-small, saves to checkpoints/encoder/):
    python scripts/train_encoder.py \\
        --tsv data/raw/xd-clues.tsv \\
        --output checkpoints/encoder \\
        --epochs 3 \\
        --batch-size 32

Evaluation (reports top-1/5/10 accuracy on test split):
    python scripts/train_encoder.py --eval \\
        --tsv data/raw/xd-clues.tsv \\
        --checkpoint checkpoints/encoder/final \\
        --num-samples 1000

Dry-run (print config without running anything):
    python scripts/train_encoder.py --dry-run

Training notes:
    - T5-small (~60M params) fits in ~2 GB VRAM; batch-size 32 fits in 8 GB.
    - ~7.4M training rows / 32 batch = ~230K steps per epoch; 3 epochs ≈ 700K steps.
    - On a single A100: ~6 hours for 3 epochs. On CPU: use --epochs 1 for a smoke run.
    - Checkpoints are saved every 5000 steps to --output/step-N/.
    - Final model is saved to --output/final/.
"""
import argparse
import sys


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--tsv", default="data/raw/xd-clues.tsv",
                        help="Path to xd-clues.tsv (default: data/raw/xd-clues.tsv)")
    parser.add_argument("--output", default="checkpoints/encoder",
                        help="Directory for checkpoints (default: checkpoints/encoder)")
    parser.add_argument("--model", default="t5-small",
                        help="HuggingFace model name or path (default: t5-small)")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--warmup-steps", type=int, default=1000)
    parser.add_argument("--save-every", type=int, default=5000,
                        help="Save checkpoint every N steps (default: 5000)")
    parser.add_argument("--eval", action="store_true",
                        help="Evaluate a checkpoint instead of training")
    parser.add_argument("--checkpoint", default=None,
                        help="Checkpoint path for --eval mode")
    parser.add_argument("--num-samples", type=int, default=1000,
                        help="Test samples for --eval (default: 1000)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print config and exit without running")
    args = parser.parse_args()

    if args.dry_run:
        print("Config:")
        for k, v in vars(args).items():
            print(f"  {k}: {v}")
        return 0

    if args.eval:
        if not args.checkpoint:
            print("[error] --checkpoint required for --eval mode", file=sys.stderr)
            return 1

        from ccross.encoder.dataset import load_splits
        from ccross.encoder.model import ClueEncoder
        from ccross.encoder.train import top_k_accuracy

        print(f"Loading encoder from {args.checkpoint} ...")
        encoder = ClueEncoder.load(args.checkpoint)

        print(f"Loading test split from {args.tsv} ...")
        _, _, test_rows = load_splits(args.tsv)
        n = min(args.num_samples, len(test_rows))
        print(f"Evaluating on {n} samples ...")

        acc = top_k_accuracy(encoder, test_rows, k_values=(1, 5, 10), num_samples=n)
        print(f"Top-1  accuracy: {acc[1]:.3f}")
        print(f"Top-5  accuracy: {acc[5]:.3f}")
        print(f"Top-10 accuracy: {acc[10]:.3f}")
        return 0

    # Training
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    from ccross.encoder.train import train
    train(
        tsv_path=args.tsv,
        output_dir=args.output,
        model_name=args.model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        warmup_steps=args.warmup_steps,
        save_every=args.save_every,
        device=device,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 2: Smoke-test the script**

```bash
cd /Users/azhou/Coding/ccross && python scripts/train_encoder.py --help
```

Expected: prints usage with all flags. Exit code 0.

```bash
cd /Users/azhou/Coding/ccross && python scripts/train_encoder.py --dry-run
```

Expected: prints config dict with defaults. Exit code 0.

```bash
cd /Users/azhou/Coding/ccross && python scripts/train_encoder.py --eval 2>&1; echo "Exit: $?"
```

Expected: `[error] --checkpoint required for --eval mode`. Exit: 1.

- [ ] **Step 3: Commit**

```bash
cd /Users/azhou/Coding/ccross
git add scripts/train_encoder.py
git commit -m "feat: training CLI script for clue encoder"
```

---

## Self-Review

**Spec coverage:**

| Requirement (from project brief) | Task |
|----------------------------------|------|
| Fine-tune T5-small on (clue, answer) pairs | Tasks 1–3 |
| Input: clue + length hint → ranked candidate answers | Task 2 (ClueEncoder.predict) |
| Top-1, top-5, top-10 accuracy evaluation | Task 3 (top_k_accuracy) |
| Training on consumer GPU (8–16 GB VRAM) | Train.py batch_size=32, T5-small |
| Clean interface for GNN to consume | Task 2: `predict(clue, length, top_k) -> list[tuple[str, float]]` |

**Type consistency:**
- `_load_and_filter(tsv_path: str) -> list[dict]` — used by `load_splits` and tests ✓
- `load_splits() -> tuple[list[dict], list[dict], list[dict]]` — used by `train()` and eval script ✓
- `ClueDataset(rows: list[dict], tokenizer)` — rows have keys `"clue"` and `"answer"` ✓
- `ClueEncoder.predict(clue, length, top_k, num_beams) -> list[tuple[str, float]]` — used by `top_k_accuracy` and eval script ✓
- `top_k_accuracy(encoder, rows: list[dict], k_values, num_samples) -> dict[int, float]` — consistent with eval script ✓

**Placeholder scan:** No TBDs or incomplete steps found.

**One practical note:** The `top_k_accuracy` function calls `predict()` once per row, which is slow for large test sets. The default `num_samples=1000` keeps evaluation to a few minutes on CPU. For a thorough eval before presenting results, use `--num-samples 5000` or higher with a GPU.
