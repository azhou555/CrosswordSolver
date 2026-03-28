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
