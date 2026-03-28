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
