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
