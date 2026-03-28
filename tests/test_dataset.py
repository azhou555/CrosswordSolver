# tests/test_dataset.py
import os
import shutil
import pytest
from ccross.data.dataset import CrosswordDataset
from ccross.data.puzzle import CrosswordPuzzle


@pytest.fixture
def puzzle_dir(simple_puz_file, tmp_path):
    """Temp directory with 3 copies of the simple test puzzle."""
    d = tmp_path / "puzzles"
    d.mkdir()
    for i in range(3):
        shutil.copy(simple_puz_file, d / f"puzzle_{i}.puz")
    return str(d)


def test_len(puzzle_dir):
    assert len(CrosswordDataset(puzzle_dir)) == 3


def test_getitem_returns_puzzle(puzzle_dir):
    assert isinstance(CrosswordDataset(puzzle_dir)[0], CrosswordPuzzle)


def test_all_items_have_slots(puzzle_dir):
    dataset = CrosswordDataset(puzzle_dir)
    for i in range(len(dataset)):
        assert len(dataset[i].slots) > 0


def test_from_paths(simple_puz_file):
    dataset = CrosswordDataset.from_paths([simple_puz_file, simple_puz_file])
    assert len(dataset) == 2
    assert isinstance(dataset[0], CrosswordPuzzle)


def test_empty_dir(tmp_path):
    d = tmp_path / "empty"
    d.mkdir()
    assert len(CrosswordDataset(str(d))) == 0


def test_ignores_non_puz_files(tmp_path, simple_puz_file):
    d = tmp_path / "mixed"
    d.mkdir()
    shutil.copy(simple_puz_file, d / "puzzle.puz")
    (d / "readme.txt").write_text("not a puzzle")
    (d / "data.csv").write_text("a,b,c")
    assert len(CrosswordDataset(str(d))) == 1
