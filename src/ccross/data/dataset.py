# src/ccross/data/dataset.py
import os

from torch.utils.data import Dataset

from ccross.data.parser import parse_puz
from ccross.data.puzzle import CrosswordPuzzle


class CrosswordDataset(Dataset):
    """PyTorch Dataset over a directory of .puz files.

    Usage:
        # From a directory:
        dataset = CrosswordDataset("/path/to/puzzles/")
        puzzle = dataset[0]  # CrosswordPuzzle

        # From an explicit list:
        dataset = CrosswordDataset.from_paths(["/a.puz", "/b.puz"])
    """

    def __init__(self, puzzle_dir: str) -> None:
        self._paths: list[str] = sorted(
            os.path.join(puzzle_dir, f)
            for f in os.listdir(puzzle_dir)
            if f.endswith(".puz")
        )

    @classmethod
    def from_paths(cls, paths: list[str]) -> "CrosswordDataset":
        """Create a dataset from an explicit list of .puz file paths."""
        obj = cls.__new__(cls)
        obj._paths = list(paths)
        return obj

    def __len__(self) -> int:
        return len(self._paths)

    def __getitem__(self, idx: int) -> CrosswordPuzzle:
        return parse_puz(self._paths[idx])
