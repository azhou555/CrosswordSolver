# src/ccross/data/puzzle.py
from dataclasses import dataclass


@dataclass
class Slot:
    """A single word slot (across or down) in a crossword puzzle."""
    slot_id: int    # unique index in the parent puzzle's slots list
    number: int     # crossword clue number (e.g. 1, 5, 12)
    direction: str  # 'across' or 'down'
    row: int        # starting row (0-indexed, top-to-bottom)
    col: int        # starting col (0-indexed, left-to-right)
    length: int     # number of letters in the answer
    clue: str       # clue text
    answer: str     # correct answer (uppercase, no spaces or hyphens)


@dataclass
class CrosswordPuzzle:
    """Complete representation of a crossword puzzle."""
    title: str
    author: str
    width: int
    height: int
    grid: list[str]   # flat, row-major; '.' = black square, letter = solution cell
    slots: list[Slot]

    def cell_index(self, row: int, col: int) -> int:
        """Convert (row, col) to a flat grid index."""
        return row * self.width + col

    def is_black(self, row: int, col: int) -> bool:
        """Return True if the cell at (row, col) is a black square."""
        return self.grid[self.cell_index(row, col)] == "."
