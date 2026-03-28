# Crossword Data Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a robust data pipeline for parsing, representing, and loading crossword puzzles (`.puz` format) for downstream ML training.

**Architecture:** A `CrosswordPuzzle` dataclass wraps grid structure, word slots, and answers; a `parse_puz()` function converts `.puz` files to this representation; a graph builder computes word-slot intersections; a PyTorch `CrosswordDataset` wraps bulk puzzle loading.

**Tech Stack:** Python 3.10+, `puz` (parser), PyTorch (Dataset), pytest

---

> **Scope:** This is Plan 1 of 4. Plans 2–4 cover the Clue Encoder, GNN Grid Solver, and Integration. Complete and verify each plan before starting the next.
>
> **After this plan:** Plan 2 (Clue Encoder) will fine-tune a small LM on `data/raw/clues.csv` produced here, taking `(clue: str, length: int) -> list[tuple[str, float]]` as its interface.

## File Structure

```
ccross/
├── src/
│   └── ccross/
│       ├── __init__.py
│       ├── data/
│       │   ├── __init__.py
│       │   ├── puzzle.py      # CrosswordPuzzle, Slot dataclasses
│       │   ├── parser.py      # parse_puz() — .puz → CrosswordPuzzle
│       │   ├── graph.py       # build_intersections(), Intersection dataclass
│       │   └── dataset.py     # CrosswordDataset (torch.utils.data.Dataset)
├── tests/
│   ├── conftest.py            # shared fixtures (creates test .puz file)
│   ├── test_puzzle.py
│   ├── test_parser.py
│   ├── test_graph.py
│   └── test_dataset.py
├── scripts/
│   └── download_data.py       # download clue CSVs and organize .puz archives
├── docs/
│   └── superpowers/
│       └── plans/
│           └── 2026-03-27-data-pipeline.md
├── .gitignore
└── pyproject.toml
```

---

### Task 1: Project Scaffolding

**Files:**
- Create: `pyproject.toml`
- Create: `src/ccross/__init__.py`
- Create: `src/ccross/data/__init__.py`
- Create: `tests/__init__.py`
- Create: `tests/conftest.py`

- [ ] **Step 1: Create directory structure**

```bash
mkdir -p src/ccross/data tests scripts
touch src/ccross/__init__.py src/ccross/data/__init__.py tests/__init__.py
```

- [ ] **Step 2: Write pyproject.toml**

```toml
[build-system]
requires = ["setuptools>=68", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "ccross"
version = "0.1.0"
requires-python = ">=3.10"
dependencies = [
    "puz>=2.0",
    "torch>=2.0",
    "numpy>=1.24",
]

[project.optional-dependencies]
dev = ["pytest>=7.4", "pytest-cov"]

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
testpaths = ["tests"]
```

- [ ] **Step 3: Write tests/conftest.py**

The fixture creates a minimal valid 3×3 .puz file. The clue order in the `.puz` format follows numbered slots ascending: all across numbers first, then all down numbers. For a fully open 3×3 grid the across numbers are 1, 4, 7 and the down numbers are 1, 2, 3.

```python
# tests/conftest.py
import puz
import pytest


@pytest.fixture(scope="session")
def simple_puz_file(tmp_path_factory):
    """3×3 open-grid puzzle (no black squares).

    Solution:
        ABC  (row 0)
        DEF  (row 1)
        GHI  (row 2)

    Across slots: 1-ABC, 4-DEF, 7-GHI
    Down slots:   1-ADG, 2-BEH, 3-CFI
    """
    tmp_dir = tmp_path_factory.mktemp("puzzles")
    path = str(tmp_dir / "simple.puz")

    p = puz.Puzzle()
    p.title = "Simple Test"
    p.author = "Test Author"
    p.copyright = ""
    p.notes = ""
    p.width = 3
    p.height = 3
    p.solution = "ABCDEFGHI"
    p.fill = "---------"
    # Clues in slot-number order: across (1, 4, 7) then down (1, 2, 3)
    p.clues = [
        "Row 0",  # 1-Across
        "Row 1",  # 4-Across
        "Row 2",  # 7-Across
        "Col 0",  # 1-Down
        "Col 1",  # 2-Down
        "Col 2",  # 3-Down
    ]
    p.save(path)
    return path
```

- [ ] **Step 4: Install dependencies and verify pytest collects**

```bash
pip install -e ".[dev]"
pytest --collect-only
```

Expected: `no tests ran` with no import errors.

- [ ] **Step 5: Write .gitignore**

```
data/
__pycache__/
*.pyc
.pytest_cache/
*.egg-info/
dist/
build/
.venv/
```

- [ ] **Step 6: Initial commit**

```bash
git init
git add pyproject.toml .gitignore src/ tests/conftest.py docs/ scripts/
git commit -m "chore: project scaffolding"
```

---

### Task 2: CrosswordPuzzle and Slot Dataclasses

**Files:**
- Create: `src/ccross/data/puzzle.py`
- Create: `tests/test_puzzle.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_puzzle.py
from ccross.data.puzzle import CrosswordPuzzle, Slot


def test_slot_fields():
    slot = Slot(
        slot_id=0,
        number=1,
        direction="across",
        row=0,
        col=0,
        length=5,
        clue="Jazz legend Miles",
        answer="DAVIS",
    )
    assert slot.slot_id == 0
    assert slot.number == 1
    assert slot.direction == "across"
    assert slot.row == 0
    assert slot.col == 0
    assert slot.length == 5
    assert slot.clue == "Jazz legend Miles"
    assert slot.answer == "DAVIS"


def test_cell_index():
    puzzle = CrosswordPuzzle(
        title="Test", author="Author",
        width=5, height=3,
        grid=["."] * 15, slots=[],
    )
    assert puzzle.cell_index(0, 0) == 0
    assert puzzle.cell_index(0, 4) == 4
    assert puzzle.cell_index(1, 0) == 5
    assert puzzle.cell_index(2, 3) == 13


def test_is_black():
    # Row 0: ABC
    # Row 1: .DE  (col 0 of row 1 is black)
    # Row 2: FGH
    grid = list("ABC.DEFGH")
    puzzle = CrosswordPuzzle(
        title="Test", author="Author",
        width=3, height=3,
        grid=grid, slots=[],
    )
    assert not puzzle.is_black(0, 0)
    assert puzzle.is_black(1, 0)
    assert not puzzle.is_black(1, 1)
    assert not puzzle.is_black(2, 2)


def test_slots_accessible():
    slots = [
        Slot(0, 1, "across", 0, 0, 3, "clue a", "ABC"),
        Slot(1, 1, "down",   0, 0, 3, "clue b", "ADF"),
    ]
    puzzle = CrosswordPuzzle(
        title="T", author="A",
        width=3, height=3,
        grid=list("ABCDEFGHI"),
        slots=slots,
    )
    assert len(puzzle.slots) == 2
    assert puzzle.slots[0].answer == "ABC"
    assert puzzle.slots[1].direction == "down"
```

- [ ] **Step 2: Run to confirm failure**

```bash
pytest tests/test_puzzle.py -v
```

Expected: `ModuleNotFoundError: No module named 'ccross.data.puzzle'`

- [ ] **Step 3: Implement puzzle.py**

```python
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
```

- [ ] **Step 4: Run to confirm pass**

```bash
pytest tests/test_puzzle.py -v
```

Expected: 4 tests PASSED.

- [ ] **Step 5: Commit**

```bash
git add src/ccross/data/puzzle.py tests/test_puzzle.py
git commit -m "feat: CrosswordPuzzle and Slot dataclasses"
```

---

### Task 3: .puz File Parser

**Files:**
- Create: `src/ccross/data/parser.py`
- Create: `tests/test_parser.py`

The parser wraps the `puz` library. It converts a `.puz` file's across/down numbering into `Slot` objects with positions, lengths, clues, and answers extracted from the solution grid.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_parser.py
from ccross.data.parser import parse_puz
from ccross.data.puzzle import CrosswordPuzzle


def test_returns_crossword_puzzle(simple_puz_file):
    assert isinstance(parse_puz(simple_puz_file), CrosswordPuzzle)


def test_dimensions(simple_puz_file):
    p = parse_puz(simple_puz_file)
    assert p.width == 3
    assert p.height == 3


def test_metadata(simple_puz_file):
    p = parse_puz(simple_puz_file)
    assert p.title == "Simple Test"
    assert p.author == "Test Author"


def test_grid_length(simple_puz_file):
    p = parse_puz(simple_puz_file)
    assert len(p.grid) == p.width * p.height


def test_slot_count(simple_puz_file):
    # 3×3 open grid: 3 across + 3 down = 6 slots
    p = parse_puz(simple_puz_file)
    assert len(p.slots) == 6


def test_across_count(simple_puz_file):
    p = parse_puz(simple_puz_file)
    across = [s for s in p.slots if s.direction == "across"]
    assert len(across) == 3
    assert all(s.length == 3 for s in across)


def test_down_count(simple_puz_file):
    p = parse_puz(simple_puz_file)
    down = [s for s in p.slots if s.direction == "down"]
    assert len(down) == 3
    assert all(s.length == 3 for s in down)


def test_across_answers(simple_puz_file):
    p = parse_puz(simple_puz_file)
    across = sorted(
        [s for s in p.slots if s.direction == "across"],
        key=lambda s: s.row,
    )
    assert across[0].answer == "ABC"
    assert across[1].answer == "DEF"
    assert across[2].answer == "GHI"


def test_down_answers(simple_puz_file):
    p = parse_puz(simple_puz_file)
    down = sorted(
        [s for s in p.slots if s.direction == "down"],
        key=lambda s: s.col,
    )
    assert down[0].answer == "ADG"
    assert down[1].answer == "BEH"
    assert down[2].answer == "CFI"


def test_across_positions(simple_puz_file):
    p = parse_puz(simple_puz_file)
    across = sorted(
        [s for s in p.slots if s.direction == "across"],
        key=lambda s: s.row,
    )
    assert (across[0].row, across[0].col) == (0, 0)
    assert (across[1].row, across[1].col) == (1, 0)
    assert (across[2].row, across[2].col) == (2, 0)


def test_slot_ids_unique(simple_puz_file):
    p = parse_puz(simple_puz_file)
    ids = [s.slot_id for s in p.slots]
    assert len(ids) == len(set(ids))


def test_clues_non_empty(simple_puz_file):
    p = parse_puz(simple_puz_file)
    assert all(isinstance(s.clue, str) and len(s.clue) > 0 for s in p.slots)
```

- [ ] **Step 2: Run to confirm failure**

```bash
pytest tests/test_parser.py -v
```

Expected: `ImportError: cannot import name 'parse_puz'`

- [ ] **Step 3: Implement parser.py**

```python
# src/ccross/data/parser.py
import puz

from ccross.data.puzzle import CrosswordPuzzle, Slot


def _across_answer(solution: str, width: int, cell: int, length: int) -> str:
    return solution[cell : cell + length]


def _down_answer(solution: str, width: int, cell: int, length: int) -> str:
    return "".join(solution[cell + i * width] for i in range(length))


def parse_puz(path: str) -> CrosswordPuzzle:
    """Parse a .puz file and return a CrosswordPuzzle.

    Args:
        path: Path to a .puz file.

    Returns:
        CrosswordPuzzle with all slots populated from the file's solution grid.
    """
    p = puz.read(path)
    numbering = p.clue_numbering()

    slots: list[Slot] = []
    slot_id = 0

    for info in numbering.across:
        cell = info["cell"]
        row, col = divmod(cell, p.width)
        slots.append(Slot(
            slot_id=slot_id,
            number=info["num"],
            direction="across",
            row=row,
            col=col,
            length=info["len"],
            clue=info["clue"],
            answer=_across_answer(p.solution, p.width, cell, info["len"]),
        ))
        slot_id += 1

    for info in numbering.down:
        cell = info["cell"]
        row, col = divmod(cell, p.width)
        slots.append(Slot(
            slot_id=slot_id,
            number=info["num"],
            direction="down",
            row=row,
            col=col,
            length=info["len"],
            clue=info["clue"],
            answer=_down_answer(p.solution, p.width, cell, info["len"]),
        ))
        slot_id += 1

    return CrosswordPuzzle(
        title=p.title,
        author=p.author,
        width=p.width,
        height=p.height,
        grid=list(p.solution),
        slots=slots,
    )
```

- [ ] **Step 4: Run to confirm pass**

```bash
pytest tests/test_parser.py -v
```

Expected: 12 tests PASSED.

- [ ] **Step 5: Commit**

```bash
git add src/ccross/data/parser.py tests/test_parser.py
git commit -m "feat: .puz file parser"
```

---

### Task 4: Intersection Graph Builder

**Files:**
- Create: `src/ccross/data/graph.py`
- Create: `tests/test_graph.py`

Each white cell in a well-formed crossword is covered by exactly one across slot and one down slot. `build_intersections()` finds all such cells and records which character position within each slot maps to that shared cell — this is the hard constraint data the GNN will use in Phase 3.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_graph.py
import pytest
from ccross.data.graph import Intersection, build_intersections
from ccross.data.puzzle import CrosswordPuzzle, Slot


def _make_3x3() -> CrosswordPuzzle:
    """
    Open 3×3 grid:
        ABC  (row 0)
        DEF  (row 1)
        GHI  (row 2)

    slot_id  number  direction  row  col  len  answer
       0       1      across     0    0    3    ABC
       1       4      across     1    0    3    DEF
       2       7      across     2    0    3    GHI
       3       1      down       0    0    3    ADG
       4       2      down       0    1    3    BEH
       5       3      down       0    2    3    CFI
    """
    return CrosswordPuzzle(
        title="Test", author="Author",
        width=3, height=3,
        grid=list("ABCDEFGHI"),
        slots=[
            Slot(0, 1, "across", 0, 0, 3, "Row 0", "ABC"),
            Slot(1, 4, "across", 1, 0, 3, "Row 1", "DEF"),
            Slot(2, 7, "across", 2, 0, 3, "Row 2", "GHI"),
            Slot(3, 1, "down",   0, 0, 3, "Col 0", "ADG"),
            Slot(4, 2, "down",   0, 1, 3, "Col 1", "BEH"),
            Slot(5, 3, "down",   0, 2, 3, "Col 2", "CFI"),
        ],
    )


def test_intersection_count():
    # Every cell in an open 3×3 is shared by one across and one down → 9 intersections
    assert len(build_intersections(_make_3x3())) == 9


def test_intersections_are_across_down_pairs():
    puzzle = _make_3x3()
    for ix in build_intersections(puzzle):
        dirs = {puzzle.slots[ix.slot_a_id].direction, puzzle.slots[ix.slot_b_id].direction}
        assert dirs == {"across", "down"}


def test_intersection_at_origin():
    # Cell (0,0): slot 0 (1-Across) at pos 0, slot 3 (1-Down) at pos 0
    puzzle = _make_3x3()
    origin = next(ix for ix in build_intersections(puzzle) if ix.row == 0 and ix.col == 0)
    assert {origin.slot_a_id, origin.slot_b_id} == {0, 3}
    # Determine which id is the across slot and check positions
    if puzzle.slots[origin.slot_a_id].direction == "across":
        assert origin.pos_in_a == 0  # first letter of "ABC"
        assert origin.pos_in_b == 0  # first letter of "ADG"
    else:
        assert origin.pos_in_a == 0
        assert origin.pos_in_b == 0


def test_intersection_at_center():
    # Cell (1,1): slot 1 (4-Across, answer DEF) at pos 1, slot 4 (2-Down, answer BEH) at pos 1
    puzzle = _make_3x3()
    center = next(ix for ix in build_intersections(puzzle) if ix.row == 1 and ix.col == 1)
    assert {center.slot_a_id, center.slot_b_id} == {1, 4}
    if puzzle.slots[center.slot_a_id].direction == "across":
        assert center.pos_in_a == 1  # 'E' in DEF
        assert center.pos_in_b == 1  # 'E' in BEH
    else:
        assert center.pos_in_a == 1
        assert center.pos_in_b == 1


def test_answers_agree_at_all_intersections():
    # At every intersection, the letter in each slot's answer must match.
    puzzle = _make_3x3()
    for ix in build_intersections(puzzle):
        a = puzzle.slots[ix.slot_a_id]
        b = puzzle.slots[ix.slot_b_id]
        assert a.answer[ix.pos_in_a] == b.answer[ix.pos_in_b], (
            f"Mismatch at ({ix.row},{ix.col}): "
            f"{a.direction} '{a.answer}'[{ix.pos_in_a}] != "
            f"{b.direction} '{b.answer}'[{ix.pos_in_b}]"
        )


def test_intersection_has_correct_row_col():
    puzzle = _make_3x3()
    for ix in build_intersections(puzzle):
        # Verify row/col are consistent with slot positions
        across = puzzle.slots[ix.slot_a_id] if puzzle.slots[ix.slot_a_id].direction == "across" else puzzle.slots[ix.slot_b_id]
        pos_in_across = ix.pos_in_a if puzzle.slots[ix.slot_a_id].direction == "across" else ix.pos_in_b
        assert ix.row == across.row
        assert ix.col == across.col + pos_in_across
```

- [ ] **Step 2: Run to confirm failure**

```bash
pytest tests/test_graph.py -v
```

Expected: `ImportError: cannot import name 'Intersection'`

- [ ] **Step 3: Implement graph.py**

```python
# src/ccross/data/graph.py
from dataclasses import dataclass

from ccross.data.puzzle import CrosswordPuzzle


@dataclass
class Intersection:
    """An intersection between an across slot and a down slot.

    Every interior white cell of a well-formed crossword is shared by exactly
    one across and one down slot.  This records which character position in
    each slot maps to the shared cell — the hard letter constraint used by
    the GNN.
    """
    slot_a_id: int  # index into puzzle.slots
    slot_b_id: int  # index into puzzle.slots
    pos_in_a: int   # 0-indexed character position within slot_a
    pos_in_b: int   # 0-indexed character position within slot_b
    row: int        # grid row of the shared cell
    col: int        # grid col of the shared cell


def build_intersections(puzzle: CrosswordPuzzle) -> list[Intersection]:
    """Find all across/down intersections in a puzzle.

    For each white cell covered by both an across and a down slot, creates an
    Intersection recording which character position in each slot maps there.

    Args:
        puzzle: A CrosswordPuzzle with fully populated slots.

    Returns:
        List of Intersection objects, one per shared cell.
    """
    # Map (row, col) -> list of (slot_id, pos_in_slot) for every covered cell.
    cell_map: dict[tuple[int, int], list[tuple[int, int]]] = {}

    for slot in puzzle.slots:
        for pos in range(slot.length):
            if slot.direction == "across":
                row, col = slot.row, slot.col + pos
            else:
                row, col = slot.row + pos, slot.col

            key = (row, col)
            if key not in cell_map:
                cell_map[key] = []
            cell_map[key].append((slot.slot_id, pos))

    intersections: list[Intersection] = []
    for (row, col), entries in cell_map.items():
        if len(entries) == 2:
            (id_a, pos_a), (id_b, pos_b) = entries
            intersections.append(Intersection(
                slot_a_id=id_a,
                slot_b_id=id_b,
                pos_in_a=pos_a,
                pos_in_b=pos_b,
                row=row,
                col=col,
            ))

    return intersections
```

- [ ] **Step 4: Run to confirm pass**

```bash
pytest tests/test_graph.py -v
```

Expected: all tests PASSED.

- [ ] **Step 5: Commit**

```bash
git add src/ccross/data/graph.py tests/test_graph.py
git commit -m "feat: intersection graph builder"
```

---

### Task 5: CrosswordDataset

**Files:**
- Create: `src/ccross/data/dataset.py`
- Create: `tests/test_dataset.py`

`CrosswordDataset` is a `torch.utils.data.Dataset` that scans a directory for `.puz` files and exposes them as `CrosswordPuzzle` objects. It also has a `from_paths()` class method for explicit file lists.

- [ ] **Step 1: Write the failing tests**

```python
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
```

- [ ] **Step 2: Run to confirm failure**

```bash
pytest tests/test_dataset.py -v
```

Expected: `ImportError: cannot import name 'CrosswordDataset'`

- [ ] **Step 3: Implement dataset.py**

```python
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
```

- [ ] **Step 4: Run full test suite**

```bash
pytest -v
```

Expected: all tests in all files PASSED.

- [ ] **Step 5: Commit**

```bash
git add src/ccross/data/dataset.py tests/test_dataset.py
git commit -m "feat: CrosswordDataset torch Dataset wrapper"
```

---

### Task 6: Data Acquisition Script

**Files:**
- Create: `scripts/download_data.py`

Downloads clue-answer CSV pairs (for Clue Encoder training in Plan 2) and organizes local `.puz` archives (for GNN training in Plan 3). No automated tests — this touches the network.

- [ ] **Step 1: Write the script**

```python
#!/usr/bin/env python3
"""Download crossword puzzle data for ccross training.

Usage:
    # Download clue-answer CSV only (~100MB):
    python scripts/download_data.py --clues-only --output data/raw

    # Also organize a local .puz archive:
    python scripts/download_data.py --output data/raw --puz-dir /path/to/puz/archive

Data sources:
    Clue-answer pairs: cryptics.georgeho.org/data/clues.csv
        ~500k cryptic and standard clue-answer pairs in CSV format.
        Columns: clue, answer, definition, puzzle_date, source, ...

    .puz grids: point --puz-dir at any local directory of .puz files.
        Free .puz archives exist on GitHub (search "crossword puz archive").
        The XD corpus (github.com/century-arcade/xd) is large but uses .xd format;
        tools to convert .xd → .puz exist separately.
"""
import argparse
import os
import shutil
import sys
import urllib.request
from pathlib import Path

CLUE_CSV_URL = "https://cryptics.georgeho.org/data/clues.csv"


def download_file(url: str, dest: Path) -> None:
    print(f"  Downloading {url}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url) as resp, open(dest, "wb") as f:
        total = int(resp.headers.get("Content-Length", 0))
        downloaded = 0
        while chunk := resp.read(65536):
            f.write(chunk)
            downloaded += len(chunk)
            if total:
                pct = 100 * downloaded // total
                print(f"\r  {pct:3d}%  {downloaded:>10,} / {total:,} bytes", end="", flush=True)
    print(f"\n  Saved to {dest}")


def organize_puz_files(src: Path, dest: Path) -> int:
    """Recursively copy .puz files from src into dest (flat layout)."""
    dest.mkdir(parents=True, exist_ok=True)
    count = 0
    for puz_file in src.rglob("*.puz"):
        target = dest / puz_file.name
        if not target.exists():
            shutil.copy2(puz_file, target)
            count += 1
    return count


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", default="data/raw",
                        help="Root output directory (default: data/raw)")
    parser.add_argument("--clues-only", action="store_true",
                        help="Only download the clue-answer CSV; skip .puz organization")
    parser.add_argument("--puz-dir", default=None,
                        help="Local directory of .puz files to organize into --output/puzzles/")
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    # 1. Clue-answer CSV
    clues_dest = output / "clues.csv"
    if clues_dest.exists():
        print(f"[skip] {clues_dest} already exists — delete it to re-download")
    else:
        print("[1/2] Downloading clue-answer CSV...")
        try:
            download_file(CLUE_CSV_URL, clues_dest)
        except Exception as exc:
            print(f"\n[error] Download failed: {exc}", file=sys.stderr)
            print(f"  Manual download: {CLUE_CSV_URL}", file=sys.stderr)
            return 1

    if args.clues_only:
        print("\nDone. Run without --clues-only and with --puz-dir to add puzzle grids.")
        return 0

    # 2. .puz files
    puz_dest = output / "puzzles"
    if args.puz_dir:
        src = Path(args.puz_dir)
        if not src.is_dir():
            print(f"[error] --puz-dir '{src}' is not a directory", file=sys.stderr)
            return 1
        print(f"[2/2] Organizing .puz files from {src} ...")
        count = organize_puz_files(src, puz_dest)
        print(f"[ok]  Copied {count} new .puz files to {puz_dest}/")
    else:
        print("[2/2] No --puz-dir given — skipping .puz organization.")
        print("      Re-run with --puz-dir /path/to/archive when you have puzzle files.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 2: Smoke-test the script (clues only)**

```bash
python scripts/download_data.py --clues-only --output /tmp/ccross_smoke_test
```

Expected: progress bar, then `Saved to /tmp/ccross_smoke_test/clues.csv`. If the URL is unreachable, a clear error message and exit code 1.

- [ ] **Step 3: Commit**

```bash
git add scripts/download_data.py
git commit -m "feat: data acquisition script"
```

---

## Self-Review

**Spec coverage:**
| Requirement | Task |
|-------------|------|
| `CrosswordPuzzle` data class with grid, slots, positions | Task 2 |
| `.puz` file parser | Task 3 |
| Intersection graph (slot-level edges with character positions) | Task 4 |
| PyTorch Dataset for bulk loading | Task 5 |
| Data download / organization script | Task 6 |
| Project scaffolding, pytest, pyproject.toml | Task 1 |

**Type consistency across tasks:**
- `parse_puz(path: str) -> CrosswordPuzzle` — defined in Task 3, used in Task 5 (`dataset.py`)
- `CrosswordPuzzle.slots: list[Slot]` — defined in Task 2, consumed by Tasks 3, 4, 5
- `build_intersections(puzzle: CrosswordPuzzle) -> list[Intersection]` — defined in Task 4
- `Intersection` fields (`slot_a_id`, `slot_b_id`, `pos_in_a`, `pos_in_b`, `row`, `col`) — consistent in `graph.py` and `test_graph.py`

**Placeholder scan:** No TBDs, "implement later", or incomplete steps found.
