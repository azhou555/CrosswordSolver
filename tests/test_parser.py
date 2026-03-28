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
