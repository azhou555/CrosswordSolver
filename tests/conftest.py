# tests/conftest.py
import puz
import pytest


@pytest.fixture(scope="session")
def simple_puz_file(tmp_path_factory):
    """3x3 open-grid puzzle (no black squares).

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
