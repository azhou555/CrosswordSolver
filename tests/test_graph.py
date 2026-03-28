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
