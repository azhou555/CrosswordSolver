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
