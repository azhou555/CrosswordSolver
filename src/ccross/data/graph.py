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
