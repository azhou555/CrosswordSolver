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
