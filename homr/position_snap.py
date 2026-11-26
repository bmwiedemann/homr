"""
Snap the image positions of notes to the detected noteheads.

The transformer has no explicit positional output; homr estimates a note's
position from the center of attention (EncodedSymbol.image_coordinates).
That point is near the symbol, but it can be off by a few staff spaces and,
on dense or indented systems, compressed or even out of order. The
segmentation found the noteheads of the staff (Staff.get_notes()) at exact
positions, and the order of the notes in the transformer output is reliable,
so each note (or chord) is paired with a notehead column:

- as many columns as note groups: pair them in order;
- otherwise: a monotone alignment by x that pairs a group only with a column
  within MAX_DX staff spaces and leaves the rest unpaired (they keep the
  attention position).

Chord members take the head of their column that is nearest in y.
"""

from homr.transformer.vocabulary import EncodedSymbol

COLUMN_DX = 0.8  # heads closer than this (staff spaces) in x form one column
MAX_DX = 3.0  # farthest pairing in the alignment (staff spaces)
SKIP_COST = 3.0  # cost of leaving a group or a column unpaired


def _note_groups(symbols: list[EncodedSymbol]) -> list[list[EncodedSymbol]]:
    groups: list[list[EncodedSymbol]] = []
    join_next = False
    for symbol in symbols:
        if symbol.rhythm.startswith("chord"):
            join_next = True
            continue
        if symbol.rhythm.startswith("note"):
            if join_next and groups:
                groups[-1].append(symbol)
            else:
                groups.append([symbol])
        join_next = False
    return [g for g in groups if all(s.image_coordinates is not None for s in g)]


def _columns(heads: list[tuple[float, float]], unit: float) -> list[list[tuple[float, float]]]:
    columns: list[list[tuple[float, float]]] = []
    for head in sorted(heads):
        if columns and head[0] - columns[-1][-1][0] < COLUMN_DX * unit:
            columns[-1].append(head)
        else:
            columns.append([head])
    return columns


def _align(xs: list[float], cx: list[float], unit: float) -> dict[int, int]:
    """Monotone alignment of xs to cx minimizing sum |dx| / unit."""
    n, m = len(xs), len(cx)
    inf = float("inf")
    cost = [[inf] * (m + 1) for _ in range(n + 1)]
    back: list[list[tuple[int, int] | None]] = [[None] * (m + 1) for _ in range(n + 1)]
    cost[0][0] = 0.0
    for i in range(n + 1):
        for j in range(m + 1):
            c = cost[i][j]
            if c == inf:
                continue
            if i < n and c + SKIP_COST < cost[i + 1][j]:
                cost[i + 1][j] = c + SKIP_COST
                back[i + 1][j] = (i, j)
            if j < m and c + SKIP_COST < cost[i][j + 1]:
                cost[i][j + 1] = c + SKIP_COST
                back[i][j + 1] = (i, j)
            if i < n and j < m:
                d = abs(xs[i] - cx[j]) / unit
                if d <= MAX_DX and c + d < cost[i + 1][j + 1]:
                    cost[i + 1][j + 1] = c + d
                    back[i + 1][j + 1] = (i, j)
    pairs: dict[int, int] = {}
    i, j = n, m
    while (i, j) != (0, 0):
        prev = back[i][j]
        if prev is None:
            break
        if prev == (i - 1, j - 1):
            pairs[i - 1] = j - 1
        i, j = prev
    return pairs


def snap_to_noteheads(
    symbols: list[EncodedSymbol], heads: list[tuple[float, float]], unit: float
) -> int:
    """
    Moves the image_coordinates of the notes in `symbols` onto the noteheads
    `heads` (same coordinate system, `unit` = staff space there). Returns the
    number of notes that were moved.
    """
    groups = _note_groups(symbols)
    if not groups or not heads or unit <= 0:
        return 0
    columns = _columns(heads, unit)
    xs = [sum(s.image_coordinates[0] for s in g) / len(g) for g in groups]  # type: ignore[index]
    cx = [sum(h[0] for h in col) / len(col) for col in columns]
    if len(groups) == len(columns):
        pairs = dict(enumerate(range(len(columns))))
    else:
        pairs = _align(xs, cx, unit)
    moved = 0
    for gi, ci in pairs.items():
        free = list(columns[ci])
        for symbol in groups[gi]:
            if not free:
                break
            y = symbol.image_coordinates[1]  # type: ignore[index]
            head = min(free, key=lambda h: abs(h[1] - y))
            if len(free) > 1:
                free.remove(head)
            symbol.image_coordinates = (float(head[0]), float(head[1]))
            moved += 1
    return moved
