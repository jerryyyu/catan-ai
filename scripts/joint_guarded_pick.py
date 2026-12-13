"""Offline selection for fixed replayable menus with additive log-odds adjustments."""

import math
from dataclasses import dataclass

from scripts import joint_polished as polished

# Empirical guard on #377's six S0 fixtures, not a floating-point error bound.
MARGIN = 1e-5


@dataclass(frozen=True)
class Selection:
    index: int
    dense: bool


def pick(model, view, seqs, root, history, adjustments):
    """Return only the final choice. Keep the full batch and original tie order on retry."""
    plans, offsets, events = tuple(seqs), tuple(adjustments), tuple(history)
    if not plans or len(plans) != len(offsets) or not all(map(math.isfinite, offsets)):
        raise ValueError("expected one finite log-odds adjustment per plan")

    def rank(reuse):
        rows = polished.score(model, view, plans, root, events, reuse=reuse)
        if tuple(seq for seq, _, _ in rows) != plans:
            raise ValueError("requires a complete replayable menu")
        values = [v + delta for (_, v, _), delta in zip(rows, offsets, strict=True)]
        if any(math.isnan(v) or v == -math.inf for v in values):
            raise ValueError("invalid plan score")
        return sorted(range(len(values)), key=values.__getitem__, reverse=True), values

    order, values = rank(True)
    # A certain win has +inf independently of the network. Avoid inf minus inf.
    if len(order) > 1 and values[order[0]] != math.inf and values[order[0]] - values[order[1]] <= MARGIN:
        order, _ = rank(False)
        return Selection(order[0], True)
    return Selection(order[0], False)
