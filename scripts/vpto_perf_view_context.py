"""Offline, serial v3 scoring. Rotate the context already built for this decision."""
from contextlib import contextmanager
from copy import copy
from dataclasses import replace

from scripts import tiles_value_v3


def _rotate(root, delta):
    """Keep only public history for the other perspective, as in V3Rows(view, seat)."""
    if not delta:
        return root
    ctx = root.ctx
    rotated = replace(ctx, played=ctx.played[delta:] + ctx.played[:delta],
                      bought=(0,) * 5, root_own=None, root_knights=None)
    rows = copy(root)
    # NativeRows delegates both extension and ctx to its V3Rows reference.
    if hasattr(root, 'reference'):
        rows.reference = copy(root.reference)
        rows.reference.ctx = rotated
    else:
        rows.ctx = rotated
    return rows


def install(net, *, verify=True):
    """Install on a fresh V3ServingNet or native wrapper. Never cache across decisions.

    bind builds the canonical end-turn context once. The bound observation must
    remain fixed during scoring. Verification replays the original seat switch.
    """
    if (not isinstance(net, tiles_value_v3.V3ServingNet) or net.view is not None or net.rows is not None
            or 'seat_rows' in vars(net) or 'bind' in vars(net)):
        raise ValueError('expected a fresh unbound v3 serving net')
    original_bind, original_switch = net.bind, net.seat_rows
    root = None
    actor = None
    depth = 0

    def bind(view):
        nonlocal root, actor
        if depth:
            raise RuntimeError('cannot rebind inside seat_rows')
        root = None
        net.rows = net.view = None
        try:
            original_bind(view)
            actor = view.seat
        except Exception:
            net.rows = net.view = None
            raise
        root = net.rows

    @contextmanager
    def seat_rows(seat):
        nonlocal depth
        if root is None:
            raise RuntimeError('seat_rows requires a successful bind')
        if seat not in range(4):
            raise ValueError('invalid seat')
        if net.view.seat != actor:
            raise RuntimeError('bound seat changed')
        rows = _rotate(root, (seat - actor) & 3)
        if verify:
            with original_switch(seat):
                if net.rows.ctx != rows.ctx:
                    raise ArithmeticError('rotated context differs from reference')
        previous = net.rows
        depth += 1
        net.rows = rows
        try:
            yield net
        finally:
            net.rows = previous
            depth -= 1

    net.bind = bind
    net.seat_rows = seat_rows
