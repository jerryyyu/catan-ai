"""Declared tiles value-net precision for OpenHex arena seats (#323 float32 Accelerate default for new runs).

``scripts/openhex_arena.py`` sets ``ENV`` only for a declaration with ``tiles_dtype: float32`` and
``tiles_accel: true`` (after its matched float64/float32 trace qualification), and clears it for every other config.
Spawned arena workers inherit it, so ``catan_ai.bots.make_policy`` builds every policy, in admission and in each
worker, under ``tiles_value.use_tiles_dtype`` and then ``attest``s it: unless both the T12s net (``net``) and the P1
placement net (``setup_net``) run float32 on the verified Accelerate kernel, construction raises (fail closed).
With ``ENV`` unset (production, every other config) nothing changes: the policy is built float64 as before.
"""
from __future__ import annotations

from collections.abc import Mapping
import os
from typing import Literal, TypeVar

ENV = 'CATAN_ARENA_TILES_DTYPE'
ACCEL_IDENTITY = {'tiles_dtype': 'float32', 'tiles_kernel': 'accelerate',
                  'setup_dtype': 'float32', 'setup_kernel': 'accelerate'}

Bot = TypeVar('Bot')


def bound_dtype(environ: Mapping[str, str] = os.environ) -> Literal['float32'] | None:
    """The declared arena dtype, or None. Only float32 (on Accelerate) is ever bound."""
    value = environ.get(ENV)
    if not value:
        return None
    if value != 'float32':
        raise ValueError(f'{ENV}={value!r}: only float32 is bound')
    if environ.get('CATAN_TILES_ACCEL') != '1':
        raise ValueError(f'{ENV}=float32 needs CATAN_TILES_ACCEL=1 (float32 runs on Accelerate only)')
    return 'float32'


def identity(bot: object) -> dict[str, str | None]:
    """{tiles,setup}_{dtype,kernel} of the loaded T12s (``net``) and P1 (``setup_net``) nets; missing nets are None."""
    out: dict[str, str | None] = {}
    for label, attr in (('tiles', 'net'), ('setup', 'setup_net')):
        net = getattr(bot, attr, None)
        dtype = getattr(net, 'dtype_name', None)
        out[f'{label}_dtype'] = dtype
        out[f'{label}_kernel'] = (None if dtype is None else
                                  'accelerate' if getattr(net, '_native_engine', None) is not None else 'numpy')
    return out


def attest(bot: Bot) -> Bot:
    """``bot`` if both nets run float32 on Accelerate; raises otherwise."""
    found = identity(bot)
    if found != ACCEL_IDENTITY:
        raise ValueError(f'declared float32 Accelerate, but the loaded nets run {found}')
    return bot
