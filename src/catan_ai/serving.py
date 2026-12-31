"""The solo server's opponents, as one ordered ladder.

A new game gets the strongest rung whose requirements all pass on this server. When that is not the top rung, the
reason shown is that of the rung just above the one served. Weights are local files pinned by SHA-256, so any of them
may be absent. ``docs/POLICIES.md`` holds the promotion history of each rung.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import logging
import re

from . import hybrid_serving
from .bots import Policy, PolicyName

Check = Callable[[], object]                 # raises when a requirement is missing or unverified


def _checkpoint() -> None:
    from .parameter_planner import load_parameters
    load_parameters()


def _tiles() -> None:
    from .tiles_value import TILES_V1, load_tiles_value_net
    load_tiles_value_net(TILES_V1)


def _arm(name: str) -> Check:
    def check() -> None:
        from .value_arms_serving import load_arm
        load_arm(name)
    return check


def _table() -> None:
    from .openhex_tuned import load_acceptance
    load_acceptance()


def _primary() -> None:
    hybrid_serving.resolve(hybrid_serving.PRIMARY)


def _original() -> None:
    """Reports both hybrids' failures: it is only asked once the primary failed."""
    try:
        hybrid_serving.resolve(hybrid_serving.ORIGINAL)
    except ValueError as second:
        try:
            _primary()
        except ValueError as first:
            raise ValueError(f'{first}, {second}') from second
        raise


@dataclass(frozen=True, slots=True)
class Rung:
    policy: PolicyName
    label: str
    needs: tuple[Check, ...]
    missing: str                             # why a game falls below this rung


_T9 = (_checkpoint, _arm('t9'))
_P1 = (*_T9, _arm('p1'))
_ET = (*_P1, _table)
_T12S = (_checkpoint, _arm('p1'), _table, _arm('t12s'))   # its own turn net: T9 is not loaded
UNBOUND = 'Trained planner checkpoint is not bound to this server version'
LADDER: tuple[Rung, ...] = (
    Rung('planner_hybrid_158k', 'Unified hybrid 158k', (*_T12S, _primary), '158k hybrid unavailable'),
    Rung('planner_hybrid_205', 'Original unified hybrid', (*_T12S, _original), '158k and original hybrids unavailable'),
    Rung('planner_pv2_tiles_va_p1_oh_et_t12s', 'Trained planner, T12s', _T12S,
         't12s value weights missing or unverified'),
    Rung('planner_pv2_tiles_va_p1_oh_et', 'Trained planner, expansion and trade offers', _ET,
         'OpenHex trade-acceptance table missing or unverified'),
    Rung('planner_pv2_tiles_va_p1', 'Trained planner, learned opening placement', _P1,
         'P1 placement weights missing or unverified'),
    Rung('planner_pv2_tiles_va_t9', 'Trained planner, retrained value net', _T9,
         'T9 value weights missing or unverified'),
    Rung('planner_pv2_tiles', 'Trained planner with value search', (_checkpoint, _tiles),
         'Tiles value weights missing or unverified'),
    Rung('planner_offer_accept', 'Trained planner, no value search', (_checkpoint,), UNBOUND),
    Rung('planner_parameter', 'Trained planner, build search only', (_checkpoint,), UNBOUND),
    Rung('tactical', 'Tactical', (), ''),
    Rung('heuristic', 'Heuristic', (), ''),
)
SERVED = LADDER[0].policy
OPPONENTS: frozenset[PolicyName] = frozenset(rung.policy for rung in LADDER)
T12S: PolicyName = 'planner_pv2_tiles_va_p1_oh_et_t12s'


@dataclass(frozen=True, slots=True)
class Status:
    default: PolicyName
    reason: str | None                       # None when the top rung is served
    detail: str | None
    available: frozenset[PolicyName]


def status() -> Status:
    """What this server can play now. Never raises: any load failure is a visible fallback, not a crash."""
    failures: dict[Check, str | None] = {}

    def failure(check: Check) -> str | None:
        if check not in failures:
            try:
                check()
                failures[check] = None
            except Exception as exc:  # noqa: BLE001
                failures[check] = f'{type(exc).__name__}: {exc}'
        return failures[check]

    details = [next((why for check in rung.needs if (why := failure(check))), None) for rung in LADDER]
    first = details.index(None)
    return Status(LADDER[first].policy, LADDER[first - 1].missing if first else None,
                  details[first - 1] if first else None,
                  frozenset(rung.policy for rung, why in zip(LADDER, details, strict=True) if why is None))


def identity(bot: Policy) -> dict[str, str]:
    """The SHA-256 of every weight file ``bot`` plays with, by the key its game record carries."""
    found = {'model_sha256': getattr(bot, 'model_hash', None), 'joint_sha256': getattr(bot, 'joint_sha256', None)}
    for key, attribute in (('value_sha256', 'net'), ('placement_sha256', 'setup_net')):
        net = getattr(bot, attribute, None)
        found[key] = net.meta['npz_sha256'] if net is not None else None
    return {key: value for key, value in found.items() if value is not None}


IDENTITY_KEYS = ('model_sha256', 'joint_sha256', 'value_sha256', 'placement_sha256')
_ABSOLUTE_PATH = re.compile(r"(?:[A-Za-z]:)?[/\\][^\s'\"]*")
_logged: set[str] = set()


def public_detail(detail: str | None) -> str | None:
    """``detail`` with absolute paths cut to their basename; the full text goes to the server log once."""
    if detail is None:
        return None
    if detail not in _logged:
        _logged.add(detail)
        logging.getLogger(__name__).warning('served bot fallback: %s', detail)
    return _ABSOLUTE_PATH.sub(lambda m: m.group().replace('\\', '/').rstrip('/').rsplit('/', 1)[-1], detail)
