"""Public-event card counting for the OpenHex bridge: the opponent-hand view native play has.

The pinned bridge (``state.reconstruct``) gives the planner one synthetic ``openhex_hands`` event: our
exact hand and every opponent card unknown (``handSize / 5`` per resource). Native play instead hands the
planner its per-viewer event history, and ``card_planner.resource_estimates`` folds each event's
``resource_deltas`` and rescales to the public hand sizes.

``CountedHistory`` rebuilds that per-viewer history from the seat-filtered OpenHex event stream
(``GET /api/games/{id}/events``; ``LocalClient.get_events`` locally). One event per native engine action,
in native order, with native ``counts`` and native visibility:

* public (``resource_deltas`` for every seat): setup grants (on the second setup settlement), production
  (on the roll), build and development-card costs, bank and player trades, Year of Plenty and Monopoly;
* a steal carries ``resource_deltas`` only when our seat is the thief or the victim (OpenHex reveals the
  card exactly to those two); otherwise it carries none and the fold moves one card's worth
  proportionally, as native does;
* a discard becomes one ``discard`` event per card, and carries ``resource_deltas`` only for the
  discarder's own discards. OpenHex publishes every discard's cards, but native hides other seats'
  discards by default; this module follows native, so the counted view equals the native one. With
  ``public_discards=True`` (native ``Game.public_discards``, the OpenHex rule) every seat's discard events
  carry their ``resource_deltas``: OpenHex's ``resourcesDiscarded`` event lists the cards and
  ``services/hidden_info.filter_event_for_player`` passes it to every seat unchanged.

Nothing else is read: no opponent hand, no development card drawn by another seat (OpenHex already strips
``devCardBought.card`` for other seats, and it is never read here either).

``counted_view`` replaces the ``openhex_hands`` snapshot of a reconstructed observation with the counted
history, after checking that the history's hand sizes equal the view's and that it folds to our exact hand.

Discard debts (v2). On a 7, native ``Observation.discard_remaining`` lists every seat that still owes a
discard (seat order; the seat being asked first). The pinned ``reconstruct`` sets only ours. The other debts
are public: OpenHex's filtered state keeps ``pendingAction.players`` (color -> cards still owed) for every
seat, as anyone can count hands over seven. ``public_debts`` reads exactly that field, and ``counted_view``
restores the other seats' debts at a discard decision (``unified_graph_features`` sums all debts; the
belief world copies the dict).

Concurrent discards. OpenHex takes every debtor's discard in any order, so the stream we read at our discard
decision can already hold another debtor's discard that the state we decide on predates (R14 ladder game
``7488e74d560b461b``: two ``CountingError`` fallbacks, both at several-debtor 7s). Until we discard the game
cannot move on, so only other seats' discards can follow that state: ``counted_events`` drops those trailing
per-card discard events until the counts meet the view's hand sizes, which is the history at that state.

Read-only events (performance only). ``counted_events`` hands out recursively read-only copies
(``catan_ai.engine.freeze``), made once per event and reused, as native ``Game.observed_view_events`` does, so
``card_planner.resource_estimates`` resumes its fold instead of refolding the whole history on every call. The
contents, their order and the fold arithmetic are unchanged. The tail of our pending own discards stays plain and
fresh per call, so a history ending in it folds from scratch, as before.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import replace

from catan_ai.engine import RESOURCES, freeze
from scripts.joint_events import PublicHistory
from tools.openhex.board import RESOURCE

COSTS = {
    'roadBuilt': {'wood': 1, 'brick': 1},
    'settlementBuilt': {'wood': 1, 'brick': 1, 'wheat': 1, 'sheep': 1},
    'cityBuilt': {'wheat': 2, 'ore': 3},
    'devCardBought': {'ore': 1, 'wheat': 1, 'sheep': 1},
}
NO_DELTAS = ({},) * 4
SETUP_PHASES = {'setupSettlementPlaced': 'setup_settlement', 'setupRoadPlaced': 'setup_road'}


class CountingError(ValueError):
    pass


def _name(resource: str) -> str:
    return RESOURCE[resource].value


def _exchange(give: dict[str, int], take: dict[str, int]) -> dict[str, int]:
    return {r: take.get(r, 0) - give.get(r, 0) for r in {**give, **take}}


class CountedHistory(PublicHistory):
    """Native-style per-viewer events for seat ``me`` from its filtered OpenHex event stream."""

    # class defaults: instances built without ``__init__`` keep the native default and start unsynced
    public_discards = False
    _frozen: list | tuple = ()    # read-only copies of ``events[:len(_frozen)]`` (performance only)
    _frozen_tuple: tuple = ()
    _frozen_hand: dict | None = None

    def __init__(self, order, board, me: str, *, public_discards: bool = False):
        super().__init__(order, board, dice=True)
        self.public_discards = public_discards
        self.events = []          # the whole history; native observations are not truncated
        self.me = self.seats.engine(me)
        self.counts = [0, 0, 0, 0]
        self.turn = 0

    # -- event construction -----------------------------------------------------------------------
    def _deltas(self, changes: dict[int, dict[str, int]]) -> list[dict]:
        deltas = [{} for _ in range(4)]
        for seat, bundle in changes.items():
            for resource, n in bundle.items():
                if n:
                    key = _name(resource)
                    deltas[seat][key] = deltas[seat].get(key, 0) + int(n)
        return deltas

    def _apply(self, deltas: list[dict]) -> None:
        for seat, delta in enumerate(deltas):
            self.counts[seat] += sum(delta.values())
        if min(self.counts) < 0:
            raise CountingError(f'negative hand size {self.counts}')

    def _annotate(self, event: dict, deltas: list[dict] | None, phase: str = 'openhex') -> None:
        if deltas is not None:
            event['resource_deltas'] = deltas
            self._apply(deltas)
        event.update(turn=self.turn, phase=event.get('phase', phase), counts=list(self.counts),
                     public_points=[0] * 4, winner=None, turn_owner=event['seat'])

    def _add_to_last(self, changes: dict[int, dict[str, int]], expected: str) -> None:
        last = self.events[-1] if self.events else None
        if last is None or last['action']['type'] != expected:
            raise CountingError(f'resources granted without a preceding {expected}')
        deltas = self._deltas(changes)
        for mine, more in zip(last['resource_deltas'], deltas):
            for key, n in more.items():
                mine[key] = mine.get(key, 0) + n
        self._apply(deltas)
        last['counts'] = list(self.counts)

    def _discard(self, seat: int, resources: dict[str, int]) -> None:
        """One event per card. Native default hides another seat's discards; only the count is public."""
        visible = seat == self.me or self.public_discards
        for resource, n in sorted(resources.items()):
            for _ in range(int(n)):
                entry = dict(seat=seat, action=dict(type='discard'))
                self.events.append(entry)
                if not visible:
                    self.counts[seat] -= 1
                self._annotate(entry, self._deltas({seat: {resource: -1}}) if visible else None)

    def _steal_deltas(self, seat: int, victim: int, event: dict) -> list[dict] | None:
        """The stolen card, or None when our seat did not see it (native folds an unseen card proportionally)."""
        stolen = event['type'] == 'resourceStolen'
        if self.me in (seat, victim):
            card = event['resource'] if stolen else None
            return self._deltas({seat: {card: 1}, victim: {card: -1}} if stolen else {})
        self.counts[seat] += stolen
        self.counts[victim] -= stolen
        return None

    def _changes(self, event: dict, seat: int | None) -> dict[int, dict[str, int]]:
        """Seat -> public resource changes of one build, purchase, trade or card play."""
        match event['type']:
            case 'roadBuilt' | 'settlementBuilt' | 'cityBuilt' | 'devCardBought' as kind:
                return {seat: _exchange(COSTS[kind], {})}
            case 'bankTradeExecuted':
                return {seat: _exchange(event['offering'], event['requesting'])}
            case 'tradeExecuted':
                give, take = event['offering'], event['requesting']
                return {seat: _exchange(give, take), self.seats.engine(event['partner']): _exchange(take, give)}
            case 'yearOfPlentyPlayed':
                return {seat: Counter(event['resources'])}
            case 'monopolyPlayed':
                resource = event['resource']
                collected = event.get('collected') or {}   # the reference table omits it when nobody held any
                return {seat: {resource: sum(int(n) for n in collected.values())},
                        **{self.seats.engine(color): {resource: -int(n)} for color, n in collected.items()}}
            case _:
                return {}

    def consume(self, event):
        kind = event['type']
        if kind == 'setupResourcesGranted':
            self._add_to_last({self.seats.engine(event['player']): event['resources']}, 'build_settlement')
            return
        if kind == 'resourcesProduced':
            self._add_to_last({self.seats.engine(c): bundle for c, bundle in event['production'].items()}, 'roll')
            return
        if kind == 'resourcesDiscarded':
            self._discard(self.seats.engine(event['player']), event['resources'])
            return
        if kind == 'turnEnded':
            self.turn = int(event.get('turnNumber', self.turn + 1))
        start = len(self.events)
        super().consume(event)
        new = self.events[start:]
        if not new:
            return
        seat = self.seats.engine(event['player']) if 'player' in event else None
        *before, last = new
        phase = SETUP_PHASES.get(kind, 'openhex')
        for entry in before:
            self._annotate(entry, self._deltas({}), phase)
        if kind in ('resourceStolen', 'nothingToSteal'):
            deltas = self._steal_deltas(seat, self.seats.engine(event['target']), event)
        else:
            deltas = self._deltas(self._changes(event, seat))
        self._annotate(last, deltas, phase)

    def _fold_own(self, event: dict, sign: int) -> None:
        for key, n in (event.get('resource_deltas') or NO_DELTAS)[self.me].items():
            self._frozen_hand[key] += sign * n

    def _sync_frozen(self) -> None:
        """Bring the read-only event copies, their tuple and our folded hand up to date with ``events``."""
        if self._frozen_hand is None or len(self.events) < len(self._frozen):
            self._frozen, self._frozen_tuple, self._frozen_hand = [], (), {r.value: 0 for r in RESOURCES}
        frozen = self._frozen
        amended = bool(frozen) and frozen[-1] != self.events[len(frozen) - 1]
        if amended:
            self._fold_own(frozen.pop(), -1)
        for event in self.events[len(frozen):]:
            frozen.append(freeze(event))
            self._fold_own(event, 1)
        if amended or len(frozen) != len(self._frozen_tuple):
            self._frozen_tuple = tuple(frozen)

    def frozen_events(self) -> list:
        """Read-only copies of ``events``, each made once and reused while its event is unchanged.

        Only the last event can still change (``_add_to_last`` amends it; ``consume`` annotates only the
        events it appends), so every copy but the last is final; the last is compared and refrozen if amended.
        """
        self._sync_frozen()
        return list(self._frozen)

    def frozen_tuple(self) -> tuple:
        """Cached immutable tuple of read-only event copies (reused across identical views)."""
        self._sync_frozen()
        return self._frozen_tuple

    # -- checks -----------------------------------------------------------------------------------
    def own_hand(self) -> dict[str, int]:
        self._sync_frozen()
        return dict(self._frozen_hand)


def reader(fetch, order, board, me: str, *, public_discards: bool = False):
    """``fetch(after) -> [{'seq', 'event'}, ...]`` (seat-filtered) -> ``read() -> CountedHistory``."""
    history = CountedHistory(order, board, me, public_discards=public_discards)

    def read():
        history.update(fetch(history.cursor))
        return history

    return read


def _pending_own_discards(history: CountedHistory, view, counts: list[int]) -> list[dict]:
    """Per-card discard events for cards our seat already chose in this discard decision (``counts``: the
    hand sizes before them).

    ``Bridge._discard`` asks the policy once per card on a game where its earlier choices are applied;
    native observations at those steps carry our earlier per-card discard events.
    """
    if view.phase != 'discard':
        return []
    me = history.me
    held = history.own_hand()
    now = {r.value: view.players[me].resources[r] for r in RESOURCES}
    gone = {r: held[r] - now[r] for r in held}
    if any(n < 0 for n in gone.values()):
        raise CountingError(f'own hand {now} exceeds the counted hand {held}')
    out, counts = [], list(counts)
    for resource, n in sorted(gone.items()):
        for _ in range(n):
            counts[me] -= 1
            delta = [{} for _ in range(4)]
            delta[me] = {resource: -1}
            out.append(dict(seat=me, action=dict(type='discard'), resource_deltas=delta, turn=history.turn,
                            phase='openhex', counts=list(counts), public_points=[0] * 4, winner=None,
                            turn_owner=me))
    return out


def counted_events(history: CountedHistory, view) -> tuple[dict, ...]:
    """The counted history for ``view`` (the reconstructed observation), verified against it."""
    sizes = [p.resource_count for p in view.players]
    mine = {r.value: view.players[history.me].resources[r] for r in RESOURCES}
    if view.phase == 'discard':
        events, hand = _discard_events(history, view, sizes)
    else:
        events = history.frozen_tuple()
        hand = history._frozen_hand
    counts = events[-1]['counts'] if events else [0] * 4
    if list(counts) != sizes:
        raise CountingError(f'counted hand sizes {counts} differ from the view {sizes}')
    if hand != mine:
        raise CountingError(f'counted own hand {hand} differs from the view {mine}')
    return events


def _discard_events(history: CountedHistory, view, sizes: list[int]) -> tuple[tuple[dict, ...], dict[str, int]]:
    """(the history at a discard decision with our pending discards appended, our hand folded from it)."""
    events = history.frozen_events()
    # Another debtor's discard the state predates (module docstring): the history at the state ends before it
    while (events and events[-1]['seat'] != history.me and events[-1]['action']['type'] == 'discard'
           and events[-1]['counts'][events[-1]['seat']] < sizes[events[-1]['seat']]):
        events.pop()
    events += _pending_own_discards(history, view, events[-1]['counts'] if events else [0] * 4)
    hand = {r.value: 0 for r in RESOURCES}
    for event in events:
        for key, n in (event.get('resource_deltas') or NO_DELTAS)[history.me].items():
            hand[key] += n
    return tuple(events), hand


def public_debts(state: dict, me: str) -> dict[int, int]:
    """Engine seat -> cards still owed, for every seat in the public ``pendingAction`` of a discard.

    Reads only ``turnOrder`` and ``pendingAction.players`` (public); empty outside a discard.
    """
    pending = state.get('pendingAction') or {}
    if pending.get('type') != 'discardResources':
        return {}
    order = list(state['turnOrder'])
    if me not in order:
        raise CountingError(f'{me} is not seated in {order}')
    return {order.index(color): int(n) for color, n in (pending.get('players') or {}).items() if int(n) > 0}


def discard_debts(view, me: int, debts: dict[int, int]) -> dict[int, int]:
    """Native-ordered ``discard_remaining`` at our discard decision: ours (from the view) first, then the
    other public debtors in seat order. Our own debt in ``view`` is what is still owed after the cards this
    decision already chose, so it may be below the public figure but never above it."""
    own = view.discard_remaining.get(me)
    if not own:
        raise CountingError(f'discard view without a debt for seat {me}: {view.discard_remaining}')
    if own > debts.get(me, 0):
        raise CountingError(f'own debt {own} exceeds the public debt {debts.get(me)}')
    return {me: own, **{s: n for s, n in sorted(debts.items()) if s != me}}


def counted_view(view, history: CountedHistory, debts: dict[int, int] | None = None):
    """``view`` with its ``openhex_hands`` snapshot replaced by the counted per-viewer history; at a discard
    decision with ``debts`` (``public_debts``), also with every seat's public discard debt."""
    out = replace(view, events=counted_events(history, view))
    if debts is not None and view.phase == 'discard':
        out = replace(out, discard_remaining=discard_debts(view, history.me, debts))
    return out


__all__ = ['CountedHistory', 'CountingError', 'counted_events', 'counted_view', 'discard_debts', 'public_debts',
           'reader']
