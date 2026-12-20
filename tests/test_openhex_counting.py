"""OpenHex public-event card counting: native parity on matched boards, and the hidden-information boundary."""
import copy
from pathlib import Path
import random
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from catan_ai.card_planner import resource_estimates  # noqa: E402
from catan_ai.engine import Game, RESOURCES  # noqa: E402
from catan_ai.observation import Observation  # noqa: E402
from tools.openhex.client import REFERENCE, LocalTable, hidden_info  # noqa: E402
from tools.openhex.counting import CountedHistory, counted_view, reader  # noqa: E402
from tools.openhex.decide import Bridge  # noqa: E402
from tools.openhex.state import DEV_CARDS, reconstruct  # noqa: E402

needs_openhex = pytest.mark.skipif(not (REFERENCE / 'openhex/engine.py').exists(), reason='needs local OpenHex')
SEEDS = [172, *range(306, 323)]


def _choices(native, knights=False):
    """Random trajectory moves the harness can mirror on both engines (no player trades; knights opt-in)."""
    out = []
    for a in native.actions:
        if a['type'] == 'offer_trade':
            continue
        if a['type'] == 'play_development' and a['card'] == 'knight' and not knights:
            continue
        if a['type'] == 'play_development' and a['card'] == 'year_of_plenty' and len(a['resources']) != 2:
            continue
        out.append(a)
    return out


class Matched:
    """A native Game and an OpenHex LocalTable on the same board, driven by the same moves."""

    def __init__(self, seed, knights=False, public_discards=False):
        self.knights, self.public_discards = knights, public_discards
        self.table = LocalTable(seed)
        self.board = self.table.static_board()['board']
        self.colors = self.table.colors
        self.reads = [reader(self.table.client(c).get_events, self.colors, self.board, c,
                             public_discards=public_discards) for c in self.colors]
        self.table.client(self.colors[0]).enable_events()
        self.game = Game.new(self.colors, seed, public_discards=public_discards)
        self.rng = random.Random(seed)
        self.bridge = Bridge()
        self.started = False

    def raw(self, start):
        return self.table._events[start:]

    def shell(self, seat):
        shell, view, ctx = reconstruct(self.table.view(self.colors[seat])['state'], self.colors[seat], self.board)
        if not self.started:
            self.game.board, self.game.robber_tile = shell.board, shell.robber_tile
            self.started = True
        return shell, view, ctx

    def submit(self, seat, action, shell, ctx):
        """Mirror ``action`` (engine) on OpenHex; False when OpenHex refuses it (nothing applied)."""
        game, color = self.game, self.colors[seat]
        if action['type'] == 'discard':
            wire = {'type': 'discardResources', 'resources': action['wire']}
        elif action['type'] == 'play_development' and action['card'] == 'knight':
            return self._knight(seat, action, ctx)
        else:
            wire = self.bridge._translate(action, shell, None, seat, ctx)['action']
        start = len(self.table._events)
        if not self.table.submit(color, wire)['success']:
            return False
        events = self.raw(start)
        if action['type'] == 'discard':
            for resource in action['cards']:
                game.apply(seat, {'type': 'discard', 'resource': resource})
            return True
        if action['type'] == 'roll':
            rolled, = [e for e in events if e['type'] == 'diceRolled']
            rolls = iter([rolled['die1'], rolled['die2']])
            game.rng.randint = lambda a, b, rolls=rolls: next(rolls)
        if action['type'] == 'steal':
            stolen = [e for e in events if e['type'] == 'resourceStolen']
            if stolen:
                from tools.openhex.board import RESOURCE
                name = RESOURCE[stolen[0]['resource']].value
                game.rng.choice = lambda cards, name=name: next(c for c in cards if c.value == name)
        if action['type'] == 'buy_development':
            bought, = [e for e in events if e['type'] == 'devCardBought']
            game.deck[-1] = DEV_CARDS[bought['card']]
        game.apply(seat, action)
        return True

    def _knight(self, seat, action, ctx):
        """``playKnight`` carries the robber hex: mirror the knight and a random robber move together."""
        from tools.openhex.board import point
        probe = self.game.clone()
        probe.apply(seat, action)
        moves = [a for a in probe.legal_actions(seat) if a['type'] == 'move_robber'] if probe.winner is None else []
        self.rng.shuffle(moves)
        for move in moves or [None]:
            wire = {'type': 'playKnight'}
            if move is not None:
                wire['hex'] = point(ctx['board_map'].tile_to_hex[move['tile']])
            if self.table.submit(self.colors[seat], wire)['success']:
                self.game.apply(seat, action)
                if move is not None and self.game.winner is None:
                    self.game.apply(seat, move)
                return True
        return False

    def step(self):
        """One mirrored move; returns (seat, native observation, reconstructed view) before it."""
        game = self.game
        seat = game.current
        native = Observation.from_game(game, seat)
        shell, view, ctx = self.shell(seat)
        if game.phase == 'discard':
            hand = dict(game.players[seat].resources)
            cards = []
            for _ in range(game.discard_remaining[seat]):
                r = self.rng.choice([r for r in RESOURCES for _ in range(hand[r])])
                hand[r] -= 1
                cards.append(r.value)
            from tools.openhex.board import RESOURCE_NAME
            from catan_ai.engine import Resource
            if self.public_discards:
                # The counted stream emits one seat's discarded cards in OpenHex-name order; public deltas make
                # the fold order visible to other seats, so native discards the same cards in that order.
                cards.sort(key=lambda c: RESOURCE_NAME[Resource(c)])
            wire = {}
            for c in cards:
                wire[RESOURCE_NAME[Resource(c)]] = wire.get(RESOURCE_NAME[Resource(c)], 0) + 1
            assert self.submit(seat, {'type': 'discard', 'cards': cards, 'wire': wire}, shell, ctx)
            return seat, native, view
        options = _choices(native, self.knights)
        if game.phase == 'actions':
            # Bias toward ending the turn so games advance through many rolls.
            ends = [a for a in options if a['type'] == 'end_turn']
            options = ends * 3 + options
        self.rng.shuffle(options)
        for action in options:
            if self.submit(seat, action, shell, ctx):
                return seat, native, view
        raise AssertionError(f'no mirrored move at {game.phase}')


def _check_all_seats(m):
    for s in range(4):
        history = m.reads[s]()
        native = Observation.from_game(m.game, s)
        assert [e['action'] for e in history.events] == [e['action'] for e in native.events]
        assert [e['counts'] for e in history.events] == [list(e['counts']) for e in native.events]
        assert resource_estimates(history.events) == resource_estimates(native.events), s


@needs_openhex
@pytest.mark.parametrize('seed', SEEDS)
def test_counted_estimates_equal_native(seed):
    """Every seat's counted history folds to exactly the native ``resource_estimates`` after every move."""
    m = Matched(seed)
    kinds = set()
    for _ in range(400):
        if m.game.winner is not None:
            break
        seat, native, view = m.step()
        kinds.update(e['action']['type'] for e in native.events)
        _check_all_seats(m)
        if m.game.winner is None:
            seat = m.game.current
            _, view, _ = m.shell(seat)
            counted = counted_view(view, m.reads[seat]())
            assert resource_estimates(counted.events) == resource_estimates(Observation.from_game(m.game, seat).events)
    assert {'roll', 'build_settlement', 'build_road', 'steal', 'discard', 'bank_trade'} <= kinds or seed != 172


def _policies(name, seed):
    if name == 'planner_hybrid_158k':
        from catan_ai import hybrid_serving as hs
        if not all((hs.CHECKPOINTS / f'{s}.npz').exists() for s in ('u158',)):
            pytest.skip('needs local release weights')
        return [hs.make_hybrid(hs.PRIMARY, random.Random(seed + i)) for i in range(4)]
    from catan_ai.bots import make_policy
    return [make_policy(name, seed + i) for i in range(4)]


@needs_openhex
@pytest.mark.parametrize('policy', ['planner_pv2_tiles_va_t9', 'planner_hybrid_158k', 'planner_hybrid_158k_d12'])
def test_counted_decisions_match_native(policy):
    """Fixed trajectories: the counted bridge chooses what native play chooses; the snapshot often does not."""
    pytest.importorskip('torch')
    try:
        _policies(policy, 0)
    except (OSError, ValueError, ImportError) as exc:
        pytest.skip(f'{policy} unavailable: {exc}')
    total = counted_match = snapshot_match = 0
    residual = []
    for seed in SEEDS:
        m = Matched(seed)
        arms = {k: _policies(policy, seed) for k in ('native', 'counted', 'snapshot')}
        for _ in range(160):
            if m.game.winner is not None:
                break
            seat = m.game.current
            if m.game.phase == 'actions':
                native = Observation.from_game(m.game, seat)
                _, view, _ = m.shell(seat)
                counted = counted_view(view, m.reads[seat]())
                want = arms['native'][seat].choose(native, seat)
                got = arms['counted'][seat].choose(counted, seat)
                old = arms['snapshot'][seat].choose(view, seat)
                total += 1
                counted_match += got == want
                snapshot_match += old == want
                if got != want:
                    residual.append((seed, m.game.turn, want, got))
            m.step()
    print('DECISIONS', policy, 'counted', counted_match, 'snapshot', snapshot_match, 'of', total, residual[:5])
    assert total >= 77
    assert counted_match == total, residual[:5]



# -- development plays and multi-player discards (Codex #172 comment 7673475407) -------------------------

def _plays(view):
    return [e['action'].get('card') for e in view.events if e['action']['type'] == 'play_development']


@needs_openhex
def test_dev_plays_of_each_type_and_deck_availability_match_native():
    """With knights mirrored too, the counted history carries every public play like native does: the deck
    count the planners read (purchases < 25) and ``purchase_scoring.deck_prior`` (full deck minus our cards
    and public plays) equal native at every decision. The pinned snapshot has the same purchase count but no
    plays, so its deck prior is wrong once anyone has played a card (the #353 gap)."""
    from catan_ai.purchase_scoring import deck_prior
    played, snapshot_wrong, decisions = set(), 0, 0
    for seed in SEEDS:
        m = Matched(seed, knights=True)
        for _ in range(400):
            if m.game.winner is not None:
                break
            seat = m.game.current
            native = Observation.from_game(m.game, seat)
            _, view, _ = m.shell(seat)
            counted = counted_view(view, m.reads[seat]())
            buys = [sum(e['action']['type'] == 'buy_development' for e in v.events) for v in (native, counted, view)]
            assert buys[0] == buys[1] == buys[2]
            assert _plays(counted) == _plays(native)
            assert deck_prior(counted, seat) == deck_prior(native, seat)
            assert [(p.knights, p.development_count) for p in view.players] == \
                [(p.knights, p.development_count) for p in native.players]
            assert view.largest_army_holder == native.largest_army_holder
            snapshot_wrong += deck_prior(view, seat) != deck_prior(native, seat)
            played.update(_plays(native))
            decisions += 1
            m.step()
            _check_all_seats(m)
    assert played == {'knight', 'road_building', 'monopoly', 'year_of_plenty'}, played
    assert snapshot_wrong > 0
    print('PLAYS', decisions, 'decisions; snapshot deck prior wrong at', snapshot_wrong)


@needs_openhex
def test_discard_debts_of_every_seat_match_native():
    """At every discard decision the counted view lists every seat's outstanding discard exactly as native
    ``discard_remaining`` does (same seats, amounts and order), from the public ``pendingAction`` only; the
    pinned reconstruction lists only ours."""
    from tools.openhex.counting import public_debts
    total = several = pinned_wrong = 0
    for seed in SEEDS:
        m = Matched(seed, knights=True)
        for _ in range(400):
            if m.game.winner is not None:
                break
            seat = m.game.current
            if m.game.phase == 'discard':
                native = Observation.from_game(m.game, seat)
                color = m.colors[seat]
                _, view, _ = m.shell(seat)
                debts = public_debts(m.table.view(color)['state'], color)
                counted = counted_view(view, m.reads[seat](), debts)
                assert list(counted.discard_remaining.items()) == list(native.discard_remaining.items())
                assert view.discard_remaining == {seat: native.discard_remaining[seat]}
                total += 1
                several += len(native.discard_remaining) > 1
                pinned_wrong += view.discard_remaining != native.discard_remaining
            m.step()
    assert several >= 10 and pinned_wrong == several
    print('DISCARDS', total, 'decisions;', several, 'with several debtors')


class _Recorder:
    def __init__(self):
        self.debts = []

    def choose(self, view, seat):
        self.debts.append(dict(view.discard_remaining))
        return view.actions[0]


@needs_openhex
def test_counted_bridge_discard_sees_every_public_debt():
    """End to end through ``CountedBridge.decide``: every per-card discard step of a several-debtor 7 sees
    the other seats' public debts and our own debt shrinking card by card."""
    from tools.openhex.decide_counted import CountedBridge
    for seed in SEEDS:
        m = Matched(seed)
        for _ in range(400):
            if m.game.winner is not None:
                break
            if m.game.phase == 'discard' and len(m.game.discard_remaining) > 1:
                seat = m.game.current
                color = m.colors[seat]
                others = {s: n for s, n in m.game.discard_remaining.items() if s != seat}
                owed = m.game.discard_remaining[seat]
                recorder = _Recorder()
                source = (m.table.client(color).get_events, m.colors, m.board, color)
                bridge = CountedBridge(factory=lambda _seed, r=recorder: r, events_for=lambda _g, s=source: s)
                reply = bridge.decide(m.table.view(color)['state'], color, m.board, game_id='g')
                assert reply['card_counting'].get('events') and 'fallback' not in reply['card_counting']
                assert recorder.debts == [{seat: owed - i, **others} for i in range(owed)]
                return
            m.step()
    pytest.fail('no several-debtor discard in the seed block')


def _discard_all(m, seat):
    """Submit ``seat``'s whole owed discard on the OpenHex table only (another debtor acting concurrently)."""
    from tools.openhex.board import RESOURCE_NAME
    hand, wire = dict(m.game.players[seat].resources), {}
    for _ in range(m.game.discard_remaining[seat]):
        r = next(r for r in RESOURCES if hand[r] > 0)
        hand[r] -= 1
        wire[RESOURCE_NAME[r]] = wire.get(RESOURCE_NAME[r], 0) + 1
    assert m.table.submit(m.colors[seat], {'type': 'discardResources', 'resources': wire})['success']


@needs_openhex
def test_discard_counted_from_a_state_that_predates_another_debtors_discard():
    """R14 ladder ``7488e74d560b461b``: another debtor discards between our state read and our event read.
    The counted view must be the one at the state (no ``CountingError`` fallback), on every per-card step."""
    from tools.openhex.counting import public_debts
    from tools.openhex.decide_counted import CountedBridge
    for seed in SEEDS:
        m = Matched(seed)
        for _ in range(400):
            if m.game.winner is not None:
                break
            if m.game.phase == 'discard' and len(m.game.discard_remaining) > 1:
                seat = m.game.current
                color = m.colors[seat]
                state = m.table.view(color)['state']
                _, view, _ = m.shell(seat)
                before = counted_view(view, m.reads[seat](), public_debts(state, color))
                others = [s for s in m.game.discard_remaining if s != seat]
                for other in others:
                    _discard_all(m, other)
                after = counted_view(view, m.reads[seat](), public_debts(state, color))
                assert len(m.reads[seat]().events) > len(before.events)   # the stream ran ahead of the state
                assert after.events == before.events and after.discard_remaining == before.discard_remaining

                recorder = _Recorder()
                source = (m.table.client(color).get_events, m.colors, m.board, color)
                bridge = CountedBridge(factory=lambda _seed, r=recorder: r, events_for=lambda _g, s=source: s)
                reply = bridge.decide(state, color, m.board, game_id='g')
                assert 'fallback' not in reply['card_counting'], reply['card_counting']
                owed = m.game.discard_remaining[seat]
                debts = {s: m.game.discard_remaining[s] for s in others}
                assert recorder.debts == [{seat: owed - i, **debts} for i in range(owed)]
                return
            m.step()
    pytest.fail('no several-debtor discard in the seed block')


def test_stale_discard_trim_keeps_every_other_mismatch_an_error():
    """Only other seats' discards past the view are dropped; any other disagreement still raises."""
    from tools.openhex.counting import CountingError, counted_events

    class P:
        def __init__(self, n):
            self.resource_count, self.resources = n, {r: 0 for r in RESOURCES}

    class V:
        phase = 'discard'
        players = [P(0), P(8), P(0), P(0)]

    h = _bare_history(me=0, counts=(0, 8, 0, 0))
    h.events.append(dict(seat=1, action=dict(type='roll'), resource_deltas=[{}] * 4, counts=[0, 8, 0, 0]))
    h.consume({'type': 'resourcesDiscarded', 'player': 'b', 'resources': {'brick': 4}})

    def sizes(view):
        return counted_events(h, view)[-1]['counts']
    assert sizes(V) == [0, 8, 0, 0]                 # the state predates b's discard: dropped
    V.players = [P(0), P(4), P(0), P(0)]
    assert sizes(V) == [0, 4, 0, 0]                 # the state has it: kept
    V.players = [P(0), P(9), P(0), P(0)]            # more cards than the stream ever had
    with pytest.raises(CountingError):
        counted_events(h, V)
    V.phase, V.players = 'actions', [P(0), P(8), P(0), P(0)]   # outside a discard nothing is dropped
    with pytest.raises(CountingError):
        counted_events(h, V)


def test_public_debts_read_only_the_pending_discard():
    from tools.openhex.counting import CountingError, discard_debts, public_debts
    state = {'turnOrder': ['a', 'b', 'c', 'd'], 'pendingAction': {'type': 'discardResources',
                                                                  'players': {'d': 5, 'b': 4}}}
    assert public_debts(state, 'b') == {3: 5, 1: 4}
    assert public_debts({**state, 'pendingAction': {'type': 'moveRobber'}}, 'b') == {}
    assert public_debts({**state, 'pendingAction': None}, 'b') == {}

    class View:
        discard_remaining = {1: 3}
    assert list(discard_debts(View, 1, {3: 5, 1: 4}).items()) == [(1, 3), (3, 5)]
    View.discard_remaining = {1: 5}
    with pytest.raises(CountingError):
        discard_debts(View, 1, {3: 5, 1: 4})

# -- boundary ---------------------------------------------------------------------------------------------


def _play_raw(seed, steps=300):
    m = Matched(seed)
    for _ in range(steps):
        if m.game.winner is not None:
            break
        m.step()
    return m


def _history(raw, order, board, me, public_discards=False):
    history = CountedHistory(order, board, me, public_discards=public_discards)
    filt = hidden_info().filter_event_for_player
    from openhex.json_codec import convert_event_field_names
    history.update([{'seq': i, 'event': convert_event_field_names(filt(copy.deepcopy(e), me))}
                    for i, e in enumerate(raw)])
    return history.events


def _perturb(raw, me):
    """Change only what ``me`` must not learn: other seats' steals among themselves, their discard cards and
    their drawn development cards."""
    out = copy.deepcopy(raw)
    names = ['wood', 'brick', 'sheep', 'wheat', 'ore']
    changed = 0
    for e in out:
        if e['type'] == 'resourceStolen' and me not in (e['player'], e['target']):
            e['resource'] = names[(names.index(e['resource']) + 1) % 5]
            changed += 1
        elif e['type'] == 'resourcesDiscarded' and e['player'] != me:
            n = sum(e['resources'].values())
            e['resources'] = {'ore': n}
            changed += 1
        elif e['type'] == 'devCardBought' and e['player'] != me:
            e['card'] = 'monopoly' if e['card'] != 'monopoly' else 'knight'
            changed += 1
    return out, changed


@needs_openhex
@pytest.mark.parametrize('seed', [172, 306, 309])
def test_counted_view_ignores_hidden_information(seed):
    m = _play_raw(seed)
    raw = m.table._events
    total = 0
    for me in m.colors:
        perturbed, changed = _perturb(raw, me)
        total += changed
        assert _history(perturbed, m.colors, m.board, me) == _history(raw, m.colors, m.board, me)
    assert total > 0
    # Opponent hands in the state never reach the counted view either.
    seat = m.game.current
    color = m.colors[seat]
    state = m.table.view(color)['state']
    _, view, _ = reconstruct(state, color, m.board)
    history = m.reads[seat]()
    leaked = copy.deepcopy(state)
    for p in leaked['players']:
        if p['color'] != color:
            p['hand'] = {'ore': p['handSize']}
            p['devCards'] = {'monopoly': 5}
    _, leaked_view, _ = reconstruct(leaked, color, m.board)
    assert counted_view(leaked_view, history).events == counted_view(view, history).events


def test_hidden_steal_and_discard_carry_no_resource_deltas():
    """Unit check without OpenHex: other seats' steals and discards fold like native (no deltas)."""
    history = _bare_history()
    history.consume({'type': 'resourceStolen', 'player': 'b', 'target': 'c'})
    history.consume({'type': 'resourcesDiscarded', 'player': 'd', 'resources': {'ore': 2}})
    history.consume({'type': 'resourceStolen', 'player': 'b', 'target': 'a', 'resource': 'ore'})
    history.consume({'type': 'resourcesDiscarded', 'player': 'a', 'resources': {'ore': 1}})
    kinds = [(e['action']['type'], 'resource_deltas' in e) for e in history.events]
    assert kinds == [('steal', False), ('discard', False), ('discard', False), ('steal', True), ('discard', True)]
    assert history.events[-1]['counts'] == [1, 5, 2, 1]


def _bare_history(me=0, counts=(3, 3, 3, 3)):
    from tools.openhex.state import Seats
    history = CountedHistory.__new__(CountedHistory)
    history.events, history.counts, history.turn = [], list(counts), 0
    history.seats, history.me = Seats(['a', 'b', 'c', 'd']), me
    history.dice, history.accepted, history.counters, history.cursor, history.mapping = True, {}, set(), -1, None
    return history


def test_player_trade_and_monopoly_deltas_are_public():
    history = _bare_history(me=3)
    history.consume({'type': 'tradeProposed', 'player': 'a', 'tradeId': 1, 'offering': {'wood': 2},
                     'requesting': {'ore': 1}})
    history.consume({'type': 'tradeAccepted', 'player': 'b', 'tradeId': 1})
    history.consume({'type': 'tradeExecuted', 'player': 'a', 'partner': 'b', 'tradeId': 1,
                     'offering': {'wood': 2}, 'requesting': {'ore': 1}})
    history.consume({'type': 'monopolyPlayed', 'player': 'c', 'resource': 'ore', 'collected': {'b': 2}})
    settle, monopoly = history.events[-2:]
    assert settle['action'] == {'type': 'settle', 'partner': 1}
    assert settle['resource_deltas'] == [{'lumber': -2, 'ore': 1}, {'lumber': 2, 'ore': -1}, {}, {}]
    assert monopoly['resource_deltas'] == [{}, {'ore': -2}, {'ore': 2}, {}]
    assert monopoly['counts'] == [2, 2, 5, 3]
    # The reference table omits ``collected`` when nobody held the resource (seen in a Release 13 arena smoke).
    history.consume({'type': 'monopolyPlayed', 'player': 'c', 'resource': 'ore'})
    assert history.events[-1]['counts'] == [2, 2, 5, 3]
    assert not any(history.events[-1]['resource_deltas'][i] for i in (0, 1, 3))


class _Inner:
    diagnostics = {'identity': 'inner'}

    def __init__(self):
        self.seen = []

    def choose(self, view, seat):
        self.seen.append(view.events)
        return {'type': 'end_turn'}


def test_counted_policy_passes_native_views_through():
    from tools.openhex.decide_counted import CountedPolicy
    inner = _Inner()
    policy = CountedPolicy(inner, read=lambda: pytest.fail('must not read the stream'))
    game = Game.new(['a', 'b', 'c', 'd'], 3)
    view = Observation.from_game(game, game.current)
    policy.choose(view, game.current)
    assert inner.seen == [view.events] and policy.last is None and policy.diagnostics == {'identity': 'inner'}


@needs_openhex
def test_counted_arena_seat_plays_a_healthy_game():
    """The arena plugin seat (no arena change) counts cards at every decision, strictly, on a full game."""
    pytest.importorskip('numpy')
    from tools.openhex import arena
    try:
        from catan_ai.bots import make_policy
        make_policy('planner_pv2_tiles_va_t9', 0)
    except (OSError, ValueError, ImportError) as exc:
        pytest.skip(f'served policy unavailable: {exc}')
    spec = 'plugin:tools.openhex.decide_counted:make_seat:checkpoints/value_tiles_va_t9'
    row, think = arena.play_game(172, 1, [spec, 'native:random', 'native:random', 'native:random'], max_actions=1500)
    assert row['healthy'] and row['crash'] is None, row
    counted = row['diagnostics'][1]
    assert counted and all('events' in d['card_counting'] for d in counted)
    assert any(d['decision'] == 'discard' for d in counted) or len(counted) > 20


def test_release13_stem_runs_release13():
    """The R13 arena stem selects planner_hybrid_158k, and that stem is the one hybrid_serving pins for it."""
    from catan_ai import hybrid_serving as hs
    from tools.openhex.decide_counted import STEM_POLICIES
    stem = 'checkpoints/u158'
    assert STEM_POLICIES[stem] == hs.PRIMARY
    assert f'checkpoints/{hs.RELEASES[hs.PRIMARY][0]}' == stem


class _SnapshotView:
    """The minimal reconstructed-OpenHex view ``is_snapshot`` recognizes."""
    events = ({'action': {'type': 'openhex_hands'}},)


@pytest.mark.parametrize('exc', [RuntimeError('GET events: HTTP 404 {"secret": "payload"}'),
                                 OSError('connection reset: raw server text'),
                                 ValueError('bad json: raw server text'),
                                 KeyError('events')])
def test_non_strict_read_failure_falls_back_once_with_a_sanitized_reason(exc):
    """A failed stream read (as ``LadderClient._ok`` raises) falls back to the pinned snapshot: the inner policy
    sees the original snapshot exactly once and the reply records only the exception class."""
    from tools.openhex.decide_counted import CountedPolicy

    def read():
        raise exc
    inner, view = _Inner(), _SnapshotView()
    policy = CountedPolicy(inner, read, strict=False)
    policy.choose(view, 0)
    assert inner.seen == [view.events]
    assert policy.last == {'identity': 'openhex-card-counting-v2', 'fallback': type(exc).__name__}


@pytest.mark.parametrize('exc', [RuntimeError('GET events: HTTP 404'), OSError('reset'), ValueError('bad')])
def test_strict_read_failure_still_raises(exc):
    from tools.openhex.decide_counted import CountedPolicy

    def read():
        raise exc
    inner = _Inner()
    with pytest.raises(type(exc)):
        CountedPolicy(inner, read).choose(_SnapshotView(), 0)
    assert inner.seen == []


@needs_openhex
def test_discard_fallback_then_success_keeps_the_fallback_for_the_reply():
    """A discard asks once per card. A read failure on the first card and success on later cards leaves the
    reply marked as a fallback (counted once); the next decide resets it."""
    from tools.openhex.decide_counted import CountedBridge
    for seed in SEEDS:
        m = Matched(seed)
        for _ in range(400):
            if m.game.winner is not None:
                break
            seat = m.game.current
            if m.game.phase == 'discard' and m.game.discard_remaining.get(seat, 0) >= 2:
                color = m.colors[seat]
                owed = m.game.discard_remaining[seat]
                recorder = _Recorder()
                source = (m.table.client(color).get_events, m.colors, m.board, color)
                bridge = CountedBridge(factory=lambda _seed, r=recorder: r, events_for=lambda _g, s=source: s,
                                       strict=False)
                policy = bridge.policy_for('g')
                good, calls = policy.read, []

                def flaky(good=good, calls=calls):
                    calls.append(1)
                    if len(calls) == 1:
                        raise RuntimeError('GET events: HTTP 503 raw body')
                    return good()
                policy.read = flaky
                state = m.table.view(color)['state']
                reply = bridge.decide(state, color, m.board, game_id='g')
                assert len(calls) == owed and len(recorder.debts) == owed
                assert recorder.debts[0] == {seat: owed}   # the pinned snapshot: our debt only
                assert reply['card_counting'] == {'identity': 'openhex-card-counting-v2', 'fallback': 'RuntimeError'}
                assert bridge.counting_fallbacks == 1
                again = bridge.decide(state, color, m.board, game_id='g')
                assert again['card_counting'].get('events') and 'fallback' not in again['card_counting']
                assert bridge.counting_fallbacks == 1
                return
            m.step()
    pytest.fail('no discard of two or more cards in the seed block')


def test_plain_replay_refuses_a_counted_recording(tmp_path, monkeypatch):
    """Plain ``--replay`` of a recording whose meta says card_counting fails closed before any bridge is built."""
    import json
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
    import openhex_daemon
    from tools.openhex.decide_counted import IDENTITY
    built = []
    monkeypatch.setattr(openhex_daemon, 'Bridge', lambda *a, **k: built.append(1))
    monkeypatch.setattr(openhex_daemon, 'replay', lambda *a, **k: pytest.fail('must not replay'))
    (tmp_path / 'meta.json').write_text(json.dumps({'policy': 'planner_hybrid_158k', 'seed': 0,
                                                    'card_counting': IDENTITY}))
    with pytest.raises(SystemExit) as exit_info:
        openhex_daemon.main(['--replay', str(tmp_path)])
    assert exit_info.value.code == 2 and built == []
    # control: the same recording without the counted identity still replays on the baseline bridge
    (tmp_path / 'meta.json').write_text(json.dumps({'policy': 'planner_hybrid_158k', 'seed': 0}))
    monkeypatch.setattr(openhex_daemon, 'replay', lambda *a, **k: {'ok': True})
    assert openhex_daemon.main(['--replay', str(tmp_path)]) == 0 and built == [1]


# -- public discards (OpenHex rule; native ``Game.public_discards``) ----------------------------------------


@needs_openhex
@pytest.mark.parametrize('seed', SEEDS[:6])
def test_public_discard_counting_equals_native(seed):
    """Under the OpenHex rule every seat's counted history folds to the native public-discard estimates."""
    m = Matched(seed, public_discards=True)
    public = 0
    for _ in range(400):
        if m.game.winner is not None:
            break
        m.step()
        _check_all_seats(m)
        for s in range(4):
            public += sum(1 for e in m.reads[s]().events if e['action']['type'] == 'discard'
                          and e['seat'] != s and 'resource_deltas' in e)
    assert public or seed != SEEDS[0]


@needs_openhex
@pytest.mark.parametrize('seed', [172, 306, 309])
def test_public_discards_reveal_only_discards(seed):
    """With public discards on, other seats' discarded cards reach the counted view; their steals among
    themselves and their drawn development cards still do not."""
    m = _play_raw(seed)
    raw = m.table._events
    discards = 0
    for me in m.colors:
        perturbed, _ = _perturb(raw, me)
        hidden_only = copy.deepcopy(perturbed)
        for event, original in zip(hidden_only, raw):
            if event['type'] == 'resourcesDiscarded':
                event['resources'] = copy.deepcopy(original['resources'])
        on = _history(raw, m.colors, m.board, me, public_discards=True)
        assert _history(hidden_only, m.colors, m.board, me, public_discards=True) == on
        if any(e['type'] == 'resourcesDiscarded' and e['player'] != me for e in raw):
            discards += 1
            assert _history(perturbed, m.colors, m.board, me, public_discards=True) != on
    assert discards


def test_public_discards_flag_annotates_every_seats_discard():
    history = _bare_history()
    history.public_discards = True
    history.consume({'type': 'resourceStolen', 'player': 'b', 'target': 'c'})
    history.consume({'type': 'resourcesDiscarded', 'player': 'd', 'resources': {'ore': 1, 'wood': 1}})
    kinds = [(e['action']['type'], e.get('resource_deltas')) for e in history.events]
    assert kinds == [('steal', None), ('discard', [{}, {}, {}, {'ore': -1}]),
                     ('discard', [{}, {}, {}, {'lumber': -1}])]
    assert history.events[-1]['counts'] == [3, 4, 2, 1]
    assert CountedHistory.public_discards is False   # the native default


def test_public_discards_seat_reports_its_own_identity():
    from tools.openhex.decide_counted import IDENTITY, PUBLIC_DISCARDS_IDENTITY, CountedBridge
    off = CountedBridge(events_for=lambda game_id: None, factory=lambda seed: object())
    on = CountedBridge(events_for=lambda game_id: None, factory=lambda seed: object(), public_discards=True)
    assert off.policy_for('g').identity == IDENTITY
    assert on.policy_for('g').identity == PUBLIC_DISCARDS_IDENTITY != IDENTITY
