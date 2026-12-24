"""The playout network proposes instead of u158 (scripts/net_proposer.py): u158's file is never read, the plans are the beam's of the
offline test (#670), no hidden card reaches the network, and Release 24 is untouched."""
import json
import math
import os
from pathlib import Path
import random
import sys

import pytest

np = pytest.importorskip('numpy')
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts'), str(ROOT / 'tests')]
from scripts import lookahead as la, net_proposer as pr, r20_closer_dc as cd, two_nets as tn  # noqa: E402

ARM = 'R23_NO_U158'
NATIVE = os.environ.get('CATAN_ENGINE') == 'cython' and os.environ.get('CATAN_TILES_ACCEL') == '1'    # as a screen runs
ready = pytest.mark.skipif(not (NATIVE and la.NET.exists() and la.LIBRARY.exists() and pr.LIBRARY.exists() and all(
    (ROOT / f'checkpoints/{n}.npz').exists() for n in ('value-c02v', 'value-c02m', 'value_tiles_va_p1'))),
    reason='needs cython_run with CATAN_TILES_ACCEL=1, both libraries and the nets')


def seats(arm, seed, dtype='float32'):
    return [la.make_look_planner(la.STEM, random.Random(seed * 17 + i + 1), dtype, arm=arm) for i in range(4)]


def play(bots, seed, watch=None):
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    game, made = Game.new([f'value-swap-{i}' for i in range(4)], seed), []
    while game.winner is None and game.turn < 1000:
        s = game.current
        view = Observation.for_policy(game, s, bots[s])
        if watch:
            watch(game, bots[s], view)
        made.append(bots[s].choose(view, s))
        game.apply(s, made[-1])
    return made


def test_the_arms_differ_from_theirs_only_in_the_proposer():
    assert cd.WITHOUT_U158 == ('C03_NO_U158', 'R23_NO_U158') and not set(cd.WITHOUT_U158) & set(cd.WITHOUT_P1)
    assert tn.PAIRS['C03_NO_U158'] == tn.PAIRS['C03_ONE'] and tn.PAIRS[ARM] == tn.PAIRS['R23']
    for arm, other in (('C03_NO_U158', 'C03_ONE'), (ARM, 'R23')):
        assert cd.SEAT_STEMS[arm] == cd.SEAT_STEMS[other] and cd.ARMS[arm] == cd.ARMS[other]
        assert la.judge_of(arm) == (la.judge_of(other) if other != 'R23' else (la.STEM, la.JUDGE_SHA256))
    assert pr.sources() == pr.SOURCES_SHA256                # the entry is the pinned one, on Release 24's pinned playout sources


def test_log_scores_are_log_probabilities_and_unknown_moves_come_last():
    got = pr.log_scores([.30, .33, None, .27])
    assert math.isclose(sum(map(math.exp, got)), 1) and math.isclose(got[1] - got[0], .03 / pr.TEMPERATURE)
    assert sorted(range(4), key=got.__getitem__) == [2, 3, 0, 1] and pr.log_scores([None, None]) == [0., 0.]


@ready
def test_u158_is_never_read(tmp_path, monkeypatch):
    """Its file is not there at all: the seat is built and plays a whole game. A Release 24 seat cannot be built then."""
    from catan_ai import hybrid_serving as hs
    stem = hs.RELEASES[hs.PRIMARY][0]
    (tmp_path / f'{stem}.meta.json').write_bytes((hs.CHECKPOINTS / f'{stem}.meta.json').read_bytes())
    monkeypatch.setattr(hs, 'CHECKPOINTS', tmp_path)
    bots = seats(ARM, 8600)
    assert len(play(bots, 8600)) > 100 and sum(b.proposer_stats['asked'] for b in bots) > 50
    with pytest.raises(RuntimeError, match='u158 is not loaded'):
        _ = bots[0].model.policy_logits
    assert bots[0].admission_identity()['proposer']['u158_loaded'] is False
    with pytest.raises(ValueError, match='planner_hybrid_158k unavailable'):
        seats('R23', 8600)


@ready
def test_release_24_plays_its_sealed_game():
    """The first of the eight games sealed at the screen's admission (#670), move for move, with this module imported and used."""
    seats(ARM, 1)
    assert la.traces(la.STEM, 36034816, 1, 'float32', 'R23') == ['1b47ded8c801dac5a292c8209f64aaa7fc424db77a38c5f16d6baafa812b3e29']
    bot = seats('R23', 1)[0]
    assert 'proposer' not in bot.admission_identity() and pr.loaded(bot) and not hasattr(bot, 'proposer_stats')


@ready
def test_float32_and_float64_play_the_same_game():
    assert la.traces(la.STEM, 8601, 1, 'float32', ARM) == la.traces(la.STEM, 8601, 1, 'float64', ARM)


@ready
def test_the_plans_are_the_beams_over_the_networks_values(monkeypatch):
    """Every proposed plan is legal and is one more than Release 24's own list without u158; the scores rank by the values."""
    from scripts.joint_union import eligible
    more, asked = [], []
    picker = pr._picker()
    extend, scores = picker._extend, picker.scores

    def spy(self, view, base):
        out = extend(self, view, base)
        assert out[:len(base)] == base                      # nothing of the other plans is lost or moved
        assert all(p[0] in view.actions and eligible(p[0]) for p in out[len(base):])
        more.append(len(out) - len(base))
        return out

    def ask(self, view, moves, root):
        got = scores(self, view, moves, root)
        assert len(got) == len(moves) and math.isclose(sum(map(math.exp, got)), 1)
        asked.append(root)
        return got
    monkeypatch.setattr(picker, '_extend', spy)
    monkeypatch.setattr(picker, 'scores', ask)
    bots = seats(ARM, 8602)
    play(bots, 8602)
    assert sum(more) > 50 and any(asked) and not all(asked)     # at the root and further down
    stats = [b.proposer_stats for b in bots]
    assert not any(s['unknown'] or s['no_deal'] for s in stats)


@ready
def test_no_hidden_card_reaches_the_proposer():
    """Redeal what our seat cannot see: opponents' hands, their development cards and the deck. No plan and no choice may change."""
    from catan_ai.observation import Observation
    checked = []
    twins = seats(ARM, 8603)

    def watch(game, bot, view):
        if len(checked) >= 15 or view.phase != 'actions' or view.turn < 8 or view.turn % 3:
            return
        seat, other, rng = view.seat, game.clone(copy_events=True), random.Random(len(checked))
        rivals = [p for i, p in enumerate(other.players) if i != seat]
        cards = [r for p in rivals for r, n in p.resources.items() for _ in range(n)]
        rng.shuffle(cards)
        for p in rivals:
            n = sum(p.resources.values())
            take, cards = cards[:n], cards[n:]
            p.resources = {r: take.count(r) for r in p.resources}
        pool = [c for p in rivals for c, _ in p.development] + other.deck
        rng.shuffle(pool)
        for p in rivals:
            p.development = [(pool.pop(), t) for _, t in p.development]
        other.deck = pool
        found = []
        for g in (game, other):
            twin, plans = twins[seat], []
            v = Observation.for_policy(g, seat, twin)
            twin.net.bind(v)
            twin._pick_memo = None
            twin.last_offer_turn, twin._oh_turn, twin._oh_made = bot.last_offer_turn, bot._oh_turn, list(bot._oh_made)
            keep = twin._score_sequences
            twin._score_sequences = lambda a, s, seqs, *r, plans=plans, keep=keep, **k: plans.append(seqs) or keep(a, s, seqs, *r, **k)
            pick = twin._pick(v, seat)
            del twin._score_sequences
            found.append(json.dumps([plans, pick]))
        assert found[0] == found[1]
        checked.append(1)
    play(seats(ARM, 8603), 8603, watch)
    assert len(checked) == 15


def test_a_missing_or_other_library_is_refused(tmp_path, monkeypatch):
    pr.library.cache_clear()
    lib = tmp_path / 'libproposer.dylib'
    monkeypatch.setattr(pr, 'LIBRARY', lib)
    try:
        with pytest.raises(FileNotFoundError, match='build it with'):
            pr.library()
        lib.write_bytes(b'library')
        lib.with_suffix('.json').write_text(json.dumps({'sources': 'older', 'binary': la._sha(lib)}))
        with pytest.raises(ValueError, match='was not built from these sources'):
            pr.library()
        monkeypatch.setattr(pr, 'SOURCES_SHA256', 'another pin')
        with pytest.raises(ValueError, match='not the pinned proposer source'):
            pr.library()
    finally:
        pr.library.cache_clear()


@pytest.mark.parametrize('proposes', [True, False])
def test_the_game_record_counts_what_the_proposer_was_asked(monkeypatch, proposes):
    """A seat without u158 writes its counts at the end of a game. Release 24's record has nothing new."""
    from types import SimpleNamespace
    from tools.openhex import decide_counted
    bot = SimpleNamespace(look_stats={'decisions': 3}, cd_diagnostics=lambda: {'checks': 1})
    if proposes:
        bot.proposer_stats = {'asked': 7, 'no_deal': 1, 'unknown': 2}
    bridge = SimpleNamespace(diagnostics=[], end_game=lambda game_id: 'ended')
    monkeypatch.setattr(decide_counted, 'policy_seat', lambda *a, factory, **k: factory(5) and SimpleNamespace(bridge=bridge))
    seat = la.look_seat(None, 'red', 1, la.STEM, build_planner=lambda arg, rng: bot)
    assert seat.bridge.end_game('g') == 'ended'
    want = [{'decision': 'lookahead', 'lookahead': {'decisions': 3}}, {'decision': 'closer_dc', 'closer_dc': {'checks': 1}}]
    assert bridge.diagnostics == want + [{'decision': 'proposer', 'proposer': {'asked': 7, 'no_deal': 1, 'unknown': 2}}] * proposes
