"""Release 15 + finishing seat (``value_swap_seat.make_r15_fin_seat``, opt-in; experiments/finish-r15-dev.json).

* routing: the seat resolves to (t15c, FIN_BASE) for float32 qualification and attestation, like make_r15_seat;
* the built planner is the Release 15 planner with ``finish_r15.FinishMixin`` in front and nothing else changed;
* finishing off, it plays action for action as Release 15 in native self-play and in full arena games;
* finishing on, arena games are healthy (0 rejected actions) and it counts strictly with 0 fallbacks."""
from pathlib import Path
import random
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from scripts import finish_r15 as fr  # noqa: E402
from scripts import openhex_arena as cli  # noqa: E402
from scripts import value_swap_seat as seat  # noqa: E402
from tools.openhex.client import REFERENCE, LocalTable  # noqa: E402

T15C = 'checkpoints/value-t15c'
R15 = f'{cli.SWAP_MODULE}make_r15_seat:{T15C}'
FIN = f'{cli.SWAP_MODULE}make_r15_fin_seat:{T15C}'
CRL = 'plugin:tools.openhex.catanrl:make:openhex-v2-tight-batch'
GAMES = [(172, 0), (306, 2)]
FIELD = ['native:random', 'native:random', 'native:random']
needs_openhex = pytest.mark.skipif(not (REFERENCE / 'openhex/engine.py').exists(), reason='needs local OpenHex')


def test_fin_seat_routes_to_its_base(monkeypatch):
    assert cli._swap_seat(FIN) == (T15C, seat.FIN_BASE) and seat.FIN_BASE in seat.BASES
    got = []
    monkeypatch.setattr(seat, 'traces', lambda stem, s, g, d, base=None: got.append((stem, base)) or ['t'])
    assert cli._traces(FIN, 5, 1, 'float64') == ['t'] and got == [(T15C, seat.FIN_BASE)]
    built = []
    monkeypatch.setattr(seat, 'make_planner', lambda stem, rng, dtype=None, base=None: built.append((stem, base)))
    cli._attested(FIN)
    assert built == [(T15C, seat.FIN_BASE)]
    config = {'matchups': [{'candidate': FIN, 'opponents': [R15, CRL, CRL]}]}
    assert cli._swap_seats(config) == sorted([R15, FIN]) and cli._ours_policies(config) == []


def _local_weights():
    pytest.importorskip('numpy')
    pytest.importorskip('torch')
    for name in ('u158', 'value_tiles_va_t12s', 'value_tiles_va_p1', 'value-t15c'):
        if not (ROOT / f'checkpoints/{name}.npz').exists():
            pytest.skip(f'local {name}.npz not installed')


def test_fin_planner_is_r15_with_the_mixin_in_front():
    _local_weights()
    r15 = seat.make_planner(T15C, random.Random(7), base=seat.R14_BASE)
    fin = seat.make_planner(T15C, random.Random(7), base=seat.FIN_BASE)
    assert type(fin).__mro__[0].__name__ == 'Finish_' + type(r15).__name__ and type(fin).__mro__[1] is fr.FinishMixin
    assert type(fin).__mro__[2].__mro__[1:] == type(r15).__mro__[1:] and fin.FIN is True
    assert fin.cfg == r15.cfg and fin.model is r15.model and fin.joint_sha256 == r15.joint_sha256
    assert fin.net.meta['npz_sha256'] == r15.net.meta['npz_sha256'] == seat.PINS[T15C][1]
    assert fin.rng.getstate() == r15.rng.getstate()
    ident = fin.admission_identity()
    assert ident['value_arm'] == 't15c' and ident['finish'].startswith('exact>=7') and 'finish' not in \
        r15.admission_identity()


def test_fin_off_equals_r15_in_native_self_play(monkeypatch):
    _local_weights()
    want = seat.traces(T15C, 172, 2, 'float64', base=seat.R14_BASE)
    monkeypatch.setattr(fr, 'ENABLED', False)
    assert seat.traces(T15C, 172, 2, 'float64', base=seat.FIN_BASE) == want
    monkeypatch.setattr(fr, 'ENABLED', True)
    assert seat.traces(T15C, 172, 2, 'float64', base=seat.FIN_BASE) != want   # finishing changes these games


def _play(monkeypatch, spec, field=FIELD, games=GAMES):
    from tools.openhex import arena
    log = []
    submit = LocalTable.submit

    def recording(self, color, action):
        log.append((color, action))
        return submit(self, color, action)
    with monkeypatch.context() as m:
        m.setattr(LocalTable, 'submit', recording)
        rows = [arena.play_game(s, rotation, [spec, *field], max_actions=1500)[0] for s, rotation in games]
    for row in rows:
        assert row['healthy'] and row['crash'] is None and sum(row['rejected']) == 0, row
    return log, [(r['vp'], r['turns'], r['actions'], r['winner_position']) for r in rows], rows


@needs_openhex
def test_fin_off_equals_the_r15_seat(monkeypatch):
    _local_weights()
    want, want_rows, _ = _play(monkeypatch, R15)
    monkeypatch.setattr(fr, 'ENABLED', False)
    got, got_rows, _ = _play(monkeypatch, FIN)
    assert got_rows == want_rows and got == want


@needs_openhex
def test_fin_seat_is_healthy_and_counts_strictly(monkeypatch):
    _local_weights()
    _, _, rows = _play(monkeypatch, FIN)
    for row in rows:
        counted = row['diagnostics'][row['candidate_position']]
        assert counted and all('events' in d['card_counting'] for d in counted)
        assert row['reply_fallbacks'][row['candidate_position']] == 0
