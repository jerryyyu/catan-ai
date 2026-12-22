"""The u158 ablation arms on Release 21 (scripts/r21_u158_ablation.py): each changes one of u158's two jobs only.

No weights: arms and arena routing. Cython + local weights: both jobs on u158 replays Release 21; on the same positions
the no-nudge arm sees Release 21's exact menu with a zero prior, and the head-proposes arm sees Release 21's exact
first-move prior with another beam; the sealed identities; float32 / float64 parity."""
import json
import os
from pathlib import Path
import random
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from scripts import r21_u158_ablation as ab  # noqa: E402

STEM = ab.STEM
SPECS = {f: f'plugin:scripts.r21_u158_ablation:{f}:{STEM}' for f in ab.ARMS}
SEED = 28990000   # outside the declared block


def test_each_arm_changes_exactly_one_job_of_release_21():
    from scripts import openhex_daemon, vpto_head_beam as hb
    assert ab.ARMS == {'make_r21_no_nudge_seat': ('u158', 'none'), 'make_r21_head_proposes_seat': ('head', 'u158')}
    for beam, prior in ab.ARMS.values():
        assert (beam != 'u158') + (prior != 'u158') == 1
    assert hb.ARMS['make_r20_head_noprior_seat'] == ('head', 'none')   # combo arm D: both at once
    assert (openhex_daemon.LADDER_VALUE_SWAP['r21'], openhex_daemon.LADDER_CLOSER_ARM['r21']) == (STEM, ab.CLOSER_ARM)


def test_arena_routes_the_ablation_seats(monkeypatch):
    from scripts import openhex_arena as oa
    assert set(oa.ABLATION_FACTORIES) == set(ab.ARMS)
    for factory, (beam, prior) in ab.ARMS.items():
        spec = SPECS[factory]
        assert oa._fast_v3(spec) and oa._ablation(spec) == {'beam': beam, 'prior': prior}
        assert oa._head_beam(spec) is None and oa._closer_arm(spec) is None and oa._swap_seat(spec)[0] == STEM
        seen = []
        monkeypatch.setattr(ab, 'traces', lambda *a, seen=seen, **k: seen.append((a, k)) or ['t'])
        monkeypatch.setattr(ab, 'make_ablation_planner', lambda stem, rng, seen=seen, **k: seen.append((stem, k)))
        assert oa._traces(spec, 5, 1, 'float64') == ['t']
        oa._attested(spec)
        assert seen == [((STEM, 5, 1, 'float64'), {'beam': beam, 'prior': prior}), (STEM, {'beam': beam, 'prior': prior})]
    monkeypatch.undo()
    with pytest.raises(oa.AdmissionRefused):
        oa._swap_seat(f'plugin:scripts.r21_u158_ablation:make_r21_x_seat:{STEM}')
    with pytest.raises(oa.AdmissionRefused, match='Release 21'):
        oa._swap_seat('plugin:scripts.r21_u158_ablation:make_r21_no_nudge_seat:checkpoints/value-c01vms')


def _native_ready():
    import importlib.util
    from scripts import vpto_head_prior as hp
    return (os.environ.get('CATAN_ENGINE') == 'cython' and importlib.util.find_spec('torch') is not None
            and all((hp.ROOT / rel).exists() for rel in hp.PINS)
            and all((ROOT / f'checkpoints/{n}.npz').exists() for n in ('value-c01vm', 'u158', 'value_tiles_va_p1')))


native = pytest.mark.skipif(not _native_ready(), reason='needs Cython, torch, c01h, value-c01vm, u158 and P1')


@native
def test_both_jobs_on_u158_replays_release_21():
    from scripts import r20_closer_dc as cd
    assert ab.traces(STEM, SEED, 2, 'float64', 'u158', 'u158') == cd.traces(STEM, SEED, 2, 'float64', 'C')


@native
def test_each_arm_differs_from_release_21_in_its_one_job_on_the_same_positions():
    """Release 21 plays; at each of its action decisions both arms and an unchanged twin rank the same view."""
    from scripts.vpto_head_beam import AbsentU158
    arms = {'twin': ('u158', 'u158'), 'no_nudge': ab.ARMS['make_r21_no_nudge_seat'],
            'head': ab.ARMS['make_r21_head_proposes_seat']}
    n = {'picks': 0, 'nudged': 0, 'head_nudged': 0, 'menu': 0, 'pick_no_nudge': 0, 'pick_head': 0}

    def on_decision(obs, seat, action):
        if obs.phase != 'actions' or n['picks'] >= 150:
            return
        rec = {}
        for name in arms:
            bot = bots[name]
            bot.hb_record = {}
            bot.net.bind(obs)
            bot._pick(obs, seat)
            rec[name] = json.loads(json.dumps(bot.hb_record))
        if 'menu' not in rec['twin']:
            return
        n['picks'] += 1
        assert rec['no_nudge']['menu'] == rec['twin']['menu']   # u158 still proposes the same plans
        if 'prior' in rec['twin']:
            n['nudged'] += 1
            a, b = rec['twin']['prior'], rec['no_nudge']['prior']
            assert a['moves'] == b['moves'] and set(b['scores']) == {0.0}
            if 'prior' in rec['head']:
                h = rec['head']['prior']
                n['head_nudged'] += 1
                assert h['moves'] == a['moves']
                assert h['scores'] == pytest.approx(a['scores'], abs=1e-5)   # u158's nudge, unchanged
        base = rec['twin']['menu'][0]   # the production menu before the beam's plans
        assert rec['head']['menu'][0] == base and rec['head']['menu'][1][:base] == rec['twin']['menu'][1][:base]
        n['menu'] += rec['head']['menu'] != rec['twin']['menu']
        n['pick_no_nudge'] += rec['no_nudge']['pick'] != rec['twin']['pick']
        n['pick_head'] += rec['head']['pick'] != rec['twin']['pick']

    bots = {k: ab.make_ablation_planner(STEM, random.Random(3), 'float64', beam=b, prior=p)
            for k, (b, p) in arms.items()}
    assert not any(isinstance(b.model, AbsentU158) for b in bots.values())   # u158 is loaded in every arm
    ab.play(STEM, SEED + 1, 'float64', 'u158', 'u158', on_decision)
    print(n)
    assert n['picks'] >= 50 and n['head_nudged'] > 0 and n['menu'] > 0 and n['pick_no_nudge'] > 0, n


@native
def test_identities_and_release_21_flags():
    from scripts import r20_closer_dc as cd
    r21 = cd.make_closer_planner(STEM, random.Random(1), 'float64', 'C').admission_identity()
    for beam, prior in ab.ARMS.values():
        bot = ab.make_ablation_planner(STEM, random.Random(1), 'float64', beam=beam, prior=prior)
        ident = bot.admission_identity()
        assert ident['closer_dc'] == r21['closer_dc'] and type(bot).__mro__[1] is cd.CloserDCMixin
        hb = ident['head_beam']
        assert (hb['beam'], hb['prior'], hb['u158_loaded']) == (beam, prior, True)
        assert (hb['search_head'] is None) == (beam == 'u158')
        assert {k: v for k, v in ident.items() if k in r21} == r21


@native
@pytest.mark.parametrize('factory', sorted(ab.ARMS))
def test_float32_and_float64_play_the_same_game(factory):
    from scripts.value_swap_seat import native_kernel_v3
    if native_kernel_v3() is None:
        pytest.skip('v3 Accelerate kernel not active')
    assert ab.traces(STEM, SEED + 2, 1, 'float64', *ab.ARMS[factory]) == ab.traces(STEM, SEED + 2, 1, 'float32',
                                                                                    *ab.ARMS[factory])
