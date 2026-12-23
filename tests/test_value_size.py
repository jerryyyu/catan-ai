"""value_size: the shortened forward equals tiles_v3's net, the root order holds out c02v's validation games, and a
stopped run resumes to exactly the uninterrupted result."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

np = pytest.importorskip('numpy')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import value_size as vs  # noqa: E402


def test_order_holds_out_validation_games(tmp_path):
    vs.make_order(SimpleNamespace(dir=tmp_path, runs=str(tmp_path), receipt=None))
    order = json.loads((tmp_path / 'order.json').read_text())
    train = {tuple(s[:2]) for s in order['train']}
    assert len(train) == len(order['train'])
    for folder, split, per, held in vs.roots().values():
        mine = sorted(int(s[1][-4:]) for s in train if s[0] == folder)
        n = split['train'][1]
        assert mine == list(range(len(mine)))                      # a prefix of the root
        assert (n - held) - per < len(mine) * per <= n - held      # no shard with a validation game, none dropped
    assert not train & {tuple(s[:2]) for s in order['val'] + order['test']}
    assert all(s[1].startswith('test-') for s in order['test'])


@pytest.mark.parametrize('size', ['S', 'M', 'L'])
def test_forward_equals_the_full_net(size):
    torch = pytest.importorskip('torch')
    torch.manual_seed(1)
    net = vs.make_net(torch, size).eval()
    x = torch.randn(8, 1797)
    with torch.no_grad():
        assert torch.allclose(net(x)[0], net.net(x), atol=2e-6)


def _shards(root, folder, stems, aux):
    rng = np.random.default_rng(len(folder))
    (root / folder).mkdir(parents=True)
    ic = vs.int_columns()
    for stem in stems:
        n = 1500
        x = rng.random((n, 1797)).astype(np.float16)
        x[:, ic] = rng.integers(0, 2, (n, int(ic.sum())))
        a = {'x': x, 'y': rng.integers(0, 2, n).astype(np.uint8), 'game': np.arange(n)}
        if aux:
            a |= {'final_vp': rng.integers(2, 10, (n, 4)).astype(np.uint8), 'rank': rng.integers(1, 5, n).astype(np.uint8)}
        np.savez(root / folder / f'{stem}.npz', **a)


def test_resume_is_exact(tmp_path, monkeypatch):
    torch = pytest.importorskip('torch')
    stems = [f's{i}' for i in range(8)]
    _shards(tmp_path, 'new', stems, True)
    _shards(tmp_path, 'old', stems, False)
    std = tmp_path / 'std.npz'
    np.savez(std, mean=np.zeros(1797, np.float32), sd=np.ones(1797, np.float32))
    monkeypatch.setattr(vs, 'BATCH', 512)
    monkeypatch.setitem(vs.SIZES, 'S', {'d': 16, 'heads': 2, 'mlp': 16, 'layers': 2})
    monkeypatch.setattr(vs, 'free_gb', lambda: 99.)

    class Local:                                                   # the feed without worker processes
        def __init__(self, args, shards):
            self.args, self.shards = args, shards
            self.pool = SimpleNamespace(terminate=lambda: None)

        def __iter__(self):
            k = self.args.group
            for i in range(0, len(self.shards), k):
                parts = [vs.load_shard(vs.shard_path(self.args, *s)) for s in self.shards[i:i + k]]
                yield [np.concatenate([p[j] for p in parts]) for j in range(5)]
    monkeypatch.setattr(vs, 'Feed', Local)
    orig = np.random.default_rng

    class Small:
        def choice(self, n, k, replace):
            return orig(0).choice(n, 200, replace=False)
    order = {'train': [['new' if i % 2 else 'old', s] for i, s in enumerate(stems)], 'val': [['new', 's7'], ['new', 's6']]}
    out = {}
    for work in ('whole', 'split'):
        d = tmp_path / work
        d.mkdir()
        (d / 'order.json').write_text(json.dumps(order))
        a = SimpleNamespace(dir=d, name='r', runs=str(tmp_path), rows=512 * 18, nets=['S:0.001'], seed=0, group=2, micro=256,
                            save_groups=1, min_free_gb=1., low='stop', standardization=std, device='cpu', workers=0, marks=6)
        with monkeypatch.context() as m:
            m.setattr(np.random, 'default_rng', lambda *_: Small())
            if work == 'split':
                calls = {'n': 0}
                real = vs.os.replace

                def stop_after_save(src, dst, real=real, calls=calls):
                    real(src, dst)
                    if not calls['n']:
                        calls['n'] = 1
                        raise KeyboardInterrupt
                m.setattr(vs.os, 'replace', stop_after_save)
                with pytest.raises(KeyboardInterrupt):
                    vs.train(a)
            vs.train(a)
        out[work] = torch.load(d / 'runs/r/S_0.001.pt', weights_only=False)['state']
    assert all(torch.equal(out['whole'][k], out['split'][k]) for k in out['whole'])


def test_report_refuses_other_labels_and_check_refuses_other_recipes(tmp_path):
    std = tmp_path / 'std.npz'
    std.write_bytes(b'x')
    (tmp_path / 'order.json').write_text('{}')
    a = SimpleNamespace(dir=tmp_path, name='r', rows=8, nets=['S:0.001'], seed=0, group=2, micro=4, standardization=std,
                        reference=tmp_path / 'ref.npz')
    out = tmp_path / 'runs/r'
    out.mkdir(parents=True)
    with pytest.raises(SystemExit) as e:
        vs.check(a)
    assert e.value.code == 3
    (out / 'S_0.001.pt').write_bytes(b'net')
    files = {'S_0.001.pt': vs.sha(out / 'S_0.001.pt')}
    vs.write_json(out / 'DONE.json', {**vs.recipe(a), 'files': files})
    with pytest.raises(SystemExit) as e:
        vs.check(a)
    assert e.value.code == 4
    lab = {'y': np.asarray([0, 1, 0, 1]), 'game': np.asarray([1, 1, 2, 2]), 'turn': np.asarray([5, 25, 45, 65]),
           'lineup': np.ones(4, int), 'bot': np.zeros(4, int)}
    z = np.asarray([-1., 1., -1., 1.])
    meta = {'order': vs.sha(tmp_path / 'order.json'), 'rows': 'r1'}
    np.savez(out / 'scores.npz', meta=json.dumps({**meta, 'files': files}), **lab, **{'net:S_0.001': z, 'net:L_0.001': 2 * z})
    np.savez(a.reference, meta=json.dumps({**meta, 'files': {}}), **lab, **{'net:c02v': z})
    vs.check(a)
    vs.report(a)
    gain = json.loads((out / 'report.json').read_text())['gain']
    assert gain['L_0.001 over S']['all']['gain'] > 0
    np.savez(a.reference, meta=json.dumps({**meta, 'files': {}}), **{**lab, 'y': 1 - lab['y']}, **{'net:c02v': z})
    with pytest.raises(SystemExit, match='other rows or labels'):
        vs.report(a)
    a.seed = 1
    with pytest.raises(SystemExit, match='another recipe'):
        vs.check(a)


def test_rates_are_the_search_choice_and_half(tmp_path, capsys):
    f = tmp_path / 's.json'
    f.write_text(json.dumps({'val': {'S:0.0007': .3, 'S:0.0014': .2, 'M:0.0014': .2, 'M:0.0028': .1, 'L:0.0007': .1}}))
    vs.rates(SimpleNamespace(search=f))
    assert capsys.readouterr().out.split() == ['S:0.0014', 'S:0.0007', 'M:0.0028', 'M:0.0014', 'L:0.0007', 'L:0.00035']
