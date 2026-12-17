"""Memory and throughput of the streaming trainers on synthetic roots in the producer's shard format.

Each phase runs in its own process so its peak RSS is its own:

* ``loader``: ``row_stream.scan`` + every group fill of one epoch (compact storage, no training) over a v3-width
  root (1,797 columns, 363 fractional): rows/s and peak RSS against ``--buffer-rows``;
* ``value``: ``value_arms.py --stream --require-all-rows`` for one epoch on a v2-width root (the tiles v2 net on
  main), on ``--device``: end-to-end rows/s, train-only rows/s, scan/load seconds and peak RSS;
* ``head``: ``search_head.py`` on search shards sized like the audit's estimate (~82 searched decisions and ~6.6
  afterstate rows per decision per game) on the value phase's trunk: feature rows/s, cached-epoch decisions/s, RSS.

    stream_bench.py --work /tmp/stream-bench --out /tmp/stream-bench/bench.json --device mps
"""
import argparse
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[1]


def peak_rss():
    import resource
    v = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return v if sys.platform == 'darwin' else v * 1024


def ensure(work, name, **kw):
    import stream_synth
    if not (work / f'{name}.decl.json').exists():
        t0 = time.monotonic()
        dirs, decl = stream_synth.write_root(work, name, **kw)
        print(json.dumps({'wrote': name, 'seconds': round(time.monotonic() - t0, 1)}), flush=True)
    hosts = kw.get('hosts', ('ultra',))
    dirs = [work / (name if len(hosts) == 1 else f'{name}-{h}') for h in hosts]
    return dirs, work / f'{name}.decl.json'


def value_cfg(work, name, dirs, decl, validation_games):
    cfg = json.loads((ROOT / 'experiments' / 'value-arms.json').read_text())
    cfg['roots'] = {name: {'shards': [str(d) for d in dirs], 'declaration': str(decl)}}
    cfg['selection'] = [name]
    cfg['storage'] = 'compact-u8f16'
    cfg['common'].update(validation_games=validation_games, epochs=1)
    cfg['arms'] = {'bench': {'data': [name]}}
    path = work / f'{name}.value.json'
    path.write_text(json.dumps(cfg))
    return cfg, path


def phase_loader(a):
    import numpy as np
    import row_stream as rs
    import value_arms as va
    import value_stream as vs
    cfg = json.loads(Path(a.cfg).read_text())
    names = ['v3w']
    roots = rs.bind_roots(cfg, '/', names, {})
    view = vs.row_view({})
    pre = vs.Prepass(cfg, names, view, compact=True, scratch=False)
    t0 = time.monotonic()
    plans, _ = rs.scan(cfg, roots, names, rs.Selection(), visit=pre, read_workers=a.read_workers)
    scan_s = time.monotonic() - t0
    rss_scan = peak_rss()
    int_cols = np.logical_and.reduce(list(pre.int_mask.values()))
    groups = rs.plan_epoch(plans, names, rs.group_count(plans, a.buffer_rows), 0, 0)
    t1, rows, biggest, xb = time.monotonic(), 0, 0, 0
    for g in groups:
        x, y, *_ = vs.fill_group(roots, g, view, int_cols, True, {'v3w': 0}, {'v3w': 1.}, a.read_workers)
        rows += len(y)
        biggest = max(biggest, len(y))
        xb = max(xb, x.nbytes)
        del x, y
    fill_s = time.monotonic() - t1
    sealed = sum(p.n for p in plans)
    print(json.dumps({'phase': 'loader', 'rows_sealed': sealed, 'fit_rows': rows, 'groups': len(groups),
                      'buffer_rows': a.buffer_rows, 'max_group_rows': biggest, 'max_group_x_bytes': xb,
                      'x_bytes_per_row': xb / max(1, biggest), 'integer_columns': int(int_cols.sum()),
                      'width': int(len(int_cols)), 'scan_s': scan_s, 'scan_rows_per_s': sealed / scan_s,
                      'fill_s': fill_s, 'fill_rows_per_s': rows / fill_s, 'peak_rss_after_scan': rss_scan,
                      'peak_rss': peak_rss(), 'read_workers': a.read_workers}))


def run_phase(args, *extra):
    cmd = [sys.executable, __file__, *extra]
    t0 = time.monotonic()
    out = subprocess.run(cmd, check=True, capture_output=True, text=True)
    lines = [ln for ln in out.stdout.splitlines() if ln.startswith('{')]
    return json.loads(lines[-1]), time.monotonic() - t0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--work', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', default='mps')
    p.add_argument('--shards', type=int, default=50)
    p.add_argument('--v3-shards', type=int, default=20)
    p.add_argument('--games-per-shard', type=int, default=1000)
    p.add_argument('--rows-per-game', type=int, default=70, help='70: stride 1 (35M rows / 500k games)')
    p.add_argument('--buffer-rows', type=int, default=1_000_000)
    p.add_argument('--read-workers', type=int, default=4)
    p.add_argument('--search-shards', type=int, default=4)
    p.add_argument('--search-decisions', type=int, default=82)
    p.add_argument('--phase', default=None)
    p.add_argument('--cfg', default=None)
    a = p.parse_args(argv)
    if a.phase == 'loader':
        return phase_loader(a)
    if a.phase == 'value':
        import value_arms as va
        r = va.main(['--config', a.cfg, '--arm', 'bench', '--runs', '/', '--out', str(a.work / 'value-run'),
                     '--device', a.device, '--stream', '--require-all-rows', '--buffer-rows', str(a.buffer_rows),
                     '--read-workers', str(a.read_workers)])
        s = r['stream']
        print(json.dumps({'phase': 'value', 'fit_rows': r['fit_rows'], 'val_rows': r['selection_val_rows'],
                          'groups': s['groups'], 'max_group_rows': s['max_group_rows'], 'scan_s': s['scan_s'],
                          'load_s': s['load_s'], 'train_s': s['train_s'], 'rows_per_s': s['rows_per_s'],
                          'train_rows_per_s': s['train_rows_per_s'], 'seconds': r['seconds'],
                          'peak_rss': r['peak_rss_bytes'], 'exactly_once': s['coverage'][0]['exactly_once'],
                          'per_root': s['rows'], 'device': r['device']}))
        return
    if a.phase == 'head':
        import search_head as sh
        head = {'arms': {'bench': {'trunk': 'frozen', 'recipe': {'epochs': 2, 'validation_games': a.games_per_shard}}}}
        hp = a.work / 'head.json'
        hp.write_text(json.dumps(head))
        r = sh.main(['--config', str(hp), '--arm', 'bench', '--search-records', a.cfg, '--trunk-run',
                     str(a.work / 'value-run'), '--out', str(a.work / 'head-run'), '--device', a.device,
                     '--shards-per-group', '2'])
        print(json.dumps({'phase': 'head', 'targets': r['targets'], 'feature_seconds': r['feature_seconds'],
                          'timing': r['timing'], 'seconds': r['seconds'], 'peak_rss': r['peak_rss_bytes'],
                          'coverage_ok': all(c['exactly_once'] for c in r['coverage']), 'history': r['history'],
                          }))
        return
    a.work.mkdir(parents=True, exist_ok=True)
    out = {'host': platform.node(), 'machine': platform.machine(), 'python': platform.python_version(),
           'args': {k: str(v) for k, v in vars(a).items()}}
    v3_dirs, v3_decl = ensure(a.work, 'v3w', train_games=a.v3_shards * a.games_per_shard, test_games=a.games_per_shard,
                              shard_games=a.games_per_shard, rows_per_game=a.rows_per_game, width=1797,
                              hosts=('ultra', 'mini'), frac=363, seed=1)
    _, v3_cfg = value_cfg(a.work, 'v3w', v3_dirs, v3_decl, a.games_per_shard)
    out['loader'], _ = run_phase(a, '--phase', 'loader', '--cfg', str(v3_cfg), '--work', str(a.work), '--out',
                                 str(a.out), '--buffer-rows', str(a.buffer_rows), '--read-workers', str(a.read_workers))
    print(json.dumps(out['loader']), flush=True)
    v2_dirs, v2_decl = ensure(a.work, 'v2', train_games=a.shards * a.games_per_shard, test_games=a.games_per_shard,
                              shard_games=a.games_per_shard, rows_per_game=a.rows_per_game, width=1324,
                              hosts=('ultra', 'mini'), frac=106, seed=2)
    _, v2_cfg = value_cfg(a.work, 'v2', v2_dirs, v2_decl, 5 * a.games_per_shard)
    if not (a.work / 'value-run' / 'bench.pt').exists():
        out['value'], _ = run_phase(a, '--phase', 'value', '--cfg', str(v2_cfg), '--work', str(a.work), '--out',
                                    str(a.out), '--device', a.device, '--buffer-rows', str(a.buffer_rows),
                                    '--read-workers', str(a.read_workers))
        print(json.dumps(out['value']), flush=True)
    s_dirs, _ = ensure(a.work, 'srch', train_games=a.search_shards * a.games_per_shard, test_games=a.games_per_shard,
                       shard_games=a.games_per_shard, rows_per_game=4, width=1324, hosts=('ultra',), seed=3,
                       search={'decisions_per_game': a.search_decisions, 'plans_per_decision': 5})
    if not (a.work / 'head-run' / 'bench.pt').exists():
        out['head'], _ = run_phase(a, '--phase', 'head', '--cfg', str(s_dirs[0]), '--work', str(a.work), '--out',
                                   str(a.out), '--device', a.device, '--games-per-shard', str(a.games_per_shard))
        print(json.dumps(out['head']), flush=True)
    a.out.write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
