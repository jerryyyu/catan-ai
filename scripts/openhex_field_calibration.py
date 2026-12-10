"""Run the declared OpenHex arena-field calibration and seal its receipt.

    uv run --group native --with numpy python scripts/cython_run.py -- uv run --group native --with numpy \\
        python scripts/openhex_field_calibration.py --declaration experiments/openhex-arena-field-calibration.json \\
        --out runs/openhex-arena-field-calibration --workers 6

Each active field of the declaration (``kind: openhex-arena-field-calibration``) becomes one arena matchup: the
declared candidate against the field's three opponents on the declared seed block, every seed in all four
rotations. The derived arena config is written once to ``<out>/arena-config.json`` and each field runs through
``scripts/openhex_arena.py --matchup <field>`` into ``<out>/fields/<field>/`` (a field whose receipt already
exists from an earlier, interrupted launch of the same config is verified and reused, never replayed). The
calibration receipt ``<out>/calibration.json`` then gives per field T9's mechanism means next to the ladder
targets, its win share with the Wilson 95% interval, health, elapsed time, the distance to the ladder target
vector and PASS / FAIL / INVALID under the declared rule, and the selected field.

Fails closed: the declaration must be committed and unmodified (its commit is recorded), the receipt is
published exclusively (exit 3 if it exists), and a field's arena run that fails leaves no calibration receipt.
Every ``ours:`` seat is loaded once before any game and its ``admission_identity()`` recorded; a declaration with
``strict: true`` sets ``CATAN_ARENA_STRICT=1`` for the run, so a policy missing a declared component (an A switch's
pinned clone) refuses to start instead of falling back. After the games, every A-switch seat of every game must
show its clone loaded and zero fallback answers, or the field is refused (``a_switch`` in the receipt).
Exit 0 when every field ran healthy (whatever the verdicts), 1 on any unhealthy game, 2 on a refused declaration
or receipt.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from scripts.artifact_guard import publish, refuse_existing  # noqa: E402
from tools.openhex.arena import (STRICT_ENV, PairingRefused, parse_seat, row_healthy,  # noqa: E402
                                 source_revision, validate_config, verify_inventory, wilson)

KIND = 'openhex-arena-field-calibration'
SCHEMA = 'openhex-field-calibration-v1'
T9_KEYS = ('settlements_built', 'cities', 'production_per_round', 'offers_proposed', 'offers_executed',
           'bank_trades', 'cards_discarded', 'production_rank')
WINNER_KEYS = T9_KEYS[:-1]
TIE_DISTANCE = 0.05


class Refused(ValueError):
    pass


# ------------------------------------------------------------------------------------------------- declaration
def validate_declaration(decl: dict) -> list[dict]:
    """The declaration's active fields; refuses anything the calibration rule depends on being absent."""
    if decl.get('kind') != KIND:
        raise Refused(f'declaration kind must be {KIND!r}')
    if decl.get('status') != 'ready':
        raise Refused(f'declaration status {decl.get("status")!r} is not ready')
    fields = decl.get('fields') or []
    names = [f.get('name') for f in fields]
    if not names or len(set(names)) != len(names) or not all(names):
        raise Refused('fields need unique names')
    for f in fields:
        if f.get('status') not in ('active', 'deferred'):
            raise Refused(f'field {f["name"]}: status must be active or deferred')
    active = [f for f in fields if f['status'] == 'active']
    if not active:
        raise Refused('no active field')
    rule = decl.get('pass_rule') or {}
    for key in ('win_share_wilson95_upper_lt', 't9_settlements_built_mean_le', 't9_production_rank_mean_ge'):
        if not isinstance(rule.get(key), (int, float)):
            raise Refused(f'pass_rule.{key} missing')
    targets = decl.get('ladder_targets') or {}
    if set(targets.get('t9') or {}) != set(T9_KEYS) or set(targets.get('winner') or {}) != set(WINNER_KEYS):
        raise Refused('ladder_targets must give every t9 and winner measure')
    if any(not v for v in [*targets['t9'].values(), *targets['winner'].values()]):
        raise Refused('ladder targets must be non-zero (the distance normalises by them)')
    if decl.get('rotations', 4) != 4 or decl['seeds'][1] * 4 != decl.get('games_per_field'):
        raise Refused('games_per_field must equal seeds x 4 rotations')
    validate_config(arena_config(decl, 'declaration.json', '0' * 64))
    return active


def arena_config(decl: dict, path: str, sha: str) -> dict:
    """The arena config the declared active fields run as (deterministic in the declaration)."""
    return {
        'kind': 'openhex-arena', 'name': decl['name'], 'status': 'ready',
        'derived_from': {'declaration': path, 'declaration_sha256': sha},
        'seeds': decl['seeds'], 'max_actions': decl['max_actions'], 'ladder_config': decl['ladder_config'],
        'matchups': [{'name': f['name'], 'candidate': decl['candidate'], 'opponents': f['opponents']}
                     for f in decl['fields'] if f['status'] == 'active'],
        'analysis': decl['analysis'],
    }


def admit_policies(decl: dict) -> dict:
    """Load every ``ours:`` seat of the candidate and the active fields once, before any game, and record what it
    loaded (``admission_identity()`` where a policy has one: switches, clone status and pins). Refuses a policy
    that does not load or whose declared component is missing (e.g. an A switch without its pinned clone)."""
    from catan_ai.bots import make_policy
    specs = sorted({spec for f in decl['fields'] if f['status'] == 'active'
                    for spec in [decl['candidate'], *f['opponents']] if parse_seat(spec)['kind'] == 'ours'})
    out = {}
    for spec in specs:
        try:
            policy = make_policy(parse_seat(spec)['policy'], 0)
            ident = getattr(policy, 'admission_identity', None)
            out[spec] = dict(ident()) if callable(ident) else {'identity': None}
        except (OSError, ValueError) as exc:
            raise Refused(f'{spec}: {exc}') from exc
    return out


def a_switch_audit(rows: list[dict], name: str) -> dict:
    """Every our-seat in ``rows`` whose policy has the A switch must have loaded its pinned clone and answered
    every offer with it (no fallback); returns the counts, refuses otherwise."""
    seats = loaded = accept_clone = accept_fallback = 0
    pins = set()
    for r in rows:
        for ident, stats in zip(r.get('policy_identity') or [], r.get('policy_stats') or []):
            if not ident or ('error' not in ident and 'A' not in str(ident.get('switches', ''))):
                continue   # an identity that failed (a declared component missing) counts as an unloaded seat
            seats += 1
            if ident.get('clone_status') == 'loaded' and ident.get('clone_npz_sha256'):
                loaded += 1
                pins.add(ident['clone_npz_sha256'])
            accept_clone += (stats or {}).get('accept_clone', 0)
            accept_fallback += (stats or {}).get('accept_fallback', 0)
    if loaded != seats or accept_fallback:
        raise Refused(f'{name}: A-switch seats {seats}, clone loaded in {loaded}, fallback answers {accept_fallback}')
    return {'seats': seats, 'clone_loaded': loaded, 'clone_npz_sha256': sorted(pins), 'accept_clone': accept_clone,
            'accept_fallback': accept_fallback}


def committed(path: Path) -> str:
    """The commit that last touched ``path``; refuses an untracked or locally modified declaration."""
    try:
        rel = str(path.resolve().relative_to(ROOT))
    except ValueError as exc:
        raise Refused(f'{path} is outside the repository') from exc
    tracked = subprocess.run(['git', 'ls-files', '--error-unmatch', rel], cwd=ROOT, capture_output=True)
    dirty = subprocess.run(['git', 'status', '--porcelain', '--', rel], cwd=ROOT, capture_output=True,
                           text=True).stdout.strip()
    if tracked.returncode or dirty:
        raise Refused(f'{rel} must be committed and unmodified before any calibration game')
    return subprocess.run(['git', 'log', '-1', '--format=%H', '--', rel], cwd=ROOT, capture_output=True,
                          text=True).stdout.strip()


# ------------------------------------------------------------------------------------------------- analysis
def _mean(values):
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), 4) if values else None


def field_stats(receipt: dict, decl: dict, name: str) -> dict:
    """T9 and winner mechanism means, win share, health, distance and verdict of one field receipt."""
    try:
        rows = verify_inventory(receipt, name)
    except PairingRefused as exc:
        raise Refused(str(exc)) from exc
    if receipt['matchup']['candidate'] != decl['candidate']:
        raise Refused(f'{name}: candidate {receipt["matchup"]["candidate"]} is not the declared one')
    if any('mechanism' not in r for r in rows):
        raise Refused(f'{name}: rows without mechanism statistics')
    a_switch = a_switch_audit(rows, name)
    games = len(rows)
    unhealthy = sum(1 for r in rows if not row_healthy(r))
    wins = sum(1 for r in rows if r['candidate_won'])
    t9 = {k: _mean(r['mechanism'][k][r['candidate_position']] for r in rows) for k in T9_KEYS}
    t9_lost = {k: _mean(r['mechanism'][k][r['candidate_position']] for r in rows if not r['candidate_won'])
               for k in T9_KEYS}
    t9_won = {k: _mean(r['mechanism'][k][r['candidate_position']] for r in rows if r['candidate_won'])
              for k in T9_KEYS}
    lost = [r for r in rows if not r['candidate_won'] and r['winner_position'] is not None]
    winner = {k: _mean(r['mechanism'][k][r['winner_position']] for r in lost) for k in WINNER_KEYS}
    targets = decl['ladder_targets']
    errors = [((t9[k] - targets['t9'][k]) / targets['t9'][k]) for k in T9_KEYS if t9[k] is not None]
    errors += [((winner[k] - targets['winner'][k]) / targets['winner'][k]) for k in WINNER_KEYS
               if winner[k] is not None]
    distance = round(math.sqrt(sum(e * e for e in errors) / len(errors)), 4) if errors else None
    ci = wilson(wins, games)
    rule = decl['pass_rule']
    legs = {
        'win_share_wilson95_upper': {'value': ci[1], 'bar': f'< {rule["win_share_wilson95_upper_lt"]}',
                                     'pass': ci[1] < rule['win_share_wilson95_upper_lt']},
        't9_settlements_built_mean': {'value': t9['settlements_built'],
                                      'bar': f'<= {rule["t9_settlements_built_mean_le"]}',
                                      'pass': t9['settlements_built'] is not None
                                      and t9['settlements_built'] <= rule['t9_settlements_built_mean_le']},
        't9_production_rank_mean': {'value': t9['production_rank'],
                                    'bar': f'>= {rule["t9_production_rank_mean_ge"]}',
                                    'pass': t9['production_rank'] is not None
                                    and t9['production_rank'] >= rule['t9_production_rank_mean_ge']},
    }
    verdict = 'INVALID' if unhealthy else ('PASS' if all(leg['pass'] for leg in legs.values()) else 'FAIL')
    return {
        'opponents': receipt['matchup']['opponents'], 'games': games, 'verdict': verdict, 'legs': legs,
        'win_share': round(wins / games, 4), 'wins': wins, 'wilson95': ci,
        'wins_by_position': receipt['candidate']['wins_by_position'],
        'opponent_wins_by_slot': receipt['opponent_wins_by_slot'],
        'health': {'unhealthy': unhealthy, 'truncated': receipt['truncated'], 'crashes': receipt['crashes'],
                   'rejected_actions': receipt['rejected_actions'], 'bridge_errors': receipt['bridge_errors'],
                   'fallbacks': receipt['fallbacks'], 'defaults': receipt['defaults']},
        'a_switch': a_switch,
        'pieces_consistent': all(r['mechanism']['pieces_consistent'] for r in rows),
        't9': t9, 't9_when_lost': t9_lost, 't9_when_won': t9_won,
        'winner_when_t9_lost': winner, 'winner_games': len(lost),
        'ladder_t9': targets['t9'], 'ladder_winner': targets['winner'], 'distance': distance,
        'elapsed_s': receipt['elapsed_s'], 'seconds_per_game': round(receipt['elapsed_s'] / games, 4),
        'mean_turns': receipt['mean_turns'], 'think_ms_ours': receipt['think_ms_ours'],
        'receipt_source': receipt['source'], 'engine_backend': receipt['engine_backend'],
    }


def select(fields: dict) -> dict:
    """The passing field closest to the ladder targets; within ``TIE_DISTANCE`` the cheaper (s/game) one."""
    passing = {n: f for n, f in fields.items() if f['verdict'] == 'PASS'}
    if not passing:
        return {'field': None, 'reason': 'no field passes; recorded as the result, nothing is tuned afterwards'}
    best = min(f['distance'] for f in passing.values())
    tied = sorted((f['seconds_per_game'], n) for n, f in passing.items() if f['distance'] - best <= TIE_DISTANCE)
    name = tied[0][1]
    return {'field': name, 'passing': sorted(passing), 'tied_within': TIE_DISTANCE, 'tied': [n for _, n in tied],
            'reason': f'{name}: passing, distance {passing[name]["distance"]} '
                      f'(smallest {best}; ties within {TIE_DISTANCE} go to the cheaper field)'}


# ------------------------------------------------------------------------------------------------- run
def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, indent=2) + '\n'
    publish(path, lambda tmp: Path(tmp).write_text(text))


def run(declaration: Path, out: Path, workers: int, *, check_committed: bool = True,
        arena_python: str = sys.executable) -> int:
    raw = declaration.read_bytes()
    decl, sha = json.loads(raw), hashlib.sha256(raw).hexdigest()
    active = validate_declaration(decl)
    declaration_commit = committed(declaration) if check_committed else None
    receipt_path = out / 'calibration.json'
    refuse_existing(receipt_path)
    if decl.get('strict'):
        os.environ[STRICT_ENV] = '1'   # inherited by the arena run and its workers: no policy falls back
    admission = admit_policies(decl)
    config = arena_config(decl, str(declaration), sha)
    config_path = out / 'arena-config.json'
    text = json.dumps(config, indent=2) + '\n'
    if config_path.exists():
        if config_path.read_text() != text:
            raise Refused(f'{config_path} exists from a different declaration')
    else:
        _write(config_path, config)
    started = time.time()
    fields, runs = {}, {}
    healthy = True
    for f in active:
        field_dir = out / 'fields' / f['name']
        receipt_file = field_dir / f'{f["name"]}.json'
        if receipt_file.exists():
            runs[f['name']] = {'reused': True, 'rc': None}
        else:
            cmd = [arena_python, str(ROOT / 'scripts' / 'openhex_arena.py'), '--config', str(config_path),
                   '--out', str(field_dir), '--workers', str(workers), '--matchup', f['name'], '--quiet']
            t0 = time.time()
            rc = subprocess.run(cmd, cwd=ROOT).returncode
            runs[f['name']] = {'reused': False, 'rc': rc, 'wall_s': round(time.time() - t0, 1)}
            if rc not in (0, 1) or not receipt_file.exists():
                print(f'field {f["name"]}: arena run failed (rc {rc}); no calibration receipt', file=sys.stderr)
                return 2
        receipt = json.loads(receipt_file.read_text())
        if receipt['config_sha256'] != hashlib.sha256(config_path.read_bytes()).hexdigest():
            raise Refused(f'{receipt_file} was produced from a different arena config')
        fields[f['name']] = field_stats(receipt, decl, f['name'])
        healthy &= fields[f['name']]['health']['unhealthy'] == 0
        print(json.dumps({'field': f['name'], 'verdict': fields[f['name']]['verdict'],
                          'win_share': fields[f['name']]['win_share'], 'wilson95': fields[f['name']]['wilson95'],
                          'distance': fields[f['name']]['distance']}), file=sys.stderr, flush=True)
    result = {
        'kind': 'openhex-arena-field-calibration-receipt', 'schema': SCHEMA,
        'declaration': str(declaration), 'declaration_sha256': sha, 'declaration_commit': declaration_commit,
        'declaration_body': decl, 'arena_config': str(config_path),
        'arena_config_sha256': hashlib.sha256(config_path.read_bytes()).hexdigest(),
        'source': source_revision(), 'workers': workers, 'seeds': decl['seeds'],
        'deferred': [{'name': f['name'], 'note': f.get('note')} for f in decl['fields'] if f['status'] == 'deferred'],
        'strict': bool(decl.get('strict')), 'admission': admission, 'runs': runs, 'fields': fields, 'selection': select(fields), 'all_healthy': healthy,
        'elapsed_s': round(time.time() - started, 2),
        'consequence': decl.get('consequence'),
    }
    _write(receipt_path, result)
    print(json.dumps({'selection': result['selection'], 'verdicts': {n: f['verdict'] for n, f in fields.items()}},
                     indent=2))
    return 0 if healthy else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--declaration', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args(argv)
    try:
        return run(args.declaration, args.out, args.workers)
    except FileExistsError as exc:
        print(f'refused: {exc}', file=sys.stderr)
        return 3
    except Refused as exc:
        print(f'refused: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
