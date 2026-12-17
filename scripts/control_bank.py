"""Shared control bank for paired OpenHex arena screens: build, seal, verify and look up banked control games.

    # seal a bank from sealed, merged control receipts of one exact control identity (no game is played):
    python scripts/control_bank.py build runs/control-bank/NAME.json --name NAME --max-screens 3 \\
        runs/A/crl-ctl.json runs/B/crl-ctl.json
    # verify a bank against the sha256 a declaration pins, and print its identity and seed coverage:
    python scripts/control_bank.py verify runs/control-bank/NAME.json SHA256
    # banked screens that pin this bank on every remote branch (git fetch first) or in one tree:
    python scripts/control_bank.py uses runs/control-bank/NAME.json [--tree .]
    # determinism pilot: replay a declared seed sample of the bank's control at this head (plays games):
    ... scripts/cython_run.py -- uv run --group native --with numpy python scripts/control_bank.py replay PILOT --out DIR

Design and statistics: ``docs/CONTROL_BANK.md``. A bank is a sealed JSON receipt (``status: DONE``,
``content_sha256`` over its canonical content) holding the per-game rows of one control matchup over a set of seeds
x 4 rotations, keyed by the control's exact identity (``control_identity``): the seat specs, every sealed seat
identity (artifact pins, model and value hashes, catanrl release), the economic binding, the tiles precision,
kernel binary and per-seat attestation, the OpenHex pin, engine backend, state copy, ladder config, ``max_actions``
and hash seed. A declaration pins the bank by file sha256 (``control_bank: {path, sha256, ...}``); any byte change
refuses. A screen whose control identity differs from the bank's in any field is a bank miss and refuses (play the
control fresh instead); so does a screen seed the bank does not hold. Banked game rows are never trusted blindly
across source revisions: every banked screen replays a canary sample of the control fresh and refuses unless every
canary game is identical to the bank (``OUTCOME_KEYS``, including the action-trace hash).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

BANK_KIND = 'openhex-control-bank'
BANK_SCHEMA = 'openhex-control-bank-v1'
CANARY_KIND = 'openhex-control-bank-canary'
IDENTITY_SCHEMA = 'control-identity-v1'
MIN_CANARY_SEEDS = 32
DEFAULT_MAX_SCREENS = 3

# The fields of a game row that are a deterministic function of (seed, rotation, seats, identity): a banked row and
# a freshly played row of the same game must agree on every one of them (timing and diagnostics are excluded).
OUTCOME_KEYS = ('seed', 'rotation', 'turn_order', 'seats', 'winner_position', 'winner_spec', 'candidate_won', 'vp',
                'turns', 'actions', 'truncated', 'rejected', 'bridge_errors', 'fallbacks', 'defaults',
                'audit_failures', 'crash', 'decisions_ours', 'reply_fallbacks', 'action_trace_sha256')
ROW_KEYS = OUTCOME_KEYS + ('candidate_position', 'healthy', 'candidate_builds_and_trades')


class BankRefused(ValueError):
    pass


def _canonical(data) -> bytes:
    return json.dumps(data, sort_keys=True, separators=(',', ':')).encode()


def content_sha256(bank: dict) -> str:
    return hashlib.sha256(_canonical({k: v for k, v in bank.items() if k != 'content_sha256'})).hexdigest()


# ------------------------------------------------------------------------------------------------- identity
def _tiles_policies(specs: list[str]) -> list[str]:
    """The keys under which admission.tiles attests these seats (``ours`` policies, counted and value-swap seats)."""
    from scripts.openhex_arena import _ours_policies, _swap_seats
    config = {'matchups': [{'candidate': specs[0], 'opponents': specs[1:]}]}
    return sorted(set(_ours_policies(config)) | set(_swap_seats(config)))


def _catanrl(value) -> dict | None:
    """A receipt's top-level ``catanrl`` as {spec: probe} (run_matchup unwraps the single plain-spec case)."""
    if not value:
        return None
    from tools.openhex.catanrl import SEAT_SPEC
    return {SEAT_SPEC: value} if 'commit' in value else value


def control_identity(receipt: dict, matchup: dict | None = None) -> dict:
    """The exact identity a banked control game depends on, from a receipt (or a pre-game stand-in of one).

    ``matchup`` (default: the receipt's own) names the control seat and opponents; a screen's candidate receipt with
    the control matchup substituted gives the identity the screen would have played its control under. Artifact pins
    are keyed by stem (declaration-local names are dropped). ``source`` is deliberately absent: a bank serves screens
    at later revisions, and the canary replay (``compare_rows``) is what proves the control still plays identically
    there."""
    m = matchup or receipt['matchup']
    specs = [m['candidate'], *m['opponents']]
    admission = receipt.get('admission') or {}
    pins = admission.get('artifacts') or {}
    seats = {}
    for spec in sorted(set(specs)):
        seat = (admission.get('policies') or {}).get(spec)
        if seat is not None and 'artifact' in seat:
            seat = {**seat, 'artifact': pins.get(seat['artifact'])}
        seats[spec] = seat
    tiles = admission.get('tiles')
    if tiles is not None:
        tiles = {'tiles_dtype': tiles.get('tiles_dtype'), 'tiles_accel': tiles.get('tiles_accel'),
                 'tiles_binary_sha256': tiles.get('tiles_binary_sha256'),
                 'identities': {p: (tiles.get('identities') or {}).get(p) for p in _tiles_policies(specs)}}
    return {
        'schema': IDENTITY_SCHEMA, 'candidate': m['candidate'], 'opponents': list(m['opponents']),
        'dev': bool(receipt.get('admission')), 'seats': seats,
        'artifacts': {p['stem']: p for p in pins.values()},
        'economic': admission.get('economic'), 'selected_arm': admission.get('selected_arm'), 'tiles': tiles,
        'catanrl': _catanrl(receipt.get('catanrl')),
        **{k: receipt.get(k) for k in ('openhex', 'engine_backend', 'ladder_config', 'max_actions', 'state_copy',
                                       'python_hash_seed')},
    }


def pre_game_stand_in(matchup: dict, admission: dict | None, config: dict) -> dict:
    """The receipt fields ``control_identity`` reads, as this process would write them, before any game (the
    top-level ``catanrl`` probe is absent: the sealed seat identities already carry it; compare with
    ``ignore=('catanrl',)``)."""
    from catan_ai.engine import BACKEND
    from scripts.openhex_build import verify
    from tools.openhex.arena import PIECE_LIMITS
    from tools.openhex.client import LADDER_4P
    from tools.openhex.fast_state_copy import TYPED_COPY
    return {'matchup': matchup, 'admission': admission, 'openhex': verify(), 'engine_backend': BACKEND,
            'ladder_config': {**LADDER_4P, **PIECE_LIMITS}, 'max_actions': int(config.get('max_actions', 5000)),
            'state_copy': TYPED_COPY, 'python_hash_seed': '0'}


def identity_mismatch(banked: dict, current: dict, ignore: tuple = ()) -> list[str]:
    """Fields where ``current`` differs from ``banked``. Artifacts: every banked pin must be present unchanged (a
    screen may declare more artifacts for its candidate); every other field must be equal."""
    differ = []
    for key in sorted(set(banked) | set(current)):
        if key in ignore:
            continue
        if key == 'artifacts':
            have = current.get(key) or {}
            differ += [f'artifacts[{stem}]' for stem, pin in sorted((banked.get(key) or {}).items())
                       if have.get(stem) != pin]
        elif banked.get(key) != current.get(key):
            differ.append(key)
    return differ


def check_identity(bank: dict, current: dict, ignore: tuple = ()) -> None:
    differ = identity_mismatch(bank['identity'], current, ignore)
    if differ:
        raise BankRefused(f'bank miss: the control identity differs from bank {bank["name"]!r} in {differ}; '
                          'play the control fresh')


# ------------------------------------------------------------------------------------------------- build and seal
def _strip(row: dict) -> dict:
    return {k: row[k] for k in ROW_KEYS if k in row}


def outcome(row: dict) -> dict:
    return {k: row.get(k) for k in OUTCOME_KEYS}


def build(sources: list[tuple[str, dict, str]], name: str, max_screens: int = DEFAULT_MAX_SCREENS) -> dict:
    """A sealed bank from ``(path, receipt, file sha256)`` control receipts sharing one exact control identity.

    Each receipt must be a full (merged) arena receipt from a clean tree whose rows are exactly its declared seeds x 4
    rotations (``verify_inventory``), with at most 1% unhealthy games; a DEV receipt must also match its own
    declaration (``check_declared``) and selected-arm seal. Identities must be equal, except that the bank keeps only
    artifact pins common to every source (a stem pinned differently refuses). A (seed, rotation) present in two sources
    must agree on every ``OUTCOME_KEYS`` field, or the control is not deterministic and the bank refuses."""
    from tools.openhex.arena import (MAX_UNHEALTHY_FRACTION, PairingRefused, check_declared, check_selected_arm_seal,
                                     row_healthy, source_revision, verify_inventory)
    if not sources:
        raise BankRefused('no source receipts')
    if not (isinstance(max_screens, int) and max_screens >= 1):
        raise BankRefused('max_screens must be a positive integer')
    identity, rows, provenance = None, {}, []
    for path, receipt, sha in sources:
        if list(receipt.get('shard', [0, 1])) != [0, 1]:
            raise BankRefused(f'{path}: a shard; bank the merged receipt')
        if (receipt.get('source') or {}).get('dirty', True):
            raise BankRefused(f'{path}: produced from a dirty source tree')
        try:
            inventory = verify_inventory(receipt, path)
            if receipt.get('admission'):
                check_declared(receipt, label=path)
                check_selected_arm_seal(receipt['config'], receipt['admission'], PairingRefused)
        except PairingRefused as exc:
            raise BankRefused(str(exc)) from exc
        unhealthy = sum(1 for row in inventory if not row_healthy(row))
        if unhealthy > MAX_UNHEALTHY_FRACTION * len(inventory):
            raise BankRefused(f'{path}: {unhealthy}/{len(inventory)} unhealthy games')
        ident = control_identity(receipt)
        if identity is None:
            identity = ident
        else:
            differ = [k for k in identity_mismatch(identity, ident, ignore=('artifacts',))]
            clash = [s for s in set(identity['artifacts']) & set(ident['artifacts'])
                     if identity['artifacts'][s] != ident['artifacts'][s]]
            if differ or clash:
                raise BankRefused(f'{path}: control identity differs from the first source in {differ + clash}')
            identity['artifacts'] = {s: p for s, p in identity['artifacts'].items() if s in ident['artifacts']}
        for row in inventory:
            key = (row['seed'], row['rotation'])
            row = {**_strip(row), 'healthy': row_healthy(row)}
            if key in rows and outcome(rows[key]) != outcome(row):
                raise BankRefused(f'{path}: game {key} differs from another source (the control is not deterministic)')
            rows[key] = row
        provenance.append({'path': str(path), 'sha256': sha, 'config_sha256': receipt.get('config_sha256'),
                           'name': (receipt.get('config') or {}).get('name'), 'matchup': receipt['matchup']['name'],
                           'seeds': receipt['seeds'], 'source': receipt['source']})
    bank = {'kind': BANK_KIND, 'schema': BANK_SCHEMA, 'name': name, 'status': 'DONE', 'max_screens': max_screens,
            'identity': identity, 'sources': provenance, 'built_by': source_revision(),
            'declaration': sources[0][1].get('config'),   # the first source's declaration: what ``replay`` admits
            'seeds': sorted({s for s, _ in rows}), 'games': len(rows),
            'rows': [rows[k] for k in sorted(rows)]}
    bank['content_sha256'] = content_sha256(bank)
    return bank


def load(path: Path, sha256: str) -> dict:
    """The bank at ``path``, refused unless its bytes hash to the pinned ``sha256`` and its seal verifies."""
    path = Path(path)
    if not path.exists():
        raise BankRefused(f'bank {path} is missing')
    raw = path.read_bytes()
    got = hashlib.sha256(raw).hexdigest()
    if got != sha256:
        raise BankRefused(f'bank {path}: sha256 {got} is not the pinned {sha256} (tampered or another bank)')
    bank = json.loads(raw)
    if bank.get('kind') != BANK_KIND or bank.get('schema') != BANK_SCHEMA or bank.get('status') != 'DONE':
        raise BankRefused(f'bank {path}: not a sealed {BANK_SCHEMA} bank')
    if bank.get('content_sha256') != content_sha256(bank):
        raise BankRefused(f'bank {path}: content does not match its seal')
    keys = [(r['seed'], r['rotation']) for r in bank['rows']]
    if len(set(keys)) != len(keys) or set(keys) != {(s, r) for s in bank['seeds'] for r in range(4)}:
        raise BankRefused(f'bank {path}: rows are not its seeds x 4 rotations')
    return bank


def lookup(bank: dict, seeds: list[int]) -> list[dict]:
    """The banked rows of ``seeds`` x 4 rotations in (seed, rotation) order; any seed the bank lacks refuses."""
    held = set(bank['seeds'])
    missing = [s for s in seeds if s not in held]
    if missing:
        raise BankRefused(f'bank {bank["name"]!r} lacks {len(missing)} of {len(seeds)} seeds (e.g. {missing[:3]}); '
                          'a banked screen plays only seeds the bank holds')
    wanted = set(seeds)
    return [dict(r) for r in bank['rows'] if r['seed'] in wanted]


def compare_rows(banked: list[dict], fresh: list[dict]) -> dict:
    """{'identical', 'games', 'differing', ...}: fresh rows against the banked rows, game by game.

    ``identical`` needs the fresh rows to hold exactly one row of every banked (seed, rotation) and nothing else: a
    duplicated, missing or extra game is a difference (Codex HOLD #493 @02bf4453: rotation 0 repeated four times
    must not stand in for rotations 1-3)."""
    by_key = {(r['seed'], r['rotation']): r for r in banked}
    keys = [(row['seed'], row['rotation']) for row in fresh]
    duplicated = sorted({k for k in keys if keys.count(k) > 1})
    missing = sorted(set(by_key) - set(keys))
    differing = []
    for row in fresh:
        key = (row['seed'], row['rotation'])
        old = by_key.get(key)
        if old is None:
            differing.append({'game': list(key), 'fields': ['absent from the bank']})
            continue
        fields = [k for k in OUTCOME_KEYS if old.get(k) != row.get(k)]
        if fields:
            differing.append({'game': list(key), 'fields': fields})
    differing += [{'game': list(k), 'fields': ['duplicated in the replay']} for k in duplicated]
    differing += [{'game': list(k), 'fields': ['not replayed']} for k in missing]
    return {'identical': not differing and len(fresh) > 0 and len(fresh) == len(by_key), 'games': len(fresh),
            'differing': differing[:20], 'differing_games': len(differing), 'duplicated_games': len(duplicated),
            'missing_games': len(missing)}


def canary_seeds(config_sha256: str, seeds: list[int], count: int) -> list[int]:
    """A sample of ``count`` screen seeds fixed by the declaration's sha256 (not chosen after any game)."""
    if count > len(seeds):
        raise BankRefused(f'{count} canary seeds requested from {len(seeds)}')
    return sorted(random.Random(int(config_sha256, 16)).sample(sorted(seeds), count))


# ------------------------------------------------------------------------------------------------- screen plan
def plan(config: dict) -> dict | None:
    """The declared ``control_bank`` block of a DEV config, validated (None when absent).

    {path, sha256, control: <declared matchup name>, canary_seeds >= 32, max_screens: K (the bank's), use: 1..K}."""
    block = config.get('control_bank')
    if block is None:
        return None
    if config.get('role') != 'dev':
        raise BankRefused('a control bank serves DEV declarations only')
    required = ('path', 'sha256', 'control', 'canary_seeds', 'max_screens', 'use')
    if not isinstance(block, dict) or any(k not in block for k in required):
        raise BankRefused(f'control_bank needs {list(required)}')
    names = {m['name'] for m in config['matchups']}
    if block['control'] not in names:
        raise BankRefused(f'control_bank.control {block["control"]!r} is not a declared matchup')
    gated = [g for g in config.get('gates') or [] if g['control'] == block['control']]
    if not gated or any(g['candidate'] == block['control'] for g in config.get('gates') or []):
        raise BankRefused('the banked matchup must be the control (never the candidate) of at least one gate')
    if not (isinstance(block['canary_seeds'], int) and block['canary_seeds'] >= MIN_CANARY_SEEDS):
        raise BankRefused(f'canary_seeds must be an integer >= {MIN_CANARY_SEEDS}')
    if not (isinstance(block['use'], int) and 1 <= block['use'] <= block['max_screens']):
        raise BankRefused(f'use {block["use"]} is outside 1..max_screens {block["max_screens"]}')
    return block


def open_bank(config: dict, root: Path = ROOT) -> tuple[dict, dict] | None:
    """(plan, bank) of a banked declaration, the bank verified against its pin and K; the screen's seed block must be
    a prefix of the bank's seeds (starting at its first seed, every seed held) and its control seats the bank's."""
    block = plan(config)
    if block is None:
        return None
    path = Path(block['path'])
    bank = load(path if path.is_absolute() else root / path, block['sha256'])
    if bank['max_screens'] != block['max_screens']:
        raise BankRefused(f'declared max_screens {block["max_screens"]} is not the bank\'s {bank["max_screens"]}')
    first, count = config['seeds']
    if first != bank['seeds'][0]:   # no choosing a lucky sub-block of the bank: every banked screen starts at its head
        raise BankRefused(f'a banked screen\'s seed block starts at the bank\'s first seed {bank["seeds"][0]}, '
                          f'not {first}')
    lookup(bank, list(range(first, first + count)))
    control = next(m for m in config['matchups'] if m['name'] == block['control'])
    if [control['candidate'], *control['opponents']] != [bank['identity']['candidate'], *bank['identity']['opponents']]:
        raise BankRefused('bank miss: the declared control matchup seats differ from the bank\'s')
    return block, bank


def banked_receipt(bank: dict, block: dict, template: dict, control: dict) -> dict:
    """The control receipt a banked screen pairs against: the screen's own candidate receipt ``template`` (its config,
    admission, source and producer fields) with the declared control matchup and the bank's rows of the screen's seeds.

    Refuses unless ``template`` (with the control matchup substituted) has exactly the bank's control identity."""
    from tools.openhex.arena import shard_seeds, summarize
    check_identity(bank, control_identity(template, control))
    rows = lookup(bank, shard_seeds(template['config']['seeds']))
    out = {k: v for k, v in template.items() if k not in ('per_game', 'external_poll_ms')}
    out.update({'matchup': {'name': control['name'], 'candidate': control['candidate'],
                            'opponents': list(control['opponents'])},
                'shard': [0, 1], 'workers': None, 'elapsed_s': 0.0, 'games_per_minute': None,
                'think_ms_ours': {'n': 0, 'p50': None, 'p95': None, 'max': None}, 'per_game': rows,
                'control_bank': {'name': bank['name'], 'sha256': block['sha256'],
                                 'content_sha256': bank['content_sha256'], 'path': block['path']}})
    out.update(summarize(rows))
    return out


def check_canary(bank: dict, block: dict, canary: dict, config_sha256: str, template: dict) -> dict:
    """Refuse unless the screen's canary receipt replayed its declared sample identically under the screen's admission:
    the declared control matchup, exactly one game of every (seed, rotation) in sample x 4, each equal to the bank."""
    from tools.openhex.arena import seat_assignment
    if canary.get('kind') != CANARY_KIND or canary.get('config_sha256') != config_sha256:
        raise BankRefused('the canary receipt is not this declaration\'s')
    if canary.get('bank_sha256') != block['sha256']:
        raise BankRefused('the canary replayed another bank')
    for key in ('admission', 'source', 'openhex', 'engine_backend'):
        if canary.get(key) != template.get(key):
            raise BankRefused(f'the canary and the candidate receipts differ in {key}')
    first, count = template['config']['seeds']
    want = canary_seeds(config_sha256, list(range(first, first + count)), block['canary_seeds'])
    control = next(m for m in template['config']['matchups'] if m['name'] == block['control'])
    declared = {'name': control['name'], 'candidate': control['candidate'], 'opponents': list(control['opponents'])}
    if canary.get('matchup') != declared:
        raise BankRefused(f'the canary replayed {canary.get("matchup")}, not the declared control {declared}')
    rows = canary.get('per_game') or []
    keys = sorted((r['seed'], r['rotation']) for r in rows)
    if keys != [(s, r) for s in want for r in range(4)]:
        raise BankRefused('the canary did not play exactly one game of each declared seed x 4 rotations')
    specs = [control['candidate'], *control['opponents']]
    if any(r.get('seats') != seat_assignment(specs, r['rotation']) for r in rows):
        raise BankRefused('a canary game was not seated as the declared control matchup')
    result = compare_rows(lookup(bank, want), rows)
    if not result['identical']:
        raise BankRefused(f'canary: {result["differing_games"]} of {result["games"]} replayed control games differ from '
                          f'the bank (e.g. {result["differing"][:3]}); the bank does not hold at this revision')
    return result


# ------------------------------------------------------------------------------------------------- uses (rolling K)
def _declarations(tree: str | None):
    """(source name, parsed JSON) of every experiments/*.json in one tree, or on every remote ref.

    The remote scan reuses ``check_seed_blocks.remote_configs``: tips are snapshotted once and every tree and blob is
    read through Git's size-framed batch reader, which raises on a missing ref, tree or blob or a short read, and on no
    remote tips at all, so a failed read is never an empty answer (Codex HOLD #493 @af5b78e8)."""
    if tree:
        folder = Path(tree, 'experiments')
        if not folder.is_dir():   # a mistyped root or a missing experiments dir is never an empty count
            raise RuntimeError(f'{folder} is not a readable experiments directory')
        # os.scandir raises on an unreadable directory (Path.glob swallows it); every OSError reaches the CLI as rc 2.
        with os.scandir(folder) as entries:
            names = sorted(e.name for e in entries if e.name.endswith('.json') and e.is_file())
        for name in names:
            try:
                config = json.loads((folder / name).read_text())
            except ValueError:
                continue
            yield name, config
        return
    from scripts.check_seed_blocks import remote_configs
    for config, name in remote_configs():
        yield name, config


def uses(sha256: str, max_screens: int, tree: str | None = None) -> dict:
    """The declarations pinning this bank and whether they respect its limit.

    Identical copies of one declaration (the same JSON content, on any ref or path) count once. Distinct declarations
    count separately even at the same path, and two distinct declarations may never share a use index. ``ok`` needs at
    most ``max_screens`` distinct declarations, each with an integer use in 1..max_screens, and no index shared. A Git
    read failure raises (fail closed)."""
    found = {}
    for name, config in _declarations(tree):
        block = config.get('control_bank') if isinstance(config, dict) else None
        if isinstance(block, dict) and block.get('sha256') == sha256:
            key = hashlib.sha256(_canonical(config)).hexdigest()
            entry = found.setdefault(key, {'declaration_sha256': key, 'names': [], 'use': block.get('use')})
            if name not in entry['names']:
                entry['names'].append(name)
    declarations = sorted(found.values(), key=lambda e: (json.dumps(e['use']), e['declaration_sha256']))

    def valid(use):
        return isinstance(use, int) and not isinstance(use, bool) and 1 <= use <= max_screens
    invalid = sorted(json.dumps(e['use']) for e in declarations if not valid(e['use']))
    by_use = {}
    for entry in declarations:
        if valid(entry['use']):   # validated first: a list or dict use is reported, never a TypeError
            by_use.setdefault(entry['use'], []).append(entry['declaration_sha256'])
    shared = sorted(str(u) for u, keys in by_use.items() if len(keys) > 1)
    over = len(declarations) > max_screens
    return {'declarations': declarations, 'distinct': len(declarations), 'max_screens': max_screens,
            'shared_use_indices': shared, 'invalid_use_indices': invalid, 'over_limit': over,
            'ok': not (over or shared or invalid)}


# ------------------------------------------------------------------------------------------------- pilot replay
def replay(pilot_path: Path, out: Path, workers: int) -> int:
    """Play a declared seed sample of a bank's control at this revision and compare every game with the bank.

    The pilot declaration (``kind: openhex-control-bank-pilot``) pins the bank and a seed sample; the control is
    admitted under the bank's sealed first-source declaration restricted to the control matchup (its artifacts, tiles
    qualification and power, unchanged), its identity must equal the bank's, and the receipt records the comparison.
    rc 0 identical, 1 any game differs, 2 refused."""
    from scripts.artifact_guard import publish, refuse_existing
    from scripts.openhex_arena import admit_with_tiles
    from tools.openhex.arena import AdmissionRefused, run_games, source_revision
    raw = Path(pilot_path).read_bytes()
    pilot = json.loads(raw)
    refuse_existing(out)
    try:
        if pilot.get('kind') != 'openhex-control-bank-pilot' or pilot.get('status') != 'ready':
            raise BankRefused(f'{pilot_path}: not a ready openhex-control-bank-pilot declaration')
        block = pilot['control_bank']
        path = Path(block['path'])
        bank = load(path if path.is_absolute() else ROOT / path, block['sha256'])
        block_seeds = pilot.get('seeds')
        if not (isinstance(block_seeds, list) and len(block_seeds) == 2
                and all(isinstance(x, int) and not isinstance(x, bool) for x in block_seeds)
                and block_seeds[0] >= 0 and 1 <= block_seeds[1] <= len(bank['seeds'])):
            raise BankRefused(f'pilot seeds must be [first, count] with 1 <= count <= {len(bank["seeds"])}')
        first, count = block_seeds
        seeds = list(range(first, first + count))
        from scripts.check_seed_blocks import replay_source
        reuse = pilot.get('seed_reuse') or {}
        if replay_source(pilot) is None or reuse.get('bank_sha256') != block['sha256']:
            raise BankRefused('a replay pilot carries a seed_reuse marker naming its source and this bank\'s sha256')
        banked = lookup(bank, seeds)
        ident = bank['identity']
        control = {'name': 'banked-control', 'candidate': ident['candidate'], 'opponents': ident['opponents']}
        config = {**bank['declaration'], 'matchups': [control]}
        admission = admit_with_tiles(config)
        stand_in = pre_game_stand_in(control, admission, config)
        check_identity(bank, control_identity(stand_in), ignore=('catanrl',))
    except (BankRefused, AdmissionRefused, KeyError) as exc:
        print(f'refused: {exc}', file=sys.stderr)
        return 2
    specs = [control['candidate'], *control['opponents']]
    tasks = [(s, r, specs, stand_in['max_actions']) for s in seeds for r in range(4)]
    rows = [row for row, _ in run_games(tasks, workers)]
    result = compare_rows(banked, rows)
    receipt = {'kind': 'openhex-control-bank-replay', 'pilot': str(pilot_path),
               'pilot_sha256': hashlib.sha256(raw).hexdigest(), 'bank': {**block, 'name': bank['name']},
               'seeds': pilot['seeds'], 'source': source_revision(), 'admission': admission,
               'identity': control_identity(stand_in), 'comparison': result, 'per_game': rows}
    out.parent.mkdir(parents=True, exist_ok=True)
    publish(out, lambda tmp: Path(tmp).write_text(json.dumps(receipt, indent=2) + '\n'))
    print(json.dumps({'comparison': result, 'out': str(out)}, indent=2))
    return 0 if result['identical'] else 1


# ------------------------------------------------------------------------------------------------- CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build')
    b.add_argument('out', type=Path)
    b.add_argument('receipts', nargs='+', type=Path)
    b.add_argument('--name', required=True)
    b.add_argument('--max-screens', type=int, default=DEFAULT_MAX_SCREENS)
    v = sub.add_parser('verify')
    v.add_argument('bank', type=Path)
    v.add_argument('sha256')
    u = sub.add_parser('uses')
    u.add_argument('bank', type=Path)
    u.add_argument('--tree', default=None)
    r = sub.add_parser('replay')
    r.add_argument('pilot', type=Path)
    r.add_argument('--out', type=Path, required=True)
    r.add_argument('--workers', type=int, default=1)
    args = ap.parse_args(argv)
    try:
        if args.cmd == 'build':
            from scripts.artifact_guard import publish, refuse_existing
            refuse_existing(args.out)
            sources = []
            for p in args.receipts:
                raw = p.read_bytes()
                sources.append((str(p), json.loads(raw), hashlib.sha256(raw).hexdigest()))
            bank = build(sources, args.name, args.max_screens)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            publish(args.out, lambda tmp: Path(tmp).write_text(json.dumps(bank, indent=1) + '\n'))
            print(json.dumps({'bank': str(args.out), 'sha256': hashlib.sha256(args.out.read_bytes()).hexdigest(),
                              'content_sha256': bank['content_sha256'], 'seeds': len(bank['seeds']),
                              'games': bank['games'], 'max_screens': bank['max_screens']}, indent=2))
            return 0
        if args.cmd == 'verify':
            bank = load(args.bank, args.sha256)
            print(json.dumps({'name': bank['name'], 'seeds': [bank['seeds'][0], bank['seeds'][-1], len(bank['seeds'])],
                              'games': bank['games'], 'max_screens': bank['max_screens'],
                              'identity': bank['identity'], 'sources': bank['sources']}, indent=2))
            return 0
        if args.cmd == 'uses':
            sha = hashlib.sha256(args.bank.read_bytes()).hexdigest()
            bank = load(args.bank, sha)
            try:
                report = uses(sha, bank['max_screens'], args.tree)
            except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
                print(f'refused: cannot read every declaration ({exc}); a use count is never assumed', file=sys.stderr)
                return 2
            print(json.dumps({'bank': bank['name'], **report}, indent=2))
            return 0 if report['ok'] else 1
        return replay(args.pilot, args.out, args.workers)
    except BankRefused as exc:
        print(f'refused: {exc}', file=sys.stderr)
        return 2
    except FileExistsError as exc:
        print(f'refused: {exc}', file=sys.stderr)
        return 3


if __name__ == '__main__':
    sys.exit(main())
