"""Polite, resumable harvest of public OpenHex 4p replays of strong-bot tables (experiments/openhex-replay-data.json).

Jerry approved public OpenHex replays as training data on 2026-12-15. Nothing here authenticates, and the ladder's API
key is never read: both sources are public, unauthenticated reads.

* Listing. ``openhex.io/api/games`` needs a bot key, so the game list comes from the public Firestore ``games``
  collection the openhex.io games page reads (``documents:runQuery`` on project ``open-hex``, no key), ordered by
  ``createdAt`` and paged with a ``createdAt`` cursor (a ``mode``/``status`` filter would need a composite index the
  project does not have). Only the index fields are selected (no game state). Rows go to ``listing.jsonl`` in the
  archive's ``index.jsonl`` format; a later run resumes from the newest cached ``createdAt``.
* Replays. ``GET https://openhex.io/api/games/<id>/replay`` (the full public event log of a finished game) into
  ``<out>/<id>.json``, written atomically, never overwritten. A replay must parse, name the requested ``gameId`` and
  be a completed 4-seat game with a winner, else it is recorded as a failure and not kept.
* Selection (``eligible``): listing rows with mode ``4p``, status ``completed``, the declared config, and at least
  one seat whose bot name is in ``STRONG`` (exact names or ``STRONG_PREFIXES``). Order: ``--ids`` first, then newest
  ``createdAt`` first. ``--max-games`` caps the replays fetched by this run.
* Politeness. One process, sequential, at least ``MIN_INTERVAL`` (1.0 s) between any two requests to either host,
  a generic User-Agent with no personal detail, exponential backoff (honouring ``Retry-After``) on 429, 5xx and
  network errors, at most ``RETRIES`` attempts per request.
* Hash pinning. ``manifest.jsonl`` gets one line per kept replay (id, sha256, bytes, fetched time, bot names);
  ``MANIFEST.json`` (rewritten at the end of every run) maps every kept id to its SHA-256 and records the listing's
  SHA-256, the selection rule and this script's SHA-256. ``verify_manifest`` re-hashes every file; a consumer
  (``openhex_replay_native_rows.py``) refuses a replay whose bytes differ.

The data is third-party and stays untracked (``runs/`` is gitignored; never commit it).

    nice -n 19 uv run python scripts/openhex_replay_harvest.py --out runs/openhex-replays --max-games 300
    uv run python scripts/openhex_replay_harvest.py --out runs/openhex-replays --list-only    # refresh the listing
    uv run python scripts/openhex_replay_harvest.py --out runs/openhex-replays --verify
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
FIRESTORE = 'https://firestore.googleapis.com/v1/projects/open-hex/databases/(default)/documents:runQuery'
REPLAY = 'https://openhex.io/api/games/{}/replay'
USER_AGENT = 'openhex-research-client'
MIN_INTERVAL = 1.0
RETRIES = 6
PAGE = 1000
CONFIG_4P = {'victoryPoints': 10, 'discardLimit': 7, 'numPlayers': 4, 'robberMode': 'normal', 'diceMode': 'random',
             'maxSettlements': 5, 'maxCities': 4, 'maxRoads': 15}
# Strong 4p bots (OpenHex 4p leaderboard, 2026-12-15; PUFFER-REPORT.md section 0). A table qualifies with one.
STRONG = frozenset({'GoodSettler', 'catanrl-4p-greedy-v2'})
STRONG_PREFIXES = ('puffer-4p-', 'daddy-o-')
INDEX_FIELDS = ('createdAt', 'completedAt', 'mode', 'status', 'players', 'winnerBotId', 'configJson', 'turnNumber')
KIND = 'openhex-public-replays-v1'


def is_strong(name: str) -> bool:
    return name in STRONG or name.startswith(STRONG_PREFIXES)


def eligible(row: dict) -> bool:
    if row.get('mode') != '4p' or row.get('status') != 'completed' or len(row.get('players') or []) != 4:
        return False
    try:
        if json.loads(row.get('configJson') or '{}') != CONFIG_4P:
            return False
    except ValueError:
        return False
    return any(is_strong(p.get('name', '')) for p in row['players'])


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


class Http:
    """Sequential requests, ``MIN_INTERVAL`` apart, with exponential backoff. ``opener``/``sleep``/``clock`` are
    injectable for tests."""

    def __init__(self, interval=MIN_INTERVAL, opener=None, sleep=time.sleep, clock=time.monotonic, log=print):
        if interval < MIN_INTERVAL:
            raise ValueError(f'request interval {interval} s is below the declared {MIN_INTERVAL} s')
        self.interval, self.sleep, self.clock, self.log = interval, sleep, clock, log
        self.opener = opener or (lambda req: urllib.request.urlopen(req, timeout=60))
        self.last = None
        self.requests = 0

    def _wait(self):
        if self.last is not None:
            gap = self.interval - (self.clock() - self.last)
            if gap > 0:
                self.sleep(gap)
        self.last = self.clock()

    def get(self, url, data=None):
        headers = {'User-Agent': USER_AGENT, 'Accept': 'application/json'}
        if data is not None:
            headers['Content-Type'] = 'application/json'
        err = None
        for attempt in range(RETRIES):
            self._wait()
            self.requests += 1
            try:
                with self.opener(urllib.request.Request(url, data=data, headers=headers)) as resp:
                    return resp.read()
            except urllib.error.HTTPError as exc:
                if exc.code != 429 and exc.code < 500:
                    raise
                err, retry_after = exc, exc.headers.get('Retry-After') if exc.headers else None
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                err, retry_after = exc, None
            delay = min(300.0, 2.0 * 2 ** attempt)
            if retry_after and str(retry_after).isdigit():
                delay = max(delay, float(retry_after))
            self.log(json.dumps({'backoff_s': delay, 'attempt': attempt + 1, 'error': f'{type(err).__name__}: {err}'}))
            self.sleep(delay)
        raise RuntimeError(f'{url}: gave up after {RETRIES} attempts: {err}')


# ------------------------------------------------------------------------------------------------- listing
def _value(v):
    (k, x), = v.items()
    if k == 'integerValue':
        return int(x)
    if k == 'nullValue':
        return None
    if k == 'arrayValue':
        return [_value(i) for i in x.get('values', [])]
    if k == 'mapValue':
        return {kk: _value(vv) for kk, vv in x.get('fields', {}).items()}
    return x


def index_row(doc: dict) -> dict:
    f = {k: _value(v) for k, v in doc['fields'].items()}
    players = [{'botId': p['botId'], 'color': p['color'], 'seat': p['seat'], 'name': p['name']} for p in f.get('players') or []]
    return {'mode': f.get('mode'), 'configJson': f.get('configJson'), 'createdAt': f['createdAt'],
            'completedAt': f.get('completedAt'), 'players': players, 'winnerBotId': f.get('winnerBotId'),
            'turnNumber': f.get('turnNumber'), 'status': f.get('status'), 'id': doc['name'].rsplit('/', 1)[1]}


def list_games(http: Http, cursor: str, log=print):
    """Every game doc with ``createdAt > cursor``, oldest first (index rows)."""
    rows = []
    while True:
        query = {'structuredQuery': {
            'from': [{'collectionId': 'games'}],
            'select': {'fields': [{'fieldPath': f} for f in INDEX_FIELDS]},
            'where': {'fieldFilter': {'field': {'fieldPath': 'createdAt'}, 'op': 'GREATER_THAN',
                                      'value': {'stringValue': cursor}}},
            'orderBy': [{'field': {'fieldPath': 'createdAt'}, 'direction': 'ASCENDING'}], 'limit': PAGE}}
        page = [d['document'] for d in json.loads(http.get(FIRESTORE, json.dumps(query).encode())) if 'document' in d]
        if not page:
            return rows
        rows += [index_row(d) for d in page]
        cursor = rows[-1]['createdAt']
        log(json.dumps({'listed': len(rows), 'cursor': cursor}))
        if len(page) < PAGE:
            return rows


def read_listing(out: Path) -> dict:
    """id -> latest index row (a game listed again later, e.g. active then completed, keeps its newest row)."""
    rows = {}
    path = out / 'listing.jsonl'
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                rows[row['id']] = row
    return rows


def refresh_listing(http: Http, out: Path, log=print) -> dict:
    """Append games created after the newest cached ``createdAt``; re-list unfinished cached games' window too."""
    cached = read_listing(out)
    unfinished = [r['createdAt'] for r in cached.values() if r.get('status') not in ('completed', 'aborted')]
    cursor = max((r['createdAt'] for r in cached.values()), default='')
    if unfinished:  # a string just below the oldest unfinished game's createdAt, so it is listed again
        oldest = min(unfinished)
        cursor = oldest[:-1] + chr(ord(oldest[-1]) - 1)
    fresh = list_games(http, cursor, log)
    changed = [r for r in fresh if cached.get(r['id']) != r]
    with (out / 'listing.jsonl').open('a') as stream:
        stream.write(''.join(json.dumps(r, sort_keys=True) + '\n' for r in changed))
    return read_listing(out)


# ------------------------------------------------------------------------------------------------- replays
def check_replay(raw: bytes, gid: str) -> dict:
    replay = json.loads(raw)
    if replay.get('gameId') != gid:
        raise ValueError(f'replay gameId {replay.get("gameId")!r} is not {gid}')
    if replay.get('status') != 'completed' or not replay.get('winnerBotId'):
        raise ValueError(f'replay status {replay.get("status")!r} winner {replay.get("winnerBotId")!r}')
    if len(replay.get('turnOrder') or []) != 4 or replay.get('config') != CONFIG_4P:
        raise ValueError('replay is not a 4-seat game under the declared config')
    return replay


def ensure_manifest(out: Path) -> Path:
    """manifest.jsonl, created empty (the canonical empty manifest: zero bytes) when absent."""
    path = out / 'manifest.jsonl'
    path.touch(exist_ok=True)
    return path


def read_manifest(out: Path) -> dict:
    kept = {}
    path = out / 'manifest.jsonl'
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                if rec['id'] in kept:
                    raise ValueError(f'{rec["id"]} appears twice in manifest.jsonl')
                kept[rec['id']] = rec
    return kept


def verify_manifest(out: Path, ids=None) -> dict:
    """Re-hash every kept replay (or ``ids``) against manifest.jsonl and MANIFEST.json; raise on any difference."""
    kept = read_manifest(out)
    sealed = json.loads((out / 'MANIFEST.json').read_text()) if (out / 'MANIFEST.json').exists() else None
    if sealed is not None:
        path = out / 'manifest.jsonl'
        if sealed['manifest_jsonl_sha256'] != sha256_bytes(path.read_bytes() if path.exists() else b''):
            raise ValueError('manifest.jsonl differs from MANIFEST.json')
        if sealed['games'] != {g: r['sha256'] for g, r in sorted(kept.items())}:
            raise ValueError('MANIFEST.json games differ from manifest.jsonl')
    for gid in (ids if ids is not None else kept):
        if gid not in kept:
            raise ValueError(f'{gid} is not in the manifest')
        path = out / f'{gid}.json'
        if not path.exists() or sha256_bytes(path.read_bytes()) != kept[gid]['sha256']:
            raise ValueError(f'{path.name}: bytes differ from the manifest')
    return kept


def seal(out: Path, started: str, requests: int, failures: list) -> dict:
    ensure_manifest(out)
    kept = read_manifest(out)
    listing = out / 'listing.jsonl'
    doc = {'kind': KIND, 'updated': now(), 'run_started': started, 'run_requests': requests, 'run_failures': failures,
           'selection': {'mode': '4p', 'status': 'completed', 'config': CONFIG_4P, 'strong_names': sorted(STRONG),
                         'strong_prefixes': list(STRONG_PREFIXES)},
           'sources': {'listing': FIRESTORE, 'replay': REPLAY.format('<id>'), 'user_agent': USER_AGENT,
                       'min_interval_s': MIN_INTERVAL, 'auth': None},
           'script_sha256': sha256_bytes(Path(__file__).read_bytes()),
           'listing_sha256': sha256_bytes(listing.read_bytes()) if listing.exists() else None,
           'manifest_jsonl_sha256': sha256_bytes((out / 'manifest.jsonl').read_bytes()),
           'games': {g: r['sha256'] for g, r in sorted(kept.items())}}
    tmp = out / 'MANIFEST.json.tmp'
    tmp.write_text(json.dumps(doc, indent=1))
    os.replace(tmp, out / 'MANIFEST.json')
    return doc


def fetch(http: Http, out: Path, todo, log=print) -> list:
    """Fetch each id in ``todo`` (index rows) not already kept; append manifest lines; return failures."""
    kept, failures = read_manifest(out), []
    with (out / 'manifest.jsonl').open('a') as manifest:
        for n, row in enumerate(todo):
            gid = row['id']
            path = out / f'{gid}.json'
            if gid in kept:
                continue
            if path.exists():
                raise ValueError(f'{path} exists without a manifest line; refusing to guess its provenance')
            try:
                raw = http.get(REPLAY.format(gid))
                check_replay(raw, gid)
            except Exception as exc:  # noqa: BLE001 (recorded, never silently dropped)
                failures.append({'id': gid, 'error': f'{type(exc).__name__}: {exc}'[:300]})
                log(json.dumps(failures[-1]))
                continue
            tmp = path.with_suffix('.json.tmp')
            tmp.write_bytes(raw)
            os.replace(tmp, path)
            rec = {'id': gid, 'sha256': sha256_bytes(raw), 'bytes': len(raw), 'fetched': now(), 'source': 'openhex.io',
                   'createdAt': row.get('createdAt'), 'names': [p['name'] for p in row['players']]}
            manifest.write(json.dumps(rec, sort_keys=True) + '\n')
            manifest.flush()
            kept[gid] = rec
            if (n + 1) % 25 == 0:
                log(json.dumps({'fetched': len(kept), 'of_todo': len(todo), 'requests': http.requests}))
    return failures


def archive_pins(archive: Path) -> dict:
    """id -> sha256 recorded by the archive's own fetch inventories (``fetch-*-new.jsonl``), where it has them."""
    pins = {}
    for inv in sorted(archive.glob('fetch-*-new.jsonl')):
        for line in inv.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                pins[rec['id']] = rec['replay_sha256']
    return pins


def seed_from_archive(out: Path, archive: Path, listing: dict, log=print) -> dict:
    """Copy the eligible replays an earlier harvest of the same endpoint already holds (``archive/replays``, read only;
    never written) into ``out``, with manifest lines naming the source. A replay must pass ``check_replay`` and, where
    the archive's fetch inventory pinned it, match that SHA-256. Returns counts."""
    kept, pins = read_manifest(out), archive_pins(archive)
    counts = {'copied': 0, 'already_kept': 0, 'not_in_archive': 0, 'refused': {}}
    with (out / 'manifest.jsonl').open('a') as manifest:
        for row in sorted((r for r in listing.values() if eligible(r)), key=lambda r: r['id']):
            gid = row['id']
            src = archive / 'replays' / f'{gid}.json'
            if gid in kept:
                counts['already_kept'] += 1
                continue
            if not src.exists():
                counts['not_in_archive'] += 1
                continue
            raw = src.read_bytes()
            digest = sha256_bytes(raw)
            try:
                if gid in pins and pins[gid] != digest:
                    raise ValueError('bytes differ from the archive fetch inventory')
                check_replay(raw, gid)
            except Exception as exc:  # noqa: BLE001 (recorded, not kept)
                counts['refused'][gid] = f'{type(exc).__name__}: {exc}'[:200]
                continue
            path = out / f'{gid}.json'
            if path.exists():
                raise ValueError(f'{path} exists without a manifest line; refusing to guess its provenance')
            tmp = path.with_suffix('.json.tmp')
            tmp.write_bytes(raw)
            os.replace(tmp, path)
            rec = {'id': gid, 'sha256': digest, 'bytes': len(raw), 'fetched': None, 'source': f'archive:{archive}',
                   'archive_pinned': gid in pins, 'createdAt': row.get('createdAt'),
                   'names': [p['name'] for p in row['players']]}
            manifest.write(json.dumps(rec, sort_keys=True) + '\n')
            kept[gid] = rec
            counts['copied'] += 1
    log(json.dumps({k: (len(v) if isinstance(v, dict) else v) for k, v in counts.items()}))
    return counts


def plan(listing: dict, kept: dict, ids=(), max_games=None) -> list:
    """Index rows to fetch: forced ``ids`` first, then eligible games newest first, minus kept, capped."""
    forced = [listing[g] for g in ids if g in listing]
    missing = [g for g in ids if g not in listing]
    if missing:
        raise ValueError(f'ids not in the listing: {missing[:5]}')
    rest = sorted((r for r in listing.values() if eligible(r) and r['id'] not in set(ids)),
                  key=lambda r: (r['createdAt'], r['id']), reverse=True)
    todo = [r for r in forced + rest if r['id'] not in kept]
    return todo[:max_games] if max_games is not None else todo


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--out', type=Path, default=ROOT / 'runs' / 'openhex-replays')
    parser.add_argument('--max-games', type=int, default=None, help='cap on replays fetched by this run')
    parser.add_argument('--ids', type=Path, help='file of game ids (one per line) fetched first')
    parser.add_argument('--interval', type=float, default=1.1, help=f'seconds between requests (>= {MIN_INTERVAL})')
    parser.add_argument('--list-only', action='store_true')
    parser.add_argument('--no-list', action='store_true', help='use the cached listing as it is')
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--seed-archive', type=Path, help='earlier harvest (index.jsonl + replays/) to copy from, read only')
    args = parser.parse_args(argv)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if args.verify:
        kept = verify_manifest(out)
        print(json.dumps({'verified': len(kept)}))
        return 0
    started, http = now(), Http(args.interval)
    listing = read_listing(out) if args.no_list else refresh_listing(http, out)
    pool = [r for r in listing.values() if eligible(r)]
    print(json.dumps({'listed': len(listing), 'eligible': len(pool)}), flush=True)
    failures = []
    if args.seed_archive:
        counts = seed_from_archive(out, args.seed_archive, listing)
        failures += [{'id': g, 'error': f'archive: {e}'} for g, e in counts['refused'].items()]
    if not args.list_only:
        ids = [line.strip() for line in args.ids.read_text().splitlines() if line.strip()] if args.ids else []
        todo = plan(listing, read_manifest(out), ids, args.max_games)
        failures = fetch(http, out, todo)
    doc = seal(out, started, http.requests, failures)
    print(json.dumps({'kept': len(doc['games']), 'eligible': len(pool), 'requests': http.requests,
                      'failures': len(failures)}), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
