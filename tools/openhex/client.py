"""The seat driver shared by the OpenHex ladder daemon and the local runner.

``SeatDriver`` plays one seat of one game through a *client*: any object with

* ``get_state(game_id)`` -> ``{"game": {"status", ...}, "state": <filtered state>, "your_color"}``
  (``GET /api/games/{id}/state``),
* ``get_board(game_id)`` -> ``{"board": {"tiles", "ports", "robberHex"}}`` (``GET .../board``),
* ``submit_action(game_id, action, duration_ms)`` -> ``{"success", "error", "events"}``
  (``POST .../actions``),
* ``sleep(seconds)``.

``LadderClient`` is that interface over HTTPS (never used by the tests); ``LocalTable`` serves it
from the pinned OpenHex reference engine with the server's own view code
(``filter_state_for_player``, ``strip_static_board``, ``convert_state_field_names`` and, for
submitted actions, ``normalize_action_fields`` / ``resolve_action_indices`` / ``_action_from_json``),
so local games run exactly the daemon's path: state JSON -> reconstruct -> policy -> translate ->
engine.

Trades. Our ``offer_trade`` becomes ``proposeTrade`` to every seat; the driver then polls (up to
``offer_wait`` seconds) and confirms with our intended recipient if it accepted, else with any seat
that accepted (the same cards for us), else cancels the offer if it still stands. When the reply lists
``partners`` (a policy that restricts confirmation, e.g. the critic proposer), only an accepting seat among them
is confirmed; with none the offer is cancelled. Offers made to us
(by the current player, or counter-offers on our turn) are each answered once.
"""
from __future__ import annotations

import copy
import functools
import hashlib
import importlib.util
import json
import math
import random
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from .state import pending_decision

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / 'runs' / 'external' / 'openhex' / 'firebase' / 'functions'
API_BASE = 'https://openhex.io'


def reference():
    """Import the pinned OpenHex reference engine from ``runs/external/openhex`` (scripts/openhex_build.py)."""
    if not (REFERENCE / 'openhex' / 'engine.py').exists():
        raise ImportError(f'{REFERENCE} is missing; run scripts/openhex_build.py')
    if str(REFERENCE) not in sys.path:
        sys.path.append(str(REFERENCE))
    import openhex
    if Path(openhex.__file__).resolve().parent != (REFERENCE / 'openhex').resolve():
        raise ImportError(f'openhex resolved to {openhex.__file__}, not the pinned checkout')
    return openhex


def hidden_info():
    """``services/hidden_info.py`` of the pinned checkout, loaded by path (no ``services`` package import)."""
    name = '_openhex_hidden_info'
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, REFERENCE / 'services' / 'hidden_info.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules[name] = module
    return sys.modules[name]


# The pinned ``filter_state_for_player`` source. ``filtered_view`` repeats its steps exactly with a JSON-tree copy in
# place of ``copy.deepcopy`` (the projection is plain JSON); any other source falls back to the pinned function.
FILTER_SOURCE_SHA256 = '7b1ee62a49a68c0cffd1b67db1c25b46d96646137f638af1d73e88f6245eab95'


def _json_copy(value):
    """Deep copy of a JSON tree (dict / list / scalars); equal to ``copy.deepcopy`` for such a tree."""
    if isinstance(value, dict):
        return {k: _json_copy(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_copy(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return copy.deepcopy(value)


@functools.cache
def _filter_pinned() -> bool:
    import inspect
    source = inspect.getsource(hidden_info().filter_state_for_player)
    return hashlib.sha256(source.encode()).hexdigest() == FILTER_SOURCE_SHA256


def filtered_view(state_json: dict, player_color: str) -> dict:
    """``hidden_info.filter_state_for_player(state_json, player_color)``, faster when the pinned source matches."""
    if not _filter_pinned():
        return hidden_info().filter_state_for_player(state_json, player_color)
    filtered = _json_copy(state_json)
    for p in filtered.get("players", []):
        if p.get("color") != player_color:
            hand = p.get("hand", {})
            dev_cards = p.get("devCards", {})
            hand_size = sum(hand.values())
            dev_card_count = sum(dev_cards.values())
            p["hand"] = {}
            p["handSize"] = hand_size
            p["devCards"] = {}
            p["devCardCount"] = dev_card_count
            p["devCardsBoughtThisTurn"] = {}
    deck = filtered.get("devCardDeck", {})
    total = sum(deck.values())
    filtered["devCardDeck"] = {"remaining": total}
    if "balancedDice" in filtered:
        bd = filtered["balancedDice"]
        filtered["balancedDice"] = {"remaining": len(bd.get("deck", []))}
    return filtered


# ---------------------------------------------------------------------------------------------
# Seat driver
# ---------------------------------------------------------------------------------------------

def _find_trade(state: dict, trade_id: int | None):
    return next((t for t in state.get('trades') or [] if t['tradeId'] == trade_id), None)


def fingerprint(state: dict, decision: str | None) -> str:
    return f'{decision}:{hash(json.dumps(state, sort_keys=True))}'


# Every ladder request finishes within the API function's 60 s timeout (firebase/functions/main.py, ``api``).
SERVER_SETTLE_S = 65


def safe_default(state: dict, me: str, decision: str, offer: dict | None) -> dict | None:
    """A move OpenHex accepts without the policy (used only after repeated refusals)."""
    pending = state.get('pendingAction') or {}
    if decision == 'discard':
        hand = {r: n for r, n in (next(p for p in state['players'] if p['color'] == me).get('hand') or {}).items() if n}
        picked = {}
        for _ in range(int(pending['players'][me])):
            r = max(hand, key=lambda k: hand[k])
            picked[r] = picked.get(r, 0) + 1
            hand[r] -= 1
            if not hand[r]:
                del hand[r]
        return {'type': 'discardResources', 'resources': picked}
    if decision == 'roll':
        return {'type': 'rollDice'}
    if decision == 'actions':
        return {'type': 'endTurn'}
    if decision == 'steal':
        return {'type': 'stealFromPlayer', 'target': pending['targets'][0]}
    if decision == 'trade_response':
        return {'type': 'rejectTrade', 'tradeId': offer['tradeId']}
    return None


class SeatDriver:
    """Plays one seat of one game: fetch the view, decide, submit, handle refusals and trades."""

    def __init__(self, client, bridge, game_id: str, *, record_dir: Path | None = None, offer_wait: float = 5.0,
                 poll: float = 0.5, max_retries: int = 3, log=None):
        self.client, self.bridge, self.game_id = client, bridge, game_id
        self.record_dir = Path(record_dir) if record_dir else None
        self.offer_wait, self.poll, self.max_retries = offer_wait, poll, max_retries
        self.log = log or (lambda *_: None)
        self.static_board = None
        self.answered: set[int] = set()
        self.answers: dict[tuple[int, str], bool] = {}
        self.banned: dict[str, set[str]] = {}
        self.stats = {'decisions': 0, 'submitted': 0, 'rejected': 0, 'fallbacks': 0, 'defaults': 0,
                      'think_ms': [], 'offers': 0, 'offers_confirmed': 0, 'offers_cancelled': 0,
                      'offers_closed': 0, 'answers': 0, 'rejections': [], 'ambiguous_writes': 0,
                      'end_reason': None, 'resumed_writes': 0}
        self.landed: list[dict] = []  # every action of ours the server confirmed committed, this game
        self.bot_id: str | None = None
        self.settle_s = SERVER_SETTLE_S
        self.seq, self._settle_until = 0, 0.0
        self._resume()
        if self.record_dir:
            self.record_dir.mkdir(parents=True, exist_ok=True)

    # -- io -------------------------------------------------------------------------------------
    def _record(self, name: str, row: dict) -> None:
        if self.record_dir:
            with (self.record_dir / name).open('a') as f:
                f.write(json.dumps(row, sort_keys=True) + '\n')

    def fetch(self) -> dict:
        gs = self.client.get_state(self.game_id)
        state = gs.get('state') or {}
        if self.bot_id is None:
            me = gs.get('your_color')
            self.bot_id = next((p.get('botId') for p in (gs.get('game') or {}).get('players') or []
                                if p.get('color') == me), None) or me
        for t in state.get('trades') or []:
            if t.get('counterTo') is None:
                for c in t.get('accepting', []):
                    self.answers[(t['tradeId'], c)] = True
                for c in t.get('rejected', []):
                    self.answers[(t['tradeId'], c)] = False
        return gs

    def board(self) -> dict:
        if self.static_board is None:
            self.static_board = self.client.get_board(self.game_id)['board']
            if self.record_dir and not (self.record_dir / 'board.json').exists():
                (self.record_dir / 'board.json').write_text(json.dumps(self.static_board, sort_keys=True))
        return self.static_board

    def trade_answers(self) -> dict[str, list[int]]:
        out: dict[str, list[int]] = {}
        for (_, color), accepted in sorted(self.answers.items()):
            row = out.setdefault(color, [0, 0])
            row[0] += accepted
            row[1] += 1
        return out

    def _resume(self) -> None:
        """A replacement driver for a game in progress (daemon restart) takes over the game's write history
        from its own ``submits.jsonl`` (Codex HOLDs @a2fbb1a and @2e6ad60, #89): confirmed writes (so the
        audit attributes them), refusals (so a restart cannot clear them), and ambiguous or unresolved
        writes (a ``pending`` row with no result: the process died while the request could be in flight).
        Those keep the game unverified, and the driver settles them before its next decision. A write that
        committed but was never recorded shows up as an extra server move, counted against the game."""
        path = self.record_dir / 'submits.jsonl' if self.record_dir else None
        if not path or not path.exists():
            return
        pending, now = {}, time.time()
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row.get('pending'):
                pending[row['seq']] = row
                continue
            pending.pop(row.get('seq'), None)
            self.seq = max(self.seq, int(row.get('seq', 0)))
            if row.get('ambiguous'):
                self.stats['ambiguous_writes'] += 1
                self._settle_until = now + self.settle_s  # see the recovery deadline below
            elif row.get('success'):
                self.landed.append(row['action'])
                self.stats['resumed_writes'] += 1
            else:
                self.stats['rejected'] += 1
                self.stats['rejections'].append({'decision': 'resumed', 'action': row['action'],
                                                 'error': row.get('error')})
        for row in pending.values():  # sent, never answered: unknown outcome
            self.seq = max(self.seq, int(row['seq']))
            self.stats['ambiguous_writes'] += 1
            # Recovery deadline (Codex HOLD @c06c353): the server's 60 s bound runs from when it admitted the
            # request, which can be after our ``sent_at``. The live driver waits a full window after the lost
            # reply; a replacement driver, which starts no earlier than that reply, waits a full window from
            # its own start, never from the journal's send time.
            self._settle_until = now + self.settle_s

    def _settle(self) -> None:
        """Wait until every request we may still have in flight has finished (the 60 s server bound)."""
        remaining = self._settle_until - time.time()
        for _ in range(max(0, math.ceil(remaining))):
            self.client.sleep(1.0)
        self._settle_until = 0.0

    def submit(self, action: dict, duration_ms: int | None = None) -> dict:
        """POST one action exactly once (Codex HOLDs @0fb1145, @a2fbb1a and @2e6ad60, #89).

        A ``pending`` row is written before the request and the result (ambiguous included) right after it,
        before any waiting, so an interrupted driver leaves an unresolved write its replacement can see.
        The transport never retries a write. When the reply is lost the outcome is unknown and the public
        action log cannot settle it: it omits the server's ``auto`` flag, so our move and a move the server
        made for us past the deadline look alike, and identical earlier moves look like this one. The driver
        never attributes it: it waits until every request has settled (the API function's 60 s timeout) and
        returns ``ambiguous`` so the caller re-reads the state and decides afresh. A game with an ambiguous
        write is unverified for the health bar.
        """
        self.stats['submitted'] += 1
        self.seq += 1
        self._record('submits.jsonl', {'pending': True, 'seq': self.seq, 'action': action, 'sent_at': time.time()})
        result = self.client.submit_action(self.game_id, action, duration_ms)
        ambiguous = bool(result.get('ambiguous'))
        if ambiguous:
            result = {**result, 'success': None}
        self._record('submits.jsonl', {'seq': self.seq, 'action': action, 'success': result.get('success'),
                                       'error': result.get('error'), 'ambiguous': ambiguous})
        if ambiguous:
            self.stats['ambiguous_writes'] += 1
            self.log(f'ambiguous write (reply lost), waiting {self.settle_s} s for it to settle: {action}')
            self._settle_until = time.time() + self.settle_s
            for _ in range(int(self.settle_s)):
                self.client.sleep(1.0)
            self._settle_until = 0.0
        elif result.get('success'):
            self.landed.append(action)
        return result

    def audit(self) -> dict:
        """Per-game health from the server's action log.

        Every successful log entry for our bot is a write we saw confirmed (``self.landed``, including a
        resumed driver's), a move the server made for us past the deadline (a timeout), or the server's
        ``leaveGame`` (removal). With an ambiguous write the split between our move and a server move cannot
        be attributed, so the game is unverified: ``timeouts`` is None and ``timeouts_max`` bounds it.
        """
        log_fn = getattr(self.client, 'action_log', None)
        if log_fn is None:
            return {'timeouts': None, 'removed': None, 'log_verified': False}
        ours = [e for e in log_fn(self.game_id) if e.get('bot_id') == self.bot_id]
        ok = [e for e in ours if e.get('success')]
        left = sum(1 for e in ok if (e.get('action') or {}).get('type') == 'leaveGame')
        extra = len(ok) - left - len(self.landed)
        verified = extra >= 0 and self.stats['ambiguous_writes'] == 0
        return {'timeouts': max(extra, 0) if verified else None, 'timeouts_max': max(extra, 0),
                'removed': bool(left), 'log_verified': verified, 'server_ok': len(ok),
                'server_refused': len(ours) - len(ok), 'ours_ok': len(self.landed)}

    # -- play -----------------------------------------------------------------------------------
    def step(self) -> str:
        """One poll: 'over', 'acted' or 'waiting'."""
        if self._settle_until:
            self._settle()  # a resumed driver: an earlier write may still be in flight
        gs = self.fetch()
        status = (gs.get('game') or {}).get('status', 'active')
        if status != 'active':
            self.stats['end_reason'] = status  # 'completed', or 'aborted' by the server's timeout handling
            return 'over'
        state, me = gs['state'], gs['your_color']
        if me in (state.get('leftPlayers') or []):
            self.stats['end_reason'] = 'removed'  # the server took the seat out (three timeouts in a row)
            return 'over'
        decision, offer = pending_decision(state, me, self.answered)
        if decision is None:
            return 'waiting'
        self.act(state, me, decision, offer)
        return 'acted'

    def act(self, state: dict, me: str, decision: str, offer: dict | None) -> None:
        key = fingerprint(state, decision)
        for _attempt in range(self.max_retries + 1):
            banned = sorted(self.banned.get(key, ()))
            answers = self.trade_answers()
            try:
                reply = self.bridge.decide(state, me, self.board(), game_id=self.game_id, decision=decision,
                                           offer=offer, trade_answers=answers, banned=banned)
            except Exception as exc:  # noqa: BLE001 (a bridge failure falls back to a safe move, counted)
                self.log(f'bridge error: {type(exc).__name__}: {exc}')
                self.stats['errors'] = self.stats.get('errors', 0) + 1
                reply = {'decision': decision, 'error': f'{type(exc).__name__}: {exc}'}
            self.stats['decisions'] += 1
            if 'think_ms' in reply:
                self.stats['think_ms'].append(reply['think_ms'])
            if 'fallback' in reply:
                self.stats['fallbacks'] += 1
            self._record('decisions.jsonl', {'decision': decision, 'offer': offer, 'trade_answers': answers,
                                             'banned': banned, 'answered': sorted(self.answered),
                                             'your_color': me, 'state': state, 'reply': reply})
            action = reply.get('action')
            if action is None:
                break
            if action['type'] == 'proposeTrade':
                self._offer(reply, me)
                return
            result = self.submit(action, int(reply.get('think_ms', 0)))
            if result.get('ambiguous') and not result.get('success'):
                return  # settled without landing: re-read the state and decide afresh (never resend)
            if result.get('success'):
                if decision == 'trade_response':
                    self.answered.add(offer['tradeId'])
                    self.stats['answers'] += 1
                return
            self.stats['rejected'] += 1
            self.stats['rejections'].append({'decision': decision, 'action': action, 'error': result.get('error')})
            self.log(f'REJECTED {action} ({decision}): {result.get("error")}')
            engine_action = reply.get('engine_action')
            if engine_action is None or decision == 'discard':
                break
            from .decide import action_key
            self.banned.setdefault(key, set()).add(action_key(engine_action))
        default = safe_default(state, me, decision, offer)
        if default is not None:
            self.stats['defaults'] += 1
            result = self.submit(default)
            if result.get('ambiguous') and not result.get('success'):
                return
            if result.get('success') and decision == 'trade_response':
                self.answered.add(offer['tradeId'])
            elif not result.get('success'):
                self.stats['rejected'] += 1
                self.stats['rejections'].append({'decision': decision, 'action': default, 'error': result.get('error')})
        elif decision == 'trade_response':
            self.answered.add(offer['tradeId'])

    def _offer(self, reply: dict, me: str) -> None:
        action, recipient = reply['action'], reply.get('recipient')
        result = self.submit(action, int(reply.get('think_ms', 0)))
        if result.get('ambiguous') and not result.get('success'):
            return
        if not result.get('success'):
            self.stats['rejected'] += 1
            self.stats['rejections'].append({'decision': 'actions', 'action': action, 'error': result.get('error')})
            self.log(f'REJECTED {action}: {result.get("error")}')
            return
        self.stats['offers'] += 1
        state = self.fetch()['state']
        mine = [t for t in state.get('trades') or [] if t['proposer'] == me and t.get('counterTo') is None
                and t['offering'] == action['offering'] and t['requesting'] == action['requesting']]
        if not mine:
            self.stats['offers_closed'] += 1
            return
        trade_id = max(t['tradeId'] for t in mine)
        waited = 0.0
        while waited < self.offer_wait:
            self.client.sleep(self.poll)
            waited += self.poll
            state = self.fetch()['state']
            trade = _find_trade(state, trade_id)
            if trade is None or recipient in trade.get('accepting', []):
                break
            seats = [c for c in state['turnOrder'] if c != me and c not in (state.get('leftPlayers') or [])]
            if set(trade.get('accepting', [])) | set(trade.get('rejected', [])) >= set(seats):
                break
        trade = _find_trade(state, trade_id)
        self._record('offers.jsonl', {'trade': trade, 'trade_id': trade_id, 'recipient': recipient, 'action': action})
        if trade is None:
            self.stats['offers_closed'] += 1
            return
        accepting = trade.get('accepting', [])
        partners = reply.get('partners')   # set only by policies that restrict confirmation (critic arms)
        eligible = accepting if partners is None else [c for c in accepting if c in partners]
        if accepting and not eligible:
            self.stats['offers_gated'] = self.stats.get('offers_gated', 0) + 1
        if eligible:
            partner = recipient if recipient in eligible else eligible[0]
            follow = {'type': 'confirmTrade', 'tradeId': trade_id, 'partner': partner}
        else:
            follow = {'type': 'cancelTrade', 'tradeId': trade_id}
        result = self.submit(follow)
        if result.get('ambiguous') and not result.get('success'):
            return
        if result.get('success'):
            self.stats['offers_confirmed' if eligible else 'offers_cancelled'] += 1
        else:
            self.stats['rejected'] += 1
            self.stats['rejections'].append({'decision': 'offer', 'action': follow, 'error': result.get('error')})

    def run(self, max_steps: int = 100_000, max_errors: int = 10) -> dict:
        """Play until the game is over (ladder). Transient client errors are retried with backoff."""
        errors = 0
        for _ in range(max_steps):
            try:
                outcome = self.step()
                errors = 0
            except (OSError, RuntimeError, ValueError) as exc:
                errors += 1
                self.log(f'step error ({errors}/{max_errors}): {type(exc).__name__}: {exc}')
                if errors >= max_errors:
                    raise
                self.client.sleep(min(30.0, 2.0 ** errors))
                continue
            if outcome == 'over':
                break
            if outcome == 'waiting':
                self.client.sleep(self.poll)
        self.bridge.end_game(self.game_id)
        if self.stats['end_reason'] is None:
            self.stats['end_reason'] = 'step_limit'
        self.stats.update(self.audit())
        return self.stats


def replay(record_dir: Path, bridge) -> dict:
    """Re-run every recorded decision of one game offline through the bridge and compare."""
    record_dir = Path(record_dir)
    board = json.loads((record_dir / 'board.json').read_text())
    game_id = record_dir.name
    out = {'game_id': game_id, 'decisions': 0, 'same': 0, 'different': [], 'errors': []}
    path = record_dir / 'decisions.jsonl'
    rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    for i, row in enumerate(rows):
        out['decisions'] += 1
        try:
            reply = bridge.decide(row['state'], row['your_color'], board, game_id=game_id,
                                  decision=row['decision'], offer=row['offer'],
                                  trade_answers=row['trade_answers'], banned=row['banned'])
        except Exception as exc:  # noqa: BLE001 (a replay reports every failure)
            out['errors'].append({'i': i, 'error': f'{type(exc).__name__}: {exc}'})
            continue
        if reply.get('action') == row['reply'].get('action'):
            out['same'] += 1
        else:
            out['different'].append({'i': i, 'recorded': row['reply'].get('action'), 'replayed': reply.get('action')})
    return out


# ---------------------------------------------------------------------------------------------
# Ladder HTTP client (daemon only)
# ---------------------------------------------------------------------------------------------

class LadderClient:
    RETRY_DELAYS = (1, 2, 5, 10, 30)

    def __init__(self, api_key: str, base_url: str = API_BASE, timeout: float = 30.0):
        if not api_key:
            raise ValueError('an API key is required')
        self.base_url, self.timeout = base_url.rstrip('/'), timeout
        self.headers = {'Authorization': f'Bearer {api_key}', 'Content-Type': 'application/json',
                        'User-Agent': 'openhex-bridge-client'}

    def _request(self, method: str, path: str, body: dict | None = None, params: dict | None = None,
                 retries: int = 5) -> tuple[int, dict]:
        url = self.base_url + path
        if params:
            url += '?' + '&'.join(f'{k}={v}' for k, v in params.items())
        data = json.dumps(body).encode() if body is not None else None
        for attempt in range(retries + 1):
            request = urllib.request.Request(url, data=data, method=method, headers=self.headers)
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    return response.status, json.loads(response.read() or b'{}')
            except urllib.error.HTTPError as exc:
                if exc.code in (502, 503, 504) and attempt < retries:
                    time.sleep(self.RETRY_DELAYS[min(attempt, len(self.RETRY_DELAYS) - 1)])
                    continue
                try:
                    payload = json.loads(exc.read() or b'{}')
                except ValueError:
                    payload = {}
                return exc.code, payload
            except (urllib.error.URLError, TimeoutError):
                if attempt >= retries:
                    raise
                time.sleep(self.RETRY_DELAYS[min(attempt, len(self.RETRY_DELAYS) - 1)])
        raise RuntimeError('unreachable')

    def _ok(self, method, path, **kw) -> dict:
        status, payload = self._request(method, path, **kw)
        if status >= 400:
            raise RuntimeError(f'{method} {path}: HTTP {status} {payload}')
        return payload

    def get_state(self, game_id: str) -> dict:
        return self._ok('GET', f'/api/games/{game_id}/state')

    def get_board(self, game_id: str) -> dict:
        return self._ok('GET', f'/api/games/{game_id}/board')

    def submit_action(self, game_id: str, action: dict, duration_ms: int | None = None) -> dict:
        body = {'action': action}
        if duration_ms is not None:
            body['duration_ms'] = int(duration_ms)
        try:  # a write is sent once: a resend after a lost reply could execute the move twice
            status, payload = self._request('POST', f'/api/games/{game_id}/actions', body=body, retries=0)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            return {'success': None, 'ambiguous': True, 'error': f'{type(exc).__name__}: {exc}', 'events': []}
        if status >= 500:  # the request may or may not have committed before the failure
            return {'success': None, 'ambiguous': True, 'error': f'HTTP {status} {payload}', 'events': []}
        if status >= 400 and 'success' not in payload:
            return {'success': False, 'error': f'HTTP {status} {payload}', 'events': []}
        return payload

    def action_log(self, game_id: str) -> list[dict]:
        """The game's public action log: ``bot_id``, ``action`` (as the server normalised it), ``success``."""
        return self._ok('GET', f'/api/games/{game_id}/action-log')

    def active_games(self) -> list[dict]:
        return self._ok('GET', '/api/games', params={'status': 'active'})

    def join_queue(self, mode: str) -> int:
        return self._request('POST', '/api/queue/join', body={'mode': mode})[0]

    def leave_queue(self, mode: str) -> int:
        return self._request('POST', '/api/queue/leave', body={'mode': mode})[0]

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)


# ---------------------------------------------------------------------------------------------
# Local table on the reference engine
# ---------------------------------------------------------------------------------------------

LADDER_4P = {'victory_points': 10, 'discard_limit': 7, 'num_players': 4, 'robber_mode': 'normal',
             'dice_mode': 'random'}  # services/game_manager.py create_game, modes 3p/4p


class LocalTable:
    """One 4-player game on the pinned reference engine, served through the ladder's view code.

    ``seats`` maps each color to a participant with ``step() -> 'over'|'acted'|'waiting'``
    (a ``SeatDriver`` on ``table.client(color)``, or a native OpenHex bot); ``sleep`` on a seat's
    client lets every other seat answer standing offers once.
    """

    def __init__(self, seed: int, *, config: dict | None = None, max_actions: int = 5000):
        oh = reference()
        from openhex.json_codec import convert_state_field_names, strip_static_board, to_json
        self.oh = oh
        self._to_json, self._strip, self._rename = to_json, strip_static_board, convert_state_field_names
        cfg = dict(LADDER_4P, **(config or {}))
        self.config = oh.GameConfig(victory_points=cfg['victory_points'], discard_limit=cfg['discard_limit'],
                                    num_players=cfg['num_players'], robber_mode=oh.RobberMode(cfg['robber_mode']),
                                    dice_mode=oh.DiceMode(cfg['dice_mode']))
        rng = random.Random(seed)
        colors = [oh.PlayerColor.RED, oh.PlayerColor.BLUE, oh.PlayerColor.WHITE, oh.PlayerColor.ORANGE]
        rng.shuffle(colors)
        self.board = oh.generate_standard_board(seed)
        self.state = oh.GameState.new_game(self.config, self.board, colors[:cfg['num_players']])
        # Typed state copy (fast_state_copy.TYPED_COPY): the pinned rules with deepcopy replaced by an exact typed
        # copier; it refuses unless the OpenHex sources match its pins. Decision- and trace-identical.
        from tools.openhex.fast_state_copy import fast_engine_type
        self.engine = fast_engine_type()(rng=random.Random(seed * 7919 + 1))
        self.seats: dict[str, object] = {}
        self.actions = 0
        self.max_actions = max_actions
        self.log: list[dict] = []
        self._events: list[dict] | None = None
        self._responding = False
        self._json: tuple | None = None

    @property
    def colors(self) -> list[str]:
        return [c.value for c in self.state.turn_order]

    def client(self, color: str) -> 'LocalClient':
        return LocalClient(self, color)

    # -- server views ---------------------------------------------------------------------------
    def view(self, color: str) -> dict:
        if self._json is None or self._json[0] is not self.state:
            state_json = self._to_json(self.state)
            # Remove static geometry before the server privacy filter copies the projection.
            self._strip(state_json)
            self._json = (self.state, state_json)   # one projection per state; the filter never mutates it
        filtered = filtered_view(self._json[1], color)
        self._rename(filtered)
        winner = self.state.winner.value if self.state.winner else None
        game = {'status': 'completed' if winner else 'active', 'current_player_color': self.state.current_player.value,
                'turn_number': self.state.turn_number, 'winner': winner}
        return {'game': game, 'state': filtered, 'your_color': color}

    def static_board(self) -> dict:
        board = self._to_json(self.board)
        return {'board': {'tiles': [{'hex': t['location'], **{k: v for k, v in t.items() if k != 'location'}}
                                    for t in board['tiles']],
                          'ports': [{'edge': p['vertices'], **{k: v for k, v in p.items() if k != 'vertices'}}
                                    for p in board['ports']],
                          'robberHex': board.get('robber')}}

    def submit(self, color: str, action: dict) -> dict:
        from openhex.json_codec import _action_from_json, normalize_action_fields, resolve_action_indices
        d = resolve_action_indices(normalize_action_fields(action))
        d['player'] = color
        try:
            parsed = _action_from_json(d)
        except Exception as exc:  # noqa: BLE001 (the server reports parse failures the same way)
            return {'success': False, 'events': [], 'error': f'Invalid action: {exc}'}
        result = self.engine.execute_action(self.state, parsed)
        self.log.append({'color': color, 'action': action, 'success': result.success, 'error': result.error})
        if not result.success:
            return {'success': False, 'events': [], 'error': result.error}
        self.state = result.state
        self.actions += 1
        if self._events is not None:
            from openhex.json_codec import _event_to_json
            self._events.extend(_event_to_json(event) for event in result.events)
        return {'success': True, 'events': [{'event': {'type': e.type}} for e in result.events], 'error': None}

    def respond(self, proposer: str) -> None:
        """Every other seat gets one look at the standing offers (the proposer's poll)."""
        if self._responding:
            return
        self._responding = True
        try:
            for color in self.colors:
                if color != proposer and color not in self.state.left_players:
                    self.seats[color].step()
        finally:
            self._responding = False

    # -- game loop ------------------------------------------------------------------------------
    def actors(self) -> list[str]:
        pa = self.state.pending_action
        if pa is not None and pa.type == 'discardResources' and pa.players:
            return [c.value for c in pa.players]
        return [self.state.current_player.value]

    def play(self) -> dict:
        stalls = 0
        while self.state.winner is None and self.actions < self.max_actions:
            before = self.actions
            for color in self.actors():
                self.seats[color].step()
            stalls = stalls + 1 if self.actions == before else 0
            if stalls > 3:
                raise RuntimeError(f'game stalled at {self.state.pending_action} for {self.actors()}')
        winner = self.state.winner.value if self.state.winner else None
        return {'winner': winner, 'actions': self.actions, 'turns': self.state.turn_number,
                'vp': {c.value: self.state.compute_vp(c) for c in self.state.turn_order}}


class LocalClient:
    """The ladder client interface for one seat of a ``LocalTable``."""

    def __init__(self, table: LocalTable, color: str):
        self.table, self.color = table, color

    def get_state(self, game_id: str) -> dict:
        return self.table.view(self.color)

    def get_board(self, game_id: str) -> dict:
        return self.table.static_board()

    def submit_action(self, game_id: str, action: dict, duration_ms: int | None = None) -> dict:
        return self.table.submit(self.color, action)

    def action_log(self, game_id: str) -> list[dict]:
        return [{'bot_id': e['color'], 'action': e['action'], 'success': e['success']} for e in self.table.log]

    def enable_events(self) -> None:
        if self.table._events is None:
            if self.table.actions:
                raise RuntimeError('the event stream must be enabled before the first action')
            self.table._events = []

    def get_events(self, after: int) -> list[dict]:
        from openhex.json_codec import convert_event_field_names

        events = self.table._events
        if events is None:
            raise RuntimeError('the event stream is disabled')
        start = max(0, after + 1)
        return [
            {'seq': index, 'event': convert_event_field_names(
                hidden_info().filter_event_for_player(events[index], self.color))}
            for index in range(start, len(events))
        ]

    def event_cursor(self) -> int:
        return len(self.table._events or ()) - 1

    def sleep(self, seconds: float) -> None:
        self.table.respond(self.color)
