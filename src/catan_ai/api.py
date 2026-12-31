from __future__ import annotations

import logging
import os
import secrets
import time
from copy import copy, deepcopy
from dataclasses import dataclass, field
from datetime import datetime, UTC
from threading import RLock
from pathlib import Path
from typing import Any, cast

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from .actions import Action
from .bots import Policy, PolicyName, make_policy
from .engine import Game, IllegalAction
from .observation import Observation
from . import hybrid_serving, pilot_store, serving
from .pilot_store import Record

from .experiments import source_files
from .local_checkpoint import CYTHON_PARAMETER_CHECKPOINT, select_parameter_checkpoint  # noqa: F401

select_parameter_checkpoint()


app = FastAPI(title="Catan AI")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@dataclass
class Session:
    game: Game
    human_seat: int
    bots: dict[int, Policy]
    game_id: str | None = None
    metadata: Record = field(default_factory=dict)
    trace: list[Record] = field(default_factory=list)


sessions: dict[str, Session] = {}
session_lock = RLock()


def persist(session: Session) -> None:
    if session.game_id is not None:
        pilot_store.save(session.game_id, {**session.metadata, 'trace': session.trace,
                                          'winner': session.game.winner, 'turn': session.game.turn})


def load_session(game_id: str) -> Session:
    if game_id in sessions:
        return sessions[game_id]
    try:
        record = pilot_store.load(game_id)
    except FileNotFoundError as exc:
        raise HTTPException(404, 'game not found') from exc
    if record['source'] != source_files():
        raise HTTPException(409, 'Saved match uses a different program version; its record is preserved.')
    if record['opponent'] not in serving.OPPONENTS:
        raise HTTPException(409, 'This opponent has been retired; its record is preserved.')
    game = Game.new(record['names'], record['seed'])
    human_seat = record.get('human_seat', 0)
    try:
        bots = {seat: make_policy(record['opponent'], record['seed'] * 31 + seat)
                for seat in range(4) if seat != human_seat}
        saved = {key: record[key] for key in serving.IDENTITY_KEYS if key in record}
        if any(serving.identity(bot) != saved for bot in bots.values()):
            raise ValueError('Saved weights differ')
    except (KeyError, OSError, ValueError, ImportError) as exc:
        raise HTTPException(409, 'Saved checkpoint unavailable or changed; record is preserved.') from exc
    for row in record['trace']:
        seat = row['seat']
        if seat != human_seat:
            if row.get('fallback') == serving.T12S and record['opponent'] in hybrid_serving.RELEASES:
                bots[seat] = _base_planner(bots[seat])
            try:
                chosen = bots[seat].choose(Observation.for_policy(game, seat, bots[seat]), seat)
            except Exception as exc:
                if record['opponent'] not in hybrid_serving.RELEASES:
                    raise
                raise HTTPException(409, 'Saved hybrid decision unavailable. Record preserved.') from exc
            if chosen != row['action']:
                raise HTTPException(409, 'Saved bot decisions do not replay; record is preserved.')
        game.apply(seat, row['action'])
    session = Session(game, human_seat, bots, game_id,
                      {k: v for k, v in record.items() if k not in ('trace', 'winner', 'turn')}, record['trace'])
    sessions[game_id] = session
    return session


class NewGame(BaseModel):
    name: str = "You"
    seed: int | None = None
    human_seat: int = Field(default=0, ge=0, le=3, strict=True)
    opponent: PolicyName | None = None      # None: the server default (``serving.status``)

    @field_validator('opponent')
    @classmethod
    def _offered(cls, value: PolicyName | None) -> PolicyName | None:
        if value is not None and value not in serving.OPPONENTS:
            raise ValueError(f'{value} is not offered to people')
        return value


class ActionBody(BaseModel):
    action: dict[str, Any]     # checked field by field, exactly, by the engine


def _base_planner(bot: Any) -> Policy:
    """Snapshot the T12s path of a hybrid before a potentially stateful neural decision."""
    base = copy(bot)
    base.rng = copy(bot.rng)
    base.stats = bot.stats.copy()
    if hasattr(bot, '_oh_made'):
        base._oh_made = list(bot._oh_made)
    base.neural = False   # the t12s planner alone
    return cast(Policy, base)


def advance_bots(session: Session, decision_cap: int = 200) -> None:
    decisions = 0
    while session.game.winner is None and session.game.current != session.human_seat:
        seat = session.game.current
        started = time.perf_counter()
        bot = session.bots[seat]
        view = Observation.for_policy(session.game, seat, bot)
        transition = {}
        if session.metadata.get('opponent') in hybrid_serving.RELEASES and getattr(bot, 'neural'):  # noqa: B009  (hybrids only)
            base = _base_planner(bot)
            try:
                action = bot.choose(view, seat)
            except Exception:
                logging.getLogger(__name__).exception('Hybrid inference failed for seat %d, switching to T12s', seat)
                action = base.choose(view, seat)
                session.bots[seat] = base
                transition['fallback'] = serving.T12S
        else:
            action = bot.choose(view, seat)
        session.game.apply(seat, action)
        session.trace.append({'seat': seat, 'action': deepcopy(action),
                              'seconds': time.perf_counter() - started, 'actor': 'bot', **transition})
        decisions += 1
        if decisions >= decision_cap:
            raise RuntimeError("bot decision cap reached")


@app.get("/api/healthz")
def health() -> dict[str, Any]:
    return {"ok": True, "games": len(sessions)}


@app.get("/api/bots")
def bots_info() -> dict[str, Any]:
    now = serving.status()
    return {'default': now.default, 'served': serving.SERVED, 'fallback_reason': now.reason,
            'fallback_detail': serving.public_detail(now.detail),
            'opponents': [{'policy': rung.policy, 'label': rung.label, 'available': rung.policy in now.available}
                          for rung in serving.LADDER]}


@app.post("/api/games")
def create_game(body: NewGame) -> dict[str, Any]:
    opponent = body.opponent or serving.status().default
    seed = body.seed if body.seed is not None else secrets.randbits(31)
    game_id = secrets.token_urlsafe(8)
    names = ["Ada", "Mina", "Lin"]
    names.insert(body.human_seat, body.name.strip() or "You")
    game = Game.new(names, seed)
    try:
        bots = {seat: make_policy(opponent, seed * 31 + seat) for seat in range(4) if seat != body.human_seat}
        weights, *others = (serving.identity(bot) for bot in bots.values())
        if any(other != weights for other in others):
            raise ValueError('Weights changed during game creation')
    except (KeyError, OSError, ValueError, ImportError) as exc:
        raise HTTPException(503, 'Requested bot checkpoint is not configured for this server version') from exc
    session = Session(
        game=game,
        human_seat=body.human_seat,
        bots=bots,
        game_id=game_id,
        metadata={'schema': 2, 'seed': seed, 'human_seat': body.human_seat,
                  'names': [p.name for p in game.players],
                  'opponent': opponent, 'source': source_files(),
                  'created_at': datetime.now(UTC).isoformat(),
                  'purpose': 'local pilot; not confirmatory human transfer', **weights},
    )
    with session_lock:
        persist(session)
        sessions[game_id] = session
        try:
            advance_bots(session)
        finally:
            persist(session)
    return {"game_id": game_id, "seat": body.human_seat, "state": game.public_state(body.human_seat),
            "opponent": opponent}


@app.get("/api/games/{game_id}")
def get_game(game_id: str) -> dict[str, Any]:
    with session_lock:
        session = load_session(game_id)
        advance_bots(session)
        persist(session)
        return session.game.public_state(session.human_seat)


@app.get('/api/games/{game_id}/replay')
def export_replay(game_id: str, step: int | None = Query(default=None, ge=0)) -> dict[str, Any]:
    with session_lock:
        session = load_session(game_id)
        total_steps = len(session.trace)
        selected = total_steps if step is None else step
        if selected > total_steps:
            raise HTTPException(422, 'Replay step exceeds the recorded match.')
        game = session.game
        if selected != total_steps:
            game = Game.new(session.metadata['names'], session.metadata['seed'])
            for row in session.trace[:selected]:
                game.apply(row['seat'], row['action'])
        return {'schema': 1, 'purpose': session.metadata['purpose'],
                'opponent': session.metadata['opponent'], 'created_at': session.metadata['created_at'],
                'human_seat': session.human_seat,
                'step': selected, 'total_steps': total_steps,
                'completed': game.winner is not None, 'state': game.public_state(session.human_seat),
                'events': game.observed_events(session.human_seat),
                'timings': [{'seat': r['seat'], 'actor': r['actor'], 'seconds': r['seconds']}
                            for r in session.trace[:selected]]}


@app.post("/api/games/{game_id}/actions")
def take_action(game_id: str, body: ActionBody) -> dict[str, Any]:
    with session_lock:
        session = load_session(game_id)
        try:
            started = time.perf_counter()
            session.game.apply(session.human_seat, cast(Action, body.action))
            session.trace.append({'seat': session.human_seat, 'action': deepcopy(body.action),
                                  'seconds': time.perf_counter() - started, 'actor': 'human'})
            advance_bots(session)
        except IllegalAction as exc:
            raise HTTPException(400, str(exc)) from exc
        finally:
            persist(session)
        return session.game.public_state(session.human_seat)


def _mount_web() -> None:
    configured = os.environ.get("CATAN_WEB_DIST")
    root = Path(configured) if configured else Path(__file__).resolve().parents[2] / "web" / "dist"
    if root.is_dir():
        app.mount("/", StaticFiles(directory=root, html=True), name="web")


from .rooms import router as room_router  # noqa: E402  (router needs `app` defined above)

app.include_router(room_router)
_mount_web()


def main() -> None:
    import uvicorn

    uvicorn.run("catan_ai.api:app", host="0.0.0.0", port=8000, reload=False)
