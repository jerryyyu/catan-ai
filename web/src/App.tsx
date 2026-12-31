import { useEffect, useState } from "react";
import type { Action, State } from "./types";
import Board from "./Board";
import Trade from "./Trade";
import Replay from "./Replay";
import Room from './Room';
import { jsonPost, requestJson } from './api';
import { actionLabel, at, ownPlayer } from './gameView';
import { RESOURCES } from './tradeLogic';

const ORIGINAL_HYBRID = 'planner_hybrid_205';
const T12S = 'planner_pv2_tiles_va_p1_oh_et_t12s';

/** Local weights a trained opponent needs; the server reports each as `<name>_available`. */
type Weights = 'served' | 'checkpoint' | 'p1et' | 'p1' | 't9' | 'tiles';
type BotsResponse = Partial<Record<`${Weights}_available`, boolean>> & { default?: string; fallback_reason?: string | null };
type Bots = { default: string; fallbackReason: string | null; available: Record<Weights, boolean> };

function readBots(data: BotsResponse | null, fallbackReason: string | null = null): Bots {
  const has = (name: Weights) => data?.[`${name}_available`] ?? data?.served_available ?? false;
  return {
    default: data?.default ?? '',
    fallbackReason: data?.fallback_reason ?? fallbackReason,
    available: { served: has('served'), checkpoint: has('checkpoint'), p1et: has('p1et'), p1: has('p1'), t9: has('t9'), tiles: has('tiles') },
  };
}

const OPPONENTS: readonly { value: string; label: string; needs?: Weights }[] = [
  { value: 'heuristic', label: 'Heuristic' },
  { value: 'mc', label: 'Monte Carlo LCB (experimental)' },
  { value: 'planner_hybrid_158k', label: 'Unified hybrid 158k (served default)', needs: 'served' },
  { value: ORIGINAL_HYBRID, label: 'Original unified hybrid' },
  { value: T12S, label: 'Trained planner, T12s (previous default)', needs: 'served' },
  { value: 'planner_pv2_tiles_va_p1_oh_et', label: 'Trained planner, expansion and trade offers', needs: 'p1et' },
  { value: 'planner_pv2_tiles_va_p1', label: 'Trained planner, learned opening placement', needs: 'p1' },
  { value: 'planner_pv2_tiles_va_t9', label: 'Trained planner, retrained value net', needs: 't9' },
  { value: 'planner_pv2_tiles', label: 'Trained planner with value search', needs: 'tiles' },
  { value: 'planner_offer_accept', label: 'Trained planner, no value search', needs: 'checkpoint' },
  { value: 'planner_offer_guard', label: 'Trained planner, offers ignore refusals', needs: 'checkpoint' },
  { value: 'planner_unified_offer', label: 'Trained planner, unguarded offers', needs: 'checkpoint' },
  { value: 'planner_unified', label: 'Trained planner, no trade offers', needs: 'checkpoint' },
  { value: 'planner_devfix', label: 'Trained planner, build search only', needs: 'checkpoint' },
  { value: 'planner_parameter', label: 'Trained planner, before the card fix', needs: 'checkpoint' },
  { value: 'tactical', label: 'Tactical (fallback)' },
  { value: 'mc_mean', label: 'Monte Carlo mean (experimental, slower)' },
  { value: 'learned', label: 'Learned baseline (experimental)' },
];

function OpponentOptions({ bots }: { bots: Bots | null }) {
  const onFallbackHybrid = bots?.default === ORIGINAL_HYBRID;
  // T12s is served by the fallback chain, so it stays selectable when the chain has reached it.
  const t12sServed = onFallbackHybrid || bots?.default === T12S;
  return OPPONENTS.filter(o => o.value !== ORIGINAL_HYBRID || onFallbackHybrid).map(({ value, label, needs }) =>
    <option key={value} value={value} disabled={Boolean(bots && needs && !bots.available[needs]) && !(value === T12S && t12sServed)}>{label}</option>);
}

/** What the server plays instead of the served bot: its named default, else the best weights it still has. */
const DEFAULT_IN_USE: Record<string, string> = {
  [ORIGINAL_HYBRID]: 'Using the original unified hybrid.',
  [T12S]: 'Using the T12s planner.',
};
const WEIGHTS_IN_USE: readonly [Weights, string][] = [
  ['p1et', 'Using the trained planner with its previous value net.'],
  ['p1', 'Using the trained planner without its expansion and trade-offer changes.'],
  ['t9', 'Using the trained planner with its previous opening placement.'],
  ['tiles', 'Using the trained planner with the previous value net.'],
  ['checkpoint', 'Using the trained planner without value search.'],
];

function FallbackNotice({ bots }: { bots: Bots }) {
  const { available, fallbackReason } = bots;
  if (!available.checkpoint) return <p className="error">Trained planner unavailable on this server version. Using Tactical.{fallbackReason && ` (${fallbackReason})`}</p>;
  if (available.served || !fallbackReason) return null;
  const inUse = DEFAULT_IN_USE[bots.default] ?? WEIGHTS_IN_USE.find(([name]) => available[name])?.[1];
  return <p className="error">{fallbackReason}. {inUse}</p>;
}

const DEVELOPMENT: readonly Action['type'][] = ['buy_development', 'play_development'];
const CARD_CHOICE: readonly Action['type'][] = ['discard', 'steal'];
const PHASE_HINTS: Record<string, string> = {
  setup_settlement: 'Choose a glowing intersection.',
  setup_road: 'Choose a glowing road.',
  robber: 'Move the robber to a highlighted tile.',
};
const PILOT_LABELS: Partial<Record<Action['type'], string>> = {
  roll: 'Roll dice', end_turn: 'End turn', buy_development: 'Buy development card',
};

export default function App() {
  const [hash, setHash] = useState(location.hash);
  useEffect(() => {
    const changed = () => setHash(location.hash);
    window.addEventListener('hashchange', changed);
    return () => window.removeEventListener('hashchange', changed);
  }, []);
  return hash.startsWith('#room') ? <Room key={hash}/> : <><a href="#room">Private three-human match</a><Pilot/></>;
}

function Pilot() {
  const [gameId, setGameId] = useState<string | null>(null);
  const [state, setState] = useState<State | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  // Empty until /api/bots answers; then the server's default (served bot or its fallback).
  const [opponent, setOpponent] = useState('');
  const [bots, setBots] = useState<Bots | null>(null);
  const [humanSeat, setHumanSeat] = useState(0);
  const [showReplay, setShowReplay] = useState(false);

  useEffect(() => {
    let active = true;
    const show = (next: Bots) => {
      if (!active) return;
      setBots(next);
      setOpponent(current => current || next.default || 'tactical');
    };
    fetch('/api/bots').then(response => response.ok ? response.json() : null)
      .then(data => show(readBots(data)))
      .catch(() => show(readBots(null, 'Bot list unavailable')));
    return () => { active = false; };
  }, []);

  useEffect(() => {
    const saved = localStorage.getItem('catan-pilot-game');
    if (!saved) return;
    let active = true;
    setBusy(true);
    requestJson<State>(`/api/games/${encodeURIComponent(saved)}`, 'Could not resume saved game')
      .then(data => { if (active) { setGameId(saved); setState(data); } })
      .catch(e => { if (active) setError(e instanceof Error ? e.message : String(e)); })
      .finally(() => { if (active) setBusy(false); });
    return () => { active = false; };
  }, []);

  async function perform(task: () => Promise<void>) {
    setBusy(true); setError(null);
    try { await task(); } catch (e) { setError(e instanceof Error ? e.message : String(e)); }
    finally { setBusy(false); }
  }

  const newGame = () => perform(async () => {
    const data = await requestJson<{ game_id: string; state: State; opponent: string; model_loaded?: boolean }>(
      '/api/games', 'Could not start game', jsonPost({ name: 'You', opponent, human_seat: humanSeat }));
    setGameId(data.game_id); setState(data.state);
    localStorage.setItem('catan-pilot-game', data.game_id);
    if (data.opponent === 'learned' && data.model_loaded === false) {
      setError('Learned model unavailable. These opponents use Tactical.');
    }
  });

  async function act(action: Action) {
    if (!gameId) return;
    await perform(async () => setState(await requestJson<State>(`/api/games/${gameId}/actions`, 'Action failed', jsonPost({ action }))));
  }

  if (!state) return <main className="landing">
    <div className="eyebrow">A reproducible game lab</div><h1>Catan<br/><em>AI</em></h1>
    <p>Play the bots. Measure the next idea. Keep the engine honest.</p>
    <label>Opponents <select aria-label="Opponents" value={opponent} onChange={e => setOpponent(e.target.value)} disabled={busy}><OpponentOptions bots={bots}/></select></label>
    <label>Your seat <select aria-label="Your seat" value={humanSeat} onChange={e => setHumanSeat(Number(e.target.value))} disabled={busy}>{[0, 1, 2, 3].map(seat => <option key={seat} value={seat}>Seat {seat + 1}</option>)}</select></label>
    <button onClick={newGame} disabled={busy || !opponent}>Start a game</button>
    {bots && <FallbackNotice bots={bots}/>}{error && <p className="error">{error}</p>}
  </main>;

  if (showReplay && gameId) return <Replay gameId={gameId} close={() => setShowReplay(false)}/>;
  const buttons = (types: readonly Action['type'][]) => state.legal_actions.filter(a => types.includes(a.type)).map((a, i) =>
    <button key={i} disabled={busy} onClick={() => act(a)}>{PILOT_LABELS[a.type] ?? actionLabel(a, state, self.seat)}</button>);
  const self = ownPlayer(state);
  const trades = buttons(['bank_trade']);
  return <main className="game-shell">
    <header><div><span className="mark">CA</span><strong>Catan AI Lab</strong></div><button disabled={busy} onClick={() => setShowReplay(true)}>Review match</button><a href={`/api/games/${gameId}/replay`} download={`catan-pilot-${gameId}.json`}>Download replay</a><button className="quiet" disabled={busy} onClick={newGame}>New game</button></header>
    <section className="players">{state.players.map(p => <article key={p.seat} className={state.current === p.seat ? "active" : ""}><div className={`avatar p${p.seat}`}>{p.name[0]}</div><div><strong>{p.name}</strong><small>{p.points} points · {p.resource_count} cards</small></div></article>)}</section>
    <section className="table"><Board state={state} onAction={act} disabled={busy}/></section>
    <aside className="panel"><div className="turn"><span>Turn {state.turn + 1}</span><strong>{state.last_event}</strong></div>
      <Trade key={gameId} state={state} busy={busy} act={act}/>
      <div aria-label="Longest Road">{state.players.filter(p => p.longest_road).map(p => <p key={p.seat}>{p.name}: Longest Road ({p.road_length}) · 2 points</p>)}</div>
      <div aria-label="Development cards"><p>Your development cards: {self.development?.map(c => c.replaceAll('_', ' ')).join(', ') || 'None'}</p>{state.players.map(p => <p key={p.seat}>{p.name}: {p.development_count} cards, {p.knights} knights{p.largest_army ? ' · Largest Army (2 points)' : ''}</p>)}</div>
      <details className="trades"><summary>Development card actions</summary>{buttons(DEVELOPMENT)}</details>
      {state.rolled && <div className="dice">{state.rolled}</div>}
      {self.resources && <div className="hand">{RESOURCES.map(r => <div key={r}><i className={r}/><span>{r}</span><strong>{self.resources![r]}</strong></div>)}</div>}
      <div className="actions">{buttons(['roll', 'end_turn'])}</div>
      {state.phase === "discard" && <p>Discard {state.discard_remaining} more cards.</p>}
      <div className="actions">{buttons(CARD_CHOICE)}</div>
      {trades.length > 0 && <details className="trades"><summary>Maritime trade</summary>{trades}</details>}
      <p className="hint">{PHASE_HINTS[state.phase] ?? 'Affordable builds glow on the board.'}</p>
      {state.winner !== null && <div className="winner">{at(state.players, state.winner).name} wins</div>}{error && <p className="error">{error}</p>}
    </aside>
  </main>;
}
