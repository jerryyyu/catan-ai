import { useState } from 'react';
import type { Action, State } from './types';
import { at, ownPlayer } from './gameView';
import { RESOURCES as resources, bundle, clampCount, validOffer, type Bundle } from './tradeLogic';

const bundleText = (values: Bundle) => Object.entries(values).map(([r, n]) => `${n} ${r}`).join(', ');

export default function Trade({state, busy, act}: {state: State; busy: boolean; act: (a: Action) => void}) {
  const self = ownPlayer(state);
  const [recipient, setRecipient] = useState(() => state.players.find(p => p.seat !== self.seat)!.seat);
  const [give, setGive] = useState<Bundle>({});
  const [receive, setReceive] = useState<Bundle>({});
  const valid = validOffer(give, receive);
  return <section>
    {state.trade_offer && <p>{at(state.players, state.trade_offer.owner).name} offers {bundleText(state.trade_offer.give)} for {bundleText(state.trade_offer.receive)}.</p>}
    {state.legal_actions.map((a,i) => a.type === 'accept_trade' || a.type === 'reject_trade' ? <button key={i} disabled={busy} onClick={() => act(a)}>{a.type === 'accept_trade' ? 'Accept trade' : 'Decline trade'}</button> : null)}
    {state.phase === 'actions' && state.current === self.seat && <details><summary>Offer player trade</summary>
      <label>Partner <select value={recipient} onChange={e => setRecipient(Number(e.target.value))}>{state.players.filter(p => p.seat !== self.seat).map(p => <option key={p.seat} value={p.seat}>{p.name}</option>)}</select></label>
      {resources.map(r => <div key={r}><span>{r}</span><label> Give <input aria-label={`Give ${r}`} type="number" min={0} max={self.resources?.[r] ?? 0} value={give[r] ?? 0} onChange={e => setGive({...give, [r]: clampCount(e.target.value, self.resources?.[r] ?? 0)})}/></label><label> Receive <input aria-label={`Receive ${r}`} type="number" min={0} max={19} value={receive[r] ?? 0} onChange={e => setReceive({...receive, [r]: clampCount(e.target.value, 19)})}/></label></div>)}
      <button disabled={busy || !valid} onClick={() => act({type:'offer_trade', recipient, give:bundle(give), receive:bundle(receive)})}>Offer trade</button>
    </details>}
  </section>;
}
