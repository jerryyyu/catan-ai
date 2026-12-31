import type { Action, State } from './types';

/** An item the server guarantees to exist (a seat, vertex or tile it named). */
export function at<T>(items: readonly T[], index: number): T {
  const item = items[index];
  if (item === undefined) throw new RangeError(`No item ${index} of ${items.length}`);
  return item;
}

export function ownPlayer(state: State) {
  return state.players.find(p => p.resources !== null)!;
}

/** Button text for an action that is not drawn on the board. */
export function actionLabel(action: Action, state: State, seat: number): string {
  switch (action.type) {
    case 'bank_trade':
      return `${at(state.players, seat).trade_rates[action.give]} ${action.give} → 1 ${action.receive}`;
    case 'play_development':
      return `Play ${action.card.replaceAll('_', ' ')} ${action.resource ?? action.resources?.join(' + ') ?? ''}`;
    case 'discard':
      return `Discard ${action.resource}`;
    case 'steal':
      return `Steal from ${at(state.players, action.victim).name}`;
    default:
      return action.type.replaceAll('_', ' ');
  }
}
