"""Offline shadow process only. Keep upstream planning, polling and virtual time intact."""
from contextlib import redirect_stdout
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np


def signal(logits, values, mask, picked, actor):
    """Sparse legal logits and independent discounted sigmoid values in ego order."""
    mask = np.asarray(mask)
    if mask.ndim != 1 or not np.isin(mask, (0, 1)).all() or np.shape(logits) != mask.shape:
        raise ValueError('invalid legal mask')
    ids = np.flatnonzero(mask)
    scores = np.asarray(logits, dtype=np.float64)[ids]
    v = np.asarray(values, dtype=np.float64)
    if not len(ids) or not np.isfinite(scores).all() or v.shape != (4,) or not ((0 <= v) & (v <= 1)).all():
        raise ValueError('invalid teacher output')
    rank = np.argsort(-scores, kind='stable')
    if actor not in range(4) or ids[rank[0]] != picked:
        raise ValueError('teacher choice mismatch')
    weights = np.exp(scores-scores.max())
    probs = weights / weights.sum()
    return dict(width=len(mask), ids=ids.tolist(), logits=scores.tolist(), pick=int(picked),
                order=ids[rank].tolist(), gap=float(scores[rank[0]]-scores[rank[1]]) if len(ids) > 1 else None,
                entropy=float(-np.dot(probs, np.log(probs.clip(min=1e-300)))),
                values=v.tolist(), seats=[(actor+i) % 4 for i in range(4)])


def install(records):
    from catanrl.bridge import openhex, trading
    from catanrl.search.evaluator import BatchEvaluator
    from catanatron.serialization import action_to_json
    from cppanatron.catanatron import to_catanatron_action

    base = openhex.OpenHexSeat
    judge = trading.TradeJudge

    class Shadow(base):
        def capture(self, game, row, mask, picked, forced):
            if game.num_players != 4 or self.memory or self.native.sample:
                raise AssertionError('requires stateless four-player greedy')
            evaluator = BatchEvaluator(self.native.model, device='cpu', heads='both', mode='strict')
            logits, values = evaluator(row[None])
            result = signal(logits[0], values[0], mask, picked, self.seat)
            space = self.native.action_space
            menu = []
            for index in result['ids']:
                action = space.decode(game, index)
                if space.index(game, action) != index or not any(action == a for a in game.playable_actions):
                    raise AssertionError('invalid decoded action')
                menu.append(action_to_json(to_catanatron_action(action))[1:])
            geometry = {}
            if not getattr(self, '_teacher_geometry_sent', False):
                geometry['vertices'] = {str(i): list(v) for i, v in self.board.vertex.items()}
                self._teacher_geometry_sent = True
            records.append(dict(kind='policy', forced=forced, menu=menu, **geometry,
                                observation_sha256=hashlib.sha256(row.tobytes()).hexdigest(), **result))

        def _act(self, row, mask, seed, game, tracker):
            pick = super()._act(row, mask, seed, game, tracker)
            self.capture(game, row, mask, pick, False)
            return pick

        def _choose(self, game, tracker, share=1):
            legal = list(game.playable_actions)
            start = len(records)
            chosen = super()._choose(game, tracker, share)
            if len(legal) == 1:
                space = self.native.action_space
                try:
                    picked = int(space.index(game, chosen))
                except (IndexError, ValueError):
                    records.append(dict(kind='unsupported', action=chosen.action_type.name))
                    return chosen
                mask = np.zeros(int(space.size), dtype=np.float32)
                mask[picked] = 1
                row = self.native.encode(game, self.seat).copy()
                row[-len(mask):] = mask
                self.capture(game, row, mask, picked, True)
            elif len(records) == start:
                records.append(dict(kind='unsupported', action=chosen.action_type.name))
            return chosen

    class Judge(judge):
        # Use exactly the samples scored by the judge. Never serialize sampled
        # worlds, features, or the per-world value vectors.
        capture_values = False
        scored = None

        def _values(self, rows):
            values = super()._values(rows)
            if self.capture_values:
                if self.scored is not None:
                    raise AssertionError('unexpected repeated judge evaluation')
                self.scored = values
            return values

        def _observe(self, fn, *args):
            self.capture_values = True
            try:
                choice = fn(*args)
                return choice, self.scored
            finally:
                self.capture_values = False
                self.scored = None

        def answer(self, game, seat, tracker, seed):
            give, get, proposer = trading.offer_of(game)
            choice, values = self._observe(super().answer, game, seat, tracker, seed)
            row = dict(kind='answer', actor=seat, proposer=proposer, give=list(give), get=list(get),
                       margin=self.accept_margin, accepted=bool(choice), samples=0, gain=None, std=None)
            if values is not None:
                k = (seat-proposer) % 4
                if len(values) % 2 or not len(values):
                    raise AssertionError('unpaired answer evaluations')
                gains = values[1::2, k] - values[0::2, k]
                row.update(samples=len(gains), gain=float(gains.mean()), std=float(gains.std()))
                if choice != (row['gain'] > self.accept_margin):
                    raise AssertionError('answer score mismatch')
            records.append(row)
            return choice

        def confirm(self, game, seat):
            partners = sorted(trading.acceptees_of(game), key=lambda q: (q-seat) % 4)
            choice, values = self._observe(super().confirm, game, seat)
            gains = (values[1:, 0]-values[0, 0]).tolist()
            candidates = [dict(partner=q, gain=g) for q, g in zip(partners, gains, strict=True)]
            records.append(dict(kind='confirm', actor=seat, margin=self.margin, pick=choice,
                                candidates=candidates))
            return choice


        def _front(self, game, seat, tracker, seed, offered):
            front = super()._front(game, seat, tracker, seed, offered)
            candidates = [dict(give=list(c.trade.give), get=list(c.trade.get), partner=int(c.partner),
                               gain=c.gain, partner_gain=c.partner_gain) for c in front]
            records.append(dict(kind='trade_front', actor=seat, margin=self.margin, candidates=candidates))
            return front

    openhex.OpenHexSeat = Shadow
    trading.TradeJudge = Judge


class Wire:
    def __init__(self, sink, records):
        self.sink, self.records = sink, records

    def write(self, text):
        reply = json.loads(text)
        if isinstance(reply.get('result'), dict):
            reply['result']['teacher'] = self.records
        self.sink.write(json.dumps(reply, allow_nan=False, separators=(',', ':'))+'\n')
        self.records.clear()

    def flush(self):
        self.sink.flush()


if __name__ == '__main__':
    path = Path(__file__).resolve().parents[1]/'tools/openhex/catanrl_worker.py'
    spec = importlib.util.spec_from_file_location('stock_worker', path)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    records = []
    worker.wire = Wire(sys.stdout, records)
    with redirect_stdout(sys.stderr):
        overlay = Path(sys.argv[4]).resolve()
        sys.path[:0] = [str(overlay/'native'), str(overlay/'upstream')]
        install(records)
        worker.main(*sys.argv[1:])
