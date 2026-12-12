"""Rerank the production trade candidates without changing eligibility or confirmation."""
import argparse
from contextlib import ExitStack
from dataclasses import replace
import json
from pathlib import Path
import time

import numpy as np
import torch

from catan_ai.bots import make_policy
from catan_ai.engine import BACKEND
from scripts.artifact_guard import publish, refuse_existing, sha256
from scripts.joint_bundle import Bundle, features
from scripts.joint_intent import OFFER
from scripts.joint_cache import unpack
from scripts.joint_fit import inventory
from scripts.joint_inputs import joint_inputs
from scripts.joint_model import JointModel, collate_joint
from scripts.joint_openhex import JointExtractor, continuation_games, fold_steps, offer_key
from scripts.joint_routing import PRODUCTION, scale_identity
from scripts.t13_policy_data import board_layout
from tools.openhex.arena import source_revision


CFG = dict(seed=172216, shard=2, games=101, bootstrap=2000, minimum_gain=.01, p95_ms=100,
           fit_revision='9eb1aa0181f7e48bd962e9156286aa159dcd2ed4',
           receipt='23b61f8cd2f4d70c5d9bc5375f82e3d2e81281034a7b7958e482a0a3a0ab56d8',
           gate='Conditional on teacher proposing, require paired game 95% lower bound over +1pp '
                'exact first proposal gain against production across all teacher offers and p95 below 100ms. '
                'Keep unreachable terms and empty menus. No timing policy or gameplay claim.')


def key(move):
    return offer_key(move['give'], move['receive'])


@torch.inference_mode()
def rerank(obs, events, candidates, model, bundle):
    """Keep recipients for production confirmation. The offer itself is broadcast."""
    if len(candidates) < 2:
        return candidates
    broadcasts = [dict(type='offer_trade', give=m['give'], receive=m['receive']) for _, m in candidates]
    inputs = joint_inputs(replace(obs, events=events), candidates=broadcasts)
    x, _ = collate_joint([(inputs, {})])
    tokens = model.encode(x['graph'], x['history'])
    scores = model.policy_logits(tokens, x['actions'], x['legal_mask'])
    revised = bundle(*features(x['graph'], tokens, x['actions']), scores, x['legal_mask'])[0]
    if not revised.isfinite().all():
        raise ValueError('nonfinite proposal score')
    return [candidates[i] for i in revised.argsort(descending=True, stable=True).tolist()]


class Probe(JointExtractor):
    def build(self, decision, obs, seat, **kwargs):
        if decision == 'actions':
            self.prior_offers = set(kwargs['made'])
        return super().build(decision, obs, seat, **kwargs)


def inspect_game(replay, data, bot, model, bundle, compare=None):
    extractor = Probe(replay)
    rows = []

    def capture(state, action):
        extractor.on_action(state, action)
        for j, (obs, moves, _) in enumerate(extractor.pending):
            i = len(extractor.rows) - len(extractor.pending) + j
            inputs, labels, seat, phase = extractor.rows[i]
            chosen = labels['policy']
            if phase != 'actions' or chosen < 0 or moves[chosen]['type'] != 'offer_trade':
                continue
            lo, hi = data['offsets'][i:i+2]
            if (chosen != data['labels'][i, 0] or seat != obs.seat
                    or not np.array_equal(data['actions'][lo:hi], inputs['actions'])
                    or not np.array_equal(data['graph'][i], np.asarray(inputs['graph'], dtype=np.float32))
                    or not np.array_equal(data['history'][i], inputs['history'])):
                raise ValueError('different teacher position')
            allowed = {key(m) for m in moves if m['type'] == 'offer_trade'}
            candidates = [(gain, m) for gain, m in bot.ranked_offers(obs, seat) if key(m) not in extractor.prior_offers]
            keys = [key(m) for _, m in candidates]
            if not set(keys) <= allowed or len(set(keys)) != len(keys):
                raise ValueError('invalid production offers')
            events = tuple(extractor.history[:i])
            if compare is None:
                baseline = candidates
                start = time.monotonic()
                revised = rerank(obs, events, candidates, model, bundle)
                ms = (time.monotonic()-start)*1000
            else:
                baseline, revised, ms = compare(obs, events, candidates, moves, extractor.prior_offers,
                                                bot, model, bundle)
            expanded = [key(m) for _, m in revised]
            if (not set(keys) <= set(expanded) <= allowed - extractor.prior_offers
                    or len(set(expanded)) != len(expanded) or bool(keys) != bool(expanded)):
                raise ValueError('invalid expanded menu')
            teacher = key(moves[chosen])
            rows.append(dict(index=i, candidates=len(expanded), covered=teacher in expanded,
                             prior_candidates=len(keys), prior_covered=teacher in keys,
                             asks_multiple=sum(moves[chosen]['receive'].values()) > 1,
                             original=bool(baseline and key(baseline[0][1]) == teacher),
                             revised=bool(revised and key(revised[0][1]) == teacher), ms=ms))

    final = fold_steps(replay, capture)
    if (len(extractor.rows) != len(data['labels']) or len(extractor.history) != len(extractor.rows)
            or {p['color']: p['botId'] for p in replay['players']}[final.winner.value] != replay['winnerBotId']):
        raise ValueError('incomplete replay')
    selected = data['labels'][:, 0]
    valid = selected >= 0
    expected = np.flatnonzero(valid)[data['actions'][data['offsets'][:-1][valid] + selected[valid], 1] == OFFER]
    if [r['index'] for r in rows] != expected.tolist():
        raise ValueError('missing proposal')
    return rows


def summarize(games, cfg):
    matrix = np.array([[len(rows), sum(r['candidates'] == 0 for r in rows),
                        *(sum(r[k] for r in rows) for k in ('asks_multiple', 'covered', 'original', 'revised'))]
                       for rows in games.values()])
    n, empty, multi, covered, old, new = matrix.sum(0)
    times = [r['ms'] for rows in games.values() for r in rows if r['candidates'] >= 2]
    if len(games) != cfg['games'] or not times or not np.isfinite(times).all():
        raise ValueError('missing comparisons')
    ids = np.random.default_rng(cfg['seed']).integers(len(games), size=(cfg['bootstrap'], len(games)))
    draws = matrix[ids].sum(1)
    if min(draws[:, 0]) <= 0:
        raise ValueError('empty resample')
    ci = np.quantile((draws[:, 5]-draws[:, 4])/draws[:, 0], [.025, .975]).tolist()
    p95 = np.quantile(times, .95)
    return dict(n=int(n), empty=int(empty), multi=int(multi), coverage=covered/n, original=old/n,
                revised=new/n, gain_ci95=ci, reranked=len(times), p95_ms=p95,
                passed=bool(ci[0] > cfg['minimum_gain'] and p95 < cfg['p95_ms']))


def run(root, fit, head, greedy, out, *, spec=CFG, compare=None):
    start = time.monotonic()
    refuse_existing(out)
    revision = source_revision()
    if revision['dirty'] or BACKEND != 'cython':
        raise ValueError('clean Cython required')
    torch.set_num_threads(1)
    torch.manual_seed(spec['seed'])
    identity = scale_identity(fit, root, spec)
    cfg = json.loads(Path('experiments/joint-172-scale.json').read_bytes())
    report = json.loads((head/'DONE.json').read_bytes())
    if (sha256(head/'DONE.json') != spec['receipt'] or not report['passed'] or report['identity'] != identity
            or sha256(head/'bundle.pt') != report['bundle_sha256']):
        raise ValueError('invalid bundle fit')
    model = JointModel(board_layout(), width=cfg['width']).eval()
    model.load_state_dict(torch.load(fit/'epoch-3.pt', map_location='cpu', weights_only=True)['state_dict'])
    bundle = Bundle(cfg['width']).eval()
    bundle.load_state_dict(torch.load(head/'bundle.pt', map_location='cpu', weights_only=True)['state_dict'])
    bot = make_policy(PRODUCTION, spec['seed'])
    shard = spec['shard']
    name = f'greedy-{shard}'
    seal = greedy/f'shard-{shard:05d}.receipt.json'
    games = {}
    with ExitStack() as stack:
        archives, hashes, roles = inventory(root, cfg, stack)
        expected = {s for n, s in roles['dev'] if n == name}
        seen = {s for _, s in report['train']} | {int(s) for group in report['outcomes'].values() for s in group}
        if expected & seen or sha256(seal) != cfg['source_sha256'][name]:
            raise ValueError('overlap or wrong shard')
        for replay in continuation_games(greedy, shard):
            seed = replay['seed']
            if seed in expected:
                if seed in games:
                    raise ValueError('duplicate game')
                games[seed] = inspect_game(replay, unpack(archives[name].read(str(seed))), bot, model, bundle, compare)
                if len(games) % 10 == 0:
                    print('games', len(games), flush=True)
    if (set(games) != expected or revision != source_revision() or identity != scale_identity(fit, root, spec)
            or sha256(head/'DONE.json') != spec['receipt'] or sha256(head/'bundle.pt') != report['bundle_sha256']
            or sha256(seal) != cfg['source_sha256'][name]):
        raise ValueError('changed or incomplete inputs')
    result = dict(revision=revision, backend=BACKEND, config=spec, fit=identity, production=bot.admission_identity(),
                  inputs=hashes, games=games, elapsed_s=time.monotonic()-start, truncated_seeds=[],
                  summary=summarize(games, spec))
    publish(out, lambda p: p.write_text(json.dumps(result, allow_nan=False)))
    print(result['summary'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for arg in ('root', 'fit', 'head', 'greedy', 'out'):
        parser.add_argument(arg, type=Path)
    run(**vars(parser.parse_args()))
