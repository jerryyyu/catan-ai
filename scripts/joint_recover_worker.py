"""Run under the sealed T13 producer checkout. Return labels only after exact replay."""
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys

from catan_ai.bots import make_policy
from catan_ai.engine import BACKEND, Game
from catan_ai.experiments import source_files
from catan_ai.observation import Observation
from catan_ai.tiles_value import use_tiles_dtype
from scripts.direct_shards import _loaded_bot_identity


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def identity(seal):
    prov = seal['provenance']
    head = subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    if (BACKEND!='cython' or head!=prov['source_revision'] or prov['dirty_paths']
            or subprocess.check_output(['git','status','--porcelain','--','src','scripts'])):
        raise ValueError('wrong producer checkout')
    for name,pin in prov['scripts_sha256'].items():
        if digest((Path('scripts')/name).read_bytes())!=pin:
            raise ValueError('changed producer script')
    bound = Path('checkpoints/planner_parameter.cython.json').read_bytes()
    local = json.loads(bound)
    original = prov['source_files']
    if local['source']!=source_files(include_tiles_binary=False):
        raise ValueError('incorrect local binding')
    for name in set(original)|set(local['source']):
        if name not in ('engine_binary','scoring_binary') and local['source'][name]!=original[name]:
            raise ValueError('changed engine source')
    restored = dict(local,source=original)
    if digest((json.dumps(restored,indent=1)+'\n').encode())!=seal['bot_identity']['checkpoint_sha256']:
        raise ValueError('different checkpoint weights')
    return dict(seal['bot_identity'],checkpoint_sha256=digest(bound))


def replay(record, policy, expected):
    seed = record['seed']
    game = Game.new(record['players'],seed)
    with use_tiles_dtype('float64'):
        bots = [make_policy(policy,seed*17+i+1) for i in range(4)]
    if any(_loaded_bot_identity(bot)!=expected for bot in bots):
        raise ValueError('different networks or precision')
    streams = [random.Random(seed*17+i+1) for i in range(4)]
    draws = []
    for step,(seat,action) in enumerate(record['actions']):
        if seat!=game.current or game.winner is not None:
            raise ValueError('invalid actor or terminal')
        bot = bots[seat]
        view = Observation.for_policy(game,seat,bot)
        kinds = {a['type'] for a in view.actions}
        trigger = view.phase=='actions' and 'end_turn' in kinds and bool({'build_city','build_settlement'} & kinds)
        explore = trigger and streams[seat].random()<.05
        before = bot.explored
        decision = bot.choose(view,seat)
        if bot.explored-before!=int(explore) or bot.rng.getstate()!=streams[seat].getstate():
            raise ValueError(f'RNG divergence {seed} {step} {seat} {view.phase}')
        if json.loads(json.dumps(decision))!=action:
            raise ValueError(f'producer move mismatch {seed} {step}')
        if trigger:
            target = None if explore or action['type']=='offer_trade' else list(view.actions).index(decision)
            draws.append([step,seat,explore,target])
        game.apply(seat,decision)
    if (game.winner,game.turn)!=(record['winner'],record['turns']) or game.winner is None:
        raise ValueError('wrong outcome')
    return dict(seed=seed,draws=draws)


if __name__=='__main__':
    seal = json.loads(sys.stdin.readline())
    expected = identity(seal)
    print(json.dumps(expected),flush=True)
    for line in sys.stdin:
        print(json.dumps(replay(json.loads(line),seal['config']['policy'],expected)),flush=True)
    if identity(seal)!=expected:
        raise ValueError('producer changed')
