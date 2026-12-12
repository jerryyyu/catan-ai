"""Fixed DEV comparisons after each continuation. Never select games by model performance."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import json
import time

import torch

from scripts import joint_panels as panel
from scripts.joint_grow import FLOOR, check_lineage, extension, inventory, read, recipe, sha256, validate

SIX = '46cab3b42e9f47fe4f213197c95af20baad167033dc4eef8877b0cd6a30a9dc7'
GROW = '58d287c624df4c6212f344e35c042921d85d4d53'


def matched(opening, turns, six):
    """Replace #185 in the diagnostic column only. Preserve P1 and T12s."""
    if set(opening) != set(turns) or set(turns) != set(six):
        raise ValueError('unmatched games')
    a, b = {}, {}
    for key, game in six.items():
        a[key] = [dict(row, policy=prev, value_win=prev['probability'])
                  for row, prev in zip(opening[key], game['setup'], strict=True)]
        b[key] = [dict(row, joint=prev['probability'])
                  for row, prev in zip(turns[key], game['end'], strict=True)]
    return a, b


def inputs(projects, receipt, grown, stack):
    def runs(name):
        return projects/f'catan-ai-joint-{name}-172'/'runs'

    root = runs('mixed')/'input'
    archives, entries, six = panel.verify(root, runs('scale')/'scale1', runs('expand')/'expand1',
                                         runs('six')/'six1', stack)
    opening, turns = panel.controls(runs('setup')/'setup1.json', runs('endturn')/'eval1.json', six, entries)
    ref = runs('panels')/'six1.json'
    if sha256(ref) != SIX:
        raise ValueError('changed six-source control')
    control = read(ref)
    if control['fit'] != six or panel.summarize(control['games'], opening, turns) != control['metrics']:
        raise ValueError('changed reference fit or metrics')
    a, b = matched(opening, turns, control['games'])

    def checked(folder, data, cfg, parent, pin, **kwargs):
        checkpoint = folder/'epoch-1.pt'
        if sha256(folder/'DONE.json') != pin:
            raise ValueError('changed receipt')
        _, hashes, roles = inventory(data, cfg, stack)
        if not set(map(tuple, entries)) <= set(map(tuple, roles['dev'])):
            raise ValueError('missing DEV boards')
        identity = validate(read(folder/'DONE.json'), cfg, parent, hashes, roles, sha256(checkpoint), **kwargs)
        return checkpoint, dict(identity, receipt=pin)

    old = recipe('continue')
    previous = runs('continue')
    check_lineage(root, previous/'input', recipe('six'), old)
    path, fit = checked(previous/'continue1', previous/'input', old, six, receipt)
    if grown:
        base = runs('grow')/'grow1'
        snap = base/'input/inventory.json'
        floor = runs('append')/'snapshot2/inventory.json'
        if sha256(floor) != FLOOR:
            raise ValueError('changed minimum inventory')
        extra = read(snap)
        extension(old, extra)
        extension(read(floor), extra)
        cfg = dict(old, **extra, seed=172256, snapshot_sha256=sha256(snap),
                   stage='One more pass from frozen #229 regardless of research gate. '
                         'New DEV means archives beyond #229. No promotion.')
        path, fit = checked(base/'fit', base/'input', cfg, dict(fit, minimum_snapshot=FLOOR),
                            grown, revision=GROW, prior='continue')
    return archives, entries, a, b, path, fit


def run(projects, receipt, out, grown=None):
    start = time.monotonic()
    rev = panel.source_revision()
    if rev['dirty'] or panel.BACKEND != 'cython':
        raise ValueError('clean Cython required')
    panel.refuse_existing(out)
    torch.set_num_threads(1)
    torch.manual_seed(panel.CFG['seed'])
    games = {}
    with ExitStack() as stack:
        archives, entries, a, b, path, fit = inputs(projects, receipt, grown, stack)
        model = panel.JointModel(panel.board_layout(), width=recipe('continue')['width']).eval()
        model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)['state_dict'])
        for name, seed in entries:
            key = str(seed)
            games[key] = panel.score(model, panel.unpack(archives[name].read(key)), a[key], b[key])
    with ExitStack() as stack:
        if inputs(projects, receipt, grown, stack)[-1] != fit or panel.source_revision() != rev:
            raise ValueError('changed inputs')
    config = dict(panel.CFG, diagnostic_parent=SIX,
                  gate=panel.CFG['gate'].replace('#185', '#210'))
    result = dict(config=config, revision=rev, backend=panel.BACKEND, fit=fit, games=games,
                  metrics=panel.summarize(games, a, b), elapsed_s=time.monotonic()-start, truncated_seeds=[])
    panel.publish(out, lambda p: p.write_text(json.dumps(result, allow_nan=False)))
    print(result['metrics'])
    print(sha256(out))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('projects', type=Path)
    parser.add_argument('receipt')
    parser.add_argument('out', type=Path)
    parser.add_argument('--grown')
    run(**vars(parser.parse_args()))
