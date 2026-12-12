"""Freeze the latest verified #251 inventory, then run one matched epoch after #229."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path

from scripts.artifact_guard import sha256
from scripts.joint_append import read, stage
from scripts.joint_continue import check_lineage, compare, fit_epoch, panels
from scripts.joint_fit import inventory
from scripts.joint_panels import recipe, verify

PARENT = '57658357ca98aef4ea914a8a8142b8c40aad20cd'
FLOOR = 'd59fe209757e41a44c62668b91a71177435016bbce69c0d445fe6972b96eb713'
PINS = ('seed_sha256', 'seal_sha256', 'source_sha256', 'shard_revisions')


def extension(base, snapshot):
    if (set(snapshot) != {'inputs', 'dev_modulus', 'dev_residue', *PINS}
            or any(snapshot[k] != base[k] for k in ('dev_modulus', 'dev_residue'))
            or not set(base['inputs']) <= set(snapshot['inputs'])
            or any(snapshot[k].get(name) != base[k][name] for name in base['inputs'] for k in PINS)):
        raise ValueError('changed snapshot or prior shard')


def validate(done, old, ancestor, hashes, roles, checkpoint, *, revision=PARENT, prior="six"):
    if (done['revision'] != dict(head=revision, dirty=False) or done['backend'] != 'cython'
            or done['device'] != 'mps' or done['config'] != old or done['parent'] != ancestor
            or done['inputs'] != hashes or done['roles'] != json.loads(json.dumps(roles))
            or len(done['epochs']) != 1):
        raise ValueError('unexpected continuation identity')
    epoch = done['epochs'][0]
    if (epoch['epoch'] != 1 or epoch['sha256'] != checkpoint or epoch['train_s'] <= 0
            or epoch['train_rows'] < len(roles['train'])
            or set(done['baseline']) != set(panels(roles['dev'], recipe(prior)))):
        raise ValueError('incomplete continuation')
    result = compare(done['baseline'], epoch['metrics'], old)
    if any(done[k] != value for k, value in result.items()):
        raise ValueError('continuation gate mismatch')
    return dict(parent=ancestor, checkpoint=checkpoint, fit_passed=result['passed'])


def run(projects, receipt, out):
    def runs(name):
        return projects/f'catan-ai-joint-{name}-172'/'runs'

    old = recipe('continue')
    six_root = runs('mixed')/'input'
    previous = runs('continue')
    folder = previous/'continue1'
    path = folder/'DONE.json'
    checkpoint = folder/'epoch-1.pt'
    floor = runs('append')/'snapshot2/inventory.json'

    def parent(stack):
        if sha256(path) != receipt or sha256(floor) != FLOOR:
            raise ValueError('changed continuation or minimum snapshot')
        ancestor = verify(six_root, runs('scale')/'scale1', runs('expand')/'expand1',
                          runs('six')/'six1', stack)[2]
        check_lineage(six_root, previous/'input', recipe('six'), old)
        _, hashes, roles = inventory(previous/'input', old, stack)
        identity = validate(read(path), old, ancestor, hashes, roles, sha256(checkpoint))
        return dict(identity, receipt=receipt, minimum_snapshot=FLOOR)

    with ExitStack() as stack:
        parent(stack)
    out.mkdir(exist_ok=False)
    root = out/'input'
    stage(projects, root)
    snapshot = read(root/'inventory.json')
    extension(old, snapshot)
    extension(read(floor), snapshot)
    cfg = dict(old, **snapshot, seed=172256,
               stage='One more pass from frozen #229 regardless of research gate. '
                     'New DEV means archives beyond #229. No promotion.',
               snapshot_sha256=sha256(root/'inventory.json'))
    def checked_parent(stack):
        if sha256(root/'inventory.json') != cfg['snapshot_sha256'] or sha256(floor) != FLOOR:
            raise ValueError('snapshot changed during training')
        return parent(stack)

    fit_epoch(root, cfg, old, checked_parent, checkpoint, out/'fit')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('projects', type=Path)
    parser.add_argument('receipt', help='independently verified SHA256 of #229 DONE.json')
    parser.add_argument('out', type=Path)
    run(**vars(parser.parse_args()))
