"""Random networks with the shapes of the pinned exports, so every seat plays on a machine without the weights."""
import json
from pathlib import Path
import zlib

import numpy as np

from catan_ai import hybrid_serving, tiles_value
from scripts import tiles_value_v3, two_nets, value_swap_seat

CHECKPOINTS = Path(__file__).resolve().parents[1] / 'checkpoints'
TOKEN_KINDS = [0] * tiles_value.N_TILES + [1] * tiles_value.N_PLAYERS + [2]


def generator(name: str) -> np.random.Generator:
    return np.random.default_rng(zlib.crc32(name.encode()))


def value_net(stem, cls):
    """The net the export at ``stem`` would load, with weights drawn from its name."""
    name = Path(stem).name
    meta = json.loads((CHECKPOINTS / f'{name}.meta.json').read_text())
    shapes, rng = meta.get('arrays') or meta['shapes'], generator(name)
    weights = {key[2:]: rng.normal(0, .12, shape) for key, shape in shapes.items() if key.startswith('w:')}
    scale = rng.normal(0, .1, shapes['mean']), rng.uniform(.5, 1.5, shapes['sd'])
    if cls is tiles_value_v3.TilesValueNetV3:
        net = cls.from_arrays(weights, *scale)
    else:
        net = cls.from_arrays(weights, *scale, tiles_value.tile_index(), weights['pos'] + weights['kind'][TOKEN_KINDS])
    net.meta = meta
    return net


def policy_net():
    import torch
    from scripts.joint_model import JointModel, board_layout
    model = JointModel(board_layout(), width=64)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            values = generator(name).normal(0, .3, tuple(parameter.shape))
            parameter.copy_(torch.from_numpy(values.astype('float32')))
    return model.eval()


def install_value_nets(monkeypatch) -> None:
    """Random v2 nets for ``load_arm`` and ``planner_pv2_tiles``; needs no torch."""
    monkeypatch.setattr(tiles_value, 'load_tiles_value_net',
                        lambda stem=tiles_value.TILES_V1, dtype=None: value_net(stem, tiles_value.TilesValueNet))


def install(monkeypatch) -> None:
    """Serve random networks wherever a pinned export would be loaded."""
    install_value_nets(monkeypatch)
    from scripts.joint_rank import ServingPlanner
    model, turn_stem = policy_net(), two_nets.PAIR[two_nets.TURN][0]

    def v3(stem, dtype=None):
        return value_net(stem, tiles_value_v3.TilesValueNetV3)

    monkeypatch.setattr(tiles_value_v3, 'load_tiles_value_net_v3', v3)
    monkeypatch.setattr(hybrid_serving, 'resolve', lambda name: (ServingPlanner, model, hybrid_serving.RELEASES[name][1]))
    monkeypatch.setattr(value_swap_seat, 'verify', lambda stem: {**value_swap_seat.PINS, **value_swap_seat.PINS_V3}[stem][0])
    monkeypatch.setattr(two_nets, 'check_pair', lambda stem: None)
    monkeypatch.setattr(two_nets, '_turn_net', lambda dtype: v3(turn_stem))
