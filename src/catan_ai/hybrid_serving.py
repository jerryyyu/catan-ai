"""Release 13. Verify local exports before importing the optional torch stack."""
from __future__ import annotations

from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path
import random
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from scripts.joint_model import JointModel
    from scripts.joint_rank import ServingPlanner

Hybrid = Literal['planner_hybrid_158k', 'planner_hybrid_205']

CHECKPOINTS = Path(__file__).resolve().parents[2] / 'checkpoints'
PRIMARY: Hybrid = 'planner_hybrid_158k'
ORIGINAL: Hybrid = 'planner_hybrid_205'
RELEASES: dict[str, tuple[str, str, str]] = {
    PRIMARY: ('u158', '0f60c29f02fcf25a9c4444062bb6394ca7e14bf879ae4e3652a20c18e653c7b4',
              '00453f286a71ed2fb2d01a4b2bac16487a4b6b763ea1414fc328ed5c0092181a'),
    ORIGINAL: ('field-172', '928ec835c220a421abf19dfad5afd857035ef968f3efea6071d08153ea7ab10d',
               'd10a54e20ee28606e4c4cf8bf158f9cf8bbf1bc17db5cf5e96678be3672e41e8'),
}
PICKER = dict(width=4, depth=5, prior_weight=.05, max_penalty=.15)


# Included in the source-bound parameter checkpoint. Changes to these dependencies
# require explicit release review even though they live outside src/catan_ai.
TORCH_VERSION = '2.15.0'
DEPENDENCIES = {
    "scripts/joint_inputs.py": "c9a3228fc6de30e14f2703d777ad44ba8cb37c37550cbab087c192a565d38a3d",
    "scripts/joint_model.py": "96db195dde702affac63d93205a8aa8ec067b68a2e3a4ce06d23bb8c98cf3edc",
    "scripts/joint_rank.py": "849cdc31309509e2ce430b0299ce445e0dac683483296c36706429675b0622a0",
}


def _verify_dependencies() -> None:
    root = Path(__file__).resolve().parents[2]
    for name, expected in DEPENDENCIES.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'unverified hybrid dependency {name}')


def _runtime(raw: bytes) -> tuple[type[ServingPlanner], JointModel]:
    _verify_dependencies()
    import torch
    if torch.__version__.split('+')[0] != TORCH_VERSION:
        raise ValueError('unverified torch version')
    from scripts.joint_rank import ServingPlanner
    return ServingPlanner, _model(raw)


@lru_cache(maxsize=2)
def _model(raw: bytes) -> JointModel:
    import numpy as np
    import torch
    from scripts.joint_model import JointModel, board_layout

    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        model = JointModel(board_layout(), width=64)
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        model.load_state_dict({k: torch.from_numpy(data[k]) for k in data.files}, strict=True)
    served: JointModel = model.eval()   # torch is optional, so its types may be unknown
    return served


def resolve(name: str) -> tuple[type[ServingPlanner], JointModel, str]:
    stem, digest, meta_digest = RELEASES[name]
    try:
        raw = (CHECKPOINTS / f'{stem}.npz').read_bytes()
        meta = (CHECKPOINTS / f'{stem}.meta.json').read_bytes()
        if (hashlib.sha256(raw).hexdigest() != digest or hashlib.sha256(meta).hexdigest() != meta_digest
                or json.loads(meta)['npz_sha256'] != digest):
            raise ValueError('release hash mismatch')
        planner, model = _runtime(raw)
        return planner, model, digest
    except Exception as exc:
        raise ValueError(f'{name} unavailable ({type(exc).__name__})') from exc


def make_hybrid(name: Hybrid, rng: random.Random, read_history: Any = None, net: Any = None) -> ServingPlanner:
    planner, model, digest = resolve(name)
    bot = planner(rng, model, PICKER.copy(), read_history, net)
    bot.joint_sha256 = digest
    return bot
