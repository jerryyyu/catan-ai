"""Release 13. Verify local exports before importing the optional torch stack."""
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path

CHECKPOINTS = Path(__file__).resolve().parents[2] / 'checkpoints'
PRIMARY = 'planner_hybrid_158k'
ORIGINAL = 'planner_hybrid_205'
RELEASES = {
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
    "scripts/_worker_env.py": "f1a91b800e6379a109c82777ac8a466437a0141c80474a7124f5d399dea7611a",
    "scripts/artifact_guard.py": "eac91dcc5d2c0b594486875770c523e7dc76a1564391bfe0d77e5fb748886289",
    "scripts/direct_shards.py": "b42108ca0c315487f0c1345e3d5521fabde0045aa2d306b6703e013df7b135a2",
    "scripts/joint_beam.py": "74f454fb3f234dd9de9e4c7daf504603f6fc8ce42ec1bdb68507b6594ef1d919",
    "scripts/joint_cache.py": "64846e3a20079a73870a3457ef57ac8e9676f84e0625cdac6aff9f031a20860b",
    "scripts/joint_fit.py": "012f2bb565aba10866eb79333a4b53482909835ca1b66f5c967b8b4ed812e03d",
    "scripts/joint_inputs.py": "c9a3228fc6de30e14f2703d777ad44ba8cb37c37550cbab087c192a565d38a3d",
    "scripts/joint_model.py": "f80e1c817346a69df99416317338b5c56af512896e8ee066f54e26b91bf2cb38",
    "scripts/joint_native.py": "38079cfc724dcbb327aa7efe111afc92a45e3d13d7b82490f98e88e8f417f816",
    "scripts/joint_openhex.py": "040b713766f684c3b3fa3bfd656fefa486e032fb92a8e8f608ff39f427d11007",
    "scripts/joint_proposal.py": "75d2b1672627d74fe8466888df8059791c02494e57dd317b729bc7a55e435826",
    "scripts/joint_rank.py": "4e6a0f51df17331f4a6c441dc069441a545b744bdf4c27ded5d1904a01d8d3fc",
    "scripts/joint_routing.py": "fa3957891396b78448098ac3e741e938c0529bc45617755ac64e6b214aef7351",
    "scripts/joint_union.py": "ef4603f919dad864b8c1b04b8ee554d06511580fc363070c4362b6348ef685ae",
    "scripts/openhex_clone_data.py": "426d44910ba8d63a1ffe3d670c6e27fd04378ed61f9990fd41b1126670d83912",
    "scripts/openhex_replay_rows.py": "0585135c9b6e5b8807610d0214f7fd18146d08eab64abb7136f2710cf078c174",
    "scripts/rank_data.py": "71cf394ef3601c9f876bf22b3fad710dc909b3ba9d3001a4f7468808e0c0cdcf",
    "scripts/t13_policy_data.py": "8b13747f51fbe7a918b273e7ddfa9c1636b50ec7758a8a3e79b6639cf87e1861",
    "scripts/train_value.py": "aae042f4feba8ba7890413dbcadae6f9657998d2c19b1d62d8ce90df62a21096",
    "scripts/train_value_v2.py": "0d14619d209a660e37ecd5f075b1d20df68290566ebef22315c65572f1c3dbe3",
    "tools/openhex/__init__.py": "c5f0216c0f39c5ebf7ca8ef57bdde65a903ab704b3309fcb51d804b58015ec79",
    "tools/openhex/arena.py": "bf8e55441ff62310d92735e716e23fc97029ae34716cc6688934599307f583e5",
    "tools/openhex/board.py": "d19a78a15e5f3545234fa48da8db5e5a4570548ce35ec52bb4da432c786d39b5",
    "tools/openhex/client.py": "5c5e2b9426cb9da985363339983b9ed2e43c3a463689058d812ea9ad9dc34a7d",
    "tools/openhex/clone.py": "e2f7e0aefce9aa837f3c4879cb56bf807ee57561536635b6d200136bc9f14525",
    "tools/openhex/fast_state_copy.py": "0f2a1ac56c32a67319f677be5780a009cf4c7d2d3008b1e6ce577f9124f526dd",
    "tools/openhex/decide.py": "751a80ab5d345c2a3b9f121d6f59cc1bd5f47997323bd3a8121de83556c696ec",
    "tools/openhex/state.py": "e3276c20623f3c8b3535aeddc8ae0220a684cdf4c11e6c1e5dd2143962d58f85"
}


def _verify_dependencies():
    root = Path(__file__).resolve().parents[2]
    for name, expected in DEPENDENCIES.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'unverified hybrid dependency {name}')


def _runtime(raw):
    _verify_dependencies()
    import torch
    if torch.__version__.split('+')[0] != TORCH_VERSION:
        raise ValueError('unverified torch version')
    from scripts.joint_rank import ServingPlanner
    return ServingPlanner, _model(raw)


@lru_cache(maxsize=2)
def _model(raw):
    import numpy as np
    import torch
    from scripts.joint_model import JointModel
    from scripts.t13_policy_data import board_layout

    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        model = JointModel(board_layout(), width=64)
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        model.load_state_dict({k: torch.from_numpy(data[k]) for k in data.files}, strict=True)
    return model.eval()


def resolve(name):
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


def make_hybrid(name, rng, read_history=None):
    planner, model, digest = resolve(name)
    bot = planner(rng, model, PICKER.copy(), read_history)
    bot.joint_sha256 = digest
    return bot
