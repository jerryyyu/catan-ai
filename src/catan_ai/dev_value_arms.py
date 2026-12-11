"""T12 DEV candidates (experiments/t12-dev.json): ``planner_pv2_tiles_t12dev_<arm>`` for arm t12a, t12b, t12s.

Each candidate is the served T9 policy (``value_arms_serving.ValueArmPlanner``: ``planner_pv2_tiles_buyfix`` scoring)
with only its actions-phase value net replaced by the T12 arm, exported for NumPy serving by
``scripts/export_t12_dev.py`` to ``checkpoints/value_tiles_dev_<arm>.{npz,meta.json}`` (local, never committed).

The arm's identity lives in its DEV declaration, not in code: ``experiments/t12-self-screen-<arm>.json`` carries an
``artifact`` pin (npz and .pt SHA-256). The loader fails closed unless the pin is bound, the npz bytes hash to it, the
metadata agrees with it and names this arm and declaration, and the bytes are not a release export
(``value_arms_serving.RELEASE_NPZ``). These names never reach the served API: ``api.py`` lists its policies
explicitly and ``value_arms_serving.make`` refuses arms it does not pin.

``DevTilesValueNet`` serves the NumPy forward pass at the trained depth (t12b adds two encoder layers to T9's four),
reusing ``TilesValueNet`` unchanged: same verification, same per-layer arithmetic, only the layer count is read
from the weights. The fused C kernel is the four-layer net's, so a deeper net always takes the NumPy path
(the evaluator runs float64, which never uses the kernel).

OH1 arms (``OH1_ARMS``, experiments/value-oh1.json: T9 fine-tuned on OpenHex games) load through the same pin checks.
They have no self-screen declaration and no ``planner_pv2_tiles_t12dev_<arm>`` name: their pins live only in the
OpenHex arena declarations that select them (``openhex_p1et_t12.selected_pin``), and their export's metadata names
``value-oh1`` as its ``dev_screen`` (``arm_source``).
"""
import hashlib
import json
from pathlib import Path
import re

from .tiles_value import LAYERS, TilesValueNet, resolve_dtype_name, tokenize
from .value_arms_serving import CHECKPOINTS, RELEASE_NPZ, ValueArmPlanner

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS = ROOT / 'experiments'
PREFIX = 'planner_pv2_tiles_t12dev_'
DEV_ARMS = ('t12a', 't12b', 't12s')
OH1_ARMS = ('oh1a',)
KNOWN_ARMS = DEV_ARMS + OH1_ARMS
_HEX64 = re.compile(r'[0-9a-f]{64}')
_LAYER_KEY = re.compile(r'encoder\.layers\.(\d+)\.')
_CACHE = {}


def declaration_path(arm):
    return EXPERIMENTS / f't12-self-screen-{arm}.json'


def checkpoint_stem(arm):
    return CHECKPOINTS / f'value_tiles_dev_{arm}'


def arm_source(arm):
    """(offline experiment, dev_screen) of a DEV arm; ``dev_screen`` is what its export metadata and pins must name."""
    if arm in DEV_ARMS:
        return EXPERIMENTS / 'value-t12.json', f't12-self-screen-{arm}'
    if arm in OH1_ARMS:
        return EXPERIMENTS / 'value-oh1.json', 'value-oh1'
    raise ValueError(f'unknown DEV arm {arm!r}')


def _sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def pinned_artifact(arm, declaration=None):
    """The artifact pin of ``arm``'s DEV declaration; raises unless it is bound to well-formed digests."""
    if arm not in DEV_ARMS:
        raise ValueError(f'unknown T12 DEV arm {arm!r}')
    path = Path(declaration) if declaration is not None else declaration_path(arm)
    config = json.loads(path.read_text())
    pin = config.get('artifact') or {}
    if config.get('candidate') != PREFIX + arm:
        raise ValueError(f'{path.name} does not declare the {arm} DEV candidate')
    check_pin(arm, pin, path.name)
    return {**pin, 'declaration': config['name'], 'declaration_sha256': _sha256(path.read_bytes())}


def check_pin(arm, pin, source):
    """Raise unless ``pin`` names ``arm`` with well-formed digests of a non-release export (``source``: for errors)."""
    if arm not in KNOWN_ARMS:
        raise ValueError(f'unknown DEV arm {arm!r}')
    if not isinstance(pin, dict) or pin.get('arm') != arm:
        raise ValueError(f'{source} does not declare the {arm} DEV candidate')
    for key in ('pt_sha256', 'npz_sha256'):
        if not isinstance(pin.get(key), str) or not _HEX64.fullmatch(pin[key]):
            raise ValueError(f'{source}: artifact {key} is not bound; export the checkpoint and bind its digests '
                             'before any game')
    # An arm promoted to release keeps its DEV identity (RELEASE_NPZ[arm] is byte-identical to its DEV export, release
    # row 12), so its own release pin is allowed; another arm's release bytes (e.g. T9 posing as a T12 arm) are not.
    if pin['npz_sha256'] in {v for k, v in RELEASE_NPZ.items() if k != arm}:
        raise ValueError(f'{source}: the pinned npz is a release export, not a DEV candidate')


class DevTilesValueNet(TilesValueNet):
    """``TilesValueNet`` at the depth its weights declare (4 for t12a/t12s, 6 for t12b)."""

    def _build_native_engine(self, mod=None):
        # Runs in TilesValueNet.__init__ once the weights are loaded and before the parity probe.
        found = {int(m.group(1)) for k in self.w for m in [_LAYER_KEY.match(k)] if m}
        if not found or found != set(range(len(found))):
            raise ValueError('encoder layers are missing or not contiguous')
        self.layers = len(found)
        if self.layers != LAYERS:
            self._native_mod = None
            self._native_engine = None
            return
        super()._build_native_engine(mod)

    def _numpy_forward_standardized(self, x):
        np = self.np
        tile, player, glob = tokenize(np, x, self.tidx)
        h = np.concatenate([self._lin(tile, 'tile'), self._lin(player, 'player'),
                            self._lin(glob, 'glob')[:, None]], 1) + self.embed
        for i in range(self.layers):
            p = f'encoder.layers.{i}'
            h = h + self._attention(self._ln(h, f'{p}.norm1'), f'{p}.self_attn')
            f = np.maximum(self._lin(self._ln(h, f'{p}.norm2'), f'{p}.linear1'), self._zero)
            h = h + self._lin(f, f'{p}.linear2')
        return self._lin(self._ln(h[:, -1], 'norm'), 'head')[:, 0]


def load_dev_net(arm, *, declaration=None, stem=None, pin=None):
    """The verified net of ``arm``: only the bytes its DEV declaration pins, never a release export.

    ``pin`` (another declaration's copy of the arm's pin, already passed through ``check_pin``, with ``declaration``
    naming the self-screen the export was made for) replaces the self-screen declaration as the source of the pin."""
    pin = pinned_artifact(arm, declaration) if pin is None else pin
    stem = Path(stem) if stem is not None else checkpoint_stem(arm)
    meta_raw = Path(f'{stem}.meta.json').read_bytes()
    npz_raw = Path(f'{stem}.npz').read_bytes()
    if _sha256(npz_raw) != pin['npz_sha256']:
        raise ValueError(f'{stem}.npz is not the npz pinned by {pin["declaration"]} ({pin["npz_sha256"]})')
    meta = json.loads(meta_raw)
    expected = {'npz_sha256': pin['npz_sha256'], 'pt_sha256': pin['pt_sha256'], 'value_arm': arm,
                'dev_screen': pin['declaration']}
    wrong = {k: meta.get(k) for k, v in expected.items() if meta.get(k) != v}
    if wrong:
        raise ValueError(f'{stem}.meta.json disagrees with the {pin["declaration"]} pin: {wrong}')
    key = (str(Path(stem).resolve()), resolve_dtype_name(None), _sha256(meta_raw), pin['npz_sha256'])
    net = _CACHE.get(key)
    if net is None:
        net = DevTilesValueNet(stem, dtype=None, _meta_bytes=meta_raw, _npz_bytes=npz_raw)
        _CACHE[key] = net
    return net


def identity(arm):
    """Evaluator checkpoint identity: the verified pin (re-hashed on every call, so a swap fails closed)."""
    pin = pinned_artifact(arm)
    npz = Path(f'{checkpoint_stem(arm)}.npz')
    if _sha256(npz.read_bytes()) != pin['npz_sha256']:
        raise ValueError(f'{npz} is not the npz pinned by {pin["declaration"]}')
    return {'path': str(npz), 'sha256': pin['npz_sha256'], 'pt_sha256': pin['pt_sha256'],
            'kind': 'value-tiles-dev-arm', 'declaration': pin['declaration'],
            'declaration_sha256': pin['declaration_sha256']}


class DevValueArmPlanner(ValueArmPlanner):
    """The served T9 policy scored by one T12 DEV arm's value net (``DEV_ARM``)."""

    DEV_ARM = None

    def __init__(self, rng=None, *, declaration=None, stem=None):
        from .unified_planner import AcceptanceOfferPlanner
        net = load_dev_net(self.DEV_ARM, declaration=declaration, stem=stem)  # fail closed before anything else
        AcceptanceOfferPlanner.__init__(self, rng)
        self.net = net


def make(arm, rng=None, **kwargs):
    if arm not in DEV_ARMS:
        raise ValueError(f'unknown T12 DEV arm {arm!r}')
    return type(f'DevValueArm_{arm}', (DevValueArmPlanner,), {'DEV_ARM': arm})(rng, **kwargs)
