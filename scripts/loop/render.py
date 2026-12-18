"""Render a cycle's declarations from the reviewed templates plus the cycle's small parameter file.

    experiments/loop/templates/*.template.json   reviewed once (TEMPLATE_LOCK.json pins their sha256)
    experiments/loop/seed-plan.json              reviewed once; seeds are a function of the cycle index
    experiments/loop/cycles/cKK.params.json      the per-cycle delta Codex reviews
    experiments/loop/cKK/loop-cKK-<stage>.json    rendered, committed next to the params, byte-checked

Placeholders are ``{{dotted.name}}``. A string that is exactly one placeholder takes the value's JSON type
(numbers, lists, objects, null); a placeholder inside a longer string is formatted with ``str``. ``{{run.*}}`` is
left for the runner (values that only exist at launch: the reviewed head, the live main pin, the attempt).
Rendering refuses an unknown placeholder, a parameter that no template of the phase consumes, a template whose
sha256 differs from the lock, an underpowered screen, an unqualified GoodSettler backend and a control bank
before its support has merged. ``check`` re-renders and compares bytes, so a reviewer only reads the params diff.

``datagen: null`` declares a cycle that generates no data (cycle 1 trains on the existing two-host 500k): the
datagen template is not rendered, the plan has no datagen stage (the runner skips it), the value declaration has no
``new_root``, and ``train.cycle_roots`` names the declared per-host roots that stand in for the cycle's new data (the
gate's new-data tests and the head's ``search_roots``). Each must be a host root of ``train.roots`` (``host`` and a
``pin.done_sha256``, filled before the cycle is declared).
"""
from __future__ import annotations

import copy
from math import sqrt
from pathlib import Path
import re
from statistics import NormalDist

from . import seedplan
from .common import LoopError, canonical, read_json, sha256_bytes, sha256_file

LOOP_DIR = Path('experiments/loop')
TEMPLATES = {  # stage key -> (template file, phase it is rendered in)
    'plan': ('plan.template.json', 'open'),
    'datagen': ('datagen.template.json', 'open'),
    'value': ('value.template.json', 'open'),
    'head': ('head.template.json', 'open'),
    'dev': ('dev.template.json', 'pins'),
    'heldout': ('heldout.template.json', 'pins'),
}
PHASE_PARAMS = {'open': ('cycle', 'name', 'hosts', 'best', 'datagen', 'train', 'screens'), 'pins': ('pins',)}
# parameters consumed by render's own derivations rather than by a placeholder
DERIVED_FROM = ('name', 'datagen.train_games', 'datagen.test_games', 'datagen.lineup_shares', 'datagen.search',
                'screens.dev_seeds', 'screens.heldout_seeds', 'screens.gs_backend', 'screens.control_bank')
HEX64 = re.compile(r'[0-9a-f]{64}')
PLACEHOLDER = re.compile(r'\{\{([a-z_][a-z0-9_.]*)\}\}')
WHOLE = re.compile(r'^\{\{([a-z_][a-z0-9_.]*)\}\}$')
LINEUPS = ('self', 'gs3', 'mix_gs2', 'mix_crl2')  # value-data-r19-500k's lineups
NULLABLE = ('prior_stem', 'control_bank', 'head', 'ssh')  # leaves that may legitimately be null
SD_FLOOR = 0.25  # tools/openhex/arena pairing floor; the LCB margin uses max(floor, sigma)
GS_ACCEL_QUALIFIED = Path('tools/openhex/goodsettler_accel_qualified.json')
GS_SEATS = {'pytorch': 'plugin:tools.openhex.goodsettler:make:uniform',
            'accel': 'plugin:tools.openhex.goodsettler_accel:make:uniform'}


def cycle_dir(cycle: int) -> Path:
    return LOOP_DIR / f'c{cycle:02d}'


def out_name(cycle: int, key: str) -> Path:
    return cycle_dir(cycle) / f'loop-c{cycle:02d}-{key}.json'


def params_path(cycle: int) -> Path:
    return LOOP_DIR / 'cycles' / f'c{cycle:02d}.params.json'


# ------------------------------------------------------------------------------------------------- templates

def check_lock(root: Path) -> dict:
    lock = read_json(root / LOOP_DIR / 'TEMPLATE_LOCK.json')
    pinned = lock.get('sha256') or {}
    want = {f'templates/{name}' for name, _ in TEMPLATES.values()} | {'seed-plan.json'}
    if set(pinned) != want:
        raise LoopError(f'TEMPLATE_LOCK.json pins {sorted(pinned)}, expected {sorted(want)}')
    for rel, digest in pinned.items():
        got = sha256_file(root / LOOP_DIR / rel)
        if got != digest:
            raise LoopError(f'{rel} sha256 {got[:16]} differs from TEMPLATE_LOCK.json {digest[:16]} '
                            '(a template change is a new one-time review, not a cycle edit)')
    return lock


def leaves(obj, prefix=''):
    """Dotted names of every leaf value (dicts recurse; lists and scalars are leaves)."""
    if isinstance(obj, dict) and obj:
        for key, value in obj.items():
            yield from leaves(value, f'{prefix}{key}.')
    else:
        yield prefix[:-1]


def lookup(ctx: dict, name: str):
    node = ctx
    for part in name.split('.'):
        if not isinstance(node, dict) or part not in node:
            raise KeyError(name)
        node = node[part]
    return node


def substitute(obj, ctx: dict, used: set):
    if isinstance(obj, dict):
        return {substitute(k, ctx, used): substitute(v, ctx, used) for k, v in obj.items()}
    if isinstance(obj, list):
        return [substitute(v, ctx, used) for v in obj]
    if not isinstance(obj, str):
        return obj
    whole = WHOLE.match(obj)
    if whole and not whole.group(1).startswith('run.'):
        name = whole.group(1)
        try:
            value = lookup(ctx, name)
        except KeyError:
            raise LoopError(f'unknown placeholder {{{{{name}}}}}') from None
        mark(used, name, value)
        return copy.deepcopy(value)

    def one(match):
        name = match.group(1)
        if name.startswith('run.'):
            return match.group(0)
        try:
            value = lookup(ctx, name)
        except KeyError:
            raise LoopError(f'unknown placeholder {{{{{name}}}}}') from None
        if isinstance(value, (dict, list)) or value is None:
            raise LoopError(f'{{{{{name}}}}} is not a scalar and cannot be embedded in {obj!r}')
        mark(used, name, value)
        return str(value)
    return PLACEHOLDER.sub(one, obj)


def mark(used: set, name: str, value) -> None:
    used.add(name)
    used.update(f'{name}.{leaf}' for leaf in leaves(value) if leaf)


# ----------------------------------------------------------------------------------------------- seat specs

def seat_plugin(spec: dict, factories: dict, role: str) -> str:
    """The plugin string of a seat spec ({factory, value_stem, prior_stem, search}) via the reviewed registry."""
    if not isinstance(spec, dict):
        raise LoopError(f'{role}: seat spec must be an object')
    extra = set(spec) - {'factory', 'value_stem', 'prior_stem', 'search'}
    if extra:
        raise LoopError(f'{role}: unknown seat fields {sorted(extra)}')
    entry = factories.get(spec.get('factory'))
    if entry is None:
        raise LoopError(f'{role}: factory {spec.get("factory")!r} is not in the reviewed seat_factories registry')
    search = spec.get('search') or {'kind': 'default'}
    if search.get('kind') not in entry['search_kinds']:
        raise LoopError(f'{role}: search kind {search.get("kind")!r} not served by {spec["factory"]} '
                        f'(registry: {entry["search_kinds"]}); a new kind is a template change')
    if spec.get('prior_stem') and not entry.get('prior'):
        raise LoopError(f'{role}: {spec["factory"]} takes no policy-head prior')
    fields = {'value_stem': spec.get('value_stem'), 'prior_stem': spec.get('prior_stem') or '',
              **{f'search_{k}': v for k, v in search.items()}}
    try:
        return entry['plugin'].format(**fields)
    except KeyError as error:
        raise LoopError(f'{role}: plugin pattern needs {error} from the seat spec') from None


def candidate_seat(best: dict, pins: dict) -> dict:
    comp = pins.get('composition') or {}
    if comp.get('value') is not True:
        raise LoopError('pins.composition.value must be true (the candidate always carries the new value net)')
    seat = dict(best, value_stem=pins['value']['stem'])
    if comp.get('head'):
        if not pins.get('head'):
            raise LoopError('pins.composition.head is true but pins.head is empty')
        seat['prior_stem'] = pins['head']['stem']
    elif pins.get('head'):
        raise LoopError('pins.head is set but the composition drops the head')
    return seat


# -------------------------------------------------------------------------------------------- screen power

def screen_power(seeds: int, gate: dict, power: dict) -> dict:
    """Pass probability at the declared alternative for the paired seed-clustered normal gate (one-sided)."""
    sigma, alt, target = power['planning_sigma'], power['alternative_effect'], power['power']
    alpha = 0.05 / max(1, int(power.get('multiplicity', 1)))
    margin = NormalDist().inv_cdf(1 - alpha) * max(SD_FLOOR, sigma) / sqrt(seeds)
    threshold = max(gate['min_point'], gate['min_lcb'] + margin)
    achieved = NormalDist().cdf((alt - threshold) * sqrt(seeds) / sigma)
    if achieved < target:
        raise LoopError(f'underpowered screen: {seeds} seeds pass with probability {achieved:.3f} at '
                        f'+{alt:.3f} (threshold {threshold:.4f}, sigma {sigma}); need {target}')
    return {'seeds': seeds, 'threshold': round(threshold, 6), 'pass_probability_at_alternative': round(achieved, 4),
            'pass_probability_at_bar': round(NormalDist().cdf((gate['min_point'] - threshold) * sqrt(seeds) / sigma), 4),
            'pass_probability_at_zero': round(NormalDist().cdf(-threshold * sqrt(seeds) / sigma), 4)}


# ------------------------------------------------------------------------------------------------- render

def context(root: Path, params: dict, plan_template: dict, phase: str, draft: bool) -> dict:
    plan = seedplan.load_plan(root / LOOP_DIR / 'seed-plan.json')
    cycle = params['cycle']
    dg, sc = params['datagen'], params.get('screens') or {}
    seeds = seedplan.assign(plan, cycle, train_games=dg['train_games'] if dg else None,
                            test_games=dg['test_games'] if dg else None,
                            dev_seeds=sc.get('dev_seeds') or 2, heldout_seeds=sc.get('heldout_seeds') or 2)
    factories = plan_template['seat_factories']
    best = params['best']['seat']
    tag, cc = f'loop-c{cycle:02d}', f'c{cycle:02d}'
    derived = {
        'status': 'template' if draft else 'ready',
        'tag': tag,
        'cc': cc,
        'best_seat_plugin': seat_plugin(best, factories, 'best'),
        'gs_seat': GS_SEATS['pytorch'],
    }
    if dg is not None:
        gen = dict(best, search=dg.get('search') or best.get('search') or {'kind': 'default'})
        shares = dg.get('lineup_shares') or {}
        if not (isinstance(shares, dict) and set(shares) == set(LINEUPS)
                and all(isinstance(v, int) and v >= 0 for v in shares.values()) and sum(shares.values()) > 0):
            raise LoopError(f'datagen.lineup_shares must be non-negative integers for {LINEUPS}')
        if shares['gs3'] * 4 < sum(shares.values()):
            raise LoopError(f'datagen.lineup_shares {shares}: one-seat GoodSettler tables (gs3) must be >= 25% of games')
        derived.update(lineup_cycle=sum(shares.values()), datagen_seat_plugin=seat_plugin(gen, factories, 'datagen'))
    derived.update(data_inputs(root, params, tag, cc, seeds, draft))
    derived.update(recipes(params['train']))
    if phase == 'pins':
        pins = params.get('pins')
        if not pins:
            raise LoopError('pins phase needs params.pins (filled by the pin-fill commit)')
        cand = candidate_seat(best, pins)
        derived['candidate_seat_plugin'] = seat_plugin(cand, factories, 'candidate')
        backend = sc.get('gs_backend', 'pytorch')
        if backend not in GS_SEATS:
            raise LoopError(f'gs_backend {backend!r} not in {sorted(GS_SEATS)}')
        derived['gs_seat'] = GS_SEATS[backend]
        derived['gs_accel_runtime'] = accel_runtime(root, sc) if backend == 'accel' else None
        if sc.get('control_bank') is not None and not (root / 'scripts' / 'control_bank.py').exists():
            raise LoopError('control_bank requested but scripts/control_bank.py (#493) is not on this tree')
    return {**params, 'seeds': seeds, 'derived': derived}


def accel_runtime(root: Path, screens: dict) -> dict:
    """The declared accel GoodSettler build: ``screens.gs_accel_binary_sha256`` must have a PASS record in
    tools/openhex/goodsettler_accel_qualified.json; its C++ source digest comes from that record."""
    want = screens.get('gs_accel_binary_sha256')
    if not (isinstance(want, str) and HEX64.fullmatch(want)):
        raise LoopError('gs_backend accel needs screens.gs_accel_binary_sha256 (the full qualified binary sha256)')
    qual = root / GS_ACCEL_QUALIFIED
    records = read_json(qual).get('qualified') if qual.exists() else None
    rec = next((r for r in records or () if r.get('binary_sha256') == want and r.get('verdict') == 'PASS'), None)
    if rec is None:
        raise LoopError(f'gs_backend accel: binary {want[:16]} has no PASS record in {GS_ACCEL_QUALIFIED}')
    return {'binary_sha256': want, 'source_sha256': rec['accel_source_sha256']}


def recipes(train: dict) -> dict:
    """The trainers' recipes with the cycle's one seed: ``train.seed`` becomes ``common.seed`` (value_stream seeds
    torch, the epoch plan and the row shuffle from it) and the head recipe's ``seed``. A recipe that names its own
    seed is a second, conflicting source and refuses."""
    seed = train.get('seed')
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise LoopError(f'train.seed must be a non-negative integer, not {seed!r}')
    out = {}
    for key, name in (('recipe', 'common'), ('head_recipe', 'head_recipe')):
        recipe = train.get(key)
        if not isinstance(recipe, dict):
            raise LoopError(f'train.{key} must be an object')
        if 'seed' in recipe:
            raise LoopError(f'train.{key}.seed conflicts with train.seed (the cycle declares one seed, train.seed)')
        out[name] = {**copy.deepcopy(recipe), 'seed': seed}
    return out


def data_inputs(root: Path, params: dict, tag: str, cc: str, seeds: dict, draft: bool) -> dict:
    """What the cycle trains and gates on: its generated root, or (datagen null) its declared per-host roots."""
    train, rank = params['train'], params['hosts']['ultra']['rank']
    names = train.get('cycle_roots')
    if params['datagen'] is not None:
        if names is not None:
            raise LoopError('train.cycle_roots is only for a cycle without datagen (its new root is the generated one)')
        return {
            'new_root': {'name': tag, 'shards': f'{tag}-datagen', 'declaration': f'loop/{cc}/{tag}-datagen.json',
                         'pin': f'bound at launch: --pin-root {tag}=<sha256 of the sealed MERGED.json> (the runner reads '
                                'it from the sealed datagen receipt; the trainer refuses any other)'},
            'cycle_roots': [tag], 'data_seeds': seeds['datagen_split'],
            'value_pin_args': ['--pin-root', f'{tag}={{{{run.datagen_pin}}}}'],
            'search_records': [f'{rank}/{tag}-datagen'], 'search_roots': None}
    roots = train.get('roots') or {}
    if not (isinstance(names, list) and names and len(set(names)) == len(names)):
        raise LoopError('datagen null: train.cycle_roots must list the declared roots that are this cycle\'s data')
    split, specs = {}, {}
    for name in names:
        spec = roots.get(name)
        if not isinstance(spec, dict) or not spec.get('host'):
            raise LoopError(f'train.cycle_roots: {name} must be a host root of train.roots (with "host")')
        pin = (spec.get('pin') or {}).get('done_sha256') if isinstance(spec.get('pin'), dict) else None
        if not draft and not (isinstance(pin, str) and HEX64.fullmatch(pin)):
            raise LoopError(f'train.roots.{name}.pin.done_sha256 must be the sealed DONE.json sha256 before the cycle '
                            'is declared')
        decl = read_json(root / 'experiments' / spec['declaration'])
        host_split = ((decl.get('hosts') or {}).get(spec['host']) or {}).get('split')
        if not host_split:
            raise LoopError(f'train.roots.{name}: {spec["declaration"]} declares no hosts.{spec["host"]}.split')
        split[name], specs[name] = host_split, copy.deepcopy(spec)
    return {'new_root': None, 'cycle_roots': list(names), 'data_seeds': split, 'value_pin_args': [],
            'search_records': [f'{rank}/{roots[n]["shards"]}' for n in names], 'search_roots': specs}


def render(root, cycle: int, phase: str, draft: bool = False) -> dict:
    """{relative output path: rendered object} for one cycle and phase ('open' or 'pins')."""
    root = Path(root)
    if phase not in PHASE_PARAMS:
        raise LoopError(f'phase {phase!r} not in {sorted(PHASE_PARAMS)}')
    lock = check_lock(root)
    params = read_json(root / params_path(cycle))
    if params.get('cycle') != cycle or params.get('name') != f'loop-c{cycle:02d}':
        raise LoopError(f'{params_path(cycle)}: cycle/name do not match c{cycle:02d}')
    if params.get('status') not in ('template', 'declared'):
        raise LoopError(f'{params_path(cycle)}: status must be template or declared')
    if params.get('status') == 'template' and not draft:
        raise LoopError(f'{params_path(cycle)} is a template; only --draft renders it')
    if params.get('template_lock') != lock.get('version'):
        raise LoopError(f'params template_lock {params.get("template_lock")} != TEMPLATE_LOCK version {lock.get("version")}')
    allowed = set(PHASE_PARAMS['open']) | set(PHASE_PARAMS['pins']) | {'status', 'template_lock', 'note'}
    missing = [k for k in PHASE_PARAMS['open'] + ('pins',) if k not in params]
    if missing:
        raise LoopError(f'{params_path(cycle)}: missing sections {missing}')
    extra = set(params) - allowed
    if extra:
        raise LoopError(f'{params_path(cycle)}: fields {sorted(extra)} are not cycle parameters')
    if not draft:
        nulls = [leaf for leaf in leaves({k: params[k] for k in PHASE_PARAMS[phase] if k in params})
                 if lookup(params, leaf) is None and leaf.rsplit('.', 1)[-1] not in NULLABLE and leaf != 'datagen']
        if nulls:
            raise LoopError(f'unfilled parameters for phase {phase}: {nulls}')
    plan_template = read_json(root / LOOP_DIR / 'templates' / TEMPLATES['plan'][0])
    ctx = context(root, params, plan_template, phase, draft)
    used, out = set(), {}
    datagen = params['datagen'] is not None
    for name in DERIVED_FROM:
        if datagen or not name.startswith('datagen.'):
            mark(used, name, lookup(params, name))
    if 'gs_accel_binary_sha256' in (params.get('screens') or {}):   # read by accel_runtime (pins phase)
        if params['screens'].get('gs_backend') != 'accel':
            raise LoopError('screens.gs_accel_binary_sha256 is only for gs_backend accel')
        mark(used, 'screens.gs_accel_binary_sha256', params['screens']['gs_accel_binary_sha256'])
    if not datagen:
        used.add('datagen')
    for name in ('train.recipe', 'train.head_recipe', 'train.seed'):   # consumed by recipes()
        mark(used, name, lookup(params, name))
    if params['train'].get('cycle_roots') is not None:
        mark(used, 'train.cycle_roots', params['train']['cycle_roots'])
    for key, (name, when) in TEMPLATES.items():
        if when != phase or (key == 'datagen' and not datagen):
            continue
        template = read_json(root / LOOP_DIR / 'templates' / name)
        if template.get('status') != 'template':
            raise LoopError(f'{name}: status must be "template"')
        body = {k: v for k, v in template.items() if k not in ('status', 'template_note')}
        if key == 'plan' and not datagen:   # no generation stage; review_open covers what remains
            body['stages'] = {k: v for k, v in body['stages'].items() if k != 'datagen'}
            body['stages']['review_open'] = dict(body['stages']['review_open'], covers=[
                c for c in body['stages']['review_open']['covers'] if c != 'datagen'])
        rendered = substitute(body, ctx, used)
        if 'status_rendered' not in rendered:
            raise LoopError(f'{name}: needs status_rendered (the rendered file\'s status)')
        rendered = {('status' if k == 'status_rendered' else k): v for k, v in rendered.items()}
        rendered = {'name': f'loop-c{cycle:02d}-{key}', **{k: v for k, v in rendered.items() if k != 'name'}}
        if key in ('dev', 'heldout'):
            rendered['power']['check'] = screen_power(rendered['seeds'][1], rendered['gates'][0], rendered['power'])
        out[str(out_name(cycle, key))] = rendered
    unused = [leaf for section in PHASE_PARAMS[phase] if section in params
              for leaf in leaves(params[section], f'{section}.') if leaf and leaf not in used]
    unused = [u for u in unused if not any(u.startswith(f'{x}.') or u == x for x in used)]
    if unused:
        raise LoopError(f'parameters no {phase} template consumes: {unused}')
    manifest = {
        'name': f'loop-c{cycle:02d}-render_{phase}', 'cycle': cycle, 'phase': phase, 'draft': draft,
        'template_lock_version': lock.get('version'),
        'template_sha256': lock['sha256'],
        'params_sha256': sha256_file(root / params_path(cycle)),
        'outputs_sha256': {path: sha256_bytes(canonical(obj)) for path, obj in out.items()},
    }
    out[str(cycle_dir(cycle) / f'render-{phase}.json')] = manifest
    return out


def write(root, rendered: dict) -> list[str]:
    root = Path(root)
    for rel, obj in rendered.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(canonical(obj))
    return sorted(rendered)


def check(root, cycle: int, phase: str) -> dict:
    """Re-render from the tree and require byte equality with the committed outputs (the reviewer's check)."""
    root = Path(root)
    params = read_json(root / params_path(cycle))
    rendered = render(root, cycle, phase, draft=params.get('status') == 'template')
    for rel, obj in rendered.items():
        path = root / rel
        if not path.is_file():
            raise LoopError(f'{rel} is missing (render it and commit it with the params)')
        if path.read_bytes() != canonical(obj):
            raise LoopError(f'{rel} differs from its render (hand edits are refused; change the params)')
    return rendered[str(cycle_dir(cycle) / f'render-{phase}.json')]
