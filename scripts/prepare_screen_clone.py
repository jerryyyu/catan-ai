"""Give a fresh screen clone every local artifact its config needs, verified against the committed pins.

    python scripts/prepare_screen_clone.py CLONE --from SOURCE_WORKTREE --config experiments/x.json [--ref HEAD40]

Fresh clones do not carry gitignored artifacts (``checkpoints/*.npz``, ``runs/catanrl-local-critics``,
``runs/external``), and a missing one has stopped launches after the slow guards (2026-12-15/16). This script,
failing closed at the first problem:

1. Creates CLONE as a detached worktree at ``--ref`` if it does not exist; otherwise requires HEAD == ``--ref``.
2. Copies ``checkpoints/<stem>.npz`` for every stem with a committed ``<stem>.meta.json`` that the source has,
   checking each copy's sha256 against that meta (and against the config's ``artifacts`` pins). Required stems
   (``value_tiles_va_t9`` for cython_run's parity probe, ``value_tiles_va_t12s`` and ``u158`` for seat builds,
   plus every ``checkpoints/...`` stem the config names) must be present.
3. Copies ``runs/catanrl-local-critics/*`` and checks the critic pins in the clone's ``tools/openhex/catanrl.py``.
4. Symlinks ``runs/external/{openhex, catanrl*}`` (and ``good-settler`` when the config seats GoodSettler) to the
   source's installs.
5. Runs the identity checks from the clone's own code: OpenHex ``verify``, ``catanrl.identity`` for each catanrl
   variant the config seats (always ``openhex-v2-tight-batch`` when any is), and the GoodSettler source/weights pin.
6. Writes ``runs/screen-clone/manifest.json`` in the clone (``runs/`` is gitignored).

Nothing here plays a game.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
ALWAYS_REQUIRED = ('value_tiles_va_t9', 'value_tiles_va_t12s', 'u158')
CATANRL_DEFAULT_VARIANT = 'openhex-v2-tight-batch'
CATANRL_SEAT = 'plugin:tools.openhex.catanrl:make'
GOODSETTLER_SEAT = 'plugin:tools.openhex.goodsettler:make'
GOODSETTLER_ACCEL_SEAT = 'plugin:tools.openhex.goodsettler_accel:make'
ACCEL_QUALIFIED = 'tools/openhex/goodsettler_accel_qualified.json'
ACCEL_BUILD = 'runs/goodsettler-accel-v1'   # tools/openhex/goodsettler_accel.DEFAULT_BUILD, relative to the clone
STEM_RE = re.compile(r'checkpoints/([A-Za-z0-9_.-]+?)(?:\.npz|\.meta\.json)?(?=["\s:,)]|$)')


class PrepareError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def git(cwd: Path, *args: str) -> str:
    result = subprocess.run(['git', '-C', str(cwd), *args], capture_output=True, text=True)
    if result.returncode:
        raise PrepareError(f'git {" ".join(args)} failed in {cwd}: {result.stderr.strip()}')
    return result.stdout.strip()


def module_constants(path: Path) -> dict:
    """Module-level string constants of a source file, read without importing it."""
    out = {}
    for node in ast.parse(Path(path).read_text()).body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    out[target.id] = node.value.value
    return out


def seat_specs(config) -> list[str]:
    specs = []

    def walk(value):
        if isinstance(value, str) and value.startswith('plugin:'):
            specs.append(value)
        elif isinstance(value, dict):
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)
    walk(config.get('matchups', []))
    for key in ('candidate', 'control', 'seat', 'seats', 'selected_seat'):   # the last two: a data-generation declaration
        walk(config.get(key))
    return specs


def catanrl_variants(config) -> list[str]:
    variants = set()
    for spec in seat_specs(config):
        if spec == CATANRL_SEAT or spec.startswith(CATANRL_SEAT + ':'):
            variants.add(spec[len(CATANRL_SEAT) + 1:] or None)
    if not variants:
        return []
    variants.add(CATANRL_DEFAULT_VARIANT)
    return sorted(variants, key=lambda v: v or '')


def uses_goodsettler(config) -> bool:
    """Any GoodSettler seat, PyTorch or accel: both need the pinned GoodSettler home in runs/external."""
    return any(s == seat or s.startswith(seat + ':') for s in seat_specs(config)
               for seat in (GOODSETTLER_SEAT, GOODSETTLER_ACCEL_SEAT))


def uses_goodsettler_accel(config) -> bool:
    return any(s == GOODSETTLER_ACCEL_SEAT or s.startswith(GOODSETTLER_ACCEL_SEAT + ':') for s in seat_specs(config))


def accel_build(clone: Path, source: Path | None, config) -> dict:
    """Link (``source`` given) or verify the accel GoodSettler build a config seats: the declared
    ``goodsettler_accel_runtime`` binary must have a PASS record in the clone's goodsettler_accel_qualified.json with the
    declared C++ source, that source must be the clone's goodsettler_accel.cpp, and the build's binary and receipt must
    be exactly those digests."""
    block = config.get('goodsettler_accel_runtime') or {}
    want_bin, want_src = block.get('binary_sha256'), block.get('source_sha256')
    if not all(isinstance(v, str) and len(v) == 64 for v in (want_bin, want_src)):
        raise PrepareError('an accel GoodSettler config declares goodsettler_accel_runtime binary_sha256 and source_sha256')
    records = json.loads((clone / ACCEL_QUALIFIED).read_text()).get('qualified') or []
    rec = next((r for r in records if r.get('binary_sha256') == want_bin and r.get('verdict') == 'PASS'), None)
    if rec is None or rec.get('accel_source_sha256') != want_src:
        raise PrepareError(f'accel GoodSettler binary {want_bin[:16]} with source {want_src[:16]} has no PASS record in '
                           f'{ACCEL_QUALIFIED}')
    cpp = sha256(clone / 'tools/openhex/goodsettler_accel.cpp')
    if cpp != want_src:
        raise PrepareError(f'the clone\'s goodsettler_accel.cpp {cpp[:16]} is not the qualified source {want_src[:16]}')
    dst = clone / ACCEL_BUILD
    action = 'present'
    if source is not None:
        src = source / ACCEL_BUILD
        if not src.exists():
            raise PrepareError(f'{src} is missing (build the qualified accel GoodSettler in the source first)')
        if dst.exists() or dst.is_symlink():
            if dst.resolve() != src.resolve():
                raise PrepareError(f'{dst} resolves to {dst.resolve()}, not {src.resolve()}')
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(src.resolve(), dst)
            action = 'linked'
    elif not dst.exists():
        raise PrepareError(f'{dst} is missing')
    binary = dst / ('libgoodsettler_accel.dylib' if sys.platform == 'darwin' else 'libgoodsettler_accel.so')
    receipt = json.loads((dst / 'build.json').read_text()) if (dst / 'build.json').exists() else {}
    got = sha256(binary) if binary.exists() else None
    if got != want_bin or receipt.get('binary_sha256') != want_bin or receipt.get('source_sha256') != want_src:
        raise PrepareError(f'{dst}: binary {str(got)[:16]} / receipt {str(receipt.get("binary_sha256"))[:16]} is not '
                           f'the declared qualified build {want_bin[:16]}')
    return {'build': str(dst.resolve()), 'binary_sha256': got, 'source_sha256': want_src, 'action': action}


def required_stems(config) -> list[str]:
    stems = set(ALWAYS_REQUIRED)
    stems.update(stem.rstrip('.') for stem in STEM_RE.findall(json.dumps(config)))
    return sorted(stems)


def artifact_pins(config) -> dict[str, str]:
    """``artifacts`` block of a DEV config: stem name -> npz sha256."""
    pins = {}
    for item in (config.get('artifacts') or {}).values():
        if isinstance(item, dict) and isinstance(item.get('stem'), str) and item.get('npz_sha256'):
            pins[Path(item['stem']).name] = item['npz_sha256']
    return pins


def ensure_clone(clone: Path, ref: str | None, source: Path) -> str:
    if not clone.exists():
        if not ref or not re.fullmatch(r'[0-9a-f]{40}', ref):
            raise PrepareError(f'{clone} does not exist; pass --ref <full 40-hex head> to create it')
        git(source, 'fetch', '-q', 'origin')
        git(source, 'worktree', 'add', '-q', '--detach', str(clone), ref)
    head = git(clone, 'rev-parse', 'HEAD')
    if ref and head != ref:
        raise PrepareError(f'{clone} HEAD {head} != --ref {ref}')
    return head


def _copy_verified(src: Path | None, dst: Path, want: str) -> str:
    if dst.is_symlink():
        raise PrepareError(f'{dst} is a symlink; screen clones hold real artifact copies')
    if dst.exists():
        got = sha256(dst)
        if got != want:
            raise PrepareError(f'{dst} sha256 {got[:16]} != pin {want[:16]} (refusing to overwrite)')
        return 'present'
    if src is None or not src.exists():
        raise PrepareError(f'{dst} is missing')
    got = sha256(src)
    if got != want:
        raise PrepareError(f'source {src} sha256 {got[:16]} != pin {want[:16]}')
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + '.partial')
    shutil.copyfile(src, tmp)
    if sha256(tmp) != want:
        tmp.unlink()
        raise PrepareError(f'copy of {src} did not verify')
    tmp.replace(dst)
    return 'copied'


def checkpoints(clone: Path, source: Path, config) -> dict:
    pins = artifact_pins(config)
    metas = {}
    for meta_path in sorted((clone / 'checkpoints').glob('*.meta.json')):
        meta = json.loads(meta_path.read_text())
        if isinstance(meta.get('npz_sha256'), str):
            metas[meta_path.name[:-len('.meta.json')]] = meta['npz_sha256']
    for stem, want in pins.items():
        if stem in metas and metas[stem] != want:
            raise PrepareError(f'config artifacts pin for {stem} differs from its committed meta')
        metas.setdefault(stem, want)
    out = {}
    for stem in required_stems(config):
        if stem not in metas:
            if (clone / 'checkpoints' / stem).is_dir() or (clone / 'checkpoints' / f'{stem}.json').exists():
                continue  # a tracked non-npz checkpoint (directory or JSON) needs no copy
            raise PrepareError(f'required checkpoint {stem} has no committed meta.json or config pin to verify')
        if not (clone / 'checkpoints' / f'{stem}.npz').exists() and not (
                source and (source / 'checkpoints' / f'{stem}.npz').exists()):
            raise PrepareError(f'required checkpoints/{stem}.npz is missing (clone and {source})')
    for stem, want in sorted(metas.items()):
        src = source / 'checkpoints' / f'{stem}.npz' if source else None
        dst = clone / 'checkpoints' / f'{stem}.npz'
        if not (src and src.exists()) and not dst.exists():
            continue  # optional and absent: no seat of this config loads it
        out[f'checkpoints/{stem}.npz'] = {'sha256': want, 'action': _copy_verified(src, dst, want)}
    return out


def critics(clone: Path, source: Path, variants) -> dict:
    if not variants:
        return {}
    constants = module_constants(clone / 'tools/openhex/catanrl.py')
    pins = {'critic-v1.py': constants['LOCAL_CRITIC_SHA256'],
            'critic-graph-local-v2.py': constants['LOCAL_GRAPH_CRITIC_SHA256']}
    src_dir = source / 'runs/catanrl-local-critics' if source else None
    if not (clone / 'runs/catanrl-local-critics/critic-v1.py').exists() and not (
            src_dir and (src_dir / 'critic-v1.py').exists()):
        raise PrepareError(f'runs/catanrl-local-critics/critic-v1.py is missing (clone and {source})')
    out = {}
    for name, want in pins.items():
        src = src_dir / name if src_dir else None
        dst = clone / 'runs/catanrl-local-critics' / name
        if (src and src.exists()) or dst.exists():
            out[f'runs/catanrl-local-critics/{name}'] = {'sha256': want, 'action': _copy_verified(src, dst, want)}
    return out


def externals(clone: Path, source: Path, variants, goodsettler: bool) -> dict:
    names = ['openhex']
    if variants:
        names += ['catanrl', 'catanrl-openhex-v1', 'catanrl-openhex-v2']
    if goodsettler:
        names.append('good-settler')
    out = {}
    for name in names:
        dst = clone / 'runs/external' / name
        if source is None:  # verify only: the install must already be there
            if not dst.exists():
                raise PrepareError(f'{dst} is missing')
            out[f'runs/external/{name}'] = {'target': str(dst.resolve()), 'action': 'present'}
            continue
        src = source / 'runs/external' / name
        if not src.exists():
            raise PrepareError(f'{src} is missing (install it in the source worktree first)')
        target = src.resolve()
        if dst.exists() or dst.is_symlink():
            if dst.resolve() != target:
                raise PrepareError(f'{dst} resolves to {dst.resolve()}, not {target}')
            action = 'present'
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(target, dst)
            action = 'linked'
        out[f'runs/external/{name}'] = {'target': str(target), 'action': action}
    return out


IDENTITY_CODE = r'''
import json, sys
sys.path.insert(0, '.')
sys.path.insert(0, 'scripts')
from pathlib import Path
import openhex_build
out = {'openhex': openhex_build.verify()}
variants = json.loads(sys.argv[1])
if variants:
    from tools.openhex import catanrl
    out['catanrl'] = {str(v): catanrl.identity(Path('runs/external/catanrl'), v) for v in variants}
print(json.dumps(out, sort_keys=True))
'''


def identities(clone: Path, variants, goodsettler: bool, python=sys.executable) -> dict:
    env = {k: v for k, v in os.environ.items() if k not in ('PYTHONPATH', 'CATAN_ENGINE')}
    probe = subprocess.run([python, '-c', IDENTITY_CODE, json.dumps(variants)], cwd=clone, env=env,
                           capture_output=True, text=True)
    if probe.returncode:
        tail = (probe.stderr.strip().splitlines() or ['(no stderr)'])[-1]
        raise PrepareError(f'identity check failed in {clone}: {tail}')
    out = json.loads(probe.stdout.strip().splitlines()[-1])
    missing = [str(v) for v in variants if str(v) not in out.get('catanrl', {})]
    if missing:
        raise PrepareError(f'catanrl identity missing for {missing}')
    if goodsettler:
        out['goodsettler'] = goodsettler_identity(clone)
    return out


def goodsettler_identity(clone: Path) -> dict:
    constants = module_constants(clone / 'tools/openhex/goodsettler.py')
    home = clone / 'runs/external/good-settler'
    if git(home / 'src', 'rev-parse', 'HEAD') != constants['SOURCE'] or git(home / 'src', 'status', '--porcelain'):
        raise PrepareError('GoodSettler source differs from the pinned commit')
    got = sha256(home / 'weights/model.safetensors')
    if got != constants['WEIGHTS']:
        raise PrepareError(f'GoodSettler weights sha256 {got[:16]} differs from the pin')
    if not (home / '.venv/bin/python').exists():
        raise PrepareError('GoodSettler .venv/bin/python is missing')
    return {'source': constants['SOURCE'], 'weights_sha256': got}


def prepare(clone: Path, source: Path | None, config_path: str | None, ref: str | None = None,
            python=sys.executable, write=True, externals_source: Path | None = None) -> dict:
    """Copy, link and verify (``source`` given), or only verify what the clone already holds (``source=None``).

    ``externals_source`` (default ``source``): where the critics, external installs and the accel GoodSettler build
    come from, so a clone made ``--from`` an earlier stage's clone (its trained checkpoints) still takes every
    verified dependency from the artifact source, whatever the earlier stage's config needed."""
    clone = Path(clone).absolute()
    source = Path(source).absolute() if source else None
    ext = Path(externals_source).absolute() if externals_source else source
    if source and clone.resolve() == source.resolve():
        raise PrepareError('--from must be a different worktree than the clone')
    if source:
        head = ensure_clone(clone, ref, source)
    else:
        head = git(clone, 'rev-parse', 'HEAD')
        if ref and head != ref:
            raise PrepareError(f'{clone} HEAD {head} != {ref}')
    config = {}
    if config_path:
        path = clone / config_path
        if not path.is_file():
            raise PrepareError(f'{config_path} is not in the clone at {head}')
        config = json.loads(path.read_text())
    variants = catanrl_variants(config) if config_path else [CATANRL_DEFAULT_VARIANT]
    goodsettler = uses_goodsettler(config)
    manifest = {
        'schema': 'screen-clone-v1', 'clone': str(clone), 'source': str(source), 'head': head,
        'config': config_path, 'catanrl_variants': variants, 'goodsettler': goodsettler,
        'checkpoints': checkpoints(clone, source, config),
        'externals_source': str(ext),
        'critics': critics(clone, ext, variants),
        'externals': externals(clone, ext, variants, goodsettler),
    }
    if uses_goodsettler_accel(config):
        manifest['goodsettler_accel'] = accel_build(clone, ext, config)
    manifest['identity'] = identities(clone, variants, goodsettler, python)
    status = git(clone, 'status', '--porcelain')
    if status:
        raise PrepareError(f'clone is not clean after preparation: {status.splitlines()[:3]}')
    manifest['prepared_at'] = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    if not write:
        return manifest
    out = clone / 'runs/screen-clone/manifest.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=1, sort_keys=True) + '\n')
    return manifest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('clone', type=Path)
    ap.add_argument('--from', dest='source', type=Path, required=True, help='worktree holding verified artifacts')
    ap.add_argument('--config', help='experiments/<name>.json in the clone (selects seats and stems)')
    ap.add_argument('--ref', help='full 40-hex head the clone must be at (created there if absent)')
    ap.add_argument('--externals-from', dest='externals_source', type=Path, default=None,
                    help='worktree holding the verified critics, external installs and accel build (default --from)')
    args = ap.parse_args(argv)
    try:
        manifest = prepare(args.clone, args.source, args.config, args.ref, externals_source=args.externals_source)
    except (PrepareError, OSError, ValueError, KeyError) as error:
        print(f'prepare_screen_clone: REFUSED: {error}', file=sys.stderr)
        return 1
    print(f"prepared {manifest['clone']} @ {manifest['head'][:12]}: {len(manifest['checkpoints'])} checkpoints, "
          f"{len(manifest['critics'])} critics, {len(manifest['externals'])} externals; identity ok "
          f"({', '.join(sorted(manifest['identity']))})")
    return 0


if __name__ == '__main__':
    sys.exit(main())
