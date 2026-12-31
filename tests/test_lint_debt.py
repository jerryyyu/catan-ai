"""The size-limit exceptions in pyproject.toml only shrink: an entry whose file now meets the limits must go."""
import json
from pathlib import Path
import shutil
import subprocess
import tomllib

import pytest

ROOT = Path(__file__).resolve().parents[1]
LIMITS = {'C90', 'PLR0911', 'PLR0912', 'PLR0915'}


@pytest.mark.skipif(shutil.which('ruff') is None, reason='needs ruff')
def test_every_size_limit_exception_is_still_needed():
    ignores = tomllib.loads((ROOT / 'pyproject.toml').read_text())['tool']['ruff']['lint']['per-file-ignores']
    listed = {(name, rule) for name, rules in ignores.items() for rule in rules if rule in LIMITS}
    out = subprocess.run(['ruff', 'check', '--isolated', '--select', ','.join(sorted(LIMITS)), '--output-format', 'json',
                          *sorted({name for name, _ in listed})], cwd=ROOT, capture_output=True, text=True).stdout
    found = {(Path(row['filename']).relative_to(ROOT).as_posix(), row['code'].replace('C901', 'C90'))
             for row in json.loads(out)}
    assert listed - found == set()
