import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import check_seed_blocks as seeds  # noqa: E402


def test_remote_snapshot_deduplicates_blobs_without_losing_names(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def git(*args):
        return subprocess.check_output(['git', *args], text=True).strip()

    git('init', '-q')
    with pytest.raises(RuntimeError, match='remote tips'):
        seeds.intervals()
    configs = tmp_path/'experiments'
    configs.mkdir()
    first = configs/'first.json'
    first.write_text('{"seeds":[15700000,3]}')
    (configs/'same blob.json').write_bytes(first.read_bytes())
    (configs/'malformed.json').write_text('{')
    (configs/'ignore.txt').write_bytes(first.read_bytes())
    for i in range(2):
        git('add', '.')
        git('-c', 'user.email=test@example.org', '-c', 'user.name=Test', 'commit', '-qm', str(i))
        git('update-ref', f'refs/remotes/origin/HEAD-test-{i}', 'HEAD')
        first.write_text('{"split":{"train":[15800000,5]}}')
    git('update-ref', 'refs/remotes/other/alias', 'HEAD')
    calls = []
    command = seeds._git

    def capture(*args, **kwargs):
        calls.append(args[0])
        return command(*args, **kwargs)

    monkeypatch.setattr(seeds, '_git', capture)
    monkeypatch.chdir(configs)
    seen, hits = seeds.overlaps(15700002, 15700002, own=['first.json'])
    assert seen == [(15700000, 15700002, 'first.json'), (15700000, 15700002, 'same blob.json'),
                    (15800000, 15800004, 'first.json')]
    assert hits == [seen[1]]
    assert calls == ['for-each-ref', 'ls-tree', 'ls-tree', 'cat-file']


@pytest.mark.parametrize('response', [b'abc missing\n', b'abc blob 100\n{}\n', b'other blob 2\n{}\n'])
def test_failed_git_read_cannot_clear_a_block(monkeypatch, response):
    answers = iter([b'abc\n', b'100644 blob abc\texperiments/config.json\0', response])
    monkeypatch.setattr(seeds, '_git', lambda *args, **kwargs: next(answers))
    with pytest.raises(RuntimeError):
        seeds.intervals()
