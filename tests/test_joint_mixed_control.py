from pathlib import Path
import sys
from types import SimpleNamespace
import pytest

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root), str(root / "src")]
pytest.importorskip("torch")
from scripts import joint_mixed_control as m  # noqa: E402


@pytest.mark.parametrize("field", m.FIELDS)
def test_all_decision_fields_bound(field):
    row = dict.fromkeys(m.FIELDS, 1)
    assert m.compare(row, dict(row, seconds=99)) == row
    with pytest.raises(ValueError, match=field):
        m.compare(row, {**row, field: 0})


def test_stock_without_callback(tmp_path, monkeypatch):
    row = dict.fromkeys(m.FIELDS, 1)
    digest = m.c.write(tmp_path / "1-1.json", dict(game=row, pattern="HHGG"))
    worker = SimpleNamespace(identity="frozen")
    monkeypatch.setattr(m.c.catanrl, "runtime", lambda variant: worker)
    monkeypatch.setattr(m.c, "validate", lambda *args: None)

    def play(seed, r, specs, limit):
        assert specs == [m.c.HYBRID] * 2 + [m.c.GREEDY] * 2
        assert m.c.client.LocalTable is not m.c.TypedTable
        return row, []

    monkeypatch.setattr(m.c.arena, "play_game", play)
    job = (tmp_path, 1, 1, "HHGG", digest, "frozen")
    assert m.control(job) == row
    (tmp_path / "1-1.json").write_text("{}")
    with pytest.raises(ValueError, match="changed qualification"):
        m.control(job)


def test_each_checkpoint_requires_its_own_binary_hashes(tmp_path):
    path = tmp_path / "params.json"
    files = dict(engine_binary="a", scoring_binary="b")
    digest = m.c.write(path, dict(source=dict(files, other="c")))
    assert m.normalized(path, digest, files) == dict(source=dict(other="c"))
    with pytest.raises(ValueError, match="binary"):
        m.normalized(path, digest, dict(files, engine_binary="bad"))
