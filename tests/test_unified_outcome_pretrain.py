import hashlib
import json
from pathlib import Path
import sys

import pytest

torch = pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from catan_ai.encoding import size  # noqa: E402
from catan_ai.unified_readout import HISTORY, UnifiedReadout  # noqa: E402
from unified_outcome_pretrain import legacy_truncations, snapshot_logits  # noqa: E402


def test_snapshot_logits_match_fully_masked_readout():
    torch.manual_seed(77)
    model = UnifiedReadout().eval()
    features = torch.randn(3, size())
    history = torch.zeros((len(features), HISTORY), dtype=torch.long)
    with torch.inference_mode():
        expected = model(features, history, features[:, None]).squeeze(1)
        torch.testing.assert_close(snapshot_logits(model, features), expected)


def test_legacy_truncation_audit_binds_outcomes_to_sealed_sources(tmp_path):
    root = tmp_path / 'legacy-shards'
    root.mkdir()
    source = tmp_path / 'legacy'
    games = source / 'games'
    games.mkdir(parents=True)
    (source / 'manifest.json').write_text('{"identity_sha256": "archive"}')
    source_hashes = {}
    for seed, winner in [(10, 0), (11, None)]:
        record = {'winner': winner, 'turns': 20, 'truncated_game': winner is None}
        raw = json.dumps(record).encode()
        (games / f'{seed}.json').write_bytes(raw)
        source_hashes[seed] = hashlib.sha256(raw).hexdigest()
    (root / 'train-0000.json').write_text(json.dumps({'source_sha256': source_hashes}))
    declaration = {'roots': [{'root': 'legacy', 'identity_sha256': 'archive'}]}
    assert legacy_truncations(root, declaration, 'train', lambda: None) == {11}
    (games / '11.json').write_text('{"winner": 0, "turns": 20, "truncated_game": false}')
    with pytest.raises(ValueError, match='invalid sealed legacy outcome'):
        legacy_truncations(root, declaration, 'train', lambda: None)
