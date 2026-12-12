import copy
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.openhex.arena import AdmissionRefused, check_power  # noqa: E402


def test_frozen_decisions_and_independent_power():
    root = Path(__file__).resolve().parents[1]/'experiments'
    prior, confirm = [json.loads((root/f'joint-172-{name}.json').read_bytes())
                      for name in ('prior', 'prior-confirm')]
    for key in ('picker', 'fit', 'fit_revision', 'artifacts', 'ladder_config', 'matchups', 'max_actions'):
        assert prior[key] == confirm[key]
    gates = copy.deepcopy(prior['gates'])
    gates[0]['alternative'] = .04
    assert confirm['gates'] == gates
    assert confirm['seeds'] == [14800000, 768] and sum(prior['seeds']) <= confirm['seeds'][0]
    assert confirm['analysis'] == dict(alpha=.05/7, variance_floor=.25)
    assert confirm['multiplicity'] == 7 and check_power(confirm)['joint'] >= .80
    with pytest.raises(AdmissionRefused):
        check_power(dict(confirm, seeds=[14800000, 512]))
