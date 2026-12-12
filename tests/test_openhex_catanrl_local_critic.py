from hashlib import sha256

import pytest

from tools.openhex.catanrl_worker import load_local_critic


def test_local_critic_factory_is_admitted_by_content(tmp_path):
    artifact = tmp_path / 'critic.py'
    contents = b'def value_only_judge(native, *, tight_batch=False):\n    return native, tight_batch\n'
    artifact.write_bytes(contents)
    pin = sha256(contents).hexdigest()
    factory = load_local_critic(str(artifact), pin)
    assert factory(7, tight_batch=True) == (7, True)

    artifact.write_bytes(b'raise AssertionError("must not load changed source")\n')
    with pytest.raises(ValueError, match='changed before worker start'):
        load_local_critic(str(artifact), pin)
