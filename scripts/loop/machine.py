"""The learning loop's state machine: pure functions over sealed stage outcomes (no I/O).

One cycle k walks these stages in order (docs/LEARNING_LOOP.md section 2):

    review_open -> datagen -> train_value -> gate_value -> [train_head -> gate_head] -> review_pins
                -> dev -> heldout -> release

``review_*`` stages wait for a Codex PASS on the exact head of the cycle's declaration PR; ``datagen`` and
``train_*`` seal ``DONE``; ``gate_*``, ``dev`` and ``heldout`` seal a scientific ``PASS`` or ``FAIL``; ``release``
seals ``DONE`` after writing the release-candidate record (the promotion itself is Jerry's call and never automatic).

A sealed outcome is final. A stage that stops for an operational reason (guard refusal, crash, missing verdict)
is *not* sealed: the cycle stays open on that stage and the same command resumes it. A scientific FAIL closes the
cycle; its data still feeds the next cycle (``close_record``).
"""
from __future__ import annotations

from dataclasses import dataclass

STAGES = ('review_open', 'datagen', 'train_value', 'gate_value', 'train_head', 'gate_head', 'review_pins',
          'dev', 'heldout', 'release')
KIND = {
    'review_open': 'review', 'review_pins': 'review',
    'datagen': 'seal', 'train_value': 'seal', 'train_head': 'seal', 'release': 'record',
    'gate_value': 'gate', 'gate_head': 'gate',
    'dev': 'screen', 'heldout': 'screen',
}
OUTCOMES = {'review': ('PASS',), 'seal': ('DONE',), 'record': ('DONE',), 'gate': ('PASS', 'FAIL'),
            'screen': ('PASS', 'FAIL')}
HEAD_STAGES = ('train_head', 'gate_head')
# Which reviewed declaration PR covers each stage: the cycle-open PR (data, training, offline gates) or the
# pin-fill PR (the candidate's committed pins plus the DEV and held-out declarations).
REVIEW_OF = {s: ('open' if STAGES.index(s) < STAGES.index('review_pins') else 'pins') for s in STAGES}


@dataclass(frozen=True)
class Step:
    stage: str


@dataclass(frozen=True)
class Close:
    outcome: str  # PASS (a release candidate) or FAIL (a result; data still carries)
    reason: str


def check_outcome(stage: str, outcome: str) -> None:
    if stage not in KIND:
        raise ValueError(f'unknown stage {stage!r}')
    if outcome not in OUTCOMES[KIND[stage]]:
        raise ValueError(f'{stage}: outcome {outcome!r} not in {OUTCOMES[KIND[stage]]}')


def decide(outcomes: dict, head_enabled: bool, datagen_enabled: bool = True) -> Step | Close:
    """The next stage to run, or the cycle's closing verdict, from the sealed outcomes so far.

    ``outcomes`` maps stage -> sealed outcome. Outcomes of stages that cannot have run yet (a gap) are refused,
    so a corrupted state file never skips a stage. ``datagen_enabled`` False: the cycle generates no data (its
    sealed plan has no datagen stage; it trains on declared roots only, e.g. cycle 1 on the two-host 500k).
    """
    for stage, outcome in outcomes.items():
        check_outcome(stage, outcome)
        if stage in HEAD_STAGES and not head_enabled:
            raise ValueError(f'{stage} sealed but the policy head is disabled for this cycle')
        if stage == 'datagen' and not datagen_enabled:
            raise ValueError('datagen sealed but this cycle generates no data')
    order = [s for s in STAGES if (head_enabled or s not in HEAD_STAGES) and (datagen_enabled or s != 'datagen')]
    for i, stage in enumerate(order):
        if stage not in outcomes:
            later = [s for s in order[i + 1:] if s in outcomes]
            if later:
                raise ValueError(f'{later} sealed before {stage}: state is inconsistent')
            return Step(stage)
        if outcomes[stage] == 'FAIL':
            if stage == 'gate_head':
                continue  # the head is dropped; the value candidate still screens (composition)
            later = [s for s in order[i + 1:] if s in outcomes]
            if later:
                raise ValueError(f'{later} sealed after {stage} FAILed: state is inconsistent')
            return Close('FAIL', stage)
    return Close('PASS', 'heldout')


def composition(outcomes: dict, head_enabled: bool, head_screen: bool = True) -> dict:
    """What the cycle's candidate seat swaps in: the new value net always; the new head only if its gate passed
    and the cycle declares it screenable (``train.head_screen``: a seat factory that serves a prior exists)."""
    if outcomes.get('gate_value') != 'PASS':
        raise ValueError('no candidate: gate_value has not passed')
    head = head_enabled and head_screen and outcomes.get('gate_head') == 'PASS'
    if head_enabled and 'gate_head' not in outcomes:
        raise ValueError('candidate composition needs the gate_head outcome first')
    return {'value': True, 'head': head}


def close_record(cycle: int, outcomes: dict, head_enabled: bool, best_before: dict, candidate: dict | None,
                 data_root: dict | None, datagen_enabled: bool = True) -> dict:
    """The cycle's closing record. PASS: the candidate becomes the best seat (a release candidate; promotion is
    Jerry's). FAIL: the best seat is unchanged. Either way, a sealed data root is added to the training pool."""
    verdict = decide(outcomes, head_enabled, datagen_enabled)
    if not isinstance(verdict, Close):
        raise ValueError(f'cycle {cycle} is not finished: next stage {verdict.stage}')
    if verdict.outcome == 'PASS' and not candidate:
        raise ValueError('a PASS close needs the candidate seat')
    if outcomes.get('datagen') == 'DONE' and not data_root:
        raise ValueError('datagen sealed but no data root recorded')
    return {
        'cycle': cycle,
        'outcome': verdict.outcome,
        'reason': verdict.reason,
        'outcomes': {s: outcomes[s] for s in STAGES if s in outcomes},
        'best_before': best_before,
        'best_after': candidate if verdict.outcome == 'PASS' else best_before,
        'data_root': data_root if outcomes.get('datagen') == 'DONE' else None,
    }
