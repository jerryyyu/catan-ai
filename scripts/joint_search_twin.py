"""Training-only S1 targets after the recorder-to-replay join.

Indices refer to the canonical legal menu. Map an empty plan to the explicit
end_turn index in the join. Scores are final, including road bias and prior.
A None result keeps both twins on the same ordinary played-action objective.
"""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Targets:
    menu_size: int
    support: tuple[int, ...]
    hard: tuple[float, ...]
    soft: tuple[float, ...]


def targets(menu_size, submitted, first_moves, scores, chosen, *, temperature, overridden=False):
    """Match OpenHexTuned's first maximum. Never reward duplicate continuations."""
    if type(menu_size) is not int or menu_size < 1 or type(overridden) is not bool:
        raise ValueError('invalid menu or override')
    if type(temperature) not in (float, int) or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('invalid temperature')
    if any(type(i) is not int or not 0 <= i < menu_size for i in (submitted, *first_moves)):
        raise ValueError('invalid action index')
    if len(first_moves) != len(scores) or any(type(x) not in (float, int) or not math.isfinite(x)
                                              for x in scores):
        raise ValueError('invalid plan scores')
    if not scores:
        if chosen is not None:
            raise ValueError('unsearched decision has a chosen plan')
        return None
    if type(chosen) is not int or chosen != max(range(len(scores)), key=scores.__getitem__):
        raise ValueError('selected plan disagrees with search')
    if overridden:
        return None
    if submitted != first_moves[chosen]:
        raise ValueError('unexplained change after search')
    best = {}
    for move, score in zip(first_moves, scores, strict=True):
        best[move] = max(best.get(move, -math.inf), score)
    if len(best) < 2:
        return None
    support = tuple(sorted(best))
    weights = [math.exp((best[i] - scores[chosen]) / temperature) for i in support]
    total = math.fsum(weights)
    return Targets(menu_size, support, tuple(float(i == submitted) for i in support),
                   tuple(w / total for w in weights))


def losses(logits, target):
    """Paired cross-entropies for one unpadded legal menu on a common support."""
    if logits.shape != (target.menu_size,) or not logits.is_floating_point():
        raise ValueError('expected floating-point menu logits')
    logp = logits[list(target.support)].float().log_softmax(0)
    return -(logp.new_tensor([target.hard, target.soft]) * logp).sum(dim=1)
