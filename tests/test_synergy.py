import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

from rip.losses.synergy import LossVarianceQueue, synergy_weights


def test_empty_variance_queue_has_unit_weights():
    q1, q2 = LossVarianceQueue(4), LossVarianceQueue(4)
    assert synergy_weights(q1, q2) == (1.0, 1.0)


def test_variance_weights_follow_equation():
    q1, q2 = LossVarianceQueue(4), LossVarianceQueue(4)
    for x in (0.0, 2.0, 4.0):
        q1.append(x)
    for x in (0.0, 1.0, 2.0):
        q2.append(x)
    a, b = synergy_weights(q1, q2)
    assert a > 1.0 and b > 1.0

