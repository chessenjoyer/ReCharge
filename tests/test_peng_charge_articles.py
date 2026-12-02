import numpy as np
import torch

from soh.peng.charge_consistency import consistency_loss
from soh.peng.initial_charge import initial_charge


def test_initial_charge_ignores_every_sample_after_the_first_crossing():
    record = dict(relative_time_min=[0., .5, 1., 1.5, 2.], current_A=np.full(5, 4.),
                  voltage_V=np.linspace(3.2, 3.8, 5))
    expected = initial_charge(record)
    assert expected.shape == (24, 3)
    np.testing.assert_allclose(expected[-1, 2], 90.)
    record["voltage_V"][-1] = np.nan
    record["current_A"][-1] = -4.
    np.testing.assert_array_equal(initial_charge(record), expected)
    assert initial_charge({k: v[:3] for k, v in record.items()}) is None


def test_direction_loss_penalizes_disagreement_for_recovery_and_fade():
    previous = torch.tensor([.80, .80, .80])
    observed = torch.tensor([.81, .78, .80])
    assert consistency_loss(observed, previous, observed, previous) == 0
    reverse = 2 * previous - observed
    torch.testing.assert_close(consistency_loss(reverse, previous, observed, previous),
                               (observed - previous).square().mean())
