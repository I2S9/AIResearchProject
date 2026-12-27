import numpy as np
import pytest

from osamodel import breathing
from osamodel.breathing import Segment
from osamodel.parameters import DEFAULT


def test_sinusoidal_range():
    t, v = breathing.sinusoidal(60.0, DEFAULT)
    assert v.min() == pytest.approx(DEFAULT.v_end)
    assert v.max() == pytest.approx(DEFAULT.v_end + DEFAULT.v_tidal - DEFAULT.v_dead)


def test_apnea_holds_end_expiration():
    t, v = breathing.from_segments([Segment("normal", 10), Segment("apnea", 20)], DEFAULT)
    assert np.all(v[(t > 10) & (t < 30)] == DEFAULT.v_end)


def test_hypopnea_halves_amplitude():
    t, v = breathing.from_segments([Segment("hypopnea", 10)], DEFAULT)
    assert v.max() - v.min() == pytest.approx(0.5 * (DEFAULT.v_tidal - DEFAULT.v_dead))


def test_volume_is_continuous_across_segments():
    """No jumps: steps never exceed the steepest breathing slope (hyperventilation)."""
    dt = 0.01
    t, v = breathing.from_segments(breathing.scenario("severe_osa"), DEFAULT, dt=dt)
    max_slope = np.pi * (24 / 60) * (1000 - DEFAULT.v_dead)  # mL/s, peak hyperventilation flow
    assert np.abs(np.diff(v)).max() <= 1.001 * max_slope * dt


@pytest.mark.parametrize("name", breathing.SCENARIOS)
def test_scenarios_last_ten_minutes(name):
    segments = breathing.scenario(name)
    assert sum(s.duration for s in segments) == pytest.approx(600.0)


def test_unknown_inputs():
    with pytest.raises(ValueError):
        breathing.scenario("sim42")
    with pytest.raises(ValueError):
        breathing.from_segments([Segment("snoring", 5)], DEFAULT)
