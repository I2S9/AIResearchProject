"""PSG preprocessing, tested on synthetic nasal pressure with a known lung volume."""

import numpy as np
import pytest

from osamodel import breathing, psg
from osamodel.parameters import DEFAULT

FS = 25.0
GAMMA = 40.0  # true pressure → flow factor of the synthetic recording


@pytest.fixture(scope="module")
def synthetic():
    p = DEFAULT.with_(v_dead=0.0)  # the nose sees the full tidal volume
    t, volume = breathing.from_segments(breathing.scenario("severe_osa"), p, dt=1 / FS)
    flow = np.gradient(volume, 1 / FS)
    rng = np.random.default_rng(0)
    pressure = flow / GAMMA + 0.3 * np.sin(2 * np.pi * t / 300) + 0.02 * rng.standard_normal(len(t))
    return t, volume, pressure


def test_moving_mean_matches_naive():
    x = np.random.default_rng(1).standard_normal(50)
    for w in (1, 4, 7):
        before = (w - 1) // 2 if w % 2 else w // 2
        after = w - 1 - before
        naive = [x[max(0, i - before): i + after + 1].mean() for i in range(len(x))]
        np.testing.assert_allclose(psg.moving_mean(x, w), naive)


def test_ideal_body_weight():
    assert psg.ideal_body_weight(152.4, "male") == pytest.approx(50.0)
    assert psg.ideal_body_weight(170.0, "female") == pytest.approx(45.5 + 0.91 * 17.6)


def test_calibration_recovers_gamma(synthetic):
    t, volume, pressure = synthetic
    _, _, cal = psg.preprocess(pressure, FS, (60, 300), v_tidal=500, v_end=2300, window_s=60)
    assert cal.gamma == pytest.approx(GAMMA, rel=0.01)
    assert cal.breathing_rate == pytest.approx(12.0, rel=0.01)


def test_tidal_swings_and_apneas_are_recovered(synthetic):
    t, volume, pressure = synthetic
    _, rec, _ = psg.preprocess(pressure, FS, (60, 300), v_tidal=500, v_end=2300, window_s=60)
    # Tidal swing of each 5-s breath between 100 s and 300 s
    swings = [np.ptp(rec[(t >= a) & (t < a + 5)]) for a in np.arange(100, 300, 5)]
    assert np.median(swings) == pytest.approx(500, rel=0.05)
    # Inside the first 40-s apnea the volume is nearly flat. It still drifts by a
    # few tens of mL: the moving-mean detrending of the paper leaks the
    # surrounding breaths into the apnea (a known limitation of the method).
    apnea = (t > 365) & (t < 395)
    assert np.ptp(rec[apnea]) < 0.15 * 500


def test_inverted_pressure(synthetic):
    t, volume, pressure = synthetic
    _, _, cal = psg.preprocess(-pressure, FS, (60, 300), 500, 2300, 60, invert=True)
    assert cal.gamma == pytest.approx(GAMMA, rel=0.01)


def test_calibration_needs_breaths():
    with pytest.raises(ValueError):
        psg.calibrate(np.zeros(1000), FS, (0, 30), v_tidal=500)
