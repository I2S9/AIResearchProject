"""Model validation.

1. Regression: the Python model reproduces the original MATLAB outputs.
2. Physiology: normal breathing gives the values reported in the paper.
"""

from pathlib import Path

import numpy as np
import pytest

from osamodel import breathing
from osamodel.model import simulate
from osamodel.parameters import DEFAULT

REFERENCE = Path(__file__).parent / "data" / "matlab_reference.npz"


@pytest.fixture(scope="module")
def reference():
    return np.load(REFERENCE)


@pytest.fixture(scope="module")
def reference_run(reference):
    return simulate(reference["t_input"], reference["volume_input"], duration=60.0)


@pytest.mark.parametrize(
    "matlab_name, getter",
    [
        ("PAO2", lambda r: r.p_alveolar),
        ("PcO2", lambda r: r.p_capillary_mean),
        ("PpaO2", lambda r: r.pulmonary_artery.pressure),
        ("PpvO2", lambda r: r.pulmonary_vein.pressure),
        ("PsaO2", lambda r: r.systemic_artery.pressure),
        ("PsvO2", lambda r: r.systemic_vein.pressure),
        ("SpaO2", lambda r: r.pulmonary_artery.saturation),
        ("SpvO2", lambda r: r.pulmonary_vein.saturation),
        ("SsaO2", lambda r: r.systemic_artery.saturation),
        ("SsvO2", lambda r: r.systemic_vein.saturation),
        ("CsaO2d", lambda r: r.systemic_artery.dissolved),
        ("CsvO2d", lambda r: r.systemic_vein.dissolved),
    ],
)
def test_matches_matlab(reference, reference_run, matlab_name, getter):
    np.testing.assert_allclose(getter(reference_run), reference[matlab_name], rtol=1e-12)


def test_reference_input_is_sinusoidal_breathing(reference):
    """The MATLAB reference run uses the default breathing pattern.

    The volume samples were generated every 0.01 s but stored with a slightly
    stretched time axis (``linspace(0, 960, 96000)``), so we compare by index.
    """
    t = np.arange(len(reference["t_input"])) * 0.01
    p = DEFAULT
    expected = p.v_end + 0.5 * (p.v_tidal - p.v_dead) * (
        1 - np.cos(2 * np.pi * p.breathing_rate / 60 * t)
    )
    np.testing.assert_allclose(reference["volume_input"], expected, atol=1e-6)


@pytest.fixture(scope="module")
def normal_breathing():
    t, v = breathing.sinusoidal(600.0, DEFAULT)
    result = simulate(t, v, duration=600.0)
    steady = result.t > 360.0  # the paper lets the model stabilise for 360 s
    return result, steady


def test_normal_breathing_matches_paper(normal_breathing):
    """Validation values of the paper (Section 3.1)."""
    r, s = normal_breathing
    assert r.p_alveolar[s].mean() == pytest.approx(99, abs=1)
    assert r.systemic_artery.saturation[s].mean() == pytest.approx(0.98, abs=0.005)
    assert r.systemic_vein.saturation[s].mean() == pytest.approx(0.76, abs=0.005)
    assert r.systemic_artery.dissolved[s].mean() * 1e9 == pytest.approx(139, abs=1)
    assert r.systemic_vein.dissolved[s].mean() * 1e9 == pytest.approx(57, abs=1)


def test_constant_heart_rate_input_equals_default():
    """Passing a constant heart rate gives the same result as no heart rate."""
    t, v = breathing.sinusoidal(30.0, DEFAULT)
    a = simulate(t, v, duration=30.0)
    b = simulate(t, v, duration=30.0, heart_rate_input=np.full_like(t, DEFAULT.heart_rate))
    np.testing.assert_allclose(a.systemic_artery.saturation, b.systemic_artery.saturation)


def test_faster_heart_rate_uses_smaller_steps():
    t, v = breathing.sinusoidal(10.0, DEFAULT)
    r = simulate(t, v, duration=10.0, heart_rate_input=np.full_like(t, 2 * DEFAULT.heart_rate))
    assert np.diff(r.t).mean() == pytest.approx(0.005)
