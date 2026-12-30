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


@pytest.fixture(scope="module", params=["numpy", "numba"])
def reference_run(reference, request):
    """Reference run with the original table inversion, for each solver."""
    return simulate(reference["t_input"], reference["volume_input"], duration=60.0,
                    solver=request.param, inversion="table")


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


def test_exact_inversion_close_to_matlab(reference):
    """The exact inversion only removes the small table interpolation error."""
    r = simulate(reference["t_input"], reference["volume_input"], duration=60.0)
    np.testing.assert_allclose(r.systemic_artery.saturation, reference["SsaO2"], rtol=1e-5)
    np.testing.assert_allclose(r.p_alveolar, reference["PAO2"], rtol=1e-5)


@pytest.mark.parametrize("varying_heart_rate", [False, True])
def test_numba_matches_numpy(varying_heart_rate):
    """The compiled solver computes the same thing as the NumPy reference loop."""
    t, v = breathing.sinusoidal(120.0, DEFAULT)
    hr = 73 + 15 * np.sin(2 * np.pi * t / 60) if varying_heart_rate else None
    a = simulate(t, v, 120.0, heart_rate_input=hr, solver="numba")
    b = simulate(t, v, 120.0, heart_rate_input=hr, solver="numpy")
    np.testing.assert_array_equal(a.t, b.t)
    for site in ["pulmonary_artery", "pulmonary_vein", "systemic_artery", "systemic_vein"]:
        np.testing.assert_allclose(getattr(a, site).dissolved, getattr(b, site).dissolved,
                                   rtol=1e-12)
    np.testing.assert_allclose(a.p_alveolar, b.p_alveolar, rtol=1e-12)


def test_invalid_options():
    t, v = breathing.sinusoidal(1.0, DEFAULT)
    with pytest.raises(ValueError):
        simulate(t, v, 1.0, solver="matlab")
    with pytest.raises(ValueError):
        simulate(t, v, 1.0, inversion="spline")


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


def _mean_arterial_o2(dt, align_dt):
    t, v = breathing.sinusoidal(150.0, DEFAULT)
    r = simulate(t, v, 150.0, dt=dt, align_dt=align_dt)
    return r.systemic_artery.dissolved[r.t > 100].mean()


def test_aligned_time_step_converges_at_first_order():
    """Halving dt halves the change in the result: regular first-order convergence."""
    x = [_mean_arterial_o2(dt, align_dt=True) for dt in (0.01, 0.005, 0.0025)]
    ratio = (x[0] - x[1]) / (x[1] - x[2])
    assert 1.6 < ratio < 2.4


def test_aligned_time_step_makes_capillary_whole():
    t, v = breathing.sinusoidal(5.0, DEFAULT)
    r = simulate(t, v, 5.0, dt=0.01, align_dt=True)
    dt = np.diff(r.t).mean()
    assert DEFAULT.t_pc / dt == pytest.approx(round(DEFAULT.t_pc / dt), abs=1e-9)
