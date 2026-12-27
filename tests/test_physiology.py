import numpy as np
import pytest

from osamodel.parameters import DEFAULT
from osamodel.physiology import (
    DissolvedFromTotal,
    saturation_from_pressure,
    total_from_dissolved,
)


def test_p50():
    """Saturation is 50 % at about 26.8 mmHg (standard human P50)."""
    assert saturation_from_pressure(26.8) == pytest.approx(0.5, abs=0.005)


def test_saturation_bounds():
    s = saturation_from_pressure(np.array([0.0, 40.0, 100.0, 600.0]))
    assert s[0] == 0.0
    assert np.all(np.diff(s) > 0)
    assert s[-1] < 1.0


def test_inverse_roundtrip():
    inverse = DissolvedFromTotal(DEFAULT)
    c_d = np.linspace(1e-8, 1.9e-6, 50)
    np.testing.assert_allclose(inverse(total_from_dissolved(c_d, DEFAULT)), c_d, rtol=1e-3)


def test_exact_inverse_roundtrip():
    inverse = DissolvedFromTotal(DEFAULT, exact=True)
    c_d = np.linspace(1e-8, 1.9e-6, 50)
    np.testing.assert_allclose(inverse(total_from_dissolved(c_d, DEFAULT)), c_d, rtol=1e-12)


def test_table_inverse_error_is_small_but_nonzero():
    """The original 8000-point table is accurate to about 1e-5, not to machine precision."""
    table = DissolvedFromTotal(DEFAULT)
    c_d = np.linspace(1e-8, 1.9e-6, 1000)
    err = np.abs(table(total_from_dissolved(c_d, DEFAULT)) - c_d) / c_d
    assert 1e-10 < err.max() < 1e-3
