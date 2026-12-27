"""Derived parameters must match the values stored in the MATLAB OSAParameters.mat."""

import dataclasses

import pytest

from osamodel.parameters import DEFAULT, Parameters

# Values copied from OSAParameters.mat (original MATLAB code)
MATLAB = {
    "k_l": 11160.714285714286,
    "mr_o2": 0.00017857142857142857,
    "cardiac_output": 85.16666666666667,
    "v_pc_velocity": 0.02838888888888889,
    "l_c": 0.043333333333333335,
    "t_cycle": 54.01174168297456,
    "t_sys_a": 9.041095890410958,
    "t_sys_cap": 3.8747553816046962,
    "dl_o2": 1.5625e-05,
}


@pytest.mark.parametrize("name, expected", MATLAB.items())
def test_derived_matches_matlab(name, expected):
    assert getattr(DEFAULT, name) == pytest.approx(expected, rel=1e-12)


def test_inspired_po2():
    assert DEFAULT.p_io2 == pytest.approx(0.21 * (760 - 47))


def test_flow_scales_with_heart_rate():
    fast = DEFAULT.with_(heart_rate=2 * DEFAULT.heart_rate)
    assert fast.cardiac_output == pytest.approx(2 * DEFAULT.cardiac_output)
    assert fast.t_cycle == pytest.approx(DEFAULT.t_cycle / 2)


def test_parameters_are_immutable():
    with pytest.raises(dataclasses.FrozenInstanceError):
        DEFAULT.heart_rate = 80  # type: ignore[misc]


def test_with_returns_new_instance():
    p = DEFAULT.with_(heart_rate=60)
    assert isinstance(p, Parameters)
    assert DEFAULT.heart_rate == 73
