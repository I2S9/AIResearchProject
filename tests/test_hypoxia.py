"""Hypoxia burden score on the paper's simulated breathing patterns."""

import numpy as np
import pytest

from osamodel import breathing, hypoxia
from osamodel.model import simulate
from osamodel.parameters import DEFAULT

WINDOW = (360.0, 600.0)


def _run(name):
    t, v = breathing.from_segments(breathing.scenario(name), DEFAULT)
    return simulate(t, v, 600.0)


@pytest.fixture(scope="module")
def runs():
    return {name: _run(name) for name in ("normal", "sim3", "sim4", "sim5", "sim6", "sim7", "sim9")}


@pytest.fixture(scope="module")
def reference(runs):
    r = runs["normal"]
    return hypoxia.wake_reference(r.t, r.systemic_artery.dissolved, [WINDOW])


def _burden(run, reference):
    return hypoxia.burden_score(run.t, run.systemic_artery.dissolved, reference, WINDOW).burden


def test_wake_reference_matches_paper(reference):
    assert reference.mean == pytest.approx(139, abs=1)  # µM, paper Section 3.1
    assert reference.threshold < reference.mean


def test_normal_breathing_scores_zero(runs, reference):
    assert _burden(runs["normal"], reference) == pytest.approx(0.0, abs=1e-6)


def test_longer_apneas_increase_burden_at_constant_ahi(runs, reference):
    """Paper: at constant AHI, burden grows with apnea duration (10, 15, 20, 30 s)."""
    scores = [_burden(runs[n], reference) for n in ("sim5", "sim9", "sim3", "sim7")]
    assert np.all(np.diff(scores) > 0)
    durations = np.array([10, 15, 20, 30])
    assert np.corrcoef(durations, scores)[0, 1] > 0.99  # close to linear


def test_unscored_short_apneas_add_burden(runs, reference):
    """Paper: six unscored 5-s apneas (sim4) add burden at the same AHI as sim3."""
    assert _burden(runs["sim4"], reference) > _burden(runs["sim3"], reference)


def test_hypopneas_with_zero_ahi_still_cause_hypoxia(runs, reference):
    """Paper: AHI = 0 hypopneas (sim6) give a burden similar to scored apneas (sim5)."""
    s6, s5 = _burden(runs["sim6"], reference), _burden(runs["sim5"], reference)
    assert s6 > 0.5 * s5


def test_hypoxic_time_and_burden_during_hypoxia(runs, reference):
    r = runs["sim7"]
    score = hypoxia.burden_score(r.t, r.systemic_artery.dissolved, reference, WINDOW)
    assert 0 < score.hypoxic_time <= WINDOW[1] - WINDOW[0]
    assert score.burden_during_hypoxia >= score.burden


def test_empty_wake_interval_raises(runs):
    r = runs["normal"]
    with pytest.raises(ValueError):
        hypoxia.wake_reference(r.t, r.systemic_artery.dissolved, [(1e6, 1e6 + 1)])
