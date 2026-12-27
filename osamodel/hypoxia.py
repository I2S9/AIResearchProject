"""Hypoxia burden score (paper Section 2.7, supplement Section S6.3).

All scores use the systemic arterial *dissolved* O2 and are returned in µM.

* Wake reference: mean of the time-averaged dissolved O2 over wake intervals
  (Eq. S41).
* Hypoxia: dissolved O2 more than one standard deviation below the wake
  reference (Eq. S43).
* Burden: time-averaged deficit below the wake reference (Eq. S42).

The supplement does not define how the wake standard deviation is computed;
here it is the standard deviation of all samples inside the wake intervals.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TO_MICROMOLAR = 1e9  # mol/mL → µM


def _integral(t, y):
    """Trapezoidal integral of y(t)."""
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(t)))


def _time_average(t, y):
    return _integral(t, y) / (t[-1] - t[0])


@dataclass
class WakeReference:
    mean: float  # µM
    std: float   # µM

    @property
    def threshold(self) -> float:
        """Hypoxia threshold (µM), Eq. S43."""
        return self.mean - self.std


def wake_reference(t, dissolved, wake_intervals) -> WakeReference:
    """Wake reference from one or more (start, end) intervals in seconds."""
    t = np.asarray(t)
    c = np.asarray(dissolved) * TO_MICROMOLAR
    averages, samples = [], []
    for start, end in wake_intervals:
        m = (t >= start) & (t <= end)
        if m.sum() < 2:
            raise ValueError(f"wake interval ({start}, {end}) contains no data")
        averages.append(_time_average(t[m], c[m]))
        samples.append(c[m])
    return WakeReference(float(np.mean(averages)), float(np.std(np.concatenate(samples))))


@dataclass
class BurdenScore:
    burden: float              # time-averaged deficit over the window (µM), Eq. S42
    burden_during_hypoxia: float  # deficit averaged over hypoxic time only (µM)
    hypoxic_time: float        # time below the threshold (s)
    window: tuple[float, float]


def burden_score(t, dissolved, reference: WakeReference,
                 window: tuple[float, float] | None = None) -> BurdenScore:
    """Hypoxia burden of arterial dissolved O2 over ``window`` (default: whole run).

    The deficit is ``reference.mean - C_sa(t)``; it is negative when O2 is above
    the wake reference, so wakefulness scores about 0.
    """
    t = np.asarray(t)
    c = np.asarray(dissolved) * TO_MICROMOLAR
    t1, t2 = window if window is not None else (t[0], t[-1])
    m = (t >= t1) & (t <= t2)
    tw, deficit = t[m], reference.mean - c[m]
    burden = _integral(tw, deficit) / (tw[-1] - tw[0])

    hypoxic = c[m] < reference.threshold
    dt = np.gradient(tw)
    hypoxic_time = float(dt[hypoxic].sum())
    during = float((deficit * dt)[hypoxic].sum() / hypoxic_time) if hypoxic_time > 0 else 0.0
    return BurdenScore(float(burden), during, hypoxic_time, (float(t1), float(t2)))
