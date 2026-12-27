"""Breathing inputs: alveolar volume as a function of time.

The model input is the *alveolar* volume: only the part of each breath that
reaches the alveoli (tidal volume minus dead space) is ventilated.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .parameters import Parameters


def sinusoidal(duration: float, params: Parameters, dt: float = 0.01):
    """Regular breathing with equal inspiration and expiration times.

    The volume oscillates between ``v_end`` and ``v_end + v_tidal - v_dead``
    and starts at end-expiration (supplementary Eq. S17).

    Returns
    -------
    t, volume : arrays (s, mL)
    """
    return from_segments([Segment("normal", duration)], params, dt)


@dataclass(frozen=True)
class Segment:
    """A stretch of breathing of one kind.

    kind : "normal", "apnea", "hypopnea" or "hyperventilation"
    duration : length of the segment (s)
    airflow : airflow relative to normal breathing (hypopnea only, default 0.5)
    v_tidal, rate : tidal volume (mL) and breaths/min (hyperventilation only,
        defaults 1000 mL and 24/min as in the paper's severe OSA case)
    """

    kind: str
    duration: float
    airflow: float = 0.5
    v_tidal: float = 1000.0
    rate: float = 24.0


def from_segments(segments, params: Parameters, dt: float = 0.01):
    """Alveolar volume for a sequence of breathing segments.

    Within each segment the volume is ``v_end + A/2 * (1 - cos(phase))`` where
    the phase advances at the breathing rate. During an apnea the phase stops
    and the volume stays at end-expiration. A hypopnea scales the airflow (and
    therefore the amplitude) by ``airflow``.

    Segments should contain whole breaths so that each one starts and ends at
    end-expiration; otherwise the volume jumps at the boundary.

    Returns
    -------
    t, volume : arrays (s, mL)
    """
    total = sum(s.duration for s in segments)
    t = np.arange(0.0, total + dt / 2, dt)
    volume = np.empty_like(t)
    start = 0.0
    for seg in segments:
        mask = (t >= start - 1e-9) & (t < start + seg.duration - 1e-9)
        tau = t[mask] - start
        amplitude, rate = _amplitude_and_rate(seg, params)
        volume[mask] = params.v_end + 0.5 * amplitude * (1.0 - np.cos(2 * np.pi * rate / 60 * tau))
        start += seg.duration
    volume[t >= start - 1e-9] = params.v_end
    return t, volume


def _amplitude_and_rate(seg: Segment, p: Parameters):
    alveolar = p.v_tidal - p.v_dead
    if seg.kind == "normal":
        return alveolar, p.breathing_rate
    if seg.kind == "apnea":
        return 0.0, p.breathing_rate
    if seg.kind == "hypopnea":
        return seg.airflow * alveolar, p.breathing_rate
    if seg.kind == "hyperventilation":
        return seg.v_tidal - p.v_dead, seg.rate
    raise ValueError(f"unknown segment kind: {seg.kind!r}")


# --------------------------------------------------------------------------- paper scenarios
STABILISATION = 360.0  # s of normal breathing before events (paper, Section 2)


def _events(event: Segment, n: int, gap: Segment | None, total: float = 600.0):
    """Stabilisation, then ``n`` events (each followed by ``gap``), then normal breathing."""
    segs = [Segment("normal", STABILISATION)]
    for _ in range(n):
        segs.append(event)
        if gap is not None:
            segs.append(gap)
    used = sum(s.duration for s in segs)
    if total > used:
        segs.append(Segment("normal", total - used))
    return segs


def scenario(name: str):
    """Breathing segments of the simulations in the paper (Section 3.2).

    Event timing between apneas is not fully specified in the paper; events
    are separated by 10 s (two breaths) of normal breathing unless stated.
    """
    normal_gap = Segment("normal", 10.0)
    hyper = Segment("hyperventilation", 10.0)
    cases = {
        "normal": [Segment("normal", 600.0)],
        # four 40-s apneas in 3.3 min, separated by 10 s of hyperventilation (AHI 72)
        "severe_osa": _events(Segment("apnea", 40.0), 4, hyper),
        "sim1": _events(Segment("apnea", 20.0), 2, normal_gap),
        "sim2": _events(Segment("apnea", 20.0), 2, Segment("hyperventilation", 20.0)),
        "sim3": _events(Segment("apnea", 20.0), 4, normal_gap),
        "sim5": _events(Segment("apnea", 10.0), 4, normal_gap),
        "sim6": _events(Segment("hypopnea", 25.0), 4, normal_gap),
        "sim7": _events(Segment("apnea", 30.0), 4, normal_gap),
        "sim8": _events(Segment("apnea", 15.0), 8, normal_gap),
        "sim9": _events(Segment("apnea", 15.0), 4, normal_gap),
    }
    # sim4 = sim3 plus six unscored 5-s apneas
    sim4 = [Segment("normal", STABILISATION)]
    for _ in range(4):
        sim4 += [Segment("apnea", 20.0), normal_gap]
    for _ in range(6):
        sim4 += [Segment("apnea", 5.0), normal_gap]
    sim4.append(Segment("normal", 600.0 - sum(s.duration for s in sim4)))
    cases["sim4"] = sim4
    if name not in cases:
        raise ValueError(f"unknown scenario {name!r}; choose from {sorted(cases)}")
    return cases[name]


SCENARIOS = ("normal", "severe_osa", "sim1", "sim2", "sim3", "sim4",
             "sim5", "sim6", "sim7", "sim8", "sim9")
