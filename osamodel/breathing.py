"""Breathing inputs: lung volume as a function of time."""

from __future__ import annotations

import numpy as np

from .parameters import Parameters


def sinusoidal(duration: float, params: Parameters, dt: float = 0.01):
    """Regular breathing with equal inspiration and expiration times.

    The model input is the *alveolar* volume: only the part of each breath
    that reaches the alveoli (``v_tidal - v_dead``) is ventilated. The volume
    oscillates between ``v_end`` and ``v_end + v_tidal - v_dead`` and starts
    at end-expiration (supplementary Eq. S17).

    Returns
    -------
    t, volume : arrays (s, mL)
    """
    t = np.arange(0.0, duration + dt, dt)
    freq = params.breathing_rate / 60.0
    v_alveolar = params.v_tidal - params.v_dead
    volume = params.v_end + 0.5 * v_alveolar * (1.0 - np.cos(2.0 * np.pi * freq * t))
    return t, volume
