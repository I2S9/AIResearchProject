"""Polysomnography (PSG) preprocessing: nasal pressure → lung volume.

Implements the procedure of the paper's supplement (Section S6):

1. Detrend the nasal pressure by subtracting a moving mean (Eq. S31–S32).
2. Calibrate a constant ``gamma`` that converts pressure to airflow, on a
   clinician-selected segment of normal breathing: the average peak pressure
   is matched to the peak airflow of an ideal sinusoidal breath,
   ``pi * br * VT`` (Eq. S19–S20).
3. Integrate the airflow from the end-expiratory volume (Eq. S21, S33–S34).

As in the paper, no drift correction is applied beyond the moving-mean
detrending.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import find_peaks


def moving_mean(x, window: int):
    """Centred moving mean with shrinking window at the edges (like MATLAB movmean)."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    half_before = (window - 1) // 2 if window % 2 else window // 2
    half_after = window - 1 - half_before
    csum = np.concatenate(([0.0], np.cumsum(x)))
    idx = np.arange(n)
    lo = np.clip(idx - half_before, 0, n)
    hi = np.clip(idx + half_after + 1, 0, n)
    return (csum[hi] - csum[lo]) / (hi - lo)


def detrend(pressure, fs: float, window_s: float):
    """Remove the slow baseline of the nasal pressure (window in seconds)."""
    return np.asarray(pressure, dtype=float) - moving_mean(pressure, max(1, round(window_s * fs)))


def ideal_body_weight(height_cm: float, sex: str) -> float:
    """Predicted body weight (kg), ARDSNet formula."""
    base = {"male": 50.0, "female": 45.5}[sex]
    return base + 0.91 * (height_cm - 152.4)


def tidal_volume(height_cm: float, sex: str, ml_per_kg: float) -> float:
    """Tidal volume (mL) from predicted body weight.

    The paper takes VT from ideal body weight but does not state the mL/kg
    factor, so it must be given explicitly.
    """
    return ml_per_kg * ideal_body_weight(height_cm, sex)


@dataclass
class Calibration:
    gamma: float          # pressure → airflow factor (mL/s per pressure unit)
    breathing_rate: float # breaths/min in the normal segment
    peak_pressure: float  # average peak detrended pressure in the normal segment
    n_breaths: int


def calibrate(pressure, fs: float, segment: tuple[float, float], v_tidal: float,
              breathing_rate: float | None = None) -> Calibration:
    """Fit ``gamma`` on a segment of normal breathing.

    Parameters
    ----------
    pressure : detrended nasal pressure (inspiration positive)
    fs : sampling frequency (Hz)
    segment : (start, end) of the normal-breathing segment (s)
    v_tidal : tidal volume of the patient (mL)
    breathing_rate : breaths/min; estimated from the detected breaths if omitted
    """
    pressure = np.asarray(pressure, dtype=float)
    i0, i1 = int(segment[0] * fs), int(segment[1] * fs)
    seg = pressure[i0:i1]
    # Breaths are at least 1.5 s apart (< 40 breaths/min)
    peaks, _ = find_peaks(seg, distance=max(1, int(1.5 * fs)), height=0.0)
    if len(peaks) < 2:
        raise ValueError("fewer than 2 breaths detected in the normal-breathing segment")
    if breathing_rate is None:
        breathing_rate = 60.0 * (len(peaks) - 1) / ((peaks[-1] - peaks[0]) / fs)
    peak_pressure = float(seg[peaks].mean())
    gamma = np.pi * (breathing_rate / 60.0) * v_tidal / peak_pressure
    return Calibration(gamma, breathing_rate, peak_pressure, len(peaks))


def lung_volume(pressure, fs: float, gamma: float, v_end: float):
    """Lung volume (mL): ``v_end`` plus the integrated airflow ``gamma * pressure``."""
    flow = gamma * np.asarray(pressure, dtype=float)
    volume = np.empty_like(flow)
    volume[0] = v_end
    volume[1:] = v_end + np.cumsum(0.5 * (flow[1:] + flow[:-1])) / fs
    return volume


def preprocess(nasal_pressure, fs: float, normal_segment: tuple[float, float],
               v_tidal: float, v_end: float, window_s: float = 60.0,
               invert: bool = False):
    """Full preprocessing: raw nasal pressure → (t, lung volume, calibration).

    ``window_s`` is the detrending window (70 s and 50 s for the paper's two
    patients). Set ``invert=True`` if the device records inspiration as
    negative pressure.
    """
    p = np.asarray(nasal_pressure, dtype=float)
    if invert:
        p = -p
    p = detrend(p, fs, window_s)
    cal = calibrate(p, fs, normal_segment, v_tidal)
    t = np.arange(len(p)) / fs
    return t, lung_volume(p, fs, cal.gamma, v_end), cal
