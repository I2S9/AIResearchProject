"""Blood oxygen chemistry: saturation curve and content conversions.

Notation:
    P   partial pressure (mmHg)
    Cd  dissolved O2 concentration (mol O2 / mL blood)
    CT  total O2 concentration, dissolved + hemoglobin-bound (mol O2 / mL blood)
    S   hemoglobin saturation (-)
"""

from __future__ import annotations

import numpy as np

from .parameters import Parameters


def saturation_from_pressure(p_o2):
    """Severinghaus (1979) oxygen–hemoglobin dissociation curve."""
    p = np.asarray(p_o2, dtype=float)
    with np.errstate(divide="ignore"):  # S(0) = 0
        return 1.0 / (1.0 + 23400.0 / (p**3 + 150.0 * p))


def saturation_from_dissolved(c_d, params: Parameters):
    """Hemoglobin saturation from dissolved O2 concentration."""
    return saturation_from_pressure(np.asarray(c_d) / params.beta_p)


def total_from_dissolved(c_d, params: Parameters):
    """Total O2 concentration: 4 O2 per hemoglobin plus dissolved O2."""
    c_d = np.asarray(c_d, dtype=float)
    return 4.0 * params.c_hb * saturation_from_dissolved(c_d, params) + c_d


class DissolvedFromTotal:
    """Inverse of :func:`total_from_dissolved` by linear interpolation on a table.

    The total-content curve is monotonic, so the inverse is well defined.
    The default table (8000 points on [0, 2e-6] mol/mL) is the one used in
    the original model.
    """

    def __init__(self, params: Parameters, n_points: int = 8000, c_d_max: float = 2e-6):
        self.c_d_table = np.linspace(0.0, c_d_max, n_points)
        self.c_t_table = total_from_dissolved(self.c_d_table, params)

    def __call__(self, c_t):
        return np.interp(c_t, self.c_t_table, self.c_d_table)
