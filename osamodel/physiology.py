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
    """Inverse of :func:`total_from_dissolved`.

    The total-content curve is monotonic, so the inverse is well defined.
    A first estimate comes from linear interpolation on a table (default:
    8000 points on [0, 2e-6] mol/mL, as in the original model). With
    ``exact=True`` it is refined by Newton iterations to machine precision.
    """

    n_newton = 3

    def __init__(self, params: Parameters, n_points: int = 8000,
                 c_d_max: float = 2e-6, exact: bool = False):
        self.params = params
        self.exact = exact
        self.c_d_table = np.linspace(0.0, c_d_max, n_points)
        self.c_t_table = total_from_dissolved(self.c_d_table, params)

    def __call__(self, c_t):
        c = np.interp(c_t, self.c_t_table, self.c_d_table)
        if self.exact:
            beta, c_hb = self.params.beta_p, self.params.c_hb
            for _ in range(self.n_newton):
                p = c / beta
                g = p**3 + 150.0 * p
                s = g / (g + 23400.0)
                ds_dp = 23400.0 * (3.0 * p**2 + 150.0) / (g + 23400.0) ** 2
                c = c - (4.0 * c_hb * s + c - c_t) / (4.0 * c_hb * ds_dp / beta + 1.0)
        return c
