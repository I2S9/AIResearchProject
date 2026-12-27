"""Compiled (Numba) time loop of the O2 transport model.

Same algorithm as the NumPy reference loop in :mod:`osamodel.model`, written
with explicit scalar loops so that Numba can compile it to machine code.

The loop is compiled once per inversion method (``run_table`` and
``run_exact``). Keeping both methods in one function behind a runtime flag
prevents the compiler from optimising the inner loop (about 2x slower).
"""

from __future__ import annotations

from collections import namedtuple

import numpy as np
from numba import njit

_N_NEWTON = 2  # Newton iterations after the initial guess (machine precision)

#: Data needed to invert total O2 -> dissolved O2.
#: ``c_d_table``/``c_t_table``: table uniform in dissolved O2 (original method).
#: ``u_t0``/``u_inv_dt``/``u_d``: table uniform in total O2 (fast initial guess).
Tables = namedtuple(
    "Tables", ["c_d_table", "c_t_table", "u_t0", "u_inv_dt", "u_d", "beta_p", "c_hb"]
)


@njit(cache=True, inline="always")
def _saturation(p):
    g = p * p * p + 150.0 * p
    return g / (g + 23400.0)


@njit(cache=True, inline="always")
def _interp(x, xp, fp):
    """Scalar linear interpolation on increasing ``xp`` (same result as np.interp)."""
    n = xp.shape[0]
    if x <= xp[0]:
        return fp[0]
    if x >= xp[n - 1]:
        return fp[n - 1]
    lo, hi = 0, n - 1
    while hi - lo > 1:
        mid = (lo + hi) >> 1
        if xp[mid] <= x:
            lo = mid
        else:
            hi = mid
    w = (x - xp[lo]) / (xp[hi] - xp[lo])
    return fp[lo] + w * (fp[hi] - fp[lo])


@njit(cache=True, inline="always")
def _dissolved_table(c_t, tab):
    """Linear interpolation on the table uniform in dissolved O2 (original method)."""
    return _interp(c_t, tab.c_t_table, tab.c_d_table)


@njit(cache=True, inline="always")
def _dissolved_exact(c_t, tab):
    """O(1) lookup in the table uniform in total O2, then Newton iterations."""
    x = (c_t - tab.u_t0) * tab.u_inv_dt
    k = int(x)
    if k < 0:
        k = 0
    elif k > tab.u_d.shape[0] - 2:
        k = tab.u_d.shape[0] - 2
    c = tab.u_d[k] + (x - k) * (tab.u_d[k + 1] - tab.u_d[k])
    for _ in range(_N_NEWTON):
        p = c / tab.beta_p
        g = p * p * p + 150.0 * p
        h = g + 23400.0
        ds_dp = 23400.0 * (3.0 * p * p + 150.0) / (h * h)
        c -= (4.0 * tab.c_hb * g / h + c - c_t) / (4.0 * tab.c_hb * ds_dp / tab.beta_p + 1.0)
    return c


def _make_run(dissolved):
    """Build the compiled time loop for one inversion method."""

    @njit  # no on-disk cache: both closures share one qualified name
    def run(t, volume, flow, n_cells, n_cycle, n_art, n_cap, dz, l_c, k_l,
            mr_o2, p_io2, rt, p_ao2_init, tab):
        beta_p, c_hb = tab.beta_p, tab.c_hb
        n = t.shape[0]
        uptake = k_l * dz / l_c

        pa_total = np.empty(n + n_cycle)
        pv_total = np.empty(n)
        sa_total = np.empty(n + n_art + 1)
        sv_total = np.empty(n + n_cap + 1)
        pa_d = np.empty(n)
        pv_d = np.empty(n)
        sa_d = np.empty(n)
        sv_d = np.empty(n)
        p_alv = np.empty(n)
        p_cap = np.empty(n)

        # Initial state: steady blood at the initial alveolar PO2
        p_alv[0] = p_ao2_init
        pv_d[0] = p_ao2_init * beta_p
        pv_total[0] = 4.0 * c_hb * _saturation(p_ao2_init) + pv_d[0]
        pa0 = pv_total[0] - mr_o2 / flow[0]
        pa_total[:n_cycle] = pa0
        pa_d[0] = dissolved(pa0, tab)
        sa_total[: n_art + 1] = pv_total[0]
        sa_d[0] = pv_d[0]
        sv_total[: n_cap + 1] = pa0
        sv_d[0] = pa_d[0]

        cap_total = np.empty(n_cells)
        cap_d = np.empty(n_cells)
        cap_total[0] = pa0
        cap_d[0] = pa_d[0]
        c_alv = p_alv[0] * beta_p
        for j in range(1, n_cells):
            cap_total[j] = cap_total[j - 1] + uptake / flow[0] * (c_alv - cap_d[j - 1])
            cap_d[j] = dissolved(cap_total[j], tab)
        p_cap[0] = dz * (cap_d.sum() - 0.5 * (cap_d[0] + cap_d[-1])) / l_c / beta_p

        for i in range(1, n):
            # Pulmonary artery: pulmonary vein one circulation earlier, minus metabolism
            pa_total[i + n_cycle - 1] = pv_total[i - 1] - mr_o2 / flow[i - 1]
            pa_d[i] = dissolved(pa_total[i], tab)

            # Capillary: shift by one cell (backwards, so old values are still
            # available) and add the O2 uptake from the alveoli
            c_alv = p_alv[i - 1] * beta_p
            f = uptake / flow[i - 1]
            for j in range(n_cells - 1, 0, -1):
                cap_total[j] = cap_total[j - 1] + f * (c_alv - cap_d[j - 1])
                cap_d[j] = dissolved(cap_total[j], tab)
            cap_total[0] = pa_total[i]
            cap_d[0] = pa_d[i]

            pv_total[i] = cap_total[n_cells - 1]
            pv_d[i] = cap_d[n_cells - 1]

            # Systemic arteries (delay) and systemic capillaries (delay + metabolism)
            sa_total[i + n_art] = pv_total[i]
            sa_d[i] = dissolved(sa_total[i], tab)
            sv_total[i + n_cap] = sa_total[i] - mr_o2 / flow[i]
            sv_d[i] = dissolved(sv_total[i], tab)

            p_cap[i] = dz * (cap_d.sum() - 0.5 * (cap_d[0] + cap_d[-1])) / l_c / beta_p

            # Alveolar gas mass balance
            v_old = volume[i - 1]
            pa = p_alv[i - 1]
            p_new = pa - k_l * rt * (t[i] - t[i - 1]) * beta_p / v_old * (pa - p_cap[i - 1])
            if volume[i] >= v_old:
                p_new += (volume[i] - v_old) / v_old * (p_io2 - pa)
            p_alv[i] = p_new

        return (pa_total[:n], pv_total, sa_total[:n], sv_total[:n],
                pa_d, pv_d, sa_d, sv_d, p_alv, p_cap)

    return run


run_table = _make_run(_dissolved_table)
run_exact = _make_run(_dissolved_exact)


@njit(cache=True)
def time_grid(t_input, hr_input, duration, dt_ref, hr_ref):
    """Adaptive time grid: each step is ``dt_ref * hr_ref / HR(t)``."""
    n_max = int(duration / (dt_ref * hr_ref / hr_input.max())) + 2
    t = np.empty(n_max)
    hr = np.empty(n_max)
    t[0] = 0.0
    hr[0] = np.interp(0.0, t_input, hr_input)
    n = 1
    while t[n - 1] + dt_ref * hr_ref / hr[n - 1] < duration:
        t[n] = t[n - 1] + dt_ref * hr_ref / hr[n - 1]
        hr[n] = np.interp(t[n], t_input, hr_input)
        n += 1
    return t[:n].copy(), hr[:n].copy()
