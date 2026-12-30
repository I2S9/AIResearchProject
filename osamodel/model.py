"""Oxygen transport model of Qayyum et al. (2023).

Blood O2 is followed around a closed loop:

    alveoli ──diffusion──▶ pulmonary capillaries ──▶ pulmonary vein
        ▲                                               │  (systemic arteries, delay t_sys_a)
        │                                               ▼
    pulmonary artery ◀── (whole circulation, delay t_cycle, minus metabolism) ── systemic capillaries

* The pulmonary capillary is discretised along its length. At each time step
  blood moves by one cell (``dz = blood velocity * dt``) and takes up O2 from
  the alveolar gas in proportion to the dissolved O2 gradient.
* The alveolar O2 pressure follows a gas mass balance, with fresh air mixing
  in during inspiration only.
* Transport through the systemic circulation is a pure delay. The pulmonary
  artery content equals the pulmonary vein content one circulation time
  earlier, minus whole-body O2 consumption.

When heart rate varies, the time step is scaled as ``dt = dt_ref * HR_ref / HR``
so that blood still moves exactly one capillary cell per step and every delay
keeps the same number of steps.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .parameters import DEFAULT, Parameters
from .physiology import DissolvedFromTotal, saturation_from_dissolved


# --------------------------------------------------------------------------- results
@dataclass
class Site:
    """O2 state of the blood at one location, as time series."""

    total: np.ndarray      # total O2 (mol/mL)
    dissolved: np.ndarray  # dissolved O2 (mol/mL)
    pressure: np.ndarray   # partial pressure (mmHg)
    saturation: np.ndarray # hemoglobin saturation (-)


@dataclass
class Result:
    """Simulation output. All arrays share the time axis ``t``."""

    t: np.ndarray                  # time (s)
    volume: np.ndarray             # lung volume (mL)
    heart_rate: np.ndarray         # heart rate (beats/min)
    p_alveolar: np.ndarray         # alveolar PO2 (mmHg)
    p_capillary_mean: np.ndarray   # mean pulmonary capillary PO2 (mmHg)
    pulmonary_artery: Site
    pulmonary_vein: Site
    systemic_artery: Site          # arterial blood reaching the tissues (≈ SpO2)
    systemic_vein: Site            # venous blood leaving the tissues
    params: Parameters


# --------------------------------------------------------------------------- helpers
def alveolar_step(p_a, p_c, v_new, v_old, dt, params: Parameters):
    """Alveolar PO2 after one time step (explicit gas mass balance).

    During inspiration (volume increasing) the incoming air at ``p_io2`` mixes
    with alveolar gas. During expiration gas leaves at alveolar composition,
    so only diffusion into the blood changes PO2.
    """
    uptake = params.k_l * params.r_gas * params.temperature * dt * params.beta_p / v_old
    p_new = p_a - uptake * (p_a - p_c)
    if v_new >= v_old:  # inspiration
        p_new += (v_new - v_old) / v_old * (params.p_io2 - p_a)
    return p_new


def time_grid(duration, dt, params: Parameters, hr_func=None):
    """Simulation times and heart rate at each step.

    With a constant heart rate the grid is uniform. Otherwise each step is
    ``dt * HR_ref / HR(t)``, with ``HR_ref = params.heart_rate``.
    """
    if hr_func is None:
        n = int(np.floor(duration / dt))
        t = np.arange(n) * dt
        return t, np.full(n, params.heart_rate)

    times, rates = [0.0], [float(hr_func(0.0))]
    while times[-1] + dt * params.heart_rate / rates[-1] < duration:
        times.append(times[-1] + dt * params.heart_rate / rates[-1])
        rates.append(float(hr_func(times[-1])))
    return np.array(times), np.array(rates)


def _trapezoid(y, dx):
    """Trapezoidal integral of uniformly spaced samples."""
    return dx * (y.sum() - 0.5 * (y[0] + y[-1]))


def _site(total, dissolved, params):
    return Site(
        total=total,
        dissolved=dissolved,
        pressure=dissolved / params.beta_p,
        saturation=saturation_from_dissolved(dissolved, params),
    )


# --------------------------------------------------------------------------- solver
SOLVERS = ("numba", "numpy")
INVERSIONS = ("exact", "table")


def simulate(
    t_input,
    volume_input,
    duration: float,
    heart_rate_input=None,
    params: Parameters = DEFAULT,
    dt: float = 0.01,
    solver: str = "numba",
    inversion: str = "exact",
    align_dt: bool = False,
) -> Result:
    """Run the oxygenation model.

    Parameters
    ----------
    t_input, volume_input : array_like
        Lung volume (mL) over time (s), e.g. from :mod:`osamodel.breathing`
        or reconstructed from polysomnography.
    duration : float
        Simulated time (s).
    heart_rate_input : array_like, optional
        Heart rate (beats/min) sampled at ``t_input``. If omitted, the
        heart rate is constant and equal to ``params.heart_rate``.
    params : Parameters
        Physiological parameters.
    dt : float
        Time step (s) at the reference heart rate ``params.heart_rate``.
    solver : {"numba", "numpy"}
        ``"numba"``: compiled loop (fast, default).
        ``"numpy"``: reference loop, vectorised over the capillary.
    inversion : {"exact", "table"}
        How dissolved O2 is recovered from total O2.
        ``"exact"``: Newton refinement to machine precision (default).
        ``"table"``: linear interpolation on an 8000-point table, as in the
        original MATLAB code.
    align_dt : bool
        If True, ``dt`` is adjusted slightly so that the pulmonary capillary
        transit time is a whole number of steps. The original discretisation
        truncates the capillary to ``floor(t_pc / dt)`` cells, which makes the
        results depend erratically on ``dt``; aligning restores a regular
        first-order convergence. Off by default to reproduce the paper.
    """
    if solver not in SOLVERS:
        raise ValueError(f"solver must be one of {SOLVERS}")
    if inversion not in INVERSIONS:
        raise ValueError(f"inversion must be one of {INVERSIONS}")

    p = params
    if align_dt:
        dt = p.t_pc / round(p.t_pc / dt)
    t_input = np.asarray(t_input, dtype=float)
    volume_input = np.asarray(volume_input, dtype=float)
    hr_values = None if heart_rate_input is None else np.asarray(heart_rate_input, dtype=float)

    if solver == "numba":
        from . import _kernel

        if hr_values is None:
            n = int(np.floor(duration / dt))
            t, hr = np.arange(n) * dt, np.full(n, p.heart_rate)
        else:
            t, hr = _kernel.time_grid(t_input, hr_values, duration, dt, p.heart_rate)
    else:
        hr_func = None
        if hr_values is not None:
            hr_func = lambda x: np.interp(x, t_input, hr_values)  # noqa: E731
        t, hr = time_grid(duration, dt, p, hr_func)

    volume = np.interp(t, t_input, volume_input)
    flow = hr * p.stroke_volume / 60.0  # cardiac output (mL/s)

    # Space and delay discretisation (fixed in steps, see module docstring)
    grid = dict(
        dz=p.v_pc_velocity * dt,
        n_cells=int(np.floor(p.l_c / (p.v_pc_velocity * dt))) + 1,
        n_cycle=int(np.floor(p.t_cycle / dt)),
        n_art=int(np.floor(p.t_sys_a / dt)),
        n_cap=int(np.floor(p.t_sys_cap / dt)),
    )
    table = DissolvedFromTotal(p)

    if solver == "numba":
        u_t0, u_dt, u_d = _uniform_inverse_table(p)
        tables = _kernel.Tables(table.c_d_table, table.c_t_table, u_t0, 1.0 / u_dt, u_d,
                                p.beta_p, p.c_hb)
        run = _kernel.run_exact if inversion == "exact" else _kernel.run_table
        out = run(
            t, volume, flow, grid["n_cells"], grid["n_cycle"], grid["n_art"], grid["n_cap"],
            grid["dz"], p.l_c, p.k_l, p.mr_o2, p.p_io2, p.r_gas * p.temperature,
            p.p_ao2_init, tables,
        )
    else:
        dissolved = table if inversion == "table" else DissolvedFromTotal(p, exact=True)
        out = _run_numpy(t, volume, flow, p, dissolved, **grid)

    pa_total, pv_total, sa_total, sv_total, pa_d, pv_d, sa_d, sv_d, p_alv, p_cap = out
    return Result(
        t=t,
        volume=volume,
        heart_rate=hr,
        p_alveolar=p_alv,
        p_capillary_mean=p_cap,
        pulmonary_artery=_site(pa_total, pa_d, p),
        pulmonary_vein=_site(pv_total, pv_d, p),
        systemic_artery=_site(sa_total, sa_d, p),
        systemic_vein=_site(sv_total, sv_d, p),
        params=p,
    )


def _uniform_inverse_table(p: Parameters, n_points: int = 8192):
    """Dissolved O2 on a grid uniform in total O2 (initial guess for Newton)."""
    reference = DissolvedFromTotal(p, exact=True)
    c_t = np.linspace(reference.c_t_table[0], reference.c_t_table[-1], n_points)
    return c_t[0], c_t[1] - c_t[0], reference(c_t)


def _run_numpy(t, volume, flow, p, dissolved, dz, n_cells, n_cycle, n_art, n_cap):
    """Reference time loop, vectorised over the capillary cells."""
    n = len(t)
    uptake = p.k_l * dz / p.l_c  # capillary uptake factor (divide by flow)

    # Delay lines are written ahead of time, hence the extra length
    pa_total = np.empty(n + n_cycle)
    pv_total = np.empty(n)
    sa_total = np.empty(n + n_art + 1)
    sv_total = np.empty(n + n_cap + 1)
    pa_d, pv_d, sa_d, sv_d = (np.empty(n) for _ in range(4))
    p_alv = np.empty(n)
    p_cap = np.empty(n)

    # ---- initial state: steady blood at the initial alveolar PO2
    p_alv[0] = p.p_ao2_init
    pv_d[0] = p.p_ao2_init * p.beta_p
    pv_total[0] = 4.0 * p.c_hb * saturation_from_dissolved(pv_d[0], p) + pv_d[0]
    pa_total[:n_cycle] = pv_total[0] - p.mr_o2 / flow[0]
    pa_d[0] = dissolved(pa_total[0])
    sa_total[: n_art + 1] = pv_total[0]
    sa_d[0] = pv_d[0]
    sv_total[: n_cap + 1] = pa_total[0]
    sv_d[0] = pa_d[0]

    # Initial capillary profile, integrated along the capillary
    cap_total = np.empty(n_cells)
    cap_d = np.empty(n_cells)
    cap_total[0], cap_d[0] = pa_total[0], pa_d[0]
    c_alv0 = p_alv[0] * p.beta_p
    for j in range(1, n_cells):
        cap_total[j] = cap_total[j - 1] + uptake / flow[0] * (c_alv0 - cap_d[j - 1])
        cap_d[j] = dissolved(cap_total[j])
    p_cap[0] = _trapezoid(cap_d, dz) / p.l_c / p.beta_p

    # ---- time loop
    for i in range(1, n):
        # Pulmonary artery: pulmonary vein one circulation earlier, minus metabolism
        pa_total[i + n_cycle - 1] = pv_total[i - 1] - p.mr_o2 / flow[i - 1]
        pa_d[i] = dissolved(pa_total[i])

        # Pulmonary capillary: blood shifts one cell and takes up O2
        c_alv = p_alv[i - 1] * p.beta_p
        cap_total[1:] = cap_total[:-1] + uptake / flow[i - 1] * (c_alv - cap_d[:-1])
        cap_total[0] = pa_total[i]
        cap_d = dissolved(cap_total)

        # Pulmonary vein = end of the capillary
        pv_total[i] = cap_total[-1]
        pv_d[i] = cap_d[-1]

        # Systemic arteries (delay) and systemic capillaries (delay + metabolism)
        sa_total[i + n_art] = pv_total[i]
        sa_d[i] = dissolved(sa_total[i])
        sv_total[i + n_cap] = sa_total[i] - p.mr_o2 / flow[i]
        sv_d[i] = dissolved(sv_total[i])

        # Alveolar gas
        p_cap[i] = _trapezoid(cap_d, dz) / p.l_c / p.beta_p
        p_alv[i] = alveolar_step(
            p_alv[i - 1], p_cap[i - 1], volume[i], volume[i - 1], t[i] - t[i - 1], p
        )

    return (pa_total[:n], pv_total, sa_total[:n], sv_total[:n],
            pa_d, pv_d, sa_d, sv_d, p_alv, p_cap)
