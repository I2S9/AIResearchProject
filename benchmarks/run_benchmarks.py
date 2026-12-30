"""Benchmarks: evidence that the Python implementation is correct, faster and more accurate.

Runs every experiment, saves figures to ``benchmarks/figures/`` and writes
``benchmarks/REPORT.md``. Takes a few minutes.

Usage:
    python benchmarks/run_benchmarks.py
"""

from __future__ import annotations

import os
import platform
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numba  # noqa: E402
import numpy as np  # noqa: E402

from osamodel import breathing, hypoxia, psg  # noqa: E402
from osamodel.model import simulate  # noqa: E402
from osamodel.parameters import DEFAULT  # noqa: E402
from osamodel.physiology import DissolvedFromTotal, total_from_dissolved  # noqa: E402

HERE = Path(__file__).resolve().parent
FIGURES = HERE / "figures"
REFERENCE = HERE.parent / "tests" / "data" / "matlab_reference.npz"

# Figure style: thin marks, recessive axes, text in neutral inks
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, MUTED, GRID = "#191919", "#666666", "#e5e5e5"
plt.rcParams.update({
    "figure.dpi": 150, "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "xtick.color": MUTED, "ytick.color": MUTED,
    "lines.linewidth": 2, "legend.frameon": False,
})


def best_time(fn, repeat: int = 3) -> float:
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return min(times)


def label_end(ax, x, y, text, color):
    ax.annotate(text, (x[-1], y[-1]), xytext=(6, 0), textcoords="offset points",
                va="center", color=TEXT, fontsize=9)
    ax.plot(x[-1], y[-1], "o", color=color, markersize=5)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES / name)
    plt.close(fig)


# --------------------------------------------------------------------------- 1. correctness
def correctness():
    ref = np.load(REFERENCE)
    outputs = {
        "PAO2": lambda r: r.p_alveolar, "PcO2": lambda r: r.p_capillary_mean,
        "SsaO2": lambda r: r.systemic_artery.saturation,
        "SsvO2": lambda r: r.systemic_vein.saturation,
        "CsaO2d": lambda r: r.systemic_artery.dissolved,
        "CsvO2d": lambda r: r.systemic_vein.dissolved,
    }
    rows = []
    for solver in ("numpy", "numba"):
        for inversion in ("table", "exact"):
            r = simulate(ref["t_input"], ref["volume_input"], 60.0, solver=solver,
                         inversion=inversion)
            err = max(np.max(np.abs(get(r) - ref[k]) / np.abs(ref[k])) for k, get in outputs.items())
            rows.append((solver, inversion, err))
    return rows


# --------------------------------------------------------------------------- 2. speed
CONFIGS = [("numpy", "table"), ("numpy", "exact"), ("numba", "table"), ("numba", "exact")]
DURATIONS = [60.0, 960.0, 3600.0, 8 * 3600.0]
MAX_NUMPY = {"table": 8 * 3600.0, "exact": 3600.0}  # skip runs that take minutes


def speed():
    for inversion in ("table", "exact"):  # compile once
        simulate(*breathing.sinusoidal(2, DEFAULT), 2, inversion=inversion)
    results = {}
    for solver, inversion in CONFIGS:
        for d in DURATIONS:
            if solver == "numpy" and d > MAX_NUMPY[inversion]:
                continue
            t, v = breathing.sinusoidal(d, DEFAULT)
            repeat = 3 if d <= 3600 else 1
            results[(solver, inversion, d)] = best_time(
                lambda: simulate(t, v, d, solver=solver, inversion=inversion), repeat)
            print(f"  speed {solver}/{inversion} {d:>6.0f} s: {results[(solver, inversion, d)]:.2f} s")

    fig, ax = plt.subplots(figsize=(7, 4))
    colors = {("numpy", "table"): MUTED, ("numpy", "exact"): ORANGE,
              ("numba", "table"): AQUA, ("numba", "exact"): BLUE}
    names = {("numpy", "table"): "NumPy + table (commit 3)", ("numpy", "exact"): "NumPy + exact",
             ("numba", "table"): "Numba + table", ("numba", "exact"): "Numba + exact (default)"}
    for cfg in CONFIGS:
        xs = [d / 60 for d in DURATIONS if (*cfg, d) in results]
        ys = [results[(*cfg, d)] for d in DURATIONS if (*cfg, d) in results]
        ax.plot(xs, ys, color=colors[cfg])
        label_end(ax, xs, ys, names[cfg], colors[cfg])
    ax.set(xscale="log", yscale="log", xlabel="Simulated time (min)", ylabel="Runtime (s)",
           title="Runtime vs simulated time (lower is better)")
    ax.set_xlim(0.8, 480 * 6)
    save(fig, "speed.png")
    return results


def memory_estimate(duration=8 * 3600.0, dt=0.008):
    """Memory of the stored outputs: original MATLAB code vs this package."""
    n = int(duration / dt)
    n_cells = int(DEFAULT.l_c / (DEFAULT.v_pc_velocity * dt)) + 1
    # MATLAB keeps 4 full capillary matrices (total, dissolved, saturation, pressure)
    matlab = 4 * n_cells * n * 8
    # This package keeps one capillary profile and ~20 time series
    python = (20 * n + 2 * n_cells) * 8
    return n, n_cells, matlab, python


# --------------------------------------------------------------------------- 3. inversion
def inversion_accuracy():
    p = DEFAULT
    c_d = np.linspace(5 * p.beta_p, 150 * p.beta_p, 4000)  # PO2 5–150 mmHg
    c_t = total_from_dissolved(c_d, p)
    err_table = np.abs(DissolvedFromTotal(p)(c_t) - c_d) / c_d
    err_exact = np.abs(DissolvedFromTotal(p, exact=True)(c_t) - c_d) / c_d

    # Plot the worst error in each 1-mmHg bin (the raw error oscillates between table points)
    po2 = c_d / p.beta_p
    bins = np.arange(5, 151)
    idx = np.digitize(po2, bins)
    centers = bins[:-1] + 0.5
    env_table = np.array([err_table[idx == k].max() for k in range(1, len(bins))])
    env_exact = np.array([max(err_exact[idx == k].max(), 1e-17) for k in range(1, len(bins))])

    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(centers, env_table, color=ORANGE)
    ax.plot(centers, env_exact, color=BLUE)
    ax.annotate("8000-point table (original)", (centers[-1], env_table[-1]), xytext=(0, 10),
                textcoords="offset points", ha="right", color=TEXT, fontsize=9)
    ax.annotate("Newton (this package)", (centers[-1], env_exact[-1]), xytext=(0, 10),
                textcoords="offset points", ha="right", color=TEXT, fontsize=9)
    ax.set(yscale="log", xlabel="PO₂ (mmHg)",
           ylabel="Max relative error on dissolved O₂",
           title="Error of the total → dissolved O₂ inversion")
    ax.set_ylim(1e-17, 1e-3)
    save(fig, "inversion.png")

    t, v = breathing.from_segments(breathing.scenario("severe_osa"), p)
    a = simulate(t, v, 600.0, inversion="table")
    b = simulate(t, v, 600.0, inversion="exact")
    d_sat = np.max(np.abs(a.systemic_artery.saturation - b.systemic_artery.saturation))
    return err_table.max(), err_exact.max(), d_sat


# --------------------------------------------------------------------------- 4. convergence
CONV_STEPS = [0.04, 0.03, 0.02, 0.015, 0.01, 0.008, 0.006, 0.005, 0.004, 0.0025]
CONV_FINEST = 0.00125


def convergence():
    """Normal-breathing arterial O2 vs time step, original vs aligned discretisation."""
    t, v = breathing.sinusoidal(400.0, DEFAULT, dt=0.001)

    def mean_o2(dt, align):
        r = simulate(t, v, 400.0, dt=dt, align_dt=align)
        return r.systemic_artery.dissolved[r.t > 360].mean() * 1e9

    reference = mean_o2(CONV_FINEST, True)
    rows = []
    for dt in CONV_STEPS:
        rows.append((dt, mean_o2(dt, False), mean_o2(dt, True)))
        print(f"  convergence dt={dt}: original {rows[-1][1]:.2f}  aligned {rows[-1][2]:.2f} µM")

    fig, ax = plt.subplots(figsize=(7, 4))
    dts = np.array([r[0] for r in rows])
    err_orig = np.abs(np.array([r[1] for r in rows]) - reference) / reference
    err_align = np.abs(np.array([r[2] for r in rows]) - reference) / reference
    ax.plot(dts, err_orig, "o-", color=ORANGE, markersize=5)
    ax.plot(dts, err_align, "o-", color=BLUE, markersize=5)
    ax.annotate("Original discretisation", (dts[1], err_orig[1]), xytext=(8, 4),
                textcoords="offset points", color=TEXT, fontsize=9)
    ax.annotate("Aligned dt (align_dt=True)", (dts[-1], err_align[-1]), xytext=(8, -4),
                textcoords="offset points", color=TEXT, fontsize=9)
    ax.axvline(0.01, color=MUTED, linewidth=1, linestyle="--")
    ax.set(xscale="log", yscale="log", xlabel="Time step dt (s)",
           ylabel="Relative error on arterial dissolved O₂",
           title="Time-step convergence, normal breathing")
    ticks = [0.0025, 0.005, 0.01, 0.02, 0.04]
    ax.set_xticks(ticks, [str(x) for x in ticks])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlim(0.002, 0.06)
    save(fig, "convergence.png")
    slope = np.polyfit(np.log(dts), np.log(err_align), 1)[0]
    return rows, reference, slope


# --------------------------------------------------------------------------- 5. paper reproduction
def paper_reproduction():
    p = DEFAULT
    runs = {name: simulate(*breathing.from_segments(breathing.scenario(name), p), 600.0)
            for name in ("normal", "severe_osa", "sim5", "sim9", "sim3", "sim7")}

    normal = runs["normal"]
    steady = normal.t > 360
    values = {
        "Alveolar PO₂ (mmHg)": (normal.p_alveolar[steady].mean(), 99),
        "Arterial saturation": (normal.systemic_artery.saturation[steady].mean(), 0.98),
        "Venous saturation": (normal.systemic_vein.saturation[steady].mean(), 0.76),
        "Arterial dissolved O₂ (µM)": (normal.systemic_artery.dissolved[steady].mean() * 1e9, 139),
        "Venous dissolved O₂ (µM)": (normal.systemic_vein.dissolved[steady].mean() * 1e9, 57),
    }

    fig, ax = plt.subplots(figsize=(7, 3.8))
    for name, color, text in (("normal", MUTED, "Normal breathing"),
                              ("severe_osa", BLUE, "Severe OSA (4 × 40 s apneas)")):
        r = runs[name]
        m = r.t >= 300
        ax.plot(r.t[m] / 60, r.systemic_artery.saturation[m], color=color, linewidth=1.5,
                label=text)
    ax.legend(loc="lower right")
    ax.set(xlabel="Time (min)", ylabel="Arterial O₂ saturation",
           title="Arterial saturation: normal breathing vs severe OSA")
    ax.set_xlim(5, 10)
    save(fig, "severe_osa.png")

    wake = hypoxia.wake_reference(normal.t, normal.systemic_artery.dissolved, [(360, 600)])
    durations = np.array([10, 15, 20, 30])
    burdens = np.array([hypoxia.burden_score(runs[n].t, runs[n].systemic_artery.dissolved,
                                             wake, (360, 600)).burden
                        for n in ("sim5", "sim9", "sim3", "sim7")])
    fit = np.polyfit(durations, burdens, 1)
    r2 = np.corrcoef(durations, burdens)[0, 1] ** 2

    fig, ax = plt.subplots(figsize=(6, 3.8))
    xs = np.linspace(8, 32, 50)
    ax.plot(xs, np.polyval(fit, xs), color=MUTED, linewidth=1, linestyle="--")
    ax.plot(durations, burdens, "o", color=BLUE, markersize=7)
    for d, b in zip(durations, burdens):
        ax.annotate(f"{b:.0f}", (d, b), xytext=(-12, 6), textcoords="offset points",
                    color=TEXT, fontsize=9)
    ax.annotate(f"linear fit, R² = {r2:.4f}", (25, np.polyval(fit, 25)),
                xytext=(6, -14), textcoords="offset points", color=MUTED, fontsize=8)
    ax.set(xlabel="Apnea duration (s), 4 apneas, constant AHI",
           ylabel="Hypoxia burden (µM)", title="Burden grows with apnea duration at constant AHI")
    ax.set_xticks(durations)
    save(fig, "burden_vs_duration.png")
    return values, durations, burdens, r2


# --------------------------------------------------------------------------- 6. PSG preprocessing
def psg_limitation():
    fs = 25.0
    p = DEFAULT.with_(v_dead=0.0)
    t, true_volume = breathing.from_segments(breathing.scenario("severe_osa"), p, dt=1 / fs)
    flow = np.gradient(true_volume, 1 / fs)
    rng = np.random.default_rng(0)
    pressure = flow / 40.0 + 0.3 * np.sin(2 * np.pi * t / 300) + 0.02 * rng.standard_normal(len(t))
    _, rec, cal = psg.preprocess(pressure, fs, (60, 300), v_tidal=500, v_end=2300, window_s=60)

    fig, ax = plt.subplots(figsize=(7, 3.8))
    m = (t >= 330) & (t <= 480)
    ax.plot(t[m], true_volume[m], color=MUTED, linewidth=1.2, label="True volume")
    ax.plot(t[m], rec[m], color=BLUE, linewidth=1.2, label="Reconstructed (paper method)")
    ax.legend(loc="upper center", ncol=2)
    ax.set_ylim(2000, 3600)
    ax.set(xlabel="Time (s)", ylabel="Lung volume (mL)",
           title="Moving-mean detrending shifts the volume around apneas")
    save(fig, "psg_detrending.png")

    a = simulate(t, true_volume, 600.0)
    b = simulate(t, rec, 600.0)
    wake = hypoxia.wake_reference(a.t, a.systemic_artery.dissolved, [(100, 350)])
    burden_true = hypoxia.burden_score(a.t, a.systemic_artery.dissolved, wake, (360, 600)).burden
    burden_rec = hypoxia.burden_score(b.t, b.systemic_artery.dissolved, wake, (360, 600)).burden
    return (cal.gamma, np.max(np.abs(rec - true_volume)),
            np.max(np.abs(a.systemic_artery.saturation - b.systemic_artery.saturation)),
            burden_true, burden_rec)


# --------------------------------------------------------------------------- report
def main() -> None:
    FIGURES.mkdir(exist_ok=True)
    print("1/6 correctness"); corr = correctness()
    print("2/6 speed"); spd = speed()
    print("3/6 inversion"); inv = inversion_accuracy()
    print("4/6 convergence"); conv, conv_ref, slope = convergence()
    print("5/6 paper reproduction"); values, durations, burdens, r2 = paper_reproduction()
    print("6/6 PSG preprocessing"); psg_res = psg_limitation()
    n, n_cells, mem_matlab, mem_python = memory_estimate()

    def fmt_t(key):
        return f"{spd[key]:.2f} s" if key in spd else "—"

    lines = [
        "# Benchmark report",
        "",
        "Generated by `python benchmarks/run_benchmarks.py`. Figures are in `benchmarks/figures/`.",
        "",
        f"Machine: {platform.processor() or platform.machine()}, {os.cpu_count()} CPU cores, "
        f"Python {platform.python_version()}, NumPy {np.__version__}, Numba {numba.__version__}. "
        "Absolute times depend on the machine; the ratios are what matters.",
        "",
        "## 1. Correctness against the original MATLAB code",
        "",
        "Maximum relative error over all outputs of the authors' 60 s reference run.",
        "",
        "| Solver | O₂ inversion | Max relative error |",
        "|---|---|---|",
        *[f"| {s} | {i} | {e:.1e} |" for s, i, e in corr],
        "",
        "With the original table inversion, both solvers reproduce MATLAB to machine precision. "
        "The exact inversion differs only by the table's own interpolation error (section 3).",
        "",
        "## 2. Speed",
        "",
        "Best of 3 runs (1 run for 8 h), normal breathing, dt = 0.01 s.",
        "",
        "| Configuration | 1 min | 16 min | 1 h | 8 h |",
        "|---|---|---|---|---|",
        *[f"| {s} + {i} | " + " | ".join(fmt_t((s, i, d)) for d in DURATIONS) + " |"
          for s, i in CONFIGS],
        "",
        f"The default configuration (Numba + exact) simulates a full night in "
        f"{spd[('numba', 'exact', DURATIONS[-1])]:.1f} s, "
        f"{spd[('numpy', 'table', DURATIONS[-1])] / spd[('numba', 'exact', DURATIONS[-1])]:.1f}× faster "
        f"than the NumPy port, while also being exact. "
        f"At the same (exact) accuracy, it is "
        f"{spd[('numpy', 'exact', 3600.0)] / spd[('numba', 'exact', 3600.0)]:.0f}× faster than NumPy.",
        "",
        "![speed](figures/speed.png)",
        "",
        "**Memory.** For an 8 h night at dt = 0.008 s "
        f"({n:,} steps, {n_cells} capillary cells), the original code stores four full "
        f"capillary matrices: about {mem_matlab / 1e9:.0f} GB. This package keeps only the "
        f"current capillary profile and the time series: about {mem_python / 1e6:.0f} MB "
        "(estimates from the array sizes in both codes).",
        "",
        "## 3. Accuracy of the O₂ inversion",
        "",
        f"The original 8000-point table recovers dissolved O₂ with a relative error up to "
        f"{inv[0]:.1e}; Newton iterations bring it to {inv[1]:.1e} (machine precision). "
        f"On the severe OSA scenario this changes arterial saturation by at most {inv[2]:.1e}: "
        "the table error is negligible for the clinical outputs, and the exact inversion "
        "removes it while being faster (section 2).",
        "",
        "![inversion](figures/inversion.png)",
        "",
        "## 4. Time-step convergence (issue found in the original discretisation)",
        "",
        "The pulmonary capillary is split into `floor(t_pc / dt)` cells, so the blood transit "
        "time is truncated by a fraction of a step that varies erratically with dt. As a result, "
        "results jump up and down when dt changes instead of converging. "
        "`simulate(..., align_dt=True)` adjusts dt slightly so the transit time is a whole "
        "number of steps.",
        "",
        f"Mean arterial dissolved O₂ in normal breathing (µM); reference: aligned run with "
        f"dt = {CONV_FINEST} s ({conv_ref:.2f} µM).",
        "",
        "| dt (s) | Original | Aligned |",
        "|---|---|---|",
        *[f"| {dt} | {a:.2f} | {b:.2f} |" for dt, a, b in conv],
        "",
        f"With alignment the error decreases regularly with dt (fitted order {slope:.2f}, "
        "first order as expected from the scheme), so results can be made as accurate as "
        "needed by reducing dt, which the faster solver now makes affordable. "
        "The option is off by default because the values published in the paper "
        "(e.g. 139 µM) were obtained with the original discretisation.",
        "",
        "![convergence](figures/convergence.png)",
        "",
        "## 5. Reproduction of the paper",
        "",
        "Normal breathing, after 360 s of stabilisation:",
        "",
        "| Quantity | This package | Paper |",
        "|---|---|---|",
        *[f"| {k} | {v:.3g} | {ref} |" for k, (v, ref) in values.items()],
        "",
        "![severe OSA](figures/severe_osa.png)",
        "",
        "At constant AHI (4 apneas in each scenario), the hypoxia burden grows with apnea duration: "
        + ", ".join(f"{b:.0f} µM ({d} s)" for d, b in zip(durations, burdens))
        + f", close to linear (R² = {r2:.4f}), as reported in the paper.",
        "",
        "![burden](figures/burden_vs_duration.png)",
        "",
        "## 6. Limitation found in the PSG preprocessing",
        "",
        "On a synthetic recording with a known lung volume, the paper's calibration recovers the "
        f"pressure-to-flow factor almost exactly (γ = {psg_res[0]:.2f}, true value 40). "
        "However, the moving-mean detrending shifts the reconstructed volume by up to "
        f"{psg_res[1]:.0f} mL around apneas and at the start of the recording. The resulting "
        f"arterial saturation differs by up to {psg_res[2]:.3f}, and the hypoxia burden is "
        f"{psg_res[4]:.1f} µM instead of {psg_res[3]:.1f} µM. A better volume reconstruction "
        "is a natural target for the AI part of the project.",
        "",
        "![psg](figures/psg_detrending.png)",
        "",
    ]
    (HERE / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved {HERE / 'REPORT.md'}")


if __name__ == "__main__":
    main()
