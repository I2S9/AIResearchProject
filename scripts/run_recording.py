"""Run the full pipeline on one PSG recording.

Input: a CSV file with columns ``time`` (s), ``nasal_pressure`` and
``heart_rate`` (beats/min).

Steps: nasal pressure → lung volume → O2 transport model → hypoxia burden.

Usage example (with the synthetic recording):
    python scripts/make_synthetic_psg.py synthetic_psg.csv
    python scripts/run_recording.py synthetic_psg.csv --normal 60 300 --vt 500 \\
        --vend 2300 --wake 100 350 --score-window 360 600 --out results.csv
"""

import argparse

import numpy as np

from osamodel import hypoxia, psg
from osamodel.model import simulate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("csv", help="input CSV (time, nasal_pressure, heart_rate)")
    parser.add_argument("--normal", nargs=2, type=float, required=True, metavar=("START", "END"),
                        help="normal-breathing segment used for calibration (s)")
    parser.add_argument("--vt", type=float, required=True, help="tidal volume (mL)")
    parser.add_argument("--vend", type=float, required=True,
                        help="end-expiratory lung volume (mL)")
    parser.add_argument("--wake", nargs=2, type=float, action="append", required=True,
                        metavar=("START", "END"), help="wake interval (s); can be repeated")
    parser.add_argument("--score-window", nargs=2, type=float, metavar=("START", "END"),
                        help="interval for the burden score (s); default: whole recording")
    parser.add_argument("--detrend-window", type=float, default=60.0,
                        help="moving-mean window (s); 70 and 50 in the paper")
    parser.add_argument("--invert", action="store_true",
                        help="inspiration is recorded as negative pressure")
    parser.add_argument("--dt", type=float, default=0.01, help="model time step (s)")
    parser.add_argument("--out", help="save the model outputs to this CSV")
    args = parser.parse_args()

    data = np.genfromtxt(args.csv, delimiter=",", names=True)
    t_raw = data["time"]
    fs = 1.0 / np.median(np.diff(t_raw))

    _, volume, cal = psg.preprocess(data["nasal_pressure"], fs, tuple(args.normal),
                                    v_tidal=args.vt, v_end=args.vend,
                                    window_s=args.detrend_window, invert=args.invert)
    print(f"Calibration: gamma = {cal.gamma:.3g}, {cal.n_breaths} breaths, "
          f"{cal.breathing_rate:.1f} breaths/min")

    duration = t_raw[-1] - t_raw[0]
    result = simulate(t_raw - t_raw[0], volume, duration,
                      heart_rate_input=data["heart_rate"], dt=args.dt)

    c_sa = result.systemic_artery.dissolved
    reference = hypoxia.wake_reference(result.t, c_sa, args.wake)
    score = hypoxia.burden_score(result.t, c_sa, reference,
                                 tuple(args.score_window) if args.score_window else None)
    print(f"Wake reference: {reference.mean:.1f} ± {reference.std:.1f} µM")
    print(f"Hypoxia burden: {score.burden:.2f} µM "
          f"(during hypoxia: {score.burden_during_hypoxia:.2f} µM, "
          f"hypoxic time: {score.hypoxic_time:.0f} s)")
    print(f"Minimum arterial saturation: {result.systemic_artery.saturation.min():.3f}")

    if args.out:
        step = max(1, int(round(0.1 / args.dt)))  # save at about 10 Hz
        columns = [result.t, result.volume, result.heart_rate, result.p_alveolar,
                   result.systemic_artery.saturation, result.systemic_vein.saturation,
                   result.systemic_artery.dissolved * hypoxia.TO_MICROMOLAR,
                   result.systemic_vein.dissolved * hypoxia.TO_MICROMOLAR]
        np.savetxt(args.out, np.column_stack(columns)[::step], delimiter=",", fmt="%.6g",
                   header="time,lung_volume,heart_rate,p_alveolar,sa_o2,sv_o2,"
                          "c_sa_dissolved_uM,c_sv_dissolved_uM", comments="")
        print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
