"""Create a synthetic PSG recording to try the pipeline without patient data.

The recording follows one of the paper's breathing scenarios. Nasal pressure
is the airflow divided by a fixed factor, plus a slow baseline and noise.
Heart rate rises slightly during apneas.

Usage:
    python scripts/make_synthetic_psg.py synthetic_psg.csv --scenario severe_osa
"""

import argparse

import numpy as np

from osamodel import breathing
from osamodel.parameters import DEFAULT


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", help="output CSV file")
    parser.add_argument("--scenario", default="severe_osa", choices=breathing.SCENARIOS)
    parser.add_argument("--fs", type=float, default=25.0, help="sampling frequency (Hz)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    params = DEFAULT.with_(v_dead=0.0)  # the nasal sensor sees the full tidal volume
    t, volume = breathing.from_segments(breathing.scenario(args.scenario), params, dt=1 / args.fs)
    flow = np.gradient(volume, 1 / args.fs)
    rng = np.random.default_rng(args.seed)
    pressure = flow / 40.0 + 0.3 * np.sin(2 * np.pi * t / 300) + 0.02 * rng.standard_normal(len(t))
    apnea = np.abs(flow) < 1e-6
    heart_rate = DEFAULT.heart_rate + 5.0 * np.convolve(apnea, np.ones(500) / 500, mode="same")

    np.savetxt(args.output, np.column_stack([t, pressure, heart_rate]), delimiter=",",
               header="time,nasal_pressure,heart_rate", comments="", fmt="%.6f")
    print(f"Saved {args.output} ({t[-1]:.0f} s at {args.fs:g} Hz)")


if __name__ == "__main__":
    main()
