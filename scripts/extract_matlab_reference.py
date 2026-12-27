"""Extract the reference run stored in the original OSAParameters.mat.

The .mat file of the original MATLAB repository
(Cardiovascular-Modeling-Laboratory/OSAModel) contains, besides the
parameters, the outputs of a 60 s simulation ("Simulation1": 12 breaths/min,
350 mL alveolar tidal volume, dt = 0.01 s). This script saves the input and
outputs of that run to a small .npz used by the regression tests.

Usage:
    python scripts/extract_matlab_reference.py path/to/OSAParameters.mat
"""

import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat

OUTPUTS = ["PAO2", "PcO2", "PpaO2", "PpvO2", "PsaO2", "PsvO2",
           "SpaO2", "SpvO2", "SsaO2", "SsvO2", "CsaO2d", "CsvO2d"]


def main(mat_path: str) -> None:
    m = loadmat(mat_path)
    t_input = m["t_Data"].ravel()
    keep = t_input <= 61.0  # enough input to cover the 60 s run
    data = {"t_input": t_input[keep], "volume_input": m["V_Data"].ravel()[keep]}
    data.update({name: m[name].ravel() for name in OUTPUTS})
    out = Path(__file__).resolve().parents[1] / "tests" / "data" / "matlab_reference.npz"
    np.savez_compressed(out, **data)
    print(f"Saved {out}")


if __name__ == "__main__":
    main(sys.argv[1])
