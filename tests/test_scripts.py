"""End-to-end smoke test of the command-line scripts."""

import subprocess
import sys
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def test_synthetic_recording_end_to_end(tmp_path):
    recording = tmp_path / "psg.csv"
    results = tmp_path / "results.csv"
    subprocess.run([sys.executable, SCRIPTS / "make_synthetic_psg.py", recording,
                    "--scenario", "sim3"], check=True)
    out = subprocess.run(
        [sys.executable, SCRIPTS / "run_recording.py", recording, "--normal", "60", "300",
         "--vt", "500", "--vend", "2300", "--wake", "100", "350",
         "--score-window", "360", "600", "--out", results],
        check=True, capture_output=True, text=True,
    ).stdout
    assert "Hypoxia burden" in out
    data = np.genfromtxt(results, delimiter=",", names=True)
    assert data["time"][-1] > 590
    assert np.all((data["sa_o2"] > 0.5) & (data["sa_o2"] < 1.0))
