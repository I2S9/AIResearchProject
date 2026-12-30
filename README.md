# AI Research Project: OSA Tissue Oxygenation Model

Python reimplementation and extension of the mathematical model of tissue oxygenation in obstructive sleep apnea (OSA) by Qayyum *et al.* (2023).

The original model is written in MATLAB ([Cardiovascular-Modeling-Laboratory/OSAModel](https://github.com/Cardiovascular-Modeling-Laboratory/OSAModel)). This repository aims to:

1. **Reimplement** the original model as a clean Python package, validated against the MATLAB outputs.
2. **Improve** it (speed, numerical accuracy, robustness), with benchmarks that compare each change to the reference.
3. Provide a clean base for the AI-based extensions of the project (patient-specific calibration, hybrid physics–ML models).

## Model overview

The model tracks oxygen through three lumped compartments (alveoli, pulmonary capillaries, systemic capillaries) using unsteady mass balances. It takes alveolar volume and heart rate as inputs and outputs arterial and venous O₂ saturation, partial pressure and dissolved O₂ over time.

## Installation

```bash
git clone https://github.com/I2S9/AIResearchProject.git
cd AIResearchProject
pip install -e ".[dev]"
```

Requires Python 3.10+.

## Usage

```python
from osamodel import breathing
from osamodel.model import simulate
from osamodel.parameters import DEFAULT

t, volume = breathing.sinusoidal(duration=600, params=DEFAULT)
result = simulate(t, volume, duration=600)

result.systemic_artery.saturation  # arterial O2 saturation over time
result.systemic_vein.saturation    # venous O2 saturation over time
```

Two solvers are available:

| Option | Description |
|---|---|
| `solver="numba"` (default) | Compiled loop, about 4× faster than the NumPy loop |
| `solver="numpy"` | Reference loop, vectorised over the capillary |
| `inversion="exact"` (default) | Dissolved O₂ recovered to machine precision (Newton) |
| `inversion="table"` | 8000-point lookup table, as in the original code |

The first call compiles the Numba loop (about 1 s).

`align_dt=True` adjusts the time step so that the capillary transit time is a whole number of steps. This gives regular convergence when `dt` is reduced (see the benchmark report). It is off by default to reproduce the values published in the paper.

### Apnea scenarios and hypoxia burden

```python
from osamodel import breathing, hypoxia

t, volume = breathing.from_segments(breathing.scenario("severe_osa"), DEFAULT)
result = simulate(t, volume, duration=600)

wake = hypoxia.wake_reference(result.t, result.systemic_artery.dissolved, [(100, 350)])
score = hypoxia.burden_score(result.t, result.systemic_artery.dissolved, wake, (360, 600))
print(score.burden)  # µM
```

`breathing.SCENARIOS` lists the simulations of the paper (normal, severe OSA, Sim 1–9).

### From a PSG recording

`scripts/run_recording.py` runs the full pipeline on a CSV file with columns `time`, `nasal_pressure` and `heart_rate`: nasal pressure → lung volume → O₂ model → hypoxia burden. To try it without patient data:

```bash
python scripts/make_synthetic_psg.py synthetic_psg.csv
python scripts/run_recording.py synthetic_psg.csv --normal 60 300 --vt 500 --vend 2300 \
    --wake 100 350 --score-window 360 600 --out results.csv
```

## Validation

- With the original table inversion, both solvers reproduce the reference run of the original MATLAB code to machine precision (relative error < 1e-12).
- The Numba and NumPy solvers agree to machine precision, with constant or varying heart rate.
- The simulated scenarios reproduce the trends of the paper: at constant AHI, the hypoxia burden grows linearly with apnea duration; unscored short apneas and AHI = 0 hypopneas still add burden.
- The PSG preprocessing is tested on synthetic recordings with a known lung volume.
- Normal breathing gives the values reported in the paper: alveolar PO₂ ≈ 99 mmHg, SaO₂ ≈ 0.98, SvO₂ ≈ 0.76.

Run the tests with `pytest`.

## Benchmarks

`python benchmarks/run_benchmarks.py` regenerates [`benchmarks/REPORT.md`](benchmarks/REPORT.md) and its figures (a few minutes). Main results:

- **Correctness:** matches the MATLAB reference run to machine precision.
- **Speed:** an 8 h night runs in about 8 s, 3.7× faster than the NumPy port and 20× faster at the same exact accuracy.
- **Memory:** about 0.6 GB instead of about 22 GB for an 8 h night (the original code stores the full capillary history).
- **Issues found in the original method:** the capillary discretisation makes results depend erratically on `dt` (fixed by `align_dt=True`), and the moving-mean detrending of the PSG signal shifts the lung volume by up to about 200 mL around apneas.

## Project structure

```
osamodel/
  parameters.py   Physiological parameters (units, derived quantities)
  physiology.py   O2–hemoglobin dissociation curve and content conversions
  breathing.py    Breathing inputs: normal, apnea, hypopnea, paper scenarios
  model.py        O2 transport model and solver
  _kernel.py      Compiled (Numba) time loop
  psg.py          PSG preprocessing: nasal pressure → lung volume
  hypoxia.py      Hypoxia burden score
benchmarks/       Benchmark script, report and figures
scripts/          Utility scripts
tests/            Unit and regression tests
```

## Roadmap

- [x] Physiological parameters with explicit units and derivations (`osamodel/parameters.py`)
- [x] Python implementation of the model, validated against the MATLAB outputs
- [x] Faster compiled solver with exact O₂ inversion
- [x] PSG preprocessing (nasal pressure → lung volume) and hypoxia burden score
- [x] Benchmark report (`benchmarks/REPORT.md`)

## Reference

Qayyum NT, Wallace CH, Khayat RN, Grosberg A. *A mathematical model to serve as a clinical tool for assessing obstructive sleep apnea severity.* Front. Physiol. 14:1198132 (2023). [doi:10.3389/fphys.2023.1198132](https://doi.org/10.3389/fphys.2023.1198132)

## Authors

Inès Gbadamassi & Maryse Goeh-Akue — AI Research Project, Università degli Studi di Genova
