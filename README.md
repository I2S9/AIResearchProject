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

## Validation

- With the original table inversion, both solvers reproduce the reference run of the original MATLAB code to machine precision (relative error < 1e-12).
- The Numba and NumPy solvers agree to machine precision, with constant or varying heart rate.
- Normal breathing gives the values reported in the paper: alveolar PO₂ ≈ 99 mmHg, SaO₂ ≈ 0.98, SvO₂ ≈ 0.76.

Run the tests with `pytest`.

## Project structure

```
osamodel/
  parameters.py   Physiological parameters (units, derived quantities)
  physiology.py   O2–hemoglobin dissociation curve and content conversions
  breathing.py    Breathing inputs (lung volume over time)
  model.py        O2 transport model and solver
  _kernel.py      Compiled (Numba) time loop
scripts/          Utility scripts
tests/            Unit and regression tests
```

## Roadmap

- [x] Physiological parameters with explicit units and derivations (`osamodel/parameters.py`)
- [x] Python implementation of the model, validated against the MATLAB outputs
- [x] Faster compiled solver with exact O₂ inversion
- [ ] Benchmark report
- [ ] PSG preprocessing (nasal pressure → lung volume) and hypoxia burden score

## Reference

Qayyum NT, Wallace CH, Khayat RN, Grosberg A. *A mathematical model to serve as a clinical tool for assessing obstructive sleep apnea severity.* Front. Physiol. 14:1198132 (2023). [doi:10.3389/fphys.2023.1198132](https://doi.org/10.3389/fphys.2023.1198132)

## Authors

Inès Gbadamassi & Maryse Goeh-Akue — AI Research Project, Università degli Studi di Genova
