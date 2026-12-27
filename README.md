# AI Research Project: OSA Tissue Oxygenation Model

Python reimplementation and extension of the mathematical model of tissue oxygenation in obstructive sleep apnea (OSA) by Qayyum *et al.* (2023).

The original model is written in MATLAB ([Cardiovascular-Modeling-Laboratory/OSAModel](https://github.com/Cardiovascular-Modeling-Laboratory/OSAModel)). This repository aims to:

1. **Reproduce** the original model faithfully in Python, validated against the MATLAB outputs.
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

## Project structure

```
osamodel/   Python package
tests/      Unit and regression tests
```

## Roadmap

- [x] Physiological parameters with explicit units and derivations (`osamodel/parameters.py`)
- [ ] Reference port of the MATLAB model + regression test
- [ ] Improved solver + benchmarks
- [ ] PSG preprocessing (nasal pressure → lung volume) and hypoxia burden score

## Reference

Qayyum NT, Wallace CH, Khayat RN, Grosberg A. *A mathematical model to serve as a clinical tool for assessing obstructive sleep apnea severity.* Front. Physiol. 14:1198132 (2023). [doi:10.3389/fphys.2023.1198132](https://doi.org/10.3389/fphys.2023.1198132)

## Authors

Inès Gbadamassi & Maryse Goeh-Akue — AI Research Project, Università degli Studi di Genova
