<div align="center">

# Rewinding the Seven Sisters

Inferring the birth state of the Pleiades, 120 million years back, from Gaia DR3 stars, GPU N-body simulation and simulation-based inference.

[![CI](https://github.com/v1nayh3g/Rewinding-The-Seven-Sisters/actions/workflows/ci.yml/badge.svg)](https://github.com/v1nayh3g/Rewinding-The-Seven-Sisters/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-38bdf8.svg)](LICENSE)
[![Live 3D Showcase](https://img.shields.io/badge/Live%203D%20Showcase-GitHub%20Pages-fbbf24)](https://v1nayh3g.github.io/Rewinding-The-Seven-Sisters/)
[![HF Space](https://img.shields.io/badge/🤗%20Space-Interactive%203D-blue)](https://huggingface.co/spaces/v1nayh3g/rewinding-seven-sisters)
[![HF Dataset](https://img.shields.io/badge/🤗%20Dataset-pleiades--nbody--sbi-green)](https://huggingface.co/datasets/v1nayh3g/pleiades-nbody-sbi)
[![HF Model](https://img.shields.io/badge/🤗%20Model-SBI%20Normalizing%20Flow-purple)](https://huggingface.co/v1nayh3g/rewinding-seven-sisters-sbi)

<br/>

<img src="outputs/figures/pleiades_rewind_evolution.gif" width="92%" alt="120 Myr evolution of our inferred Pleiades twin alongside real Gaia DR3 stars"/>

*Our inferred birth cluster (left) evolving for 120 Myr under stellar mass loss and Milky Way gravity, next to the real Gaia DR3 Pleiades today (right).*

</div>

## Overview

The Pleiades (M45, the Seven Sisters) is an open cluster of about 1,370 stars, 444 light-years away and visible to the naked eye in winter. We can only observe it as it is now. This repo works backward to its state at birth, 120 million years ago, by combining Gaia DR3 observations, a batched GPU N-body code (with an optional `PeTar` backend), and simulation-based inference with normalizing flows.

- Interactive 3D view: [GitHub Pages](https://v1nayh3g.github.io/Rewinding-The-Seven-Sisters/) or [Hugging Face Space](https://huggingface.co/spaces/v1nayh3g/rewinding-seven-sisters)
- Simulations and Gaia catalog: [`v1nayh3g/pleiades-nbody-sbi`](https://huggingface.co/datasets/v1nayh3g/pleiades-nbody-sbi)
- Trained normalizing flow: [`v1nayh3g/rewinding-seven-sisters-sbi`](https://huggingface.co/v1nayh3g/rewinding-seven-sisters-sbi)

## Results

| Quantity | Value | Meaning |
| :--- | :--- | :--- |
| Pleiades today (Gaia DR3) | `1,370` stars, `482 M☉` core, `3.96 pc` half-mass radius | `15.1%` of its mass is already in tidal tails |
| Birth mass `M₀` | `1,003 M☉` (68%: `[929, 1,076]`) | About twice today's core mass |
| Birth radius `r₀` | `2.64 pc` (68%: `[1.80, 3.63]`) | More compact at birth; it expanded as massive stars lost mass |
| Birth virial ratio `Q₀` | `1.05` (68%: `[0.70, 1.30]`) | Close to equilibrium; `r₀` and `Q₀` trade off along a curved ridge |

<p align="center">
  <img src="outputs/figures/pleiades_birth_posterior.png" width="95%" alt="Inferred Pleiades birth posterior and 24-cluster Posterior Predictive Check"/>
</p>

### One mismatch

We re-simulated 24 clusters drawn from the posterior. They match Gaia DR3 on core mass, half-mass radius, concentration and tidal-tail fraction, but their stars move more slowly than the real ones (`0.36 km/s` vs `0.51 km/s`). Our simulations contain no binary stars. Unresolved binaries add orbital motion to the measured proper motions, typically around 0.1–0.15 km/s in open clusters, which could explain much of the gap. Adding primordial binaries, for example through `sim/petar_backend.py`, is the next step.

## Validation

Each stage passed numerical checks before we used real Gaia data.

1. The GPU simulator (`python run.py validate`, 4 of 4 checks pass on an RTX 4070):
   - Energy drift for an isolated Kroupa-IMF cluster: `|ΔE/E₀| = 1.84 × 10⁻⁴` (target `< 2 × 10⁻³`)
   - Center-of-mass drift: `9.09 × 10⁻¹⁵ pc`, at float64 precision
   - Halving the timestep twice (`dt = 0.08 → 0.02 Myr`) cuts the error 25×
   - A 120 Myr Milky Way orbit run forward and back closes to `0.016 pc`; solar circular speed is `229.1 km/s`

2. Inference (`eval.py`, fixed in advance, 36 held-out simulated clusters):
   - The calibration check rejected an overconfident MAF (`44%` coverage on `r₀` at the 68% level) and selected `nsf_regularized`.
   - Recovery $R^2$: `0.99` for `M₀`, `0.85` for `r₀`, `0.53` for `Q₀`.
   - Coverage: `69% / 61% / 61%` at the 68% level, `84%` on average at 90%.

<details>
<summary>Gaia DR3 HR diagram and calibration plots</summary>

<p align="center">
  <img src="outputs/figures/gaia_pleiades_portrait.png" width="95%" alt="Real Gaia DR3 Pleiades 3D map and HR diagram"/>
  <br/><br/>
  <img src="outputs/figures/sbi_calibration.png" width="95%" alt="Blind SBI recovery and SBC calibration"/>
</p>

</details>

## Layout

```text
rewinding-seven-sisters/
├── AGENTS.md           # Physics rules, unit conventions, and coding guardrails
├── program.md          # Science question and target checks
├── run.py              # Single CLI driver (fetch-gaia, validate, simulate, train, infer, viz, test)
├── sim/
│   ├── physics.py      # Kroupa IMF, stellar mass loss, blackbody colors, 3-component Milky Way
│   ├── nbody_gpu.py    # Batched mixed-precision leapfrog N-body in PyTorch
│   ├── petar_backend.py# Optional PeTar backend (Linux/WSL2), same I/O
│   ├── observables.py  # The same 5 summary statistics for Gaia and simulations
│   └── validate.py     # 4 physics validation gates
├── data/fetch_gaia.py  # Live Gaia DR3 TAP fetcher + Galactocentric transform
├── eval.py             # Calibration and SBC checks (fixed in advance)
├── train.py            # LHS GPU dataset generator + SBI Normalizing Flow training
├── viz.py              # Figures, 3D WebGL page, 120 Myr movie
├── docs/index.html     # Interactive page (GitHub Pages and HF Space)
├── results.tsv         # Experiment ledger (every candidate flow logged)
└── tests/              # Numerical physics unit tests (5/5 passing)
```


## Quickstart

```bash
git clone https://github.com/v1nayh3g/Rewinding-The-Seven-Sisters.git
cd rewinding-seven-sisters
pip install -e ".[dev]"

# Unit tests and physics checks (runs on CPU or NVIDIA GPU)
python run.py test
python run.py validate

# Rebuild figures, 3D viewer and GIF from the included outputs
python run.py viz

# Or the whole pipeline from scratch (live Gaia DR3 -> 216 GPU clusters -> SBI -> visuals)
python run.py all

# Optional: swap in PeTar on Linux/WSL2
python run.py simulate --backend petar
```


## Citation

Use "Cite this repository" in the GitHub sidebar ([`CITATION.cff`](CITATION.cff)) or:

```bibtex
@software{hegde2026_rewinding_seven_sisters,
  author  = {Hegde, Vinayaka},
  title   = {Rewinding the Seven Sisters: GPU N-Body Simulation and Simulation-Based Inference of the Pleiades' Birth Conditions from Gaia DR3},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/v1nayh3g/Rewinding-The-Seven-Sisters}
}
```
