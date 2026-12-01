<div align="center">

# ✨ Rewinding the Seven Sisters

**Can an AI rewind the clock 120 million years on a star cluster you can see with your naked eye tonight?**

[![CI](https://github.com/v1nayh3g/Rewinding-The-Seven-Sisters/actions/workflows/ci.yml/badge.svg)](https://github.com/v1nayh3g/Rewinding-The-Seven-Sisters/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-38bdf8.svg)](LICENSE)
[![Live 3D Showcase](https://img.shields.io/badge/Live%203D%20Showcase-GitHub%20Pages-fbbf24)](https://v1nayh3g.github.io/Rewinding-The-Seven-Sisters/)
[![HF Space](https://img.shields.io/badge/🤗%20Space-Interactive%203D-blue)](https://huggingface.co/spaces/v1nayh3g/rewinding-seven-sisters)
[![HF Dataset](https://img.shields.io/badge/🤗%20Dataset-pleiades--nbody--sbi-green)](https://huggingface.co/datasets/v1nayh3g/pleiades-nbody-sbi)
[![HF Model](https://img.shields.io/badge/🤗%20Model-SBI%20Normalizing%20Flow-purple)](https://huggingface.co/v1nayh3g/rewinding-seven-sisters-sbi)

<br/>

<img src="outputs/figures/pleiades_rewind_evolution.gif" width="92%" alt="120 Myr evolution of our inferred Pleiades twin alongside real Gaia DR3 stars"/>

*Watch 120 million years of Milky Way gravity and stellar evolution turn our inferred birth cluster (left) into tonight's real Gaia DR3 Pleiades (right).*

</div>

---

## Why This Exists

Walk outside on a clear winter night and look up at the **Pleiades (M45, the Seven Sisters)**—a glittering blue-white knot of ~1,370 stars 444 light-years away. We only ever get a single snapshot of them *today*.

This repository combines **live ESA Gaia DR3 telescope observations**, a **batched GPU N-body star-cluster engine** (with a pluggable `PeTar` backend), and **Simulation-Based Inference (Normalizing Flows)** to work backward and infer what the Pleiades looked like at birth 120 million years ago.

- **Try the interactive 3D fly-through right in your browser:** [Live Web Showcase](https://v1nayh3g.github.io/Rewinding-The-Seven-Sisters/) or [Hugging Face Space](https://huggingface.co/spaces/v1nayh3g/rewinding-seven-sisters)
- **Download the simulation suite + Gaia catalog:** [`v1nayh3g/pleiades-nbody-sbi`](https://huggingface.co/datasets/v1nayh3g/pleiades-nbody-sbi)
- **Download the calibrated Normalizing Flow:** [`v1nayh3g/rewinding-seven-sisters-sbi`](https://huggingface.co/v1nayh3g/rewinding-seven-sisters-sbi)

---

## The Story in Four Numbers

| What We Measured / Inferred | Result | Human Takeaway |
| :--- | :--- | :--- |
| **Real Pleiades Tonight (Gaia DR3)** | `1,370` stars · `482 M☉` core · `3.96 pc` half-mass radius | `15.1%` of its mass is already pulled into Milky Way tidal tails |
| **Inferred Birth Mass `M₀`** | **`1,003 M☉`** (`[929, 1,076] M☉` at 68%) | Born roughly **2× heavier** than today's visible core |
| **Inferred Birth Radius `r₀`** | **`2.64 pc`** (`[1.80, 3.63] pc` at 68%) | Born more compact; puffed up as massive stars shed mass |
| **Inferred Virial Ratio `Q₀`** | **`1.05`** (`[0.70, 1.30]` at 68%) | Born near equilibrium along a curved `(r₀, Q₀)` physical ridge |

<p align="center">
  <img src="outputs/figures/pleiades_birth_posterior.png" width="95%" alt="Inferred Pleiades birth posterior and 24-cluster Posterior Predictive Check"/>
</p>

### An Honest Science Catch (Look at Row 4 Above!)
When we re-simulate 24 star clusters drawn from our inferred posterior, they match Gaia DR3's **core mass, half-mass radius, concentration, and tidal-tail fraction**—while real Gaia stars move slightly faster (`0.51 km/s` vs. `0.36 km/s`).

That gap isn't a bug—it's real astronomy: **unresolved binary stars** orbiting each other inflate apparent proper-motion velocities by ~0.1–0.15 km/s in real open clusters. Adding primordial binaries (e.g., via the included `sim/petar_backend.py`) is the natural next step.

---

## Physics First, Trust Verified

Before ever touching real Gaia data, every layer had to pass strict numerical gates:

1. **GPU Simulator Physics Gates (`python run.py validate` — 4/4 PASS on RTX 4070):**
   - Isolated Kroupa-IMF energy drift: **`|ΔE/E₀| = 1.84 × 10⁻⁴`** (target `< 2 × 10⁻³`)
   - Center-of-mass drift: **`9.09 × 10⁻¹⁵ pc`** (float64 machine floor)
   - Timestep convergence (`dt = 0.08 → 0.02 Myr`): **`25×` error drop**
   - Milky Way 120-Myr orbit round-trip closure: **`0.016 pc`**, solar circular speed **`229.1 km/s`**

2. **Blind SBI Calibration (`eval.py` — locked on 36 held-out simulated clusters):**
   - Enforcing our calibration gate rejected an overconfident MAF (`44%` coverage on `r₀`) and selected **`nsf_regularized`**:
   - Held-out recovery **$R^2$:** **`0.99`** (`M₀`), **`0.85`** (`r₀`), **`0.53`** (`Q₀`)
   - Empirical coverage: **`69% / 61% / 61%`** at 68% · **`84%`** mean at 90%

<details>
<summary><b>View Real Gaia DR3 HR Diagram &amp; Locked Calibration Plots</b></summary>

<p align="center">
  <img src="outputs/figures/gaia_pleiades_portrait.png" width="95%" alt="Real Gaia DR3 Pleiades 3D map and HR diagram"/>
  <br/><br/>
  <img src="outputs/figures/sbi_calibration.png" width="95%" alt="Blind SBI recovery and SBC calibration"/>
</p>

</details>

---

## Clean Repo Structure

```text
rewinding-seven-sisters/
├── AGENTS.md           # Physics rules, unit conventions, and coding guardrails
├── program.md          # 1-page science question and locked target gates
├── run.py              # Single CLI driver (fetch-gaia, validate, simulate, train, infer, viz, test)
├── sim/
│   ├── physics.py      # Kroupa IMF, stellar mass loss, blackbody colors, 3-component Milky Way
│   ├── nbody_gpu.py    # Batched mixed-precision PyTorch CUDA Leapfrog N-body engine
│   ├── petar_backend.py# Pluggable PeTar (Linux/WSL2) backend with identical I/O
│   ├── observables.py  # Identical 5-summary-statistic extractor for Gaia DR3 & simulations
│   └── validate.py     # 4 physics validation gates
├── data/fetch_gaia.py  # Live Gaia DR3 TAP fetcher + Galactocentric transform
├── eval.py             # LOCKED blind calibration & SBC harness
├── train.py            # LHS GPU dataset generator + SBI Normalizing Flow training
├── viz.py              # Dark-sky portraits, interactive 3D WebGL HTML, 120-Myr movie
├── docs/index.html     # Zero-dependency interactive showcase (GitHub Pages & HF Space)
├── results.tsv         # Experiment ledger (every candidate flow logged)
└── tests/              # Numerical physics unit tests (5/5 passing)
```

---

## Quickstart

```bash
git clone https://github.com/v1nayh3g/Rewinding-The-Seven-Sisters.git
cd rewinding-seven-sisters
pip install -e ".[dev]"

# Verify physics & unit tests (runs on CPU or NVIDIA GPU)
python run.py test
python run.py validate

# Regenerate all figures, 3D WebGL viewer & evolution GIF from included outputs
python run.py viz

# Or run the entire pipeline from scratch (live Gaia DR3 -> 216 GPU clusters -> SBI -> visuals)
python run.py all

# Optional: swap in PeTar on Linux/WSL2
python run.py simulate --backend petar
```

---

## Citation

If you use this code, dataset, or trained Normalizing Flow, click **"Cite this repository"** in the GitHub sidebar (powered by [`CITATION.cff`](CITATION.cff)) or use:

```bibtex
@software{hegde2026_rewinding_seven_sisters,
  author  = {Hegde, Vinayaka},
  title   = {Rewinding the Seven Sisters: GPU N-Body Simulation and Simulation-Based Inference of the Pleiades' Birth Conditions from Gaia DR3},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/v1nayh3g/Rewinding-The-Seven-Sisters}
}
```
