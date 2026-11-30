# program.md — Experiment Specification

## Science Question
If you walk outside tonight and look at the **Pleiades (M45, the Seven Sisters)**, you see ~1,000 stars spread across ~4 pc with faint tidal tails pulled by the Milky Way. **What did the Pleiades look like 120 million years ago at birth?**

Specifically, recover the joint posterior over three birth parameters:
- $M_0 \in [400,\, 2200]\,M_\odot$ — initial cluster stellar mass (Kroupa IMF, $0.08\text{–}30\,M_\odot$)
- $r_0 \in [0.5,\, 5.0]\,\text{pc}$ — initial Plummer scale radius
- $Q_0 \in [0.3,\, 1.4]$ — initial virial ratio ($Q_0 < 1$ cold collapse, $Q_0 = 1$ equilibrium, $Q_0 > 1$ expanding)

## Forward Model (`sim/`)
- Realistic open star cluster evolved for $T = 120\,\text{Myr}$ in a 3D Milky Way potential (Miyamoto-Nagai disk + Hernquist bulge + NFW halo) on the Pleiades' real Galactic orbit.
- Realistic Kroupa (2001) IMF + main-sequence stellar evolution mass loss (massive stars $M > 4.5\,M_\odot$ evolve off the main sequence within 120 Myr and lose envelope mass to compact remnants).
- **Default engine:** Vectorized PyTorch CUDA 64-bit Leapfrog on RTX 4070 (`sim/nbody_gpu.py`) — runs batched clusters natively on Windows GPU.
- **Pluggable research backend:** `sim/petar_backend.py` wraps `PeTar` (WSL2/Linux CUDA) with identical inputs/outputs.

## Observable Summary Vector (computed identically on Sims & Gaia DR3)
Measured on visible stars ($M \ge 0.25\,M_\odot$, matching Gaia DR3 completeness at Pleiades distance $d \approx 136\,\text{pc}$):
1. $\log_{10} M_{\mathrm{core}}$ — visible bound stellar mass inside $r < 12\,\text{pc}$ ($M_\odot$)
2. $r_{50}$ — 3D half-mass radius of bound core stars ($\text{pc}$)
3. $r_{90}/r_{50}$ — radial concentration / halo-to-core ratio
4. $\sigma_v$ — 3D velocity dispersion of bound core stars ($\text{km/s}$)
5. $f_{\mathrm{tail}}$ — fraction of cluster stars stretched into the $12\text{–}35\,\text{pc}$ tidal corona/tails

## Target Gates (Locked in `eval.py`)
- **Physics:** Isolated cluster $|\Delta E/E_0|_{\max} < 2\times 10^{-3}$; Milky Way orbit energy drift $< 10^{-4}$; COM drift $< 10^{-10}\,\text{pc}$.
- **Inference Calibration (held-out test sims):**
  - 68% empirical coverage in $[0.58,\, 0.78]$
  - 90% empirical coverage in $[0.82,\, 0.98]$
  - Posterior predictive checks match held-out & Gaia DR3 observables within $2\sigma$.
