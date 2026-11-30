# AGENTS.md — Rewinding the Seven Sisters

## Mission
Infer the birth conditions $(M_0, r_0, Q_0)$ of the real **Pleiades** open star cluster (age $\approx 120\,\text{Myr}$, observed by ESA Gaia DR3) using GPU-accelerated $N$-body simulations + Simulation-Based Inference (Normalizing Flows).

## Non-Negotiable Physics & Scientific Rules
1. **Physics first, ML second.** Never trust simulation data until energy conservation, center-of-mass stability, and Milky Way orbital conservation pass all gates in `sim/validate.py`.
2. **Consistent astrophysical units everywhere.**
   - Length: parsecs (`pc`)
   - Mass: solar masses (`M_sun`)
   - Time: megayears (`Myr`)
   - Velocity: `pc / Myr` (`1 pc/Myr = 0.977792 km/s`)
   - Gravitational constant: `G = 0.00449850215 pc^3 / (M_sun * Myr^2)`
3. **Locked evaluation (`eval.py`).** Once written, `eval.py` is immutable during ML iteration. Never tune hyperparameters on real Gaia data; calibrate strictly on held-out simulated clusters (Simulation-Based Calibration / TARP / 68% & 90% empirical coverage).
4. **Honest observables.** Compute the exact same summary statistics on Gaia DR3 stars and simulated clusters, applying Gaia's brightness/mass visibility cut and coordinate frame (`Galactocentric` / cluster-centered 3D) identically.
5. **No bloat.** Keep modules short, readable, and single-purpose. Log every training experiment to `results.tsv`.

## Visualization Standards
- Dark-sky aesthetic (`#070B14` background) for astrophysical plots, physically realistic stellar colors (blackbody $T_{\mathrm{eff}}$ from blue-white O/B/A stars to orange-red K/M dwarfs).
- Every figure states its human takeaway in the title—no raw variable names without physical units.
- Export interactive HTML (Plotly WebGL) for 3D exploration and smooth animations (GIF/MP4) alongside crisp static PNGs.
