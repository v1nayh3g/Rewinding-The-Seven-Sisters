# Contributing to Rewinding the Seven Sisters

Welcome! Contributions that keep the codebase lean, physically honest, and easy for humans to understand are warmly encouraged.

## Core Principles
1. **Physics gates first:** Any change to `sim/` must pass all 4 validation gates (`python run.py validate`) and unit tests (`python run.py test`).
2. **Respect locked evaluation:** Keep `eval.py` strictly blind to real Gaia DR3 data during model selection. Log new SBI experiments in `results.tsv`.
3. **Keep it simple:** Prefer clear, single-purpose functions over deep abstractions.

## Ideas for Contributions
- Add primordial binary populations (via `sim/petar_backend.py` or a binary velocity-jitter forward model) to explain the observed `0.51 vs 0.36 km/s` dispersion gap!
- Extend `data/fetch_gaia.py` to rewind other nearby Gaia DR3 open clusters (Hyades, Praesepe, Alpha Persei, M67).
- Compare Normalizing Flows (`nsf`) against Flow Matching (`fmpe`) in `train.py`.

## Submitting a PR
```bash
pip install -e ".[dev]"
pytest -v
```
Open a PR describing the physics or ML change and include the updated `results.tsv` row if you modified training.
