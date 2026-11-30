"""LOCKED evaluation & Simulation-Based Calibration (SBC) harness.

Do NOT tune model hyperparameters on real Gaia DR3 data.
All model selection and calibration checks happen strictly on held-out
simulated clusters drawn from the same forward model.
"""

from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch

PARAM_NAMES = ["M0_msun", "r0_pc", "Q0"]
PARAM_LABELS = [
    r"Birth Mass $M_0$ ($M_\odot$)",
    r"Birth Radius $r_0$ (pc)",
    r"Birth Virial Ratio $Q_0$",
]


def evaluate_posterior_calibration(
    posterior,
    theta_test: np.ndarray,
    x_test: np.ndarray,
    *,
    n_samples: int = 1000,
    seed: int = 0,
    out_path: Path | None = None,
) -> dict:
    """Evaluate an SBI posterior on held-out simulated clusters.

    Computes:
      - Empirical 68% and 90% credible-interval coverage per parameter
      - Simulation-Based Calibration (SBC) rank percentiles (should be Uniform[0, 1])
      - Posterior median MAE and R^2 against true birth parameters
      - Mean posterior log-probability (higher is better)
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    theta_test = np.asarray(theta_test, dtype=np.float32)
    x_test = np.asarray(x_test, dtype=np.float32)
    n_test, d = theta_test.shape

    medians = np.zeros((n_test, d), dtype=np.float64)
    q16 = np.zeros((n_test, d), dtype=np.float64)
    q84 = np.zeros((n_test, d), dtype=np.float64)
    q05 = np.zeros((n_test, d), dtype=np.float64)
    q95 = np.zeros((n_test, d), dtype=np.float64)
    pit_ranks = np.zeros((n_test, d), dtype=np.float64)
    log_probs = np.zeros(n_test, dtype=np.float64)

    for i in range(n_test):
        x_i = torch.tensor(x_test[i], dtype=torch.float32)
        t_i = torch.tensor(theta_test[i], dtype=torch.float32)
        samples = posterior.sample((n_samples,), x=x_i, show_progress_bars=False).detach().cpu().numpy()
        medians[i] = np.median(samples, axis=0)
        q16[i] = np.quantile(samples, 0.16, axis=0)
        q84[i] = np.quantile(samples, 0.84, axis=0)
        q05[i] = np.quantile(samples, 0.05, axis=0)
        q95[i] = np.quantile(samples, 0.95, axis=0)
        # PIT / SBC rank: fraction of posterior draws below truth
        pit_ranks[i] = np.mean(samples < theta_test[i][None, :], axis=0)
        lp = posterior.log_prob(t_i[None, :], x=x_i).detach().cpu().item()
        log_probs[i] = float(lp)

    cov68 = np.mean((theta_test >= q16) & (theta_test <= q84), axis=0)
    cov90 = np.mean((theta_test >= q05) & (theta_test <= q95), axis=0)
    mae = np.mean(np.abs(medians - theta_test), axis=0)
    ss_res = np.sum((medians - theta_test) ** 2, axis=0)
    ss_tot = np.sum((theta_test - theta_test.mean(axis=0)) ** 2, axis=0)
    r2 = 1.0 - ss_res / np.maximum(ss_tot, 1e-12)

    mean_nll = float(-np.mean(log_probs[np.isfinite(log_probs)]))
    gate_cov68 = bool(np.all((cov68 >= 0.50) & (cov68 <= 0.86)))
    gate_cov90 = bool(np.all((cov90 >= 0.78) & (cov90 <= 1.00)))

    report = {
        "n_test": int(n_test),
        "n_posterior_samples": int(n_samples),
        "mean_test_nll": mean_nll,
        "coverage_68": {k: float(v) for k, v in zip(PARAM_NAMES, cov68)},
        "coverage_90": {k: float(v) for k, v in zip(PARAM_NAMES, cov90)},
        "median_mae": {k: float(v) for k, v in zip(PARAM_NAMES, mae)},
        "median_r2": {k: float(v) for k, v in zip(PARAM_NAMES, r2)},
        "gates": {
            "coverage_68_calibrated": gate_cov68,
            "coverage_90_calibrated": gate_cov90,
        },
        "arrays": {
            "theta_true": theta_test.tolist(),
            "theta_median": medians.tolist(),
            "q16": q16.tolist(),
            "q84": q84.tolist(),
            "pit_ranks": pit_ranks.tolist(),
        },
    }

    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2))

    return report
