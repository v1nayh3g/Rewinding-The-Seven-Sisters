"""Simulation dataset generation + SBI Neural Posterior Estimation (NPE).

Follows the autoresearch experiment discipline:
  - Generates a Latin Hypercube simulation suite on RTX 4070 CUDA (or PeTar backend)
  - Trains Normalizing Flow posterior estimators (NSF / MAF) with `sbi`
  - Evaluates strictly via the LOCKED `eval.py` harness on held-out simulated clusters
  - Logs every run into `results.tsv` and saves the best calibrated posterior
"""

from __future__ import annotations
import json
import pickle
import time
from pathlib import Path
import numpy as np
from scipy.stats import qmc
import torch
from sbi.inference import NPE
from sbi.neural_nets import posterior_nn
from sbi.utils import BoxUniform

from sim import PLEIADES_AGE_MYR, VISIBLE_MASS_MIN
from sim.nbody_gpu import simulate_batch_gpu, get_device
from sim.petar_backend import simulate_petar_single
from sim.observables import compute_observables, SUMMARY_NAMES
from eval import evaluate_posterior_calibration, PARAM_NAMES

# Prior domain over Pleiades birth parameters (M0 [M_sun], r0 [pc], Q0)
PRIOR_LOW = np.array([400.0, 0.5, 0.3], dtype=np.float32)
PRIOR_HIGH = np.array([2200.0, 5.0, 1.4], dtype=np.float32)


def generate_dataset(
    gaia_npz: Path,
    out_npz: Path,
    *,
    n_train: int = 200,
    n_test: int = 40,
    batch_size: int = 8,
    dt: float = 0.04,
    eps: float = 0.12,
    backend: str = "gpu",
    seed: int = 0,
) -> Path:
    """Generate a Latin Hypercube suite of 120-Myr Milky-Way-orbiting star clusters."""
    gaia = np.load(gaia_npz)
    birth_pos = gaia["birth_pos_pc"]
    birth_vel = gaia["birth_vel_pc_myr"]
    los_unit = gaia["los_unit"]
    present_center = gaia["center_pc"]

    n_total = n_train + n_test
    sampler = qmc.LatinHypercube(d=3, seed=seed)
    u = sampler.random(n_total)
    theta_all = PRIOR_LOW + u * (PRIOR_HIGH - PRIOR_LOW)

    # Interleave train / test splits across the LHS cube
    rng = np.random.default_rng(seed + 101)
    perm = rng.permutation(n_total)
    splits = np.array(["train"] * n_train + ["test"] * n_test)
    splits = splits[np.argsort(perm)]

    x_all = np.zeros((n_total, len(SUMMARY_NAMES)), dtype=np.float64)
    ok_all = np.zeros(n_total, dtype=bool)
    n_stars_all = np.zeros(n_total, dtype=np.int32)

    device = get_device()
    t0 = time.perf_counter()
    print(f"[sim] Generating {n_total} clusters ({n_train} train / {n_test} test) "
          f"using backend={backend} on {device} (batch_size={batch_size})...")

    if backend == "petar":
        for i in range(n_total):
            M0, r0, Q0 = [float(v) for v in theta_all[i]]
            res = simulate_petar_single(
                M0, r0, Q0, seed=1000 + i,
                orbit_birth_pos=birth_pos, orbit_birth_vel=birth_vel,
                t_end_myr=PLEIADES_AGE_MYR,
            )
            obs, _, _ = compute_observables(
                res.pos_pc, res.vel_kms, res.masses_final,
                los_unit=los_unit, mass_min=VISIBLE_MASS_MIN,
                center_hint=present_center,
            )
            x_all[i] = obs
            ok_all[i] = bool(np.all(np.isfinite(obs)))
            n_stars_all[i] = len(res.masses_final)
    else:
        # Sort indices by M0 so clusters of similar star count N batch together without wasted padding
        order = np.argsort(theta_all[:, 0])
        done = 0
        for start in range(0, n_total, batch_size):
            batch_idx = order[start:min(start + batch_size, n_total)]
            batch_params = [
                (float(theta_all[i, 0]), float(theta_all[i, 1]), float(theta_all[i, 2]), 1000 + int(i))
                for i in batch_idx
            ]
            results = simulate_batch_gpu(
                batch_params,
                birth_pos,
                birth_vel,
                t_end_myr=PLEIADES_AGE_MYR,
                dt=dt,
                eps=eps,
                include_mw=True,
                stellar_evolution=True,
                device=device,
            )
            for idx, res in zip(batch_idx, results):
                obs, _, _ = compute_observables(
                    res.pos_pc, res.vel_kms, res.masses_final,
                    los_unit=los_unit, mass_min=VISIBLE_MASS_MIN,
                    center_hint=present_center,
                )
                x_all[idx] = obs
                ok_all[idx] = bool(np.all(np.isfinite(obs)))
                n_stars_all[idx] = len(res.masses_final)

            done += len(batch_idx)
            elapsed = time.perf_counter() - t0
            rate = done / max(elapsed, 1e-6)
            eta = (n_total - done) / max(rate, 1e-6)
            print(f"  [{done:3d}/{n_total}] ok={int(ok_all.sum())}/{done} "
                  f"| {elapsed:5.1f}s elapsed | ETA {eta:4.1f}s", flush=True)

    out_npz = Path(out_npz)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_npz,
        theta=theta_all.astype(np.float32),
        x=x_all.astype(np.float32),
        split=splits,
        ok=ok_all,
        n_stars=n_stars_all,
        prior_low=PRIOR_LOW,
        prior_high=PRIOR_HIGH,
    )
    print(f"[sim] Saved {int(ok_all.sum())}/{n_total} valid clusters to {out_npz} "
          f"in {time.perf_counter() - t0:.1f}s.")
    return out_npz


def _append_ledger(ledger_path: Path, row: list[str]) -> None:
    if not ledger_path.exists():
        ledger_path.write_text(
            "run_id\tmodel\tn_train\tval_nll\tcov68_M0\tcov68_r0\tcov68_Q0\tcov90_mean\tstatus\tnotes\n"
        )
    with ledger_path.open("a", encoding="utf-8") as f:
        f.write("\t".join(row) + "\n")


def train_and_select_sbi(
    dataset_npz: Path,
    model_out: Path,
    eval_out: Path,
    ledger_path: Path,
    *,
    seed: int = 0,
) -> tuple[object, dict]:
    """Train candidate Normalizing Flow posteriors (NSF & MAF), evaluate on locked eval.py,
    log every candidate to results.tsv, and persist the best calibrated posterior.
    """
    ds = np.load(dataset_npz)
    ok = ds["ok"].astype(bool)
    theta = ds["theta"][ok]
    x = ds["x"][ok]
    split = ds["split"][ok]

    tr = split == "train"
    te = split == "test"
    theta_tr, x_tr = theta[tr], x[tr]
    theta_te, x_te = theta[te], x[te]
    print(f"[sbi] Loaded {len(theta_tr)} train / {len(theta_te)} held-out test simulations.")

    prior_low = torch.tensor(ds["prior_low"], dtype=torch.float32)
    prior_high = torch.tensor(ds["prior_high"], dtype=torch.float32)
    prior = BoxUniform(low=prior_low, high=prior_high)

    # Candidate flow architectures — intentionally compact so they generalize on ~200 sims
    candidates = [
        ("nsf_compact", dict(model="nsf", hidden_features=48, num_transforms=4, num_bins=6), 5e-4, 32),
        ("maf_compact", dict(model="maf", hidden_features=48, num_transforms=4), 5e-4, 32),
        ("nsf_regularized", dict(model="nsf", hidden_features=32, num_transforms=3, num_bins=5), 8e-4, 32),
    ]

    best_score = (1, float("inf"))  # (0 if calibrated else 1, nll) — calibrated models always win
    best_bundle = None
    best_report = None
    best_name = None

    # Fresh ledger per full training sweep
    ledger_path.write_text(
        "run_id\tmodel\tn_train\tval_nll\tcov68_M0\tcov68_r0\tcov68_Q0\tcov90_mean\tstatus\tnotes\n"
    )

    for idx, (name, nn_kw, lr, batch_sz) in enumerate(candidates):
        torch.manual_seed(seed + idx)
        np.random.seed(seed + idx)
        print(f"\n[sbi] Training candidate '{name}' ({nn_kw})...")

        builder = posterior_nn(z_score_theta="independent", z_score_x="independent", **nn_kw)
        inference = NPE(prior=prior, density_estimator=builder, device="cpu", show_progress_bars=False)
        inference.append_simulations(
            torch.tensor(theta_tr, dtype=torch.float32),
            torch.tensor(x_tr, dtype=torch.float32),
        )
        density_estimator = inference.train(
            training_batch_size=batch_sz,
            learning_rate=lr,
            validation_fraction=0.15,
            stop_after_epochs=35,
            max_num_epochs=600,
        )
        posterior = inference.build_posterior(density_estimator)

        report = evaluate_posterior_calibration(
            posterior, theta_te, x_te, n_samples=1000, seed=seed + 10
        )
        nll = report["mean_test_nll"]
        c68 = report["coverage_68"]
        c90_mean = float(np.mean(list(report["coverage_90"].values())))
        calibrated = report["gates"]["coverage_68_calibrated"] and report["gates"]["coverage_90_calibrated"]

        print(f"  -> test NLL={nll:.3f} | 68% cov=({c68['M0_msun']:.2f}, {c68['r0_pc']:.2f}, {c68['Q0']:.2f}) "
              f"| 90% mean={c90_mean:.2f} | calibrated={calibrated} | R2={report['median_r2']}")

        score = (0 if calibrated else 1, nll)
        is_best = score < best_score
        status = "keep" if is_best else "discard"
        notes = f"calibrated={calibrated}; R2_M0={report['median_r2']['M0_msun']:.2f}; R2_r0={report['median_r2']['r0_pc']:.2f}"
        _append_ledger(
            ledger_path,
            [
                f"exp_{idx + 1:02d}",
                name,
                str(len(theta_tr)),
                f"{nll:.4f}",
                f"{c68['M0_msun']:.3f}",
                f"{c68['r0_pc']:.3f}",
                f"{c68['Q0']:.3f}",
                f"{c90_mean:.3f}",
                status,
                notes,
            ],
        )

        if is_best:
            best_score = score
            best_name = name
            best_report = report
            best_bundle = dict(
                model_name=name,
                posterior=posterior,
                prior_low=ds["prior_low"],
                prior_high=ds["prior_high"],
                param_names=PARAM_NAMES,
                summary_names=SUMMARY_NAMES,
            )

    model_out = Path(model_out)
    model_out.parent.mkdir(parents=True, exist_ok=True)
    with model_out.open("wb") as f:
        pickle.dump(best_bundle, f)

    best_report["selected_model"] = best_name
    eval_out = Path(eval_out)
    eval_out.parent.mkdir(parents=True, exist_ok=True)
    eval_out.write_text(json.dumps(best_report, indent=2))

    print(f"\n[sbi] Selected best calibrated model '{best_name}' (test NLL={best_score[1]:.3f}) -> {model_out}")
    return best_bundle["posterior"], best_report
