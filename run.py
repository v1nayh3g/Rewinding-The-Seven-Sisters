"""CLI driver for Rewinding the Seven Sisters (Project 1).

Subcommands:
  python run.py fetch-gaia   # Query live Gaia DR3 TAP mirror for real Pleiades stars
  python run.py validate     # Run GPU N-body physics validation gates
  python run.py simulate     # Generate Latin Hypercube cluster suite on RTX 4070 CUDA
  python run.py train        # Train & select SBI Normalizing Flows via locked eval.py
  python run.py infer        # Infer Pleiades birth conditions + Posterior Predictive Check
  python run.py viz          # Build all dark-sky portraits, 3D WebGL HTML & 120-Myr GIF
  python run.py test         # Run pytest numerical unit test suite
  python run.py all          # Execute the entire end-to-end pipeline
"""

from __future__ import annotations
import argparse
import json
import pickle
import subprocess
import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

DATA_DIR = ROOT / "data"
GAIA_NPZ = DATA_DIR / "pleiades_gaia_dr3.npz"
SIM_NPZ = DATA_DIR / "sim_dataset.npz"
MODEL_PKL = ROOT / "outputs" / "models" / "sbi_posterior.pkl"
RESULTS_DIR = ROOT / "outputs" / "results"
FIG_DIR = ROOT / "outputs" / "figures"
EVAL_JSON = RESULTS_DIR / "sbi_eval.json"
INFER_NPZ = RESULTS_DIR / "pleiades_posterior.npz"
INFER_JSON = RESULTS_DIR / "pleiades_birth_summary.json"
TWIN_NPZ = RESULTS_DIR / "best_fit_twin_history.npz"
LEDGER_TSV = ROOT / "results.tsv"


def cmd_fetch_gaia(_args):
    from data.fetch_gaia import fetch_pleiades_gaia
    fetch_pleiades_gaia(DATA_DIR)
    return 0


def cmd_validate(_args):
    from sim.validate import run_validation_gates
    ok, _ = run_validation_gates(RESULTS_DIR)
    return 0 if ok else 1


def cmd_simulate(args):
    from train import generate_dataset
    generate_dataset(
        GAIA_NPZ,
        SIM_NPZ,
        n_train=args.n_train,
        n_test=args.n_test,
        batch_size=args.batch_size,
        dt=args.dt,
        eps=args.eps,
        backend=args.backend,
        seed=args.seed,
    )
    return 0


def cmd_train(args):
    from train import train_and_select_sbi
    train_and_select_sbi(SIM_NPZ, MODEL_PKL, EVAL_JSON, LEDGER_TSV, seed=args.seed)
    return 0


def cmd_infer(args):
    """Draw posterior birth conditions for the REAL Gaia DR3 Pleiades, run a 20-cluster
    Posterior Predictive Check on GPU, and record a 60-frame 120-Myr movie of the median twin.
    """
    from sim import PLEIADES_AGE_MYR, VISIBLE_MASS_MIN
    from sim.nbody_gpu import simulate_batch_gpu, get_device
    from sim.observables import compute_observables, SUMMARY_NAMES
    from eval import PARAM_NAMES

    gaia = np.load(GAIA_NPZ)
    obs_gaia = gaia["observables"].astype(np.float32)
    birth_pos = gaia["birth_pos_pc"]
    birth_vel = gaia["birth_vel_pc_myr"]
    los_unit = gaia["los_unit"]
    present_center = gaia["center_pc"]

    with MODEL_PKL.open("rb") as f:
        bundle = pickle.load(f)
    posterior = bundle["posterior"]

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    samples = posterior.sample((args.n_samples,), x=torch.tensor(obs_gaia), show_progress_bars=False)
    samples_np = samples.detach().cpu().numpy()

    med = np.median(samples_np, axis=0)
    q16 = np.quantile(samples_np, 0.16, axis=0)
    q84 = np.quantile(samples_np, 0.84, axis=0)
    q05 = np.quantile(samples_np, 0.05, axis=0)
    q95 = np.quantile(samples_np, 0.95, axis=0)

    print("[infer] Inferred Pleiades (M45) birth conditions 120 Myr ago:")
    summary = {"model": bundle["model_name"], "gaia_observables": {}, "birth_posterior": {}}
    for k, name in enumerate(SUMMARY_NAMES):
        summary["gaia_observables"][name] = float(obs_gaia[k])
    for k, name in enumerate(PARAM_NAMES):
        summary["birth_posterior"][name] = {
            "median": float(med[k]),
            "q16": float(q16[k]),
            "q84": float(q84[k]),
            "q05": float(q05[k]),
            "q95": float(q95[k]),
        }
        print(f"  {name:<10s} = {med[k]:7.2f}  [68%: {q16[k]:7.2f} .. {q84[k]:7.2f}]")

    # Posterior Predictive Check: re-simulate n_ppc draws from the posterior on GPU
    device = get_device()
    n_ppc = args.n_ppc
    rng = np.random.default_rng(args.seed + 77)
    ppc_idx = rng.choice(len(samples_np), size=n_ppc, replace=False)
    ppc_thetas = samples_np[ppc_idx]
    print(f"[infer] Running {n_ppc}-cluster Posterior Predictive Check on {device}...")
    ppc_obs = np.zeros((n_ppc, len(SUMMARY_NAMES)), dtype=np.float64)
    for start in range(0, n_ppc, 8):
        end = min(start + 8, n_ppc)
        batch_p = [
            (float(ppc_thetas[i, 0]), float(ppc_thetas[i, 1]), float(ppc_thetas[i, 2]), 5000 + i)
            for i in range(start, end)
        ]
        res_list = simulate_batch_gpu(
            batch_p, birth_pos, birth_vel,
            t_end_myr=PLEIADES_AGE_MYR, dt=0.04, eps=0.12,
            include_mw=True, stellar_evolution=True, device=device,
        )
        for k, res in enumerate(res_list):
            o, _, _ = compute_observables(
                res.pos_pc, res.vel_kms, res.masses_final,
                los_unit=los_unit, mass_min=VISIBLE_MASS_MIN, center_hint=present_center,
            )
            ppc_obs[start + k] = o

    # Record a smooth 55-frame evolution history of the posterior-median Pleiades twin
    print("[infer] Recording 55-frame 120-Myr evolution movie of the best-fit Pleiades twin...")
    twin = simulate_batch_gpu(
        [(float(med[0]), float(med[1]), float(med[2]), 9999)],
        birth_pos, birth_vel,
        t_end_myr=PLEIADES_AGE_MYR, dt=0.04, eps=0.12,
        include_mw=True, stellar_evolution=True, record_frames=55, device=device,
    )[0]
    twin_obs, twin_center, _ = compute_observables(
        twin.pos_pc, twin.vel_kms, twin.masses_final,
        los_unit=los_unit, mass_min=VISIBLE_MASS_MIN, center_hint=present_center,
    )
    summary["best_fit_twin_observables"] = {k: float(v) for k, v in zip(SUMMARY_NAMES, twin_obs)}

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(INFER_NPZ, samples=samples_np, gaia_obs=obs_gaia, ppc_obs=ppc_obs, birth_median=med)
    np.savez(
        TWIN_NPZ,
        times_myr=twin.history["times_myr"],
        pos_pc=twin.history["pos_pc"],
        vel_kms=twin.history["vel_kms"],
        masses_msun=twin.history["masses_msun"],
        final_pos_pc=twin.pos_pc,
        final_masses=twin.masses_final,
        final_center_pc=twin_center,
        birth_median=med,
    )
    INFER_JSON.write_text(json.dumps(summary, indent=2))
    print(f"[infer] Saved posterior & twin history to {RESULTS_DIR}")
    return 0


def cmd_viz(_args):
    import viz

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    print("[viz] 1/5 Real Gaia DR3 portrait + HR diagram...")
    viz.make_gaia_portrait(GAIA_NPZ, FIG_DIR / "gaia_pleiades_portrait.png")

    if EVAL_JSON.exists():
        print("[viz] 2/5 Locked SBI calibration & SBC rank plots...")
        eval_rep = json.loads(EVAL_JSON.read_text())
        viz.make_calibration_figure(eval_rep, FIG_DIR / "sbi_calibration.png")

    if INFER_NPZ.exists():
        print("[viz] 3/5 Pleiades birth posterior + Posterior Predictive Check...")
        inf = np.load(INFER_NPZ)
        viz.make_birth_posterior_figure(
            inf["samples"], inf["gaia_obs"], inf["ppc_obs"],
            FIG_DIR / "pleiades_birth_posterior.png",
        )

    if TWIN_NPZ.exists():
        tw = np.load(TWIN_NPZ)
        print("[viz] 4/5 Interactive 3D WebGL fly-through HTML...")
        viz.make_3d_flythrough_html(
            GAIA_NPZ,
            tw["final_pos_pc"], tw["final_masses"], tw["final_center_pc"], tw["birth_median"],
            FIG_DIR / "pleiades_3d_flythrough.html",
        )
        print("[viz] 5/5 120-Myr dark-sky evolution animation GIF...")
        history = {
            "times_myr": tw["times_myr"],
            "pos_pc": tw["pos_pc"],
            "masses_msun": tw["masses_msun"],
        }
        viz.make_rewind_animation(
            history, GAIA_NPZ, tw["birth_median"],
            FIG_DIR / "pleiades_rewind_evolution.gif",
        )

    print(f"[viz] All visualizations saved in {FIG_DIR}")
    return 0


def cmd_test(_args):
    return subprocess.call([sys.executable, "-m", "pytest", str(ROOT / "tests"), "-v"])


def cmd_all(args):
    for fn in (cmd_fetch_gaia, cmd_validate, cmd_simulate, cmd_train, cmd_infer, cmd_viz, cmd_test):
        rc = fn(args)
        if rc != 0:
            return rc
    return 0


def main():
    p = argparse.ArgumentParser(description="Rewinding the Seven Sisters — Project 1 Pipeline")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch-gaia")
    sub.add_parser("validate")

    for name in ("simulate", "all"):
        sp = sub.add_parser(name)
        sp.add_argument("--n-train", type=int, default=200)
        sp.add_argument("--n-test", type=int, default=40)
        sp.add_argument("--batch-size", type=int, default=8)
        sp.add_argument("--dt", type=float, default=0.04)
        sp.add_argument("--eps", type=float, default=0.12)
        sp.add_argument("--backend", choices=["gpu", "petar"], default="gpu")
        sp.add_argument("--n-samples", type=int, default=8000)
        sp.add_argument("--n-ppc", type=int, default=24)
        sp.add_argument("--seed", type=int, default=0)

    tr = sub.add_parser("train")
    tr.add_argument("--seed", type=int, default=0)

    inf = sub.add_parser("infer")
    inf.add_argument("--n-samples", type=int, default=8000)
    inf.add_argument("--n-ppc", type=int, default=24)
    inf.add_argument("--seed", type=int, default=0)

    sub.add_parser("viz")
    sub.add_parser("test")

    args = p.parse_args()
    dispatch = {
        "fetch-gaia": cmd_fetch_gaia,
        "validate": cmd_validate,
        "simulate": cmd_simulate,
        "train": cmd_train,
        "infer": cmd_infer,
        "viz": cmd_viz,
        "test": cmd_test,
        "all": cmd_all,
    }
    return dispatch[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
