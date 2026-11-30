"""Physics validation gates — must all PASS before generating training data.

Gates:
  1. Isolated Kroupa-IMF cluster energy conservation: |dE/E0|_max < 2e-3
  2. Isolated cluster center-of-mass drift: |COM| < 1e-10 pc
  3. Milky Way single-orbit energy conservation & 120 Myr backward/forward closure
  4. Timestep convergence: fine dt error < 0.5 * coarse dt error
"""

from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch

from . import G_ASTRO, KMS_TO_PC_MYR, PC_MYR_TO_KMS, PLEIADES_AGE_MYR
from .physics import mw_acceleration_torch, mw_potential_torch, integrate_orbit_backward
from .nbody_gpu import (
    get_device,
    make_plummer_ic,
    self_accelerations,
    total_energy,
)


def _run_isolated_energy_trace(M0=800.0, r0=2.0, Q0=1.0, dt=0.04, t_end=60.0, eps=0.12, seed=42):
    device = get_device()
    masses, pos, vel = make_plummer_ic(M0, r0, Q0, seed, eps=eps)
    p = torch.tensor(pos[None], dtype=torch.float64, device=device)
    v = torch.tensor(vel[None], dtype=torch.float64, device=device)
    m = torch.tensor(masses[None], dtype=torch.float64, device=device)

    n_steps = int(round(t_end / dt))
    dt_a = t_end / n_steps
    E0 = float(total_energy(p, v, m, eps, include_mw=False)[0])
    a = self_accelerations(p, m, eps)

    e_errs = []
    com_drifts = []
    times = []
    for step in range(1, n_steps + 1):
        vh = v + 0.5 * dt_a * a
        p = p + dt_a * vh
        a = self_accelerations(p, m, eps)
        v = vh + 0.5 * dt_a * a
        if step % max(1, n_steps // 100) == 0 or step == n_steps:
            E = float(total_energy(p, v, m, eps, include_mw=False)[0])
            e_errs.append((E - E0) / abs(E0))
            com = (torch.sum(m[:, :, None] * p, dim=1) / torch.sum(m, dim=1, keepdim=True))[0]
            com_drifts.append(float(torch.linalg.norm(com)))
            times.append(step * dt_a)
    return np.array(times), np.array(e_errs), np.array(com_drifts)


def run_validation_gates(out_dir: Path | None = None) -> tuple[bool, dict]:
    """Run all four physics gates and return (all_passed, report_dict)."""
    device = get_device()
    print(f"[validate] Running physics gates on device: {device}")

    # Gate 1 & 2: Isolated cluster energy + COM conservation at production dt=0.04 Myr, eps=0.12 pc
    t_prod, e_prod, com_prod = _run_isolated_energy_trace(dt=0.04, t_end=60.0, eps=0.12)
    max_e_err = float(np.max(np.abs(e_prod)))
    max_com = float(np.max(com_prod))
    gate_energy = max_e_err < 2e-3
    gate_com = max_com < 1e-10

    # Gate 3: Timestep convergence (dt=0.08 vs dt=0.02)
    _, e_coarse, _ = _run_isolated_energy_trace(dt=0.08, t_end=60.0, eps=0.12)
    _, e_fine, _ = _run_isolated_energy_trace(dt=0.02, t_end=60.0, eps=0.12)
    max_coarse = float(np.max(np.abs(e_coarse)))
    max_fine = float(np.max(np.abs(e_fine)))
    gate_conv = max_fine < 0.5 * max_coarse

    # Gate 4: Milky Way orbit conservation + backward-forward round-trip closure
    # Canonical Pleiades-like Galactocentric state (pc, pc/Myr)
    pos_now = np.array([-8245.0, 29.0, -34.0], dtype=np.float64)
    vel_now = np.array([5.3, 218.0, -6.5], dtype=np.float64) * KMS_TO_PC_MYR
    pos_birth, vel_birth = integrate_orbit_backward(pos_now, vel_now, t_back_myr=PLEIADES_AGE_MYR, dt=0.05)

    # Forward integrate back to today and measure energy drift + closure
    p = torch.tensor(pos_birth, dtype=torch.float64)
    v = torch.tensor(vel_birth, dtype=torch.float64)
    E0_mw = float(0.5 * torch.sum(v * v) + mw_potential_torch(p))
    dt_mw = 0.08
    n_mw = int(round(PLEIADES_AGE_MYR / dt_mw))
    dt_a = PLEIADES_AGE_MYR / n_mw
    a = mw_acceleration_torch(p)
    mw_e_max = 0.0
    for _ in range(n_mw):
        vh = v + 0.5 * dt_a * a
        p = p + dt_a * vh
        a = mw_acceleration_torch(p)
        v = vh + 0.5 * dt_a * a
        E_mw = float(0.5 * torch.sum(v * v) + mw_potential_torch(p))
        mw_e_max = max(mw_e_max, abs(E_mw - E0_mw) / abs(E0_mw))

    closure_pc = float(np.linalg.norm(p.numpy() - pos_now))
    # Also verify Milky Way circular velocity at solar radius (8122 pc)
    r_sun = torch.tensor([8122.0, 0.0, 0.0], dtype=torch.float64)
    a_sun = float(torch.linalg.norm(mw_acceleration_torch(r_sun)))
    v_circ_sun_kms = float(np.sqrt(a_sun * 8122.0) * PC_MYR_TO_KMS)

    gate_mw = (mw_e_max < 1e-4) and (closure_pc < 0.05) and (215.0 < v_circ_sun_kms < 250.0)

    all_ok = bool(gate_energy and gate_com and gate_conv and gate_mw)
    report = {
        "device": str(device),
        "gates": {
            "isolated_energy_conservation": {
                "pass": gate_energy,
                "max_rel_err": max_e_err,
                "target": 2e-3,
            },
            "com_stability": {
                "pass": gate_com,
                "max_com_pc": max_com,
                "target": 1e-10,
            },
            "timestep_convergence": {
                "pass": gate_conv,
                "max_err_dt016": max_coarse,
                "max_err_dt004": max_fine,
            },
            "milky_way_orbit": {
                "pass": gate_mw,
                "max_orbit_energy_err": mw_e_max,
                "roundtrip_closure_pc": closure_pc,
                "v_circ_solar_kms": v_circ_sun_kms,
            },
        },
        "all_passed": all_ok,
    }

    for name, g in report["gates"].items():
        tag = "PASS" if g["pass"] else "FAIL"
        print(f"  [{tag}] {name}: {g}")

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "validation_report.json").write_text(json.dumps(report, indent=2))

    return all_ok, report
