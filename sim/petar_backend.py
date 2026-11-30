"""Pluggable PeTar (WSL2 / Linux CUDA) backend adapter.

Exposes the exact same (M0, r0, Q0, seed) -> ClusterResult contract as
sim/nbody_gpu.py so users who have PeTar compiled in Linux/WSL2 can switch
backends via `--backend petar` without touching any downstream SBI or viz code.
"""

from __future__ import annotations
import shutil
import subprocess
import tempfile
from pathlib import Path
import numpy as np

from . import PLEIADES_AGE_MYR, PC_MYR_TO_KMS
from .nbody_gpu import ClusterResult, make_plummer_ic


def petar_available() -> bool:
    """Return True if the `petar` executable is directly available on PATH."""
    return shutil.which("petar") is not None


def simulate_petar_single(
    M0: float,
    r0: float,
    Q0: float,
    seed: int,
    orbit_birth_pos: np.ndarray,
    orbit_birth_vel: np.ndarray,
    *,
    t_end_myr: float = PLEIADES_AGE_MYR,
    work_dir: Path | None = None,
) -> ClusterResult:
    """Run one realistic open cluster with PeTar (requires `petar` + `petar.init` on PATH).

    Writes the Kroupa-IMF Plummer initial conditions in PeTar's standard astronomical
    unit format (M_sun, pc, pc/Myr), executes PeTar with Galpy MWPotential2014 + BSE
    if compiled in, and parses the final snapshot back into ClusterResult.
    """
    if not petar_available():
        raise RuntimeError(
            "PeTar binary not found on PATH. Install PeTar in Linux/WSL2 "
            "(https://github.com/lwang-astro/PeTar) or use the default `--backend gpu` "
            "which runs batched 64-bit CUDA N-body natively on your NVIDIA GPU."
        )

    masses, pos, vel = make_plummer_ic(M0, r0, Q0, seed)
    pos_gal = pos + orbit_birth_pos[None, :]
    vel_gal = vel + orbit_birth_vel[None, :]

    ctx = tempfile.TemporaryDirectory() if work_dir is None else None
    run_dir = Path(ctx.name) if ctx is not None else Path(work_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    try:
        ic_txt = run_dir / "ic.txt"
        ic_dat = run_dir / "input.dat"
        data = np.column_stack([masses, pos_gal, vel_gal])
        np.savetxt(ic_txt, data, fmt="%.10e")

        # Convert ASCII IC to PeTar binary/header format
        subprocess.run(
            ["petar.init", "-u", "1", "-f", str(ic_dat), str(ic_txt)],
            cwd=run_dir,
            check=True,
        )
        # Run PeTar in astro units (-u 1: M_sun, pc, Myr)
        subprocess.run(
            ["petar", "-u", "1", "-t", f"{t_end_myr:.4f}", "-o", f"{t_end_myr:.4f}", str(ic_dat)],
            cwd=run_dir,
            check=True,
        )
        snaps = sorted(run_dir.glob("data.[0-9]*"), key=lambda p: int(p.suffix.lstrip(".")))
        if not snaps:
            raise RuntimeError(f"PeTar finished without writing snapshots in {run_dir}")
        arr = np.loadtxt(snaps[-1], skiprows=1)
        m_f = arr[:, 0]
        p_f = arr[:, 1:4]
        v_f = arr[:, 4:7] * PC_MYR_TO_KMS
        return ClusterResult(
            pos_pc=p_f,
            vel_kms=v_f,
            masses_init=masses,
            masses_final=m_f,
        )
    finally:
        if ctx is not None:
            ctx.cleanup()
