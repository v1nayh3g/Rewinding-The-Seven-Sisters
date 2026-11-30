"""Observable summary statistics computed identically on simulations and Gaia DR3.

Returns a 5-element vector describing a star cluster at age ~120 Myr:
  0. log10_M_core : log10 visible stellar mass inside r < 12 pc [log10(M_sun)]
  1. r50          : 3D half-mass radius of core stars (r < 12 pc) [pc]
  2. r90_r50      : radial concentration ratio r90 / r50 inside 12 pc [dimensionless]
  3. sigma_v1d    : robust 1D velocity dispersion in the core [km/s]
  4. f_tail       : mass fraction in the 12-35 pc tidal corona/tails [0, 1]
"""

from __future__ import annotations
import numpy as np
from . import CORE_RADIUS_PC, TAIL_RADIUS_PC, VISIBLE_MASS_MIN, PC_MYR_TO_KMS

SUMMARY_NAMES = [
    "log10_M_core",
    "r50_pc",
    "r90_r50",
    "sigma_v1d_kms",
    "f_tail",
]

SUMMARY_LABELS = [
    r"$\log_{10}(M_{\mathrm{core}} / M_\odot)$",
    r"Core Half-Mass Radius $r_{50}$ (pc)",
    r"Concentration $r_{90}/r_{50}$",
    r"1D Velocity Dispersion $\sigma_v$ (km/s)",
    r"Tidal Tail Fraction $f_{\mathrm{tail}}$",
]


def find_density_center(pos: np.ndarray, masses: np.ndarray) -> np.ndarray:
    """Iterative shrinking-sphere mass-weighted center (robust to tidal tails)."""
    center = np.median(pos, axis=0).astype(np.float64)
    for radius in (40.0, 20.0, 12.0, 6.0):
        r = np.linalg.norm(pos - center, axis=1)
        mask = r < radius
        if np.sum(mask) >= 15:
            center = np.average(pos[mask], axis=0, weights=masses[mask])
    return center


def _weighted_quantile_radius(r: np.ndarray, w: np.ndarray, q: float) -> float:
    order = np.argsort(r)
    r_s = r[order]
    w_s = w[order]
    cum = np.cumsum(w_s)
    if cum[-1] <= 0:
        return float("nan")
    idx = int(np.searchsorted(cum, q * cum[-1]))
    idx = min(max(idx, 0), len(r_s) - 1)
    return float(r_s[idx])


def compute_observables(
    pos_pc: np.ndarray,
    vel_kms: np.ndarray,
    masses_msun: np.ndarray,
    los_unit: np.ndarray | None = None,
    mass_min: float = VISIBLE_MASS_MIN,
    core_radius: float = CORE_RADIUS_PC,
    tail_radius: float = TAIL_RADIUS_PC,
    center_hint: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute the 5-vector summary statistics, core center (pc), and bulk velocity (km/s).

    Parameters
    ----------
    pos_pc : (N, 3) array
        3D Galactocentric positions in pc.
    vel_kms : (N, 3) array
        3D velocities in km/s (if los_unit is given, only components perpendicular
        to los_unit are used for sigma_v1d, matching Gaia proper-motion precision).
    masses_msun : (N,) array
        Present-day stellar masses in M_sun.
    los_unit : (3,) array, optional
        Unit vector from Sun to cluster center in Galactocentric coordinates.
    """
    pos = np.asarray(pos_pc, dtype=np.float64)
    vel = np.asarray(vel_kms, dtype=np.float64)
    m = np.asarray(masses_msun, dtype=np.float64)

    vis = (m >= mass_min) & np.all(np.isfinite(pos), axis=1) & np.all(np.isfinite(vel), axis=1)
    pos, vel, m = pos[vis], vel[vis], m[vis]

    if len(m) < 10:
        return np.full(5, np.nan), np.zeros(3), np.zeros(3)

    if center_hint is not None:
        center = np.asarray(center_hint, dtype=np.float64)
        for radius in (20.0, 12.0, 6.0):
            r = np.linalg.norm(pos - center, axis=1)
            mask = r < radius
            if np.sum(mask) >= 15:
                center = np.average(pos[mask], axis=0, weights=m[mask])
    else:
        center = find_density_center(pos, m)

    r = np.linalg.norm(pos - center, axis=1)
    in_core = r < core_radius
    in_halo = r < tail_radius

    if np.sum(in_core) < 10:
        return np.full(5, np.nan), center, np.zeros(3)

    m_core = float(np.sum(m[in_core]))
    m_all = float(np.sum(m[in_halo]))
    log10_m_core = float(np.log10(max(m_core, 1.0)))

    r50 = _weighted_quantile_radius(r[in_core], m[in_core], 0.50)
    r90 = _weighted_quantile_radius(r[in_core], m[in_core], 0.90)
    r90_r50 = float(r90 / max(r50, 1e-4))

    # Bulk velocity from inner core median (immune to unbound escapers / binaries)
    inner = r < min(8.0, core_radius)
    if np.sum(inner) < 10:
        inner = in_core
    v_bulk = np.median(vel[inner], axis=0)
    dv = vel[in_core] - v_bulk

    # Project perpendicular to Sun-cluster line of sight if provided (matches Gaia proper motions)
    if los_unit is not None:
        n_hat = np.asarray(los_unit, dtype=np.float64)
        n_hat = n_hat / np.linalg.norm(n_hat)
        dv_perp = dv - np.outer(dv @ n_hat, n_hat)
        speed = np.linalg.norm(dv_perp, axis=1)
        # Robust 3-sigma clip to reject binary orbital kicks & field interlopers
        med_s = float(np.median(speed))
        mad_s = float(np.median(np.abs(speed - med_s))) * 1.4826 + 1e-6
        keep = speed < med_s + 3.5 * mad_s
        if np.sum(keep) < 8:
            keep = np.ones_like(speed, dtype=bool)
        # 2D tangential variance = 2 * sigma_1d^2
        sigma_v1d = float(np.sqrt(np.mean(speed[keep] ** 2) / 2.0))
    else:
        speed = np.linalg.norm(dv, axis=1)
        med_s = float(np.median(speed))
        mad_s = float(np.median(np.abs(speed - med_s))) * 1.4826 + 1e-6
        keep = speed < med_s + 3.5 * mad_s
        if np.sum(keep) < 8:
            keep = np.ones_like(speed, dtype=bool)
        sigma_v1d = float(np.sqrt(np.mean(speed[keep] ** 2) / 3.0))

    m_tail = max(m_all - m_core, 0.0)
    f_tail = float(m_tail / max(m_all, 1e-6))

    stats = np.array([log10_m_core, r50, r90_r50, sigma_v1d, f_tail], dtype=np.float64)
    return stats, center, v_bulk
