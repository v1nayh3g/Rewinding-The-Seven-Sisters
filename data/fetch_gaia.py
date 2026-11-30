"""Fetch real Pleiades (M45) stars directly from official Gaia DR3 TAP mirrors.

Queries NASA/IPAC IRSA (`gaia_dr3_source`, official US Gaia DR3 mirror) with
automatic fallback to ARI Heidelberg (`gaiadr3.gaia_source`), transforms stars
into 3D Galactocentric coordinates (pc, km/s), estimates physical masses &
effective temperatures from Gaia photometry, removes field interlopers, and
computes the exact 5 summary statistics used by the SBI pipeline.
"""

from __future__ import annotations
import csv
import io
import json
from pathlib import Path
import numpy as np
import requests
import astropy.units as u
from astropy.coordinates import SkyCoord, Galactocentric

from sim import VISIBLE_MASS_MIN, KMS_TO_PC_MYR
from sim.observables import compute_observables, SUMMARY_NAMES
from sim.physics import integrate_orbit_backward

# Pleiades (M45) literature anchor for cone & initial kinematic filter
PLEIADES_RA = 56.75       # deg
PLEIADES_DEC = 24.12      # deg
PLEIADES_PMRA = 20.0      # mas / yr
PLEIADES_PMDEC = -45.5    # mas / yr
PLEIADES_RV_KMS = 5.65    # km / s (Gaia DR3 cluster median)
PLEIADES_AG_MAG = 0.12    # G-band extinction (E(B-V) ~ 0.04)

# Empirical Pecaut & Mamajek (2013) main-sequence table for 120 Myr solar metallicity:
# Absolute G magnitude M_G -> (Mass [M_sun], Teff [K])
_MG_GRID = np.array([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5, 4.67, 5.8, 7.0, 8.2, 9.5, 11.0, 12.5, 14.0])
_MASS_GRID = np.array([6.5, 4.5, 3.2, 2.3, 1.85, 1.55, 1.25, 1.00, 0.84, 0.70, 0.57, 0.43, 0.26, 0.16, 0.11])
_TEFF_GRID = np.array([15500, 13000, 11000, 9500, 8100, 7200, 6400, 5778, 5150, 4450, 3920, 3560, 3230, 3000, 2750])

GAIA_MIRRORS = [
    ("NASA/IPAC IRSA (Gaia DR3)", "https://irsa.ipac.caltech.edu/TAP/sync", "gaia_dr3_source"),
    ("ARI Heidelberg (Gaia DR3)", "https://gaia.ari.uni-heidelberg.de/tap/sync", "gaiadr3.gaia_source"),
]


def estimate_mass_and_teff(g_mag: np.ndarray, dist_pc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Estimate stellar mass (M_sun) and Teff (K) from Gaia apparent G and distance."""
    M_G = g_mag - 5.0 * np.log10(np.clip(dist_pc, 1.0, None)) + 5.0 - PLEIADES_AG_MAG
    masses = np.interp(M_G, _MG_GRID, _MASS_GRID)
    teff = np.interp(M_G, _MG_GRID, _TEFF_GRID)
    return masses, teff


def _query_gaia_mirrors() -> tuple[str, list[dict]]:
    """Run synchronous ADQL query against live official Gaia DR3 TAP mirrors."""
    last_err = None
    for mirror_name, tap_url, table in GAIA_MIRRORS:
        adql = f"""
        SELECT TOP 5000
            source_id, ra, dec, parallax, parallax_error,
            pmra, pmdec, radial_velocity, phot_g_mean_mag, bp_rp, ruwe
        FROM {table}
        WHERE CONTAINS(
            POINT('ICRS', ra, dec),
            CIRCLE('ICRS', {PLEIADES_RA}, {PLEIADES_DEC}, 13.0)
        ) = 1
        AND parallax BETWEEN 5.5 AND 9.5
        AND pmra BETWEEN 13.5 AND 26.5
        AND pmdec BETWEEN -52.0 AND -39.0
        AND phot_g_mean_mag < 18.5
        AND ruwe < 1.6
        """
        print(f"[gaia] Querying {mirror_name}...")
        try:
            resp = requests.post(
                tap_url,
                data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql},
                timeout=90,
            )
            resp.raise_for_status()
            if resp.text.lstrip().startswith("<"):
                raise RuntimeError("Mirror returned XML/HTML instead of CSV")
            reader = csv.DictReader(io.StringIO(resp.text))
            rows = list(reader)
            if len(rows) < 50:
                raise RuntimeError(f"Too few rows returned ({len(rows)})")
            print(f"[gaia] Retrieved {len(rows)} candidate stars from {mirror_name}.")
            return mirror_name, rows
        except Exception as exc:
            print(f"[gaia] Mirror '{mirror_name}' failed: {exc}")
            last_err = exc
    raise RuntimeError(f"All Gaia DR3 TAP mirrors failed. Last error: {last_err}")


def _col_float(rows: list[dict], key: str, default: float = np.nan) -> np.ndarray:
    out = np.empty(len(rows), dtype=np.float64)
    for i, r in enumerate(rows):
        val = r.get(key, "")
        try:
            out[i] = float(val) if val not in ("", "null", "None", None) else default
        except ValueError:
            out[i] = default
    return out


def fetch_pleiades_gaia(out_dir: Path) -> dict:
    """Query Gaia DR3 for the Pleiades core + tidal tails and save processed artifacts."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    mirror_name, rows = _query_gaia_mirrors()

    ra = _col_float(rows, "ra")
    dec = _col_float(rows, "dec")
    plx = _col_float(rows, "parallax")
    plx_err = _col_float(rows, "parallax_error")
    pmra = _col_float(rows, "pmra")
    pmdec = _col_float(rows, "pmdec")
    rv_raw = _col_float(rows, "radial_velocity")
    g_mag = _col_float(rows, "phot_g_mean_mag")
    bp_rp = _col_float(rows, "bp_rp")

    good_plx = np.isfinite(plx) & np.isfinite(plx_err) & (plx / np.maximum(plx_err, 1e-6) > 5.0) & np.isfinite(bp_rp)
    ra, dec, plx, pmra, pmdec, rv_raw, g_mag, bp_rp = (
        ra[good_plx], dec[good_plx], plx[good_plx], pmra[good_plx],
        pmdec[good_plx], rv_raw[good_plx], g_mag[good_plx], bp_rp[good_plx],
    )

    has_rv = np.isfinite(rv_raw)
    core_rv = rv_raw[has_rv & (np.abs(rv_raw - PLEIADES_RV_KMS) < 10.0)]
    rv_med = float(np.median(core_rv)) if len(core_rv) >= 10 else PLEIADES_RV_KMS
    rv = np.where(has_rv & (np.abs(rv_raw - rv_med) < 15.0), rv_raw, rv_med)

    dist_pc = 1000.0 / plx
    masses, teff = estimate_mass_and_teff(g_mag, dist_pc)

    # Convert to 3D Galactocentric coordinates (Astropy default v4.0 frame)
    icrs = SkyCoord(
        ra=ra * u.deg,
        dec=dec * u.deg,
        distance=dist_pc * u.pc,
        pm_ra_cosdec=pmra * u.mas / u.yr,
        pm_dec=pmdec * u.mas / u.yr,
        radial_velocity=rv * u.km / u.s,
        frame="icrs",
    )
    galcen_frame = Galactocentric()
    gal = icrs.transform_to(galcen_frame)
    pos_pc = np.column_stack([gal.x.to_value(u.pc), gal.y.to_value(u.pc), gal.z.to_value(u.pc)])
    vel_kms = np.column_stack([gal.v_x.to_value(u.km / u.s), gal.v_y.to_value(u.km / u.s), gal.v_z.to_value(u.km / u.s)])

    # Sun's Galactocentric position (for exact line-of-sight projection)
    sun_gal = SkyCoord(ra=0 * u.deg, dec=0 * u.deg, distance=1e-6 * u.pc, frame="icrs").transform_to(galcen_frame)
    sun_pos_pc = np.array([sun_gal.x.to_value(u.pc), sun_gal.y.to_value(u.pc), sun_gal.z.to_value(u.pc)], dtype=np.float64)

    # Initial core center + tangential velocity filter to remove field interlopers
    _, core_center_init, v_bulk_init = compute_observables(pos_pc, vel_kms, masses, mass_min=0.1)
    los_unit = (core_center_init - sun_pos_pc) / np.linalg.norm(core_center_init - sun_pos_pc)

    r_3d = np.linalg.norm(pos_pc - core_center_init, axis=1)
    dv = vel_kms - v_bulk_init
    dv_perp = dv - np.outer(dv @ los_unit, los_unit)
    v_tan_rel = np.linalg.norm(dv_perp, axis=1)

    # Keep genuine Pleiades core + tidal tails within 35 pc & 2.8 km/s tangential
    member = (r_3d < 35.0) & (v_tan_rel < 2.8) & np.isfinite(bp_rp)
    pos_m = pos_pc[member]
    vel_m = vel_kms[member]
    masses_m = masses[member]
    teff_m = teff[member]
    g_m = g_mag[member]
    bprp_m = bp_rp[member]

    obs_vec, center_final, v_bulk_final = compute_observables(
        pos_m, vel_m, masses_m, los_unit=los_unit, mass_min=VISIBLE_MASS_MIN
    )
    los_unit = (center_final - sun_pos_pc) / np.linalg.norm(center_final - sun_pos_pc)

    # Rewind guiding center 120 Myr backward in the Milky Way potential
    birth_pos_pc, birth_vel_pc_myr = integrate_orbit_backward(
        center_final, v_bulk_final * KMS_TO_PC_MYR, t_back_myr=120.0, dt=0.05
    )

    np.savez(
        out_dir / "pleiades_gaia_dr3.npz",
        pos_pc=pos_m,
        vel_kms=vel_m,
        masses_msun=masses_m,
        teff_k=teff_m,
        g_mag=g_m,
        bp_rp=bprp_m,
        center_pc=center_final,
        v_bulk_kms=v_bulk_final,
        sun_pos_pc=sun_pos_pc,
        los_unit=los_unit,
        birth_pos_pc=birth_pos_pc,
        birth_vel_pc_myr=birth_vel_pc_myr,
        observables=obs_vec,
    )

    summary = {
        "cluster": "Pleiades (M45)",
        "source": mirror_name,
        "n_raw_cone": int(len(rows)),
        "n_members_total": int(len(masses_m)),
        "n_members_visible": int(np.sum(masses_m >= VISIBLE_MASS_MIN)),
        "n_with_gaia_rv": int(np.sum(has_rv[member])),
        "median_rv_kms": rv_med,
        "present_center_galcen_pc": center_final.tolist(),
        "present_vel_galcen_kms": v_bulk_final.tolist(),
        "birth_center_galcen_pc": birth_pos_pc.tolist(),
        "birth_vel_galcen_pc_myr": birth_vel_pc_myr.tolist(),
        "los_unit": los_unit.tolist(),
        "observables": {k: float(v) for k, v in zip(SUMMARY_NAMES, obs_vec)},
    }
    (out_dir / "pleiades_observables.json").write_text(json.dumps(summary, indent=2))

    print(f"[gaia] Retained {len(masses_m)} real Pleiades members "
          f"({summary['n_members_visible']} with M >= {VISIBLE_MASS_MIN} M_sun, "
          f"{summary['n_with_gaia_rv']} with Gaia RVs).")
    print("[gaia] Pleiades observables:")
    for k, v in summary["observables"].items():
        print(f"       {k:<16s} = {v:.4f}")
    return summary
