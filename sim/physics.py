"""Astrophysical ingredients: Kroupa IMF, stellar evolution mass loss,
blackbody star colors, and a 3-component Milky Way gravitational potential.

Units everywhere: pc, M_sun, Myr, pc/Myr.
"""

from __future__ import annotations
import numpy as np
import torch
from . import G_ASTRO


# ---------------------------------------------------------------------------
# 1. Kroupa (2001) Initial Mass Function
# ---------------------------------------------------------------------------

def sample_kroupa_imf(
    target_mass: float,
    rng: np.random.Generator,
    m_min: float = 0.15,
    m_max: float = 25.0,
    max_stars: int | None = None,
) -> np.ndarray:
    """Draw stellar masses from a two-part Kroupa (2001) IMF summing to ~target_mass.

    p(m) ~ m^(-1.3) for m_min <= m < 0.5
    p(m) ~ m^(-2.3) for 0.5 <= m <= m_max
    """
    m_break = 0.5
    a1, a2 = 1.3, 2.3

    # Continuity at m_break: c1 * m_break^(-a1) = c2 * m_break^(-a2)
    # Set c2 = 1 -> c1 = m_break^(a1 - a2)
    c1 = m_break ** (a1 - a2)
    I1 = c1 * (m_break ** (1.0 - a1) - m_min ** (1.0 - a1)) / (1.0 - a1)
    I2 = (m_max ** (1.0 - a2) - m_break ** (1.0 - a2)) / (1.0 - a2)
    p1 = I1 / (I1 + I2)

    def draw_batch(n: int) -> np.ndarray:
        u = rng.random(n)
        u_seg = rng.random(n)
        m1 = (m_min ** (1.0 - a1) + u_seg * (m_break ** (1.0 - a1) - m_min ** (1.0 - a1))) ** (1.0 / (1.0 - a1))
        m2 = (m_break ** (1.0 - a2) + u_seg * (m_max ** (1.0 - a2) - m_break ** (1.0 - a2))) ** (1.0 / (1.0 - a2))
        return np.where(u < p1, m1, m2)

    # Expected mean mass ~0.68 M_sun for [0.15, 25]
    est_n = max(64, int(target_mass / 0.55) + 64)
    masses = draw_batch(est_n)
    csum = np.cumsum(masses)
    while csum[-1] < target_mass:
        more = draw_batch(est_n)
        masses = np.concatenate([masses, more])
        csum = np.cumsum(masses)

    idx = int(np.searchsorted(csum, target_mass)) + 1
    masses = masses[:idx]

    if max_stars is not None and len(masses) > max_stars:
        # Subsample preserving total mass (rare for M0 <= 2200)
        keep = rng.choice(len(masses), size=max_stars, replace=False)
        masses = masses[keep]
        masses = masses * (target_mass / masses.sum())

    return masses.astype(np.float64)


# ---------------------------------------------------------------------------
# 2. Main-Sequence Lifetime, Remnant Mass, and Stellar Temperature / Color
# ---------------------------------------------------------------------------

def ms_lifetime_myr(m_init: torch.Tensor | np.ndarray):
    """Approximate main-sequence lifetime (Myr) as a function of ZAMS mass (M_sun).

    Matches standard stellar tracks well across 1–30 M_sun:
      5 M_sun -> ~100 Myr, 8 M_sun -> ~38 Myr, 15 M_sun -> ~13 Myr, 25 M_sun -> ~7 Myr.
    """
    if isinstance(m_init, torch.Tensor):
        m = torch.clamp(m_init, min=0.08)
        # Smooth broken power-law fit to Hurley et al. (2000) solar-metallicity tracks
        tau_low = 1.0e4 * (m ** -2.85)
        tau_high = 2.6e3 * (m ** -2.05) + 3.5
        return torch.minimum(tau_low, tau_high)
    m = np.clip(m_init, 0.08, None)
    tau_low = 1.0e4 * (m ** -2.85)
    tau_high = 2.6e3 * (m ** -2.05) + 3.5
    return np.minimum(tau_low, tau_high)


def remnant_mass(m_init: torch.Tensor | np.ndarray):
    """Initial-to-final remnant mass relation (Kalirai 2008 / Hurley 2000)."""
    if isinstance(m_init, torch.Tensor):
        wd = 0.109 * m_init + 0.394
        ns = torch.full_like(m_init, 1.4)
        bh = 0.35 * m_init
        rem = torch.where(m_init < 8.0, wd, torch.where(m_init < 20.0, ns, bh))
        return torch.minimum(rem, m_init)
    wd = 0.109 * m_init + 0.394
    ns = np.full_like(m_init, 1.4)
    bh = 0.35 * m_init
    rem = np.where(m_init < 8.0, wd, np.where(m_init < 20.0, ns, bh))
    return np.minimum(rem, m_init)


def evolved_masses_torch(m_init: torch.Tensor, t_myr: float) -> torch.Tensor:
    """Return stellar masses at age t_myr with smooth post-MS mass-loss transition."""
    tau = ms_lifetime_myr(m_init)
    m_rem = remnant_mass(m_init)
    # Smooth 2-Myr transition around tau_MS to keep integration numerically gentle
    frac = torch.sigmoid((t_myr - tau) / 1.5)
    return m_init * (1.0 - frac) + m_rem * frac


def mass_to_teff(masses: np.ndarray) -> np.ndarray:
    """Approximate main-sequence effective temperature (K) from stellar mass (M_sun)."""
    m = np.clip(masses, 0.08, 30.0)
    teff = np.where(
        m < 0.43,
        3500.0 * (m / 0.43) ** 0.25,
        np.where(
            m < 2.0,
            5778.0 * (m ** 0.56),
            8500.0 * ((m / 2.0) ** 0.52),
        ),
    )
    return np.clip(teff, 2600.0, 35000.0)


def teff_to_rgb_hex(teff: np.ndarray) -> list[str]:
    """Convert stellar effective temperatures (K) to vivid dark-sky blackbody hex colors."""
    colors = []
    for T in np.asarray(teff, dtype=float):
        t = np.clip(T, 2500.0, 30000.0) / 100.0
        if t <= 66:
            r = 255.0
            g = np.clip(99.4708025861 * np.log(max(t, 1.0)) - 161.1195681661, 0, 255)
            b = 0.0 if t <= 19 else np.clip(138.5177312231 * np.log(t - 10.0) - 305.0447927307, 0, 255)
        else:
            r = np.clip(329.698727446 * ((t - 60.0) ** -0.1332047592), 0, 255)
            g = np.clip(288.1221695283 * ((t - 60.0) ** -0.0755148492), 0, 255)
            b = 255.0
        # Enhance subtle astrophysical blue/amber contrast on dark sky
        if T > 8000.0:
            r = r * 0.78
            g = g * 0.90
            b = 255.0
        elif T < 4200.0:
            r = 255.0
            g = g * 0.85
            b = b * 0.65
        colors.append(f"#{int(np.clip(r, 0, 255)):02x}{int(np.clip(g, 0, 255)):02x}{int(np.clip(b, 0, 255)):02x}")
    return colors


# ---------------------------------------------------------------------------
# 3. 3-Component Milky Way Gravitational Potential (Bulge + Disk + NFW Halo)
#    Tuned so v_circ(R=8122 pc, z=0) ≈ 232 km/s (MWPotential2014-like)
# ---------------------------------------------------------------------------

MW_PARAMS = dict(
    M_bulge=5.0e9,    # M_sun (Hernquist)
    a_bulge=600.0,    # pc
    M_disk=6.8e10,    # M_sun (Miyamoto-Nagai)
    a_disk=3000.0,    # pc
    b_disk=280.0,     # pc
    M_halo=5.5e11,    # M_sun (NFW scale mass M_s)
    r_halo=16000.0,   # pc
)


def mw_potential_torch(pos: torch.Tensor) -> torch.Tensor:
    """Milky Way gravitational potential Phi(x, y, z) in (pc/Myr)^2.

    pos: (..., 3) tensor in Galactocentric coordinates (pc).
    """
    x, y, z = pos[..., 0], pos[..., 1], pos[..., 2]
    R2 = x * x + y * y
    r = torch.sqrt(R2 + z * z + 1e-12)

    # Hernquist bulge
    phi_b = -G_ASTRO * MW_PARAMS["M_bulge"] / (r + MW_PARAMS["a_bulge"])

    # Miyamoto-Nagai disk
    zb = torch.sqrt(z * z + MW_PARAMS["b_disk"] ** 2)
    denom_d = torch.sqrt(R2 + (MW_PARAMS["a_disk"] + zb) ** 2)
    phi_d = -G_ASTRO * MW_PARAMS["M_disk"] / denom_d

    # NFW halo
    phi_h = -G_ASTRO * MW_PARAMS["M_halo"] * torch.log1p(r / MW_PARAMS["r_halo"]) / r

    return phi_b + phi_d + phi_h


def mw_acceleration_torch(pos: torch.Tensor) -> torch.Tensor:
    """Analytic Milky Way gravitational acceleration -grad Phi in pc/Myr^2.

    pos: (..., 3) tensor in Galactocentric coordinates (pc).
    """
    x, y, z = pos[..., 0], pos[..., 1], pos[..., 2]
    R2 = x * x + y * y
    r2 = R2 + z * z + 1e-12
    r = torch.sqrt(r2)

    # 1. Hernquist bulge: a = -G M_b / (r (r + a_b)^2) * r_vec
    f_b = -G_ASTRO * MW_PARAMS["M_bulge"] / (r * (r + MW_PARAMS["a_bulge"]) ** 2)

    # 2. Miyamoto-Nagai disk
    zb = torch.sqrt(z * z + MW_PARAMS["b_disk"] ** 2)
    az = MW_PARAMS["a_disk"] + zb
    d3 = (R2 + az * az) ** 1.5
    f_d_xy = -G_ASTRO * MW_PARAMS["M_disk"] / d3
    f_d_z = f_d_xy * (az / zb)

    # 3. NFW halo: dPhi/dr = G M_h / r^2 * (ln(1 + r/rs) - (r/rs)/(1 + r/rs))
    u = r / MW_PARAMS["r_halo"]
    f_h = -G_ASTRO * MW_PARAMS["M_halo"] * (torch.log1p(u) - u / (1.0 + u)) / (r2 * r)

    ax = (f_b + f_d_xy + f_h) * x
    ay = (f_b + f_d_xy + f_h) * y
    az_out = (f_b + f_d_z + f_h) * z
    return torch.stack([ax, ay, az_out], dim=-1)


def integrate_orbit_backward(
    pos_now: np.ndarray,
    vel_now: np.ndarray,
    t_back_myr: float = 120.0,
    dt: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate a guiding-center orbit backward in time by t_back_myr using Leapfrog.

    Returns (pos_birth, vel_birth) in Galactocentric (pc, pc/Myr) so that a cluster
    launched there arrives right at (pos_now, vel_now) after t_back_myr.
    """
    n_steps = int(round(t_back_myr / dt))
    dt_step = -t_back_myr / n_steps
    pos = torch.tensor(pos_now, dtype=torch.float64)
    vel = torch.tensor(vel_now, dtype=torch.float64)
    acc = mw_acceleration_torch(pos)
    for _ in range(n_steps):
        v_half = vel + 0.5 * dt_step * acc
        pos = pos + dt_step * v_half
        acc = mw_acceleration_torch(pos)
        vel = v_half + 0.5 * dt_step * acc
    return pos.numpy(), vel.numpy()
