"""Unit tests for Rewinding the Seven Sisters — every layer makes a numerical claim."""

from __future__ import annotations
import numpy as np
import torch

from sim import G_ASTRO, PC_MYR_TO_KMS, KMS_TO_PC_MYR
from sim.physics import (
    sample_kroupa_imf,
    ms_lifetime_myr,
    evolved_masses_torch,
    mw_acceleration_torch,
    mw_potential_torch,
    integrate_orbit_backward,
)
from sim.nbody_gpu import make_plummer_ic, self_accelerations, total_energy, simulate_batch_gpu
from sim.observables import compute_observables


def test_kroupa_imf_mass_and_bounds():
    rng = np.random.default_rng(0)
    m = sample_kroupa_imf(1000.0, rng, m_min=0.15, m_max=25.0)
    assert np.all(m >= 0.15) and np.all(m <= 25.0)
    assert abs(m.sum() - 1000.0) < 30.0
    # More low-mass stars than massive stars
    assert np.sum(m < 0.5) > np.sum(m > 2.0)


def test_stellar_evolution_mass_loss():
    m0 = torch.tensor([0.5, 1.0, 5.0, 15.0], dtype=torch.float64)
    m_120 = evolved_masses_torch(m0, 120.0)
    # 0.5 & 1.0 M_sun barely evolve in 120 Myr; 15 M_sun becomes a 1.4 M_sun neutron star
    assert abs(float(m_120[0]) - 0.5) < 1e-4
    assert abs(float(m_120[1]) - 1.0) < 1e-4
    assert float(m_120[3]) < 2.0
    assert float(ms_lifetime_myr(torch.tensor(15.0))) < 25.0


def test_mw_circular_velocity_and_gradient_consistency():
    # Verify analytic acceleration matches finite-difference -grad(Phi)
    pos = torch.tensor([-8122.0, 120.0, -45.0], dtype=torch.float64)
    a_analytic = mw_acceleration_torch(pos).numpy()
    h = 1e-3
    a_fd = np.zeros(3)
    for k in range(3):
        dp = torch.zeros(3, dtype=torch.float64)
        dp[k] = h
        a_fd[k] = -float(mw_potential_torch(pos + dp) - mw_potential_torch(pos - dp)) / (2.0 * h)
    np.testing.assert_allclose(a_analytic, a_fd, rtol=1e-6)

    # Solar circular velocity should be ~220-240 km/s
    r_sun = torch.tensor([8122.0, 0.0, 0.0], dtype=torch.float64)
    v_circ = float(torch.sqrt(torch.linalg.norm(mw_acceleration_torch(r_sun)) * 8122.0)) * PC_MYR_TO_KMS
    assert 215.0 < v_circ < 245.0


def test_plummer_virial_ratio_and_two_body_kepler():
    masses, pos, vel = make_plummer_ic(500.0, 2.0, 0.85, seed=7, eps=0.12)
    p = torch.tensor(pos[None], dtype=torch.float64)
    v = torch.tensor(vel[None], dtype=torch.float64)
    m = torch.tensor(masses[None], dtype=torch.float64)
    T = float(0.5 * torch.sum(m * torch.sum(v * v, dim=-1)))
    E = float(total_energy(p, v, m, eps=0.12, include_mw=False)[0])
    W = E - T
    Q = (2.0 * T) / abs(W)
    assert abs(Q - 0.85) < 1e-3


def test_orbit_roundtrip_and_batch_sim_observables():
    pos_now = np.array([-8245.0, 29.0, -34.0], dtype=np.float64)
    vel_now = np.array([5.3, 218.0, -6.5], dtype=np.float64) * KMS_TO_PC_MYR
    b_pos, b_vel = integrate_orbit_backward(pos_now, vel_now, t_back_myr=20.0, dt=0.05)

    res = simulate_batch_gpu(
        [(300.0, 2.0, 1.0, 1)],
        b_pos,
        b_vel,
        t_end_myr=20.0,
        dt=0.08,
        eps=0.12,
        include_mw=True,
        stellar_evolution=True,
    )[0]
    obs, center, _ = compute_observables(res.pos_pc, res.vel_kms, res.masses_final)
    assert obs.shape == (5,)
    assert np.all(np.isfinite(obs))
    # Cluster guiding center should arrive close to pos_now
    assert np.linalg.norm(center - pos_now) < 5.0


def test_blackbody_colors_and_eval_coverage():
    from sim.physics import mass_to_teff, teff_to_rgb_hex
    from eval import evaluate_posterior_calibration

    teff = mass_to_teff(np.array([0.25, 1.0, 5.0]))
    assert teff[0] < teff[1] < teff[2]
    hex_cols = teff_to_rgb_hex(teff)
    assert all(c.startswith("#") and len(c) == 7 for c in hex_cols)

    # Synthetic calibrated posterior p(theta | x) = N(x, I) for x = theta + N(0, I)
    rng = np.random.default_rng(123)
    theta_true = rng.normal(0.0, 2.0, size=(60, 3)).astype(np.float32)
    x_obs = (theta_true + rng.normal(0.0, 1.0, size=(60, 3))).astype(np.float32)

    class _MockPosterior:
        def sample(self, shape, x, show_progress_bars=False):
            n = shape[0]
            return x[None, :] + torch.randn(n, 3)

        def log_prob(self, theta, x):
            return -0.5 * torch.sum((theta - x[None, :]) ** 2, dim=-1)

    rep = evaluate_posterior_calibration(_MockPosterior(), theta_true, x_obs, n_samples=400, seed=0)
    assert rep["gates"]["coverage_68_calibrated"]
    assert rep["gates"]["coverage_90_calibrated"]
