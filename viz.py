"""Cinematic, human-connecting visualizations for Rewinding the Seven Sisters.

Produces:
  1. outputs/figures/gaia_pleiades_portrait.png   - Real Gaia DR3 sky + HR diagram
  2. outputs/figures/sbi_calibration.png          - Held-out recovery & SBC calibration
  3. outputs/figures/pleiades_birth_posterior.png - Inferred birth conditions + PPC check
  4. outputs/figures/pleiades_3d_flythrough.html  - Interactive 3D WebGL Gaia vs Sim twin
  5. outputs/figures/pleiades_rewind_evolution.gif - 120 Myr dark-sky evolution movie
"""

from __future__ import annotations
from pathlib import Path
import io
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import imageio.v2 as imageio
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from sim.physics import mass_to_teff, teff_to_rgb_hex
from sim.observables import SUMMARY_NAMES, SUMMARY_LABELS
from eval import PARAM_NAMES, PARAM_LABELS

BG = "#060913"
PANEL = "#0B1120"
GRID = "#1E293B"
TEXT = "#F1F5F9"
MUTED = "#94A3B8"
ACCENT = "#38BDF8"
GOLD = "#FBBF24"
CORAL = "#FB7185"
MINT = "#34D399"


def _style_dark_ax(ax):
    ax.set_facecolor(PANEL)
    ax.tick_params(colors=MUTED, labelsize=9)
    for spine in ax.spines.values():
        spine.set_color(GRID)
        spine.set_linewidth(0.8)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.title.set_color(TEXT)


def _star_glow_scatter(ax, x, y, masses, teff, size_scale=1.0, alpha_core=0.92):
    """Render physically colored stars with soft dark-sky glow halos."""
    colors = teff_to_rgb_hex(teff)
    sizes = (6.0 + 22.0 * np.clip(masses, 0.15, 7.0) ** 1.25) * size_scale
    # Soft outer glow
    ax.scatter(x, y, s=sizes * 4.5, c=colors, alpha=0.14, linewidths=0, zorder=2)
    ax.scatter(x, y, s=sizes * 1.9, c=colors, alpha=0.30, linewidths=0, zorder=3)
    # Bright core
    ax.scatter(x, y, s=sizes * 0.7, c=colors, alpha=alpha_core, linewidths=0, zorder=4)


def make_gaia_portrait(gaia_npz: Path, out_png: Path) -> Path:
    """Two-panel dark-sky portrait of the real Gaia DR3 Pleiades: spatial + HR diagram."""
    g = np.load(gaia_npz)
    pos = g["pos_pc"] - g["center_pc"][None, :]
    masses = g["masses_msun"]
    teff = g["teff_k"]
    bprp = g["bp_rp"]
    g_mag = g["g_mag"]
    dist = np.linalg.norm(g["pos_pc"] - g["sun_pos_pc"][None, :], axis=1)
    M_G = g_mag - 5.0 * np.log10(np.clip(dist, 1.0, None)) + 5.0 - 0.12

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 6.2), facecolor=BG)
    fig.subplots_adjust(wspace=0.22, top=0.84, bottom=0.12, left=0.07, right=0.97)

    # Panel 1: Galactocentric X-Y map
    _style_dark_ax(ax1)
    _star_glow_scatter(ax1, pos[:, 0], pos[:, 1], masses, teff, size_scale=0.95)
    core_circle = Circle((0, 0), 12.0, fill=False, ec=ACCENT, ls="--", lw=1.1, alpha=0.65, zorder=5)
    ax1.add_patch(core_circle)
    ax1.text(0, 13.0, "12 pc core", color=ACCENT, ha="center", fontsize=8.5, alpha=0.85)
    ax1.text(22.0, -30.5, "Galactic Center", color=GOLD, fontsize=8.5, ha="right", va="center")
    ax1.annotate(
        "",
        xy=(32.5, -30.5), xytext=(23.5, -30.5),
        arrowprops=dict(arrowstyle="->", color=GOLD, lw=1.4),
    )
    ax1.set_xlim(-35, 35)
    ax1.set_ylim(-35, 35)
    ax1.set_aspect("equal")
    ax1.set_xlabel("Galactocentric ΔX (pc)")
    ax1.set_ylabel("Galactocentric ΔY (pc)")
    ax1.set_title(f"3D Spatial Map ({len(masses)} Real Gaia DR3 Members)", fontsize=11.5, pad=10)
    ax1.grid(color=GRID, alpha=0.35, lw=0.5)

    # Panel 2: Gaia Color-Magnitude (HR) Diagram
    _style_dark_ax(ax2)
    _star_glow_scatter(ax2, bprp, M_G, masses, teff, size_scale=0.9)
    ax2.invert_yaxis()
    ax2.set_xlabel(r"Gaia Color $G_{\mathrm{BP}} - G_{\mathrm{RP}}$  (Blue Hot  ←   →  Red Cool)")
    ax2.set_ylabel(r"Absolute Magnitude $M_G$  (Brighter ↑)")
    ax2.set_title("Hertzsprung–Russell Diagram (The Seven Sisters at 120 Myr)", fontsize=11.5, pad=10)
    ax2.grid(color=GRID, alpha=0.35, lw=0.5)
    ax2.annotate(
        "Hot blue-white B-stars\n(Alcyone, Electra, Maia...)",
        xy=(0.05, 0.2), xytext=(1.15, 0.6),
        color="#93C5FD", fontsize=8.8, va="center",
        arrowprops=dict(arrowstyle="->", color="#93C5FD", lw=1.0, alpha=0.8),
    )
    ax2.annotate(
        "Cool orange-red M-dwarfs\n(low-mass main sequence)",
        xy=(3.1, 11.1), xytext=(0.45, 11.4),
        color="#FCA5A5", fontsize=8.8, va="center",
        arrowprops=dict(arrowstyle="->", color="#FCA5A5", lw=1.0, alpha=0.8),
    )

    fig.suptitle(
        "The Real Pleiades Tonight — Live ESA Gaia DR3 Observation",
        color=TEXT, fontsize=15, fontweight="bold", y=0.95,
    )
    fig.text(
        0.5, 0.895,
        "Colored by real stellar surface temperature  •  Faint stars outside 12 pc trace Milky Way tidal stripping",
        color=MUTED, ha="center", fontsize=10,
    )
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, facecolor=BG)
    plt.close(fig)
    return out_png


def make_calibration_figure(eval_report: dict, out_png: Path) -> Path:
    """2x3 dark-sky calibration figure: held-out recovery (top) + SBC CDF (bottom)."""
    arr = eval_report["arrays"]
    t_true = np.asarray(arr["theta_true"])
    t_med = np.asarray(arr["theta_median"])
    q16 = np.asarray(arr["q16"])
    q84 = np.asarray(arr["q84"])
    ranks = np.asarray(arr["pit_ranks"])

    fig, axes = plt.subplots(2, 3, figsize=(14, 8.2), facecolor=BG)
    fig.subplots_adjust(hspace=0.34, wspace=0.26, top=0.85, bottom=0.09, left=0.06, right=0.97)

    for j in range(3):
        ax = axes[0, j]
        _style_dark_ax(ax)
        lo = min(t_true[:, j].min(), q16[:, j].min())
        hi = max(t_true[:, j].max(), q84[:, j].max())
        ax.plot([lo, hi], [lo, hi], "--", color=MUTED, lw=1.0, alpha=0.8, label="Perfect recovery")
        yerr = np.vstack([np.maximum(0, t_med[:, j] - q16[:, j]), np.maximum(0, q84[:, j] - t_med[:, j])])
        ax.errorbar(
            t_true[:, j], t_med[:, j], yerr=yerr,
            fmt="o", ms=4.5, color=ACCENT, ecolor=ACCENT, elinewidth=1.0, alpha=0.75, capsize=0,
        )
        c68 = eval_report["coverage_68"][PARAM_NAMES[j]]
        c90 = eval_report["coverage_90"][PARAM_NAMES[j]]
        r2 = eval_report["median_r2"][PARAM_NAMES[j]]
        ax.text(
            0.04, 0.94,
            f"68% cov: {c68*100:.0f}%\n90% cov: {c90*100:.0f}%\nR²: {r2:.2f}",
            transform=ax.transAxes, va="top", fontsize=8.5, color=TEXT,
            bbox=dict(boxstyle="round,pad=0.35", fc=BG, ec=GRID, alpha=0.9),
        )
        ax.set_xlabel(f"True {PARAM_LABELS[j]}")
        ax.set_ylabel("Inferred Median ± 68%")
        ax.set_title(PARAM_LABELS[j], fontsize=10.5)
        ax.grid(color=GRID, alpha=0.35, lw=0.5)

        # Bottom row: SBC rank ECDF vs Uniform[0, 1]
        ax_s = axes[1, j]
        _style_dark_ax(ax_s)
        u_grid = np.linspace(0, 1, 100)
        # Approximate 95% binomial band around ideal diagonal for n_test
        n_te = len(ranks)
        band = 1.96 * np.sqrt(u_grid * (1.0 - u_grid) / max(n_te, 1))
        ax_s.fill_between(u_grid, np.clip(u_grid - band, 0, 1), np.clip(u_grid + band, 0, 1),
                          color=MINT, alpha=0.18, label="95% ideal band")
        ax_s.plot([0, 1], [0, 1], "--", color=MINT, lw=1.1, label="Ideal calibration")
        r_sorted = np.sort(ranks[:, j])
        ecdf = np.arange(1, n_te + 1) / n_te
        ax_s.step(r_sorted, ecdf, where="post", color=GOLD, lw=2.0, label="Empirical SBC")
        ax_s.set_xlim(0, 1)
        ax_s.set_ylim(0, 1)
        ax_s.set_xlabel("Posterior Rank Percentile")
        ax_s.set_ylabel("Empirical CDF")
        if j == 0:
            ax_s.legend(loc="lower right", fontsize=8, facecolor=BG, edgecolor=GRID, labelcolor=TEXT)
        ax_s.grid(color=GRID, alpha=0.35, lw=0.5)

    model_name = eval_report.get("selected_model", "SBI Flow")
    fig.suptitle(
        f"Can We Trust the AI Before Looking at Real Stars? — Locked Calibration ({model_name})",
        color=TEXT, fontsize=14, fontweight="bold", y=0.95,
    )
    fig.text(
        0.5, 0.895,
        f"Tested blind on {eval_report['n_test']} held-out simulated clusters  •  Well-calibrated posteriors hug the green diagonal",
        color=MUTED, ha="center", fontsize=9.8,
    )
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, facecolor=BG)
    plt.close(fig)
    return out_png


def make_birth_posterior_figure(
    samples: np.ndarray,
    gaia_obs: np.ndarray,
    ppc_obs: np.ndarray,
    out_png: Path,
) -> Path:
    """Dark-sky 3x3 posterior corner plot + Posterior Predictive Check inset."""
    fig = plt.figure(figsize=(14.4, 9.2), facecolor=BG)
    gs_left = fig.add_gridspec(3, 3, hspace=0.14, wspace=0.14, top=0.84, bottom=0.09, left=0.06, right=0.61)
    gs_right = fig.add_gridspec(1, 1, top=0.84, bottom=0.09, left=0.71, right=0.98)

    med = np.median(samples, axis=0)
    q16 = np.quantile(samples, 0.16, axis=0)
    q84 = np.quantile(samples, 0.84, axis=0)

    for i in range(3):
        for j in range(3):
            if j > i:
                continue
            ax = fig.add_subplot(gs_left[i, j])
            _style_dark_ax(ax)
            if i == j:
                ax.hist(samples[:, i], bins=36, density=True, color=ACCENT, alpha=0.55, edgecolor=ACCENT, lw=0.6)
                ax.axvline(med[i], color=GOLD, lw=1.8)
                ax.axvline(q16[i], color=GOLD, lw=1.0, ls="--", alpha=0.8)
                ax.axvline(q84[i], color=GOLD, lw=1.0, ls="--", alpha=0.8)
                ax.set_yticks([])
                ax.set_title(
                    f"{med[i]:.2f} (+{q84[i]-med[i]:.2f} / -{med[i]-q16[i]:.2f})"
                    if i > 0 else f"{med[i]:.0f} (+{q84[i]-med[i]:.0f} / -{med[i]-q16[i]:.0f}) M☉",
                    fontsize=9.5, color=GOLD, pad=6,
                )
            else:
                ax.hist2d(samples[:, j], samples[:, i], bins=34, cmap="magma")
                ax.scatter([med[j]], [med[i]], s=45, c=GOLD, marker="*", zorder=6)
            if i == 2:
                ax.set_xlabel(PARAM_LABELS[j], fontsize=9)
            else:
                ax.set_xticklabels([])
            if j == 0 and i > 0:
                ax.set_ylabel(PARAM_LABELS[i], fontsize=9)
            elif j > 0:
                ax.set_yticklabels([])

    # Right column: Posterior Predictive Check (5 observables standardized)
    ax_ppc = fig.add_subplot(gs_right[0, 0])
    _style_dark_ax(ax_ppc)
    ppc_ok = ppc_obs[np.all(np.isfinite(ppc_obs), axis=1)]
    y_pos = np.arange(len(SUMMARY_NAMES))
    short_labels = ["Core Mass\nlog10(M)", "Half-Mass\nRadius r50", "Concentration\nr90 / r50",
                    "Velocity Disp.\nσv (km/s)", "Tidal Tail\nFraction"]

    # Normalize each row by PPC std so all 5 observables plot cleanly on one z-score axis
    ppc_med = np.median(ppc_ok, axis=0)
    ppc_std = np.std(ppc_ok, axis=0) + 1e-6
    z_ppc = (ppc_ok - ppc_med[None, :]) / ppc_std[None, :]
    z_gaia = (gaia_obs - ppc_med) / ppc_std

    ax_ppc.axvspan(-1, 1, color=ACCENT, alpha=0.14, label="±1σ Posterior Predictive")
    ax_ppc.axvspan(-2, 2, color=ACCENT, alpha=0.07, label="±2σ Posterior Predictive")
    ax_ppc.axvline(0, color=MUTED, ls=":", lw=1.0)
    for k in range(len(SUMMARY_NAMES)):
        jitter = np.random.default_rng(k).uniform(-0.18, 0.18, size=len(z_ppc))
        ax_ppc.scatter(z_ppc[:, k], k + jitter, s=26, c=ACCENT, alpha=0.65, linewidths=0)
        ax_ppc.scatter([z_gaia[k]], [k], s=140, c=CORAL, marker="*", edgecolor=TEXT, lw=0.6, zorder=8,
                       label="Real Gaia DR3 Pleiades" if k == 0 else None)
        ax_ppc.text(
            4.25, k,
            f"Gaia: {gaia_obs[k]:.2f}\nSim:  {ppc_med[k]:.2f}",
            va="center", ha="left", fontsize=8.0, color=TEXT,
        )

    ax_ppc.set_yticks(y_pos)
    ax_ppc.set_yticklabels(short_labels, color=TEXT, fontsize=9)
    ax_ppc.invert_yaxis()
    ax_ppc.set_xlim(-3.2, 6.4)
    ax_ppc.set_xlabel("Standardized Residual (z-score vs. Re-simulated Twins)")
    ax_ppc.set_title("Reality Check:\nDo Re-Simulated Twins Match Gaia?", fontsize=10.5, pad=10)
    ax_ppc.legend(loc="lower left", fontsize=8, facecolor=BG, edgecolor=GRID, labelcolor=TEXT)
    ax_ppc.grid(axis="x", color=GRID, alpha=0.35, lw=0.5)

    fig.suptitle(
        f"How the Pleiades Was Born 120 Million Years Ago — Neural Posterior Inference",
        color=TEXT, fontsize=14.5, fontweight="bold", y=0.95,
    )
    fig.text(
        0.5, 0.895,
        f"Inferred birth cluster: M₀ ≈ {med[0]:.0f} M☉  •  r₀ ≈ {med[1]:.2f} pc  •  Q₀ ≈ {med[2]:.2f}  "
        f"(posterior median & 68% credible interval)",
        color=GOLD, ha="center", fontsize=10.5,
    )
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, facecolor=BG)
    plt.close(fig)
    return out_png


def make_3d_flythrough_html(
    gaia_npz: Path,
    twin_pos_pc: np.ndarray,
    twin_masses: np.ndarray,
    twin_center_pc: np.ndarray,
    birth_median: np.ndarray,
    out_html: Path,
) -> Path:
    """Interactive 3D WebGL comparison: Real Gaia DR3 Pleiades vs Best-Fit Rewound Twin."""
    g = np.load(gaia_npz)
    g_pos = g["pos_pc"] - g["center_pc"][None, :]
    g_m = g["masses_msun"]
    g_teff = g["teff_k"]

    s_pos = twin_pos_pc - twin_center_pc[None, :]
    r_sim = np.linalg.norm(s_pos, axis=1)
    keep_s = (r_sim < 35.0) & (twin_masses >= 0.20)
    s_pos = s_pos[keep_s]
    s_m = twin_masses[keep_s]
    s_teff = mass_to_teff(s_m)

    fig = make_subplots(
        rows=1, cols=2,
        specs=[[{"type": "scene"}, {"type": "scene"}]],
        subplot_titles=(
            f"Real Pleiades Tonight (ESA Gaia DR3 • {len(g_m)} stars)",
            f"Best-Fit Rewound Twin at 120 Myr (Born: {birth_median[0]:.0f} M☉, r₀={birth_median[1]:.2f} pc, Q₀={birth_median[2]:.2f})",
        ),
        horizontal_spacing=0.03,
    )

    def add_star_cloud(pos, m, teff, col):
        colors = teff_to_rgb_hex(teff)
        sizes = np.clip(2.4 + 4.8 * (m ** 0.85), 2.5, 16.0)
        r_dist = np.linalg.norm(pos, axis=1)
        hover = [
            f"Mass: {mi:.2f} M☉<br>Temp: {ti:,.0f} K<br>Core dist: {ri:.1f} pc"
            for mi, ti, ri in zip(m, teff, r_dist)
        ]
        # Subtle glow halo trace
        fig.add_trace(
            go.Scatter3d(
                x=pos[:, 0], y=pos[:, 1], z=pos[:, 2],
                mode="markers",
                marker=dict(size=sizes * 2.1, color=colors, opacity=0.18, line=dict(width=0)),
                hoverinfo="skip",
                showlegend=False,
            ),
            row=1, col=col,
        )
        # Bright star core trace
        fig.add_trace(
            go.Scatter3d(
                x=pos[:, 0], y=pos[:, 1], z=pos[:, 2],
                mode="markers",
                marker=dict(size=sizes, color=colors, opacity=0.92, line=dict(width=0)),
                text=hover,
                hovertemplate="%{text}<extra></extra>",
                showlegend=False,
            ),
            row=1, col=col,
        )

    add_star_cloud(g_pos, g_m, g_teff, col=1)
    add_star_cloud(s_pos, s_m, s_teff, col=2)

    scene_cfg = dict(
        bgcolor=BG,
        xaxis=dict(title="ΔX (pc)", range=[-35, 35], backgroundcolor=BG, gridcolor=GRID, zerolinecolor=GRID, color=MUTED),
        yaxis=dict(title="ΔY (pc)", range=[-35, 35], backgroundcolor=BG, gridcolor=GRID, zerolinecolor=GRID, color=MUTED),
        zaxis=dict(title="ΔZ (pc)", range=[-35, 35], backgroundcolor=BG, gridcolor=GRID, zerolinecolor=GRID, color=MUTED),
        aspectmode="cube",
        camera=dict(eye=dict(x=1.35, y=1.35, z=0.85)),
    )
    fig.update_layout(
        title=dict(
            text="<b>Rewinding the Seven Sisters</b> — Interactive 3D Fly-Through (Drag to Rotate, Scroll to Zoom)",
            x=0.5, font=dict(size=18, color=TEXT),
        ),
        paper_bgcolor=BG,
        font=dict(color=TEXT, family="Inter, Segoe UI, sans-serif"),
        scene=scene_cfg,
        scene2=scene_cfg,
        margin=dict(l=10, r=10, t=75, b=15),
        height=720,
    )
    for ann in fig.layout.annotations:
        ann.font.color = ACCENT
        ann.font.size = 13

    out_html = Path(out_html)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out_html), include_plotlyjs="cdn")
    return out_html


def make_rewind_animation(
    history: dict,
    gaia_npz: Path,
    birth_median: np.ndarray,
    out_gif: Path,
) -> Path:
    """Cinematic dark-sky GIF showing 120 Myr evolution + final comparison vs real Gaia DR3."""
    times = history["times_myr"]
    pos_h = history["pos_pc"]       # (T, N, 3)
    mass_h = history["masses_msun"] # (T, N)

    g = np.load(gaia_npz)
    g_pos = g["pos_pc"] - g["center_pc"][None, :]
    g_m = g["masses_msun"]
    g_teff = g["teff_k"]

    frames = []
    # Precompute cluster guiding center at each frame via iterative median
    for idx in range(len(times)):
        t = times[idx]
        p = pos_h[idx]
        m = mass_h[idx]
        # Density center of current snapshot
        c = np.median(p, axis=0)
        for rad in (25.0, 12.0, 6.0):
            d = np.linalg.norm(p - c, axis=1)
            mk = d < rad
            if np.sum(mk) >= 15:
                c = np.average(p[mk], axis=0, weights=m[mk])
        rel = p - c[None, :]
        r = np.linalg.norm(rel, axis=1)
        vis = (m >= 0.20) & (r < 42.0)

        teff = mass_to_teff(m[vis])
        m_core = float(np.sum(m[(m >= 0.25) & (r < 12.0)]))
        r_core = r[(m >= 0.25) & (r < 12.0)]
        r50 = float(np.median(r_core)) if len(r_core) > 5 else 0.0

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 5.4), facecolor=BG)
        fig.subplots_adjust(wspace=0.14, top=0.83, bottom=0.11, left=0.06, right=0.97)

        # Left: Evolving Rewound Simulation
        _style_dark_ax(ax1)
        _star_glow_scatter(ax1, rel[vis, 0], rel[vis, 1], m[vis], teff, size_scale=0.85)
        ax1.add_patch(Circle((0, 0), 12.0, fill=False, ec=ACCENT, ls="--", lw=0.9, alpha=0.55))
        ax1.set_xlim(-35, 35)
        ax1.set_ylim(-35, 35)
        ax1.set_aspect("equal")
        ax1.set_xlabel("ΔX (pc)")
        ax1.set_ylabel("ΔY (pc)")
        ax1.set_title(f"Inferred Pleiades Twin  |  Age = {t:5.1f} Myr", fontsize=11, color=GOLD)
        ax1.text(
            0.03, 0.96,
            f"Birth: M₀={birth_median[0]:.0f} M☉, r₀={birth_median[1]:.2f} pc, Q₀={birth_median[2]:.2f}\n"
            f"Now:   M_core={m_core:.0f} M☉  •  r₅₀={r50:.2f} pc",
            transform=ax1.transAxes, va="top", fontsize=8.3, color=TEXT,
            bbox=dict(boxstyle="round,pad=0.35", fc=BG, ec=GRID, alpha=0.85),
        )
        ax1.grid(color=GRID, alpha=0.25, lw=0.5)

        # Right: Real Gaia DR3 target (static reference so you watch the sim converge onto reality!)
        _style_dark_ax(ax2)
        _star_glow_scatter(ax2, g_pos[:, 0], g_pos[:, 1], g_m, g_teff, size_scale=0.85)
        ax2.add_patch(Circle((0, 0), 12.0, fill=False, ec=CORAL, ls="--", lw=0.9, alpha=0.55))
        ax2.set_xlim(-35, 35)
        ax2.set_ylim(-35, 35)
        ax2.set_aspect("equal")
        ax2.set_xlabel("ΔX (pc)")
        ax2.set_yticklabels([])
        ax2.set_title("Real Pleiades Tonight (ESA Gaia DR3 • 120 Myr)", fontsize=11, color=CORAL)
        ax2.grid(color=GRID, alpha=0.25, lw=0.5)

        fig.suptitle(
            "Rewinding the Seven Sisters: 120 Million Years in the Milky Way",
            color=TEXT, fontsize=13.5, fontweight="bold", y=0.95,
        )
        fig.text(
            0.5, 0.885,
            "Watch Milky Way gravity & stellar evolution sculpt our inferred birth cluster into today's Pleiades",
            color=MUTED, ha="center", fontsize=9.2,
        )

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=120, facecolor=BG)
        plt.close(fig)
        buf.seek(0)
        frames.append(imageio.imread(buf))

    # Hold final comparison frame longer so viewer can admire the match
    durations = [0.09] * len(frames)
    durations[0] = 0.7
    durations[-1] = 2.4

    out_gif = Path(out_gif)
    out_gif.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(out_gif, frames, duration=durations, loop=0)
    return out_gif
