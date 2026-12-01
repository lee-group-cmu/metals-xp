"""
Paper figures built from {data_dir}/catalog_glance_aggregates.npz (script/aggregate_catalog_glance.py):

  catalog_at_a_glance.png          Fig. 1: Kiel density, median [M/H], median 68% [M/H] CI width, width vs G
  quality_flags_at_a_glance.png    Fig. 2: Galactic Mollweide maps of the fraction of stars carrying selected flags
  residuals_vs_g.png               Fig. 4: residual densities vs G against GSP-Spec and Andrae et al. (2023)

Each is written as .png and .pdf (metalsxp.style) to {1d_assets_dir}/figures/paper_ready/.
Summary numbers quoted in the paper are printed to stdout.
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from metalsxp.paths import get_paths  # noqa: E402
from metalsxp.sky import to_plot_grid  # noqa: E402
from metalsxp.style import use_paper_style  # noqa: E402

PATHS = get_paths(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.environ.get('FIG_DIR', f"{PATHS['1d_assets_dir']}/figures/paper_ready")
os.makedirs(FIG_DIR, exist_ok=True)
D = np.load(f"{PATHS['data_dir']}/catalog_glance_aggregates.npz")

use_paper_style('white')
plt.rcParams.update({'font.size': 12, 'axes.labelsize': 13, 'axes.titlesize': 13, 'xtick.labelsize': 11,
                     'ytick.labelsize': 11, 'legend.fontsize': 11})

MIN_KIEL = 10      # Kiel cells with fewer clean stars are left blank in the median panels
MIN_GBIN = 1000    # G bins with fewer stars get no median / quantile curve
G_MAX = 17.65      # DR3 XP publication limit; fainter stars (FAINT_XP) are a sparse, special-list tail
LABEL = {'m_h': r'$[M/H]$', 't_eff': r'$T_\mathrm{eff}$', 'log_g': r'$\log g$'}
UNIT = {'m_h': 'dex', 't_eff': 'K', 'log_g': 'dex'}
SURVEY_TITLE = {'gspspec': 'GSP-Spec', 'andrae': 'Andrae et al. (2023)'}
OURS = 'magenta'
PI_COLOR = 'cornflowerblue'


def centers(e):
    return 0.5 * (e[1:] + e[:-1])


def hist_quantile(h, edges, q):
    """Quantile q of the distribution in each row of `h` (last axis = bins over `edges`), linear within a bin."""
    h = h.astype(float)
    cum = np.cumsum(h, axis=-1)
    tot = cum[..., -1:]
    target = q * tot
    idx = np.clip((cum < target).sum(axis=-1), 0, h.shape[-1] - 1)
    prev = np.take_along_axis(np.concatenate([np.zeros_like(cum[..., :1]), cum[..., :-1]], -1), idx[..., None], -1)[..., 0]
    inbin = np.take_along_axis(h, idx[..., None], -1)[..., 0]
    frac = np.where(inbin > 0, (target[..., 0] - prev) / np.maximum(inbin, 1), 0.5)
    out = edges[idx] + frac * (edges[1] - edges[0])
    return np.where(tot[..., 0] > 0, out, np.nan)


# ---------------------------------------------------------------- Fig. 1
def fig_catalog_at_a_glance():
    te, le = D['teff_edges'], D['logg_edges']
    n = D['kiel_n']                                   # (teff, logg)
    med_mh = hist_quantile(D['kiel_mh_hist'], D['mh_edges'], 0.5)
    med_w = hist_quantile(D['kiel_w68_hist'], D['w_edges'], 0.5)
    sparse = n < MIN_KIEL
    med_mh[sparse] = np.nan
    med_w[sparse] = np.nan

    fig, axes = plt.subplots(2, 2, figsize=(10, 8.2), gridspec_kw={'hspace': 0.32, 'wspace': 0.35})
    (a, b), (c, d) = axes
    pa = a.pcolormesh(te, le, np.where(n > 0, n, np.nan).T, cmap='gray_r', norm=LogNorm(vmin=1), rasterized=True)
    fig.colorbar(pa, ax=a, label='stars per bin')
    pb = b.pcolormesh(te, le, med_mh.T, cmap='plasma', vmin=-1.5, vmax=0.25, rasterized=True)
    fig.colorbar(pb, ax=b, label=r'median $[M/H]$ [dex]', extend='both')
    pc = c.pcolormesh(te, le, med_w.T, cmap='viridis', vmin=0.1, vmax=0.6, rasterized=True)
    fig.colorbar(pc, ax=c, label=r'median 68\% width of $[M/H]$ [dex]', extend='both')
    occupied = np.argwhere(n >= MIN_KIEL)
    t_lo, t_hi = te[occupied[:, 0].min()], te[occupied[:, 0].max() + 1]
    for ax, tag in ((a, '(a)'), (b, '(b)'), (c, '(c)')):
        ax.set_xlim(min(t_hi, 8000), max(t_lo, 3000))
        ax.set_ylim(5.5, -0.5)
        ax.set_xlabel(r'predicted $T_\mathrm{eff}$ [K]')
        ax.set_ylabel(r'predicted $\log g$ [dex]')
        ax.text(0.04, 0.95, tag, transform=ax.transAxes, va='top', fontweight='bold')

    ge, we = D['g_edges'], D['wg_edges']
    h_ci, h_pi = D['g_w68_ci'], D['g_w68_pi']
    pd_ = d.pcolormesh(ge, we, np.where(h_ci > 0, h_ci, np.nan).T, cmap='gray_r', norm=LogNorm(vmin=1),
                       rasterized=True)
    fig.colorbar(pd_, ax=d, label='stars per bin')
    gc = centers(ge)
    for h, col, ls, lab in ((h_ci, OURS, '-', 'confidence (ours)'), (h_pi, PI_COLOR, '--', 'normal prediction')):
        med = hist_quantile(h, we, 0.5)
        ok = (h.sum(axis=1) >= MIN_GBIN) & (ge[1:] <= G_MAX + 1e-9)
        d.plot(gc[ok], med[ok], color=col, ls=ls, lw=2, label=lab)
    d.set_xlim(ge[np.flatnonzero(h_ci.sum(1) >= MIN_GBIN)[0]], G_MAX)
    d.set_ylim(0, 0.9)
    d.set_xlabel(r'$G$ [mag]')
    d.set_ylabel(r'68\% width of $[M/H]$ [dex]')
    d.legend(title='median', loc='upper left', frameon=False)
    d.text(0.96, 0.95, '(d)', transform=d.transAxes, va='top', ha='right', fontweight='bold')
    plt.savefig(f'{FIG_DIR}/catalog_at_a_glance.png', dpi=300, bbox_inches='tight')
    plt.close(fig)

    tot_ci, tot_pi = h_ci.sum(0), h_pi.sum(0)
    print(f"[Fig 1] stars {D['n_stars'][0]:,.0f}; clean (bits 0-2 unset) {D['n_clean'][0]:,.0f} "
          f"({D['n_clean'][0] / D['n_stars'][0]:.1%}); in Kiel range {n.sum():,.0f}")
    print(f"[Fig 1] catalog-wide median 68% [M/H] width: CI {hist_quantile(tot_ci, we, .5):.3f}, "
          f"PI {hist_quantile(tot_pi, we, .5):.3f} dex")
    for g0 in (10, 12, 14, 16, 17):
        i = np.searchsorted(ge, g0 + 1e-9) - 1
        print(f"         G={g0}: CI {hist_quantile(h_ci[i], we, .5):.3f}, PI {hist_quantile(h_pi[i], we, .5):.3f}")


# ---------------------------------------------------------------- Fig. 2
N_L, N_S = int(D['n_l']), int(D['n_s'])
L_EDGES = np.linspace(-np.pi, np.pi, N_L + 1)
B_EDGES = np.arcsin(np.linspace(-1, 1, N_S + 1))


def fig_quality_flags(vertical=False):
    """Fig. 2: flagged fractions on the sky; vertical=True stacks the three maps in one column
    (quality_flags_at_a_glance_vertical)."""
    panels = [('PREDICTED_OOD', r'(a) \texttt{PREDICTED\_OOD}'),
              ('XP_CROWDED_or_LOW_SNR_XP', r'(b) \texttt{XP\_CROWDED} or \texttt{LOW\_SNR\_XP}'),
              ('NO_CATWISE', r'(c) \texttt{NO\_CATWISE}')]
    n = to_plot_grid(D['sky_n'])
    if vertical:
        fig, axes = plt.subplots(3, 1, figsize=(6.2, 10.2), subplot_kw={'projection': 'mollweide'},
                                 gridspec_kw={'hspace': 0.22})
    else:
        fig, axes = plt.subplots(1, 3, figsize=(15, 3.6), subplot_kw={'projection': 'mollweide'},
                                 gridspec_kw={'wspace': 0.08})
    for ax, (key, title) in zip(axes, panels):
        frac = np.where(n >= 5, to_plot_grid(D[f'sky_flag_{key}']) / np.maximum(n, 1), np.nan)
        vmax = min(1.0, np.ceil(np.nanpercentile(frac, 99.5) * 10) / 10)
        pc = ax.pcolormesh(L_EDGES, B_EDGES, np.ma.masked_invalid(frac), cmap='magma_r', vmin=0, vmax=vmax,
                           rasterized=True)
        ax.set_title(title, pad=10)
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.grid(True, alpha=0.3)
        if vertical:
            fig.colorbar(pc, ax=ax, orientation='vertical', shrink=0.8, pad=0.03, label='fraction flagged')
        else:
            fig.colorbar(pc, ax=ax, orientation='horizontal', shrink=0.7, pad=0.06, label='fraction flagged')
            tot = D[f'sky_flag_{key}'].sum()
            print(f"[Fig 2] {key}: {tot:,.0f} stars ({tot / D['n_stars'][0]:.2%})")
    for name, l, b in (('LMC', 280.47, -32.89), ('SMC', 302.80, -44.30)):
        x = -np.radians(l - 360 if l > 180 else l)
        axes[0].annotate(name, xy=(x, np.radians(b)), xytext=(x + 0.55, np.radians(b) + 0.05), fontsize=9,
                         arrowprops=dict(arrowstyle='-', lw=0.6))
    suffix = '_vertical' if vertical else ''
    plt.savefig(f'{FIG_DIR}/quality_flags_at_a_glance{suffix}.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    if vertical:
        return
    names = ['LOW_SNR_XP', 'FLUX_EXCESS', 'FEW_TRANSITS', 'DISJOINT_CI_TEFF', 'DISJOINT_CI_LOGG', 'DISJOINT_CI_MH',
             'PREDICTED_OOD', 'TRAIN_SOURCE', 'XP_CROWDED', 'XP_NOISE_ONLY', 'NON_STELLAR', 'NO_CATWISE',
             'NO_PARALLAX', 'FAINT_XP', 'NOT_EVALUATED']
    for bit, nm in enumerate(names):
        c = D[f'flag_count_{bit}'][0]
        print(f"         bit {bit:2d} {nm:17s} {c:>13,.0f}  {c / D['n_stars'][0]:7.3%}")


# ---------------------------------------------------------------- Fig. 4
YLIM = {'m_h': 0.6, 't_eff': 400, 'log_g': 0.6}


def fig_residuals_vs_g():
    params, surveys = ['m_h', 't_eff', 'log_g'], ['gspspec', 'andrae']
    ge = D['g_edges']
    gc = centers(ge)
    fig, axes = plt.subplots(3, 2, figsize=(7.2, 8.4), sharex=True, gridspec_kw={'hspace': 0.08, 'wspace': 0.08})
    for i, p in enumerate(params):
        re = D[f'res_edges_{p}']
        for j, s in enumerate(surveys):
            ax = axes[i, j]
            h = D[f'res_{s}_{p}']                           # (G, residual)
            colmax = h.max(axis=1, keepdims=True)
            dens = np.where(h > 0, h / np.maximum(colmax, 1), np.nan)
            ax.pcolormesh(ge, re, dens.T, cmap='gray_r', vmin=0, vmax=1, rasterized=True)
            ok = (h.sum(axis=1) >= MIN_GBIN) & (ge[1:] <= G_MAX + 1e-9)
            for q, ls in ((0.5, '-'), (0.16, '--'), (0.84, '--')):
                ax.plot(gc[ok], hist_quantile(h, re, q)[ok], color=OURS, ls=ls, lw=2 if q == 0.5 else 1)
            ax.axhline(0, color='k', lw=0.8)
            ax.set_ylim(-YLIM[p], YLIM[p])
            tot = h.sum(axis=0)
            med = hist_quantile(tot, re, 0.5)
            nn = D[f'n_{s}_{p}'][0]
            nn_s = rf'${nn / 1e6:.1f}$\,M' if nn >= 1e6 else rf'${nn / 1e3:.0f}$\,k'
            med_s = rf'${med:+.0f}$ K' if p == 't_eff' else rf'${med:+.3f}$ dex'
            ax.text(0.04, 0.05, rf'$N=$ {nn_s}' + '\n' + f'median {med_s}', transform=ax.transAxes, fontsize=10,
                    va='bottom', bbox=dict(facecolor='white', edgecolor='none', alpha=0.8, pad=1.5))
            if i == 0:
                ax.set_title(SURVEY_TITLE[s])
            if j == 0:
                ax.set_ylabel(rf'$\Delta${LABEL[p]} [{UNIT[p]}]')
            else:
                ax.set_yticklabels([])
            if i == 2:
                ax.set_xlabel(r'$G$ [mag]')
            q16, q84 = hist_quantile(tot, re, 0.16), hist_quantile(tot, re, 0.84)
            print(f'[Fig 4] {s:8s} {p:6s} N {nn:>12,.0f}  median {med:+.4g}  16-84% half-width {(q84 - q16) / 2:.4g}')
    used = np.flatnonzero(sum(D[f'res_{s}_{p}'].sum(1) for s in surveys for p in params) >= MIN_GBIN)
    axes[0, 0].set_xlim(ge[used[0]], G_MAX)
    plt.savefig(f'{FIG_DIR}/residuals_vs_g.png', dpi=300, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    fig_catalog_at_a_glance()
    fig_quality_flags()
    fig_quality_flags(vertical=True)
    fig_residuals_vs_g()
    print('figures in', FIG_DIR)
