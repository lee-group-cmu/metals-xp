"""
Build tab:oc_consistency (per-cluster, Table 4) and tab:oc_consistency_summary (level-wise, Table 5) LaTeX from
{1d_assets_dir}/open_cluster_consistency.csv (script/open_cluster_consistency.py). Writes
<repo>/tables/consistency_tables.tex (override with TABLES_DIR) and prints it.
"""
import os

import pandas as pd

from metalsxp.paths import get_paths

HERE = os.path.dirname(os.path.abspath(__file__))
PATHS = get_paths(HERE)
OUT_DIR = os.environ.get('TABLES_DIR', os.path.join(HERE, '..', 'tables'))
df = pd.read_csv(os.path.join(PATHS['1d_assets_dir'], 'open_cluster_consistency.csv'))
df['level'] = df['level'].astype(str)
# The 29 clusters shown in fig_applications.ipynb's literature-comparison figure: all clusters except FSR_1758 and those
# missing >= 2 of the 3 literature [Fe/H] catalogs (Carrera, Dias, Heiter).
DISPLAYED = ['ASCC_21',
    'Berkeley_17',
    'Collinder_261',
    'Collinder_69',
    'Czernik_20',
    'Gulliver_6',
    'IC_166',
    'IC_1805',
    'Melotte_20',
    'Melotte_22',
    'Melotte_25',
    'NGC_1245',
    'NGC_1798',
    'NGC_1817',
    'NGC_188',
    'NGC_1977',
    'NGC_2168',
    'NGC_2243',
    'NGC_2244',
    'NGC_2420',
    'NGC_2632',
    'NGC_2682',
    'NGC_6791',
    'NGC_6811',
    'NGC_6819',
    'NGC_752',
    'NGC_7789',
    'Ruprecht_147',
    'Trumpler_5']
df = df[df['cluster'].isin(DISPLAYED)]
assert df['cluster'].nunique() == len(DISPLAYED)
PARAMS = [('m_h', r'[M/H]')]
LEVELS = [('0.68', r'68\%'), ('0.95', r'95\%')]
PASS, FAIL = r'\checkmark', r'$\times$'


def fmt_p(p):
    return r'$<\!10^{-3}$' if p < 1e-3 else f'{p:.3f}'


def esc(name):
    return name.replace('_', r'\_')


lines = [r'\begin{deluxetable}{lr' + 'rrc' * 2 + '}',
         r'\digitalasset', r'\tablewidth{0pt}', r'\tabletypesize{\scriptsize}',
         r'\tablecaption{Per-cluster Results of the Coverage-count Consistency Test for the Displayed Open Clusters ([M/H]) \label{tab:oc_consistency}}',
         r'\tablehead{\colhead{Cluster} & \colhead{$N$} & ' + ' & '.join(
             rf'\multicolumn{{3}}{{c}}{{{ll}}}' for pl in [p[1] for p in PARAMS] for ll in [l[1] for l in LEVELS]
         ).replace(r'\multicolumn{3}{c}', r'\multicolumn{3}{c}') + r' \\']
# header: a single multicolumn row followed by sub-header
lines[-1] = lines[-1].replace(r'\\', r'\\ ' + r'\cline{3-5} \cline{6-8}')
lines.append(r'\colhead{} & \colhead{} & ' + ' & '.join([r'\colhead{$c_{\max}$} & \colhead{$p$} & \colhead{Test}'] * 2) + '}')
lines.append(r'\startdata')
for cl in sorted(df['cluster'].unique()):
    sub = df[df['cluster'] == cl]
    cells = [esc(cl), str(int(sub['n'].iloc[0]))]
    for pk, _ in PARAMS:
        for lk, _ in LEVELS:
            r = sub[(sub['param'] == pk) & (sub['level'] == lk)].iloc[0]
            cells += [str(int(r['c_max'])), fmt_p(r['p_value']), FAIL if r['reject'] else PASS]
    lines.append(' & '.join(cells) + r' \\')
lines += [r'\enddata',
          r'\tablecomments{For each cluster, $N$ is the number of member stars, $c_{\max}=\max_\theta\sum_i\mathbf{1}\{\theta\in I_i\}$ is the largest number of member confidence intervals $I_i$ (at the stated level $1-\alpha$) with a common point, and $p=\mathrm{P}[\mathrm{Bin}(N,1-\alpha)\le c_{\max}]$. A cluster fails ($\times$) the test of a single common value if $p<\alpha$ and passes (\checkmark) otherwise.}',
          r'\end{deluxetable}', '', '',
          r'\begin{deluxetable}{llrrrrr}', r'\tablewidth{0pt}', r'\tabletypesize{\scriptsize}',
          r'\tablecaption{Level-wise Summary of the Open-cluster Consistency Tests \label{tab:oc_consistency_summary}}',
          r'\tablehead{\colhead{Parameter} & \colhead{Level} & \colhead{Clusters} & \colhead{Pass} & \colhead{Fail} & \colhead{Fail fraction} & \colhead{Nominal $\alpha$}}',
          r'\startdata']
for pk, pl in PARAMS:
    for lk, ll in LEVELS:
        s = df[(df['param'] == pk) & (df['level'] == lk)]
        n, f = len(s), int(s['reject'].sum())
        lines.append(f'{pl} & {ll} & {n} & {n - f} & {f} & {100 * f / n:.0f}\\% & {100 * (1 - float(lk)):.0f}\\% \\\\')
lines += [r'\enddata',
          r'\tablecomments{A cluster fails when the coverage-count test rejects the hypothesis that all its member stars share one parameter value (Table~\ref{tab:oc_consistency}). Under a true common value, the fail fraction would be at most the nominal $\alpha$.}',
          r'\end{deluxetable}']
out = '\n'.join(lines)

# Binomial tail probabilities quoted in Section 5.1: P[Bin(n, alpha) >= fails] if every cluster shared one value.
from scipy.stats import binom  # noqa: E402
for pk, _ in PARAMS:
    for lk, _ in LEVELS:
        s = df[(df['param'] == pk) & (df['level'] == lk)]
        n, f = len(s), int(s['reject'].sum())
        alpha = 1 - float(lk)
        print(f'{pk} {lk}: {f}/{n} fail; binomial tail P[Bin({n}, {alpha:.2f}) >= {f}] = {binom.sf(f - 1, n, alpha):.3f}')

os.makedirs(OUT_DIR, exist_ok=True)
open(os.path.join(OUT_DIR, 'consistency_tables.tex'), 'w').write(out + '\n')
print(out)
