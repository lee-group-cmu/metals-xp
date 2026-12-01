"""Shared matplotlib style for the paper figures.

`use_paper_style()` replaces the per-notebook background settings (formerly a gainsboro figure and a
light-blue axes face) with a plain white (or transparent) background, and by default makes every
`savefig(... .png)` also write a vector `.pdf` twin next to it (the paper includes the PDFs).
Large mesh / scatter layers are rasterized in the PDF only, so axes, labels and text stay vector while
file sizes stay small.
"""
import os

import matplotlib as mpl
from matplotlib.collections import Collection, PathCollection, PolyCollection, QuadMesh
from matplotlib.figure import Figure

RASTER_MIN_ELEMENTS = 2000  # collections with more elements than this are rasterized in the PDF

_orig_savefig = Figure.savefig


def _n_elements(artist):
    if isinstance(artist, QuadMesh):
        return artist.get_array().size if artist.get_array() is not None else 0
    if isinstance(artist, (PathCollection, PolyCollection, Collection)):
        try:
            return len(artist.get_offsets()) if isinstance(artist, PathCollection) else len(artist.get_paths())
        except Exception:
            return 0
    return 0


def _rasterize_heavy(fig):
    """Mark heavy collections rasterized; return the artists changed so they can be restored."""
    changed = []
    for ax in fig.get_axes():
        for art in ax.get_children():
            if isinstance(art, Collection) and not art.get_rasterized() and _n_elements(art) > RASTER_MIN_ELEMENTS:
                art.set_rasterized(True)
                changed.append(art)
    return changed


def _savefig_with_pdf(self, fname, *args, **kwargs):
    out = _orig_savefig(self, fname, *args, **kwargs)
    if isinstance(fname, (str, os.PathLike)) and str(fname).lower().endswith('.png'):
        pdf = os.path.splitext(str(fname))[0] + '.pdf'
        kw = dict(kwargs)
        kw.pop('format', None)
        kw.setdefault('dpi', 300)  # resolution of the rasterized layers
        changed = _rasterize_heavy(self)
        try:
            _orig_savefig(self, pdf, *args, **kw)
        finally:
            for art in changed:
                art.set_rasterized(False)
    return out


LATEX_PREAMBLE = r"""
    \usepackage{amsmath}
    \usepackage{amssymb}
    \usepackage{bm}
    \usepackage{underscore}
"""
PAPER_FONT_SIZES = {'font.size': 13, 'axes.titlesize': 18, 'axes.labelsize': 16, 'xtick.labelsize': 13,
                    'ytick.labelsize': 13, 'legend.fontsize': 14, 'legend.title_fontsize': 15, 'figure.titlesize': 22}


def use_paper_style(background='white', also_pdf=True, text=True):
    """Matplotlib settings shared by all paper figures.

    background: 'white' or 'transparent' figure background.
    also_pdf: when True, every Figure.savefig / plt.savefig to a .png also writes a .pdf twin.
    text: when True, LaTeX-rendered serif text (unless the NO_TEX environment variable is set) and the paper's
          font sizes (PAPER_FONT_SIZES); scripts that need other sizes update rcParams afterwards.
    """
    if background not in ('white', 'transparent'):
        raise ValueError("background must be 'white' or 'transparent'")
    rc = mpl.rcParams
    if text:
        rc['text.usetex'] = os.environ.get('NO_TEX') is None
        rc['font.family'] = 'serif'
        rc['text.latex.preamble'] = LATEX_PREAMBLE
        rc.update(PAPER_FONT_SIZES)
    rc['figure.facecolor'] = 'white'
    rc['axes.facecolor'] = 'white'
    rc['figure.edgecolor'] = 'none'
    rc['savefig.edgecolor'] = 'none'
    rc['savefig.facecolor'] = 'white'
    rc['legend.facecolor'] = 'white'
    rc['savefig.transparent'] = background == 'transparent'
    Figure.savefig = _savefig_with_pdf if also_pdf else _orig_savefig


def save_fig(fig, path_png, **kwargs):
    """Explicit helper: write `path_png` and its `.pdf` twin (dpi 300, tight bbox by default)."""
    kwargs.setdefault('dpi', 300)
    kwargs.setdefault('bbox_inches', 'tight')
    _savefig_with_pdf(fig, path_png, **kwargs)
