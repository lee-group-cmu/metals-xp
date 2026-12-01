"""Sky coordinates and the equal-area grids used by the catalog aggregates and sky-map figures."""
import numpy as np

PARAMS = ['m_h', 't_eff', 'log_g']
KINDS = ['confidence', 'prediction', 'conformal']
LEVELS = ['0.68', '0.95']
# catalog column holding the point estimate each interval kind is centred on
POINT_COL = {'confidence': 'ci_point', 'prediction': 'pred', 'conformal': 'ci_point'}

# ICRS -> Galactic rotation (Hipparcos / astropy definition)
R = np.array([[-0.0548755604162154, -0.8734370902348850, -0.4838350155487132],
              [+0.4941094278755837, -0.4448296299600112, +0.7469822444972189],
              [-0.8676661490190047, -0.1980763734312015, +0.4559837761750669]])

SQRT3 = np.sqrt(3.0)


def icrs_to_l_sinb(ra_deg, dec_deg):
    """Galactic longitude (deg, (-180, 180]) and sin(b) from ICRS ra/dec in degrees."""
    a, d = np.radians(ra_deg), np.radians(dec_deg)
    g = R @ np.stack([np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)])
    return np.degrees(np.arctan2(g[1], g[0])), np.clip(g[2], -1, 1)


def to_plot_grid(a):
    """Rearrange an (n_sinb, n_l) grid with l in [0, 360) for Mollweide plotting: l = 0 at the centre,
    increasing to the left."""
    return np.roll(a, a.shape[1] // 2, axis=1)[:, ::-1]


# --- hexagonal lattice in equal-area (l, sin b), hex_dx deg between centres along l ---

def _lattice(hex_dx):
    ni = int(round(360 / hex_dx))                           # columns per lattice
    j0 = int(np.ceil(np.degrees(1.0) / hex_dx / SQRT3)) + 2  # row offset so rows are >= 0
    return ni, j0


def hex_n_flat(hex_dx):
    """Number of flat hexagon ids (two interleaved rectangular lattices)."""
    ni, j0 = _lattice(hex_dx)
    return (2 * j0 + 1) * ni * 2


def hex_id(l_deg, sin_b, hex_dx):
    """Flat id of the hexagon containing each point: nearest centre of two interleaved lattices."""
    ni, j0 = _lattice(hex_dx)
    x = np.mod(l_deg, 360.0) / hex_dx
    y = sin_b * np.degrees(1.0) / hex_dx
    i1, j1 = np.round(x), np.round(y / SQRT3)
    i2, j2 = np.floor(x) + 0.5, np.floor(y / SQRT3) + 0.5
    d1 = (x - i1) ** 2 + (y - j1 * SQRT3) ** 2
    d2 = (x - i2) ** 2 + (y - j2 * SQRT3) ** 2
    second = d2 < d1
    i = np.where(second, np.floor(x), np.mod(i1, ni)).astype(np.int64)
    j = np.where(second, j2 - 0.5, j1).astype(np.int64) + j0
    return (j * ni + i) * 2 + second


def hex_decode(flat, hex_dx):
    """Hexagon centres (l_deg in [0, 360), sin b) of flat ids."""
    ni, j0 = _lattice(hex_dx)
    flat = np.asarray(flat, np.int64)
    second = flat % 2
    r = flat // 2
    i, j = r % ni, r // ni - j0
    return (i + 0.5 * second) * hex_dx, (j + 0.5 * second) * SQRT3 * hex_dx / np.degrees(1.0)
