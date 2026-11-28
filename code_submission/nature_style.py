import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.transforms import Bbox

MM = 1 / 25.4
FIG_W = 183 * MM

C_RED, C_BLUE, C_GREEN, C_BLACK = '#D62728', '#1F5FAD', '#1A9E5A', '#1A1A1A'
C_UGC, C_AIGC, C_PGC = C_GREEN, C_BLUE, C_RED
C_NOAIGC = C_BLACK
C_OPT = C_RED
C_THEORY = C_RED
C_MC = C_BLACK
C_REF = '#9A9A9A'
CMAP_THETA = LinearSegmentedColormap.from_list(
    'theta', ['#2166ac', '#4393c3', '#67a9cf', '#92c5de', '#d1e5f0',
              '#c7e9c0', '#a1d99b', '#74c476', '#238b45'], N=256)
THETA_NORM = mpl.colors.Normalize(0.1, 0.9)
def theta_color(th):
    return CMAP_THETA(THETA_NORM(th))
THETA3 = {0.2: C_BLUE, 0.5: C_RED, 0.8: C_GREEN}
LAM_COLORS = {0.25: C_GREEN, 0.40: C_BLUE}
SIGMA_COLORS = {0.3: C_RED, 0.5: C_GREEN, 0.7: C_BLUE}
CMAP_HEAT = plt.get_cmap('jet')
C_THRESHOLD = 'red'

def _fix_math_constants():
    from matplotlib import _mathtext as mt
    class TNRConstants(mt.FontConstantsBase):
        sup1 = 0.42
        sub1 = 0.25
        sub2 = 0.4
        subdrop = 0.3
    for name in ['Times New Roman']:
        mt._font_constant_mapping[name] = TNRConstants

def apply_style():
    _fix_math_constants()
    mpl.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman'],
        'mathtext.fontset': 'custom',
        'mathtext.rm': 'Times New Roman',
        'mathtext.it': 'Times New Roman:italic',
        'mathtext.bf': 'Times New Roman:bold',
        'mathtext.sf': 'Times New Roman',
        'mathtext.fallback': 'stix',
        'font.size': 9.5,
        'axes.labelsize': 11,
        'axes.titlesize': 8,
        'xtick.labelsize': 9.5,
        'ytick.labelsize': 9.5,
        'legend.fontsize': 8.5,
        'axes.linewidth': 0.6,
        'axes.edgecolor': '#222222',
        'axes.labelcolor': '#111111',
        'axes.labelpad': 2.5,
        'axes.spines.top': True,
        'axes.spines.right': True,
        'xtick.direction': 'out',
        'ytick.direction': 'out',
        'xtick.major.size': 0,
        'ytick.major.size': 0,
        'xtick.major.width': 0.6,
        'ytick.major.width': 0.6,
        'xtick.major.pad': 5,
        'ytick.major.pad': 6,
        'xtick.color': '#222222',
        'ytick.color': '#222222',
        'lines.linewidth': 1.3,
        'lines.markersize': 4,
        'legend.frameon': False,
        'legend.handlelength': 2.0,
        'legend.handletextpad': 0.5,
        'legend.labelspacing': 0.35,
        'legend.borderaxespad': 0.6,
        'figure.dpi': 150,
        'savefig.dpi': 600,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.03,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'svg.fonttype': 'none',
        'axes.unicode_minus': False,
    })

def panel_title(ax, label, text=None, y=1.04):
    s = r'$\bf{' + label + r'}$'
    if text:
        s = s + '  ' + text
    ax.text(0.0, y, s, transform=ax.transAxes, ha='left', va='bottom',
            fontsize=10.5, color='#111111')

def heat_axes(ax):
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.6)

def legend_overlap(ax, leg, pad_px=1.5):
    fig = ax.figure
    fig.canvas.draw()
    bb = leg.get_window_extent().expanded(1.0, 1.0)
    bb = Bbox.from_extents(bb.x0 - pad_px, bb.y0 - pad_px, bb.x1 + pad_px, bb.y1 + pad_px)
    n = 0
    for ln in ax.get_lines():
        if ln.get_label().startswith('_') and len(ln.get_xdata()) == 0:
            continue
        xy = np.column_stack([ln.get_xdata(), ln.get_ydata()]).astype(float)
        if len(xy) < 2:
            continue
        t = np.linspace(0, 1, 30)[:, None]
        dense = np.vstack([xy[i] + t * (xy[i + 1] - xy[i]) for i in range(len(xy) - 1)])
        pix = ax.transData.transform(dense)
        n += int(np.sum(bb.contains_points(pix) if hasattr(bb, 'contains_points') else
                        ((pix[:, 0] > bb.x0) & (pix[:, 0] < bb.x1) & (pix[:, 1] > bb.y0) & (pix[:, 1] < bb.y1))))
    for coll in ax.collections:
        try:
            paths = coll.get_paths()
        except Exception:
            continue
        for p in paths:
            pix = coll.get_transform().transform(p.vertices) if len(p.vertices) else np.empty((0, 2))
            if len(pix) == 0:
                continue
            inside = (pix[:, 0] > bb.x0) & (pix[:, 0] < bb.x1) & (pix[:, 1] > bb.y0) & (pix[:, 1] < bb.y1)
            n += int(inside.sum())
    return n

PNG_WIDTH_PX = 7480
PNG_DPI_TAG = 1000

def save(fig, name, outdir):
    import os, io, math, time
    os.makedirs(outdir, exist_ok=True)
    pad = mpl.rcParams['savefig.pad_inches']
    pad = 0.1 if not isinstance(pad, (int, float)) else pad
    fig.canvas.draw()
    width_in = fig.get_tightbbox(fig.canvas.get_renderer()).width + 2 * pad
    dpi_png = math.ceil(PNG_WIDTH_PX / width_in)
    with mpl.rc_context({'pdf.fonttype': 42, 'ps.fonttype': 42}):
        for ext in ('png', 'pdf'):
            buf = io.BytesIO()
            if ext == 'png':
                fig.savefig(buf, format='png', dpi=dpi_png, bbox_inches='tight', pad_inches=pad,
                            pil_kwargs={'dpi': (PNG_DPI_TAG, PNG_DPI_TAG)})
            else:
                fig.savefig(buf, format='pdf', bbox_inches='tight', pad_inches=pad)
            data = buf.getvalue()
            path = os.path.join(outdir, f'{name}.{ext}')
            for _ in range(5):
                try:
                    with open(path, 'wb') as f:
                        f.write(data)
                    break
                except OSError:
                    time.sleep(0.6)
            else:
                alt = os.path.join(outdir, f'{name}_new.{ext}')
                with open(alt, 'wb') as f:
                    f.write(data)
                print(f'  [Note] {name}.{ext} is in use by another program; saved as {name}_new.{ext}')
    plt.close(fig)
