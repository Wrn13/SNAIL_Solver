"""Shared presentation style for the SNAIL flux operating-point figures
(plot_flux_op_map.py, plot_flux_gate_time.py, plot_flux_op_ablation.py)."""
import matplotlib
import matplotlib.patheffects as pe
from matplotlib.colors import LogNorm
from matplotlib.ticker import FuncFormatter

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#1a1a1a", "#6b6b6b", "#e4e4e4"
KF_COLOR = ORANGE

# heat-map scales shared with the g4-scan maps (plot_kf_g4_scan.py / plot_kf_g4_valid.py)
LEAK_CMAP, LEAK_MIN = "magma_r", 1e-4      # LogNorm(1e-4, 1)
TRANSFER_CMAP = "viridis"                 # 0 .. 1
KF_MAP = dict(color=BLUE, lw=1.6, ls="--")  # Kerr-free line on heat maps (as on the g4-scan maps)

PHI = r"$\Phi_\mathrm{ext}/\Phi_0$"
WP = r"Pump frequency $\omega_p/2\pi$ (GHz)"
ETA = r"$|\eta|$"
TRANSFER = r"$|01\rangle \rightarrow |10\rangle$ transfer"

# a dashed line that stays visible on both light and dark heat-map cells
HALO = [pe.Stroke(linewidth=2.8, foreground="black", alpha=0.75), pe.Normal()]


def apply():
    matplotlib.rcParams.update({
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 12,
        "xtick.labelsize": 10.5,
        "ytick.labelsize": 10.5,
        "legend.fontsize": 10,
        "figure.titlesize": 14,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.labelcolor": INK,
        "ytick.labelcolor": INK,
        "axes.linewidth": 0.8,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "lines.linewidth": 2.0,
        "legend.frameon": False,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.08,
    })


def clean_axes(ax):
    """Line-plot axes: no top/right spines, recessive grid behind the data."""
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(True, which="major")
    ax.set_axisbelow(True)


def pow10(x, _pos=None):
    """Colorbar/axis tick for a log10 value: -3 -> 10^-3."""
    return rf"$10^{{{int(round(x))}}}$"


POW10 = FuncFormatter(pow10)


def ratio_label(x, _pos=None):
    """Tick for log10(ratio): -2 -> 1/100, 0 -> 1, 1 -> 10x."""
    k = int(round(x))
    if k == 0:
        return "1×"
    return f"{10 ** k:g}×" if k > 0 else f"1/{10 ** -k:g}"


RATIO = FuncFormatter(ratio_label)


def title_block(fig, title, subtitle=None, y=1.0, dy=0.045):
    """Bold-ish title with an optional smaller grey subtitle line."""
    fig.suptitle(title, y=y + (dy if subtitle else 0.0), va="bottom", fontsize=14, color=INK)
    if subtitle:
        fig.text(0.5, y, subtitle, ha="center", va="bottom", fontsize=10.5, color=INK2)


def leak_norm():
    return LogNorm(LEAK_MIN, 1)
