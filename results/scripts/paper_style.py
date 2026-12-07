"""One style for every figure of the paper: the palette (main colour b52c37; 9fc2b2, 96bfe6, a5a1a5, d99e73), the colours
of the implementations and of the machines, the fonts and font sizes, and save(), which writes the PDF and the PNG and prints the
printed scale of the figure."""
import os
import matplotlib
from matplotlib.colors import to_rgb, to_hex

# ---- colours -------------------------------------------------------------------------------------------------------------
MAIN = "#b52c37"                                      # main colour: particles, HIP, the quantity the figure is about
SAGE, SKY, GREY, TAN = "#9fc2b2", "#96bfe6", "#a5a1a5", "#d99e73"
PALETTE = [SKY, TAN, SAGE, GREY]
INK, MUTED, RULE = "#231f20", "#6d6a66", "#e6e3df"


def tint(c, a):
    """c mixed with white: a = 1 -> c, a = 0 -> white (light fills behind text, second shade of a hue)."""
    r = to_rgb(c)
    return to_hex([1 - a * (1 - x) for x in r])


def shade(c, a):
    """c mixed with black: a = 1 -> c, a = 0 -> black (dark text in the hue of a light fill)."""
    return to_hex([a * x for x in to_rgb(c)])


IMPL_COL = {"HIP": MAIN, "alpaka": SKY, "Kokkos": SAGE, "OpenMP": TAN}     # the four implementations, in every figure
CPU_COL = GREY
MACH_COL = {"CPU": GREY, "H100": SKY, "MI300A": TAN}                       # machines, where colour is the machine
MI_HATCH = "///"                                                           # MI300A / offloaded part

# ---- sizes ---------------------------------------------------------------------------------------------------------------
SCALE = 0.536                                         # printed size / canvas size of figure 8
COLUMN_IN, TEXT_IN = 3.34, 7.03                       # acmart sigconf \columnwidth, \textwidth
FS_LABEL, FS_TICK, FS_LEGEND, FS_TITLE, FS_ANNOT = 16, 14, 15, 16, 13
EDGE_LW, GRID_LW, LINE_LW, MS = 0.8, 0.6, 1.2, 6.5


def width_for(display_in):
    """canvas width (in) of a figure shown display_in wide in the paper."""
    return display_in / SCALE


def apply():
    matplotlib.rcParams.update({
        "font.family": "cmb10", "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
        "font.size": FS_LABEL, "axes.labelsize": FS_LABEL, "axes.titlesize": FS_TITLE, "legend.fontsize": FS_LEGEND,
        "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK,
        "text.color": INK, "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.linewidth": 0.9, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "out", "ytick.direction": "out",
        "hatch.color": INK, "hatch.linewidth": 0.6,
        "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42})


def grid(ax, axis="y"):
    getattr(ax, f"{axis}axis").grid(True, which="major", color=RULE, linewidth=GRID_LW, zorder=0)
    ax.set_axisbelow(True)


def save(fig, path_noext, display_in):
    """write <path>.pdf / .png and print the printed scale (display width / PDF width) against SCALE."""
    for ext in ("pdf", "png"):
        fig.savefig(f"{path_noext}.{ext}")
    w = fig.get_tightbbox(fig.canvas.get_renderer()).width + 2 * matplotlib.rcParams["savefig.pad_inches"]
    s = display_in / w
    print(f"{os.path.basename(path_noext)}: PDF {w:.2f} in wide, printed scale {s:.3f} (target {SCALE}, "
          f"{100 * (s / SCALE - 1):+.0f} %) -> labels {FS_LABEL * s:.1f} pt, ticks {FS_TICK * s:.1f} pt")
