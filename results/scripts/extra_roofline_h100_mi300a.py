#!/usr/bin/env python3
"""Not in the paper: FP64 roofline of the HIP kernels on one H100 (left) and one MI300A (right), JET case, n_tor 15, 2.5e6
markers per GPU. H100: Nsight Compute (data/roof_h100.csv). MI300A: rocprof counters, FLOP = 64 (ADD + MUL + TRANS) + 128 FMA per
wave instruction (counts masked lanes, an upper bound), bytes = FETCH_SIZE + WRITE_SIZE (data/roof_mi300a.csv). Bandwidth roofs =
measured STREAM triad of the machine probes (data/probe_*.txt). Writes figures/extra_roofline_h100_mi300a.{png,pdf}."""
import csv, math, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data"); FIG = os.path.join(HERE, "..", "figures")
H100_CSV = os.path.join(DATA, "roof_h100.csv")
H100_RUN = "ncu5_2818863_01_ncu_jet_n15_N4e7_hip"
MI300A_CSV = os.path.join(DATA, "roof_mi300a.csv")
MI300A_RUN = "jet_n15_N2.5e6pg_hip_CLt64"   # Viper job 13889609 roof_t64, tile-64 default (CLth tile 128: job 13876376, roof_mi300a_t128.csv) (roof_extract_rocprof.py); None -> placeholder copy of H100

PROBE = {"H100": os.path.join(DATA, "probe_h100.txt"), "MI300A": os.path.join(DATA, "probe_mi300a.txt")}


def triad_tbs(path):                             # best-of-reps STREAM triad of the machine probe, TB/s
    kv = dict(l.strip().split("=", 1) for l in open(path) if "=" in l)
    return float(kv["STREAM_triad_GBs"]) / 1e3


INK = "#231f20"; MUTED = "#6d6a66"; RULE = "#e6e3df"
_CMB = os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "cmb10.ttf")
B = lambda size: FontProperties(fname=_CMB, size=size)
plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10", "DejaVu Serif"], "mathtext.fontset": "cm",
                     "axes.formatter.use_mathtext": True, "text.color": INK,
                     "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.9})
# kernel -> (label, fill, marker, label offset in points); s2a/s2b/s3 share the s2-s3 blue of plot_kernels_paper.py
KERN = [("s2a", "s2a", "#95c5e0", "o", (9, 3)), ("s2b", "s2b", "#95c5e0", "s", (9, -2)),
        ("s3", "s3", "#95c5e0", "^", (-4, 10)), ("accumulate", "accumulate", "#e9a466", "o", (0, 11)),
        ("stage", "stage", "#b9d49e", "o", (6, -9)), ("s1", "s1", "#d6bddb", "o", (-9, 4))]
# per-panel label offsets where the default collides (MI300A: s1 / s3 / s2a cluster at AI 9-13)
OFFS = {"H100": {"s1": (0, -10)}, "MI300A": {"s2a": (-9, -3), "s1": (-9, 2), "s3": (0, 10), "stage": (9, -3)}}


def load(path, run):
    rows = [r for r in csv.DictReader(open(path)) if r["run"] == run]
    assert rows, f"no rows for {run} in {path}"
    return {r["kernel"]: r for r in rows}


H = load(H100_CSV, H100_RUN)
MACH = [("H100", H, False),
        ("MI300A", load(MI300A_CSV, MI300A_RUN) if MI300A_CSV else H, MI300A_CSV is None)]

XMIN, XMAX, YMIN, YMAX = 0.5, 200.0, 1.0, 120.0  # FLOP/byte, TFLOP/s
fig, axs = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"wspace": 0.16})
for ax, (name, D, placeholder) in zip(axs, MACH):
    P = float(np.median([float(r["flops_peak"]) for r in D.values()])) / 1e12      # TFLOP/s (ncu: per-kernel clock)
    BW = triad_tbs(PROBE[name])                                                     # TB/s, measured STREAM triad
    ridge = P / BW
    x = np.logspace(math.log10(XMIN), math.log10(XMAX), 400)
    ax.plot(x, np.minimum(x * BW, P), color=INK, lw=1.6, zorder=2, solid_capstyle="butt")
    ax.axvline(ridge, color=MUTED, lw=0.8, ls=(0, (2, 3)), zorder=1)
    ax.text(XMAX / 1.15, P * 1.08, f"FP64 {P:.1f} TFLOP/s", ha="right", va="bottom", fontproperties=B(13), color=INK)
    ax.text(ridge * 1.08, YMIN * 1.08, f"ridge {ridge:.0f}", ha="left", va="bottom", fontproperties=B(11.5), color=MUTED)
    for k, lab, col, mk, off in KERN:
        off = OFFS.get(name, {}).get(k, off)
        r = D.get(k)
        if r is None:
            continue
        F = float(r["flops"]) / 1e12; ai = float(r["flops"]) / float(r["dram_bps"])
        ax.scatter([ai], [F], s=95, marker=mk, color=col, edgecolor=INK, linewidth=0.9, zorder=4)
        ax.annotate(lab, (ai, F), xytext=off, textcoords="offset points", fontproperties=B(13),
                    ha="center" if off[0] == 0 else ("left" if off[0] > 0 else "right"),
                    va="bottom" if off[1] >= 0 else "top", zorder=5)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(XMIN, XMAX); ax.set_ylim(YMIN, YMAX)
    plain = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")
    ax.xaxis.set_major_formatter(plain); ax.yaxis.set_major_formatter(plain)
    ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([1, 2, 5, 10, 20, 50, 100]))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    fig.canvas.draw()
    # HBM label along the diagonal, rotated to its on-screen slope
    xl = 1.0
    (a0, b0), (a1, b1) = ax.transData.transform([(xl, xl * BW), (xl * 10, xl * 10 * BW)])
    ax.text(xl, xl * BW * 1.25, f"STREAM triad {BW:.2f} TB/s", rotation=math.degrees(math.atan2(b1 - b0, a1 - a0)),
            rotation_mode="anchor", ha="left", va="bottom", fontproperties=B(13), color=INK)
    ax.grid(True, which="major", color=RULE, linewidth=0.7, zorder=0); ax.set_axisbelow(True)
    ax.set_xlabel("arithmetic intensity (FLOP / HBM byte)", fontproperties=B(16), labelpad=5)
    ax.set_title(name, fontproperties=B(17), pad=8)
    if placeholder:
        ax.text(0.97, 0.06, "PLACEHOLDER: H100 data", transform=ax.transAxes, ha="right", va="bottom",
                fontproperties=B(17), color="#c0392b", alpha=0.75, zorder=6)
axs[0].set_ylabel("FP64 performance (TFLOP/s)", fontproperties=B(16))

leg = [Line2D([], [], ls="none", marker=mk, markersize=10, markerfacecolor=c, markeredgecolor=INK, markeredgewidth=0.9,
              label=lab) for _, lab, c, mk, _ in KERN]
fig.legend(handles=leg, loc="lower center", bbox_to_anchor=(0.5, axs[0].get_position().y1 + 0.075), ncol=6, frameon=False,
           prop=B(15), handletextpad=0.3, columnspacing=1.8)
fig.canvas.draw()
for ax in axs:
    for t in ax.get_xticklabels() + ax.get_yticklabels():
        t.set_fontproperties(B(14))
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(FIG, f"extra_roofline_h100_mi300a.{ext}"), dpi=220, bbox_inches="tight")
print("written roofline_paper")
