#!/usr/bin/env python3
"""Figure 8: FP64 roofline of the HIP kernels on one H100, JET case, n_tor 15, 4e7 markers on 4 Pitagora nodes (Nsight Compute,
rank 0). Roof = nominal FP64 peak at the boost clock (SMs x 128 FLOP/clock x max SM clock of the machine probe) and the nominal HBM
bandwidth (ncu dram_peak). p_field = s2a + s2b, merged by total FLOP and bytes over the summed time.
Inputs: data/roof_h100.csv, data/probe_h100.txt. Writes figures/fig8_roofline_h100.{png,pdf}."""
import csv, math, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data"); FIG = os.path.join(HERE, "..", "figures")
sys.path.insert(0, HERE)
import paper_style as ST
ST.apply()
CSV = os.path.join(DATA, "roof_h100.csv")
RUN = "ncu5_2818863_01_ncu_jet_n15_N4e7_hip"
PROBE = os.path.join(DATA, "probe_h100.txt")

rows = {r["kernel"]: r for r in csv.DictReader(open(CSV)) if r["run"] == RUN}
assert rows, f"no rows for {RUN}"


def point(ks):
    """(arithmetic intensity FLOP / HBM byte, TFLOP/s) of one or more kernels taken together"""
    t = sum(float(rows[k]["time_us"]) for k in ks)
    fl = sum(float(rows[k]["flops"]) * float(rows[k]["time_us"]) for k in ks)          # FLOP/s x us
    by = sum(float(rows[k]["dram_bps"]) * float(rows[k]["time_us"]) for k in ks)
    return fl / by, fl / t / 1e12


# paper name, ncu kernels, colour (as plot_kernels_paper.py)
KERN = [(r"p$\_$field", ["s2a", "s2b"], ST.SKY), (r"p$\_$search$\_$2", ["s3"], ST.tint(ST.SAGE, 0.5)),
        ("accumulate", ["accumulate"], ST.TAN), ("stage", ["stage"], ST.tint(ST.TAN, 0.5)),
        (r"p$\_$search$\_$1", ["s1"], ST.SAGE)]
kv = dict(l.strip().split("=", 1) for l in open(PROBE) if "=" in l)
BW = float(kv["STREAM_triad_GBs"]) / 1e3                                            # TB/s
P = float(np.median([float(r["flops_peak"]) for r in rows.values()])) / 1e12        # TFLOP/s, ncu: at the base clock it locks
P_NOM = int(kv["multiProcessorCount"]) * 128 * float(kv["clockRate_kHz"]) * 1e3 / 1e12
BW_NOM = float(np.median([float(r["dram_peak"]) for r in rows.values()])) / 1e12
ridge = P / BW

XMIN, XMAX, YMIN, YMAX = 1.0, 100.0, 1.0, 60.0
fig, ax = plt.subplots(figsize=(4.85, 3.9))
x = np.logspace(math.log10(XMIN), math.log10(XMAX), 400)
ax.plot(x, np.minimum(x * BW_NOM, P_NOM), color=ST.INK, lw=1.6, zorder=3, solid_capstyle="butt")
ax.text(XMAX / 1.1, P_NOM * 1.07, f"FP64 peak {P_NOM:.1f} TFLOP/s", ha="right", va="bottom", fontsize=ST.FS_ANNOT)
for lab, ks, col in KERN:
    ai, F = point(ks)
    print(f"{lab:24s} AI {ai:6.2f} FLOP/B  {F:6.2f} TFLOP/s  ({100 * F / min(ai * BW_NOM, P_NOM):.0f} % of the nominal roof)")
    ax.scatter([ai], [F], s=110, marker="o", color=col, edgecolor=ST.INK, linewidth=ST.EDGE_LW, zorder=4)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(XMIN, XMAX); ax.set_ylim(YMIN, YMAX)
plain = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")
ax.xaxis.set_major_formatter(plain); ax.yaxis.set_major_formatter(plain)
ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([1, 2, 5, 10, 20, 50]))
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ST.grid(ax, "x"); ST.grid(ax, "y")
ax.set_xlabel("arithmetic intensity (FLOP / HBM byte)")
ax.set_ylabel("FP64 performance (TFLOP/s)")
fig.canvas.draw()
xl = 1.5                                                  # bandwidth label along the diagonal, rotated to its on-screen slope
(a0, b0), (a1, b1) = ax.transData.transform([(xl, xl * BW_NOM), (xl * 10, xl * 10 * BW_NOM)])
ax.text(xl, xl * BW_NOM / 1.25, f"HBM {BW_NOM:.2f} TB/s", rotation=math.degrees(math.atan2(b1 - b0, a1 - a0)),
        rotation_mode="anchor", ha="left", va="top", fontsize=ST.FS_ANNOT)
leg = [Line2D([], [], ls="none", marker="o", markersize=10, markerfacecolor=c, markeredgecolor=ST.INK,
              markeredgewidth=ST.EDGE_LW, label=lab) for lab, _, c in KERN]
ax.legend(handles=leg, loc="center left", bbox_to_anchor=(1.02, 0.5), ncol=1, handletextpad=0.2,
          borderaxespad=0.0, labelspacing=0.8)
ST.save(fig, os.path.join(FIG, "fig8_roofline_h100"), ST.COLUMN_IN)
