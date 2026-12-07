#!/usr/bin/env python3
"""Figure 7: time of each kernel group of the HIP implementation per marker over one fluid step (12 966 kinetic steps), in
microseconds, on 4 Pitagora nodes (H100, plain) and 4 Viper nodes (MI300A, hatched), for the n_tor scan (JET, 1e7 markers), the
marker scan (JET, n_tor 15) and the grid scan (TM, n_tor 15, 4e7 markers). Inputs: data/summary_{pitagora,viper}.json (rank-0
kernel times per fluid step). Writes figures/fig7_kernel_time.{png,pdf}."""
import json, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data"); FIG = os.path.join(HERE, "..", "figures")
sys.path.insert(0, HERE)
import paper_style as ST
ST.apply()
L = lambda f: json.load(open(os.path.join(DATA, f)))
MACH = [("H100", L("summary_pitagora.json"), None), ("MI300A", L("summary_viper.json"), ST.MI_HATCH)]
NKIN = 12966                                     # kinetic steps per fluid step
DISPLAY = ST.TEXT_IN

# bottom -> top. Hues by role: field evaluation blue, the two element searches green (second one lighter), the two projection
# kernels tan (stage lighter), the rest grey. cmb10 has no "_" glyph: mathtext underscore.
GROUPS = [("s2", r"p$\_$field", ST.SKY), ("s3", r"p$\_$search$\_$2", ST.tint(ST.SAGE, 0.5)),
          ("accumulate", "accumulate", ST.TAN), ("stage", "stage", ST.tint(ST.TAN, 0.5)),
          ("s1", r"p$\_$search$\_$1", ST.SAGE), ("sort/other", "sort / other", ST.tint(ST.GREY, 0.55))]
COLS = [("ntor", ["1", "3", "7", "15"], ["1", "3", "7", "15"], r"$\mathbf{n_{tor}}$", lambda x: 1e7),
        ("particles", ["2.5e6", "1e7", "4e7", "1.6e8"],
         ["2.5", "10", "40", "160"], r"markers ($\mathbf{\times 10^6}$)", float),
        ("grid4e7", ["G1", "G2", "G4", "G5"], ["640", "2.6k", "10k", "13k"], "elements", lambda x: 4e7)]

fig, axs = plt.subplots(1, 3, figsize=(15.7, 3.7), gridspec_kw={"width_ratios": [4, 4, 4], "wspace": 0.42})
W = 0.38
for ax, (key, xs, xt, xl, nmark) in zip(axs, COLS):
    top = 0.0
    for i, x in enumerate(xs):
        for m, (name, D, hatch) in enumerate(MACH):
            xb = i + (m - 0.5) * (W + 0.03)
            h = D[key].get(x, {}).get("HIP")
            if not h:
                ax.text(xb, 0.0, "OOM", rotation=90, ha="center", va="bottom", fontsize=ST.FS_ANNOT, color=ST.MUTED)
                continue
            assert abs(h["s2"] + h["s3"] - h["s2-s3"]) < 1e-6 * h["s2-s3"], (name, key, x)   # split must add up to the group
            y0 = 0.0
            for g, _, col in GROUPS:
                v = h.get(g, 0.0) * 1e6 / nmark(x)
                ax.bar(xb, v, W, bottom=y0, color=col, edgecolor=ST.INK, linewidth=ST.EDGE_LW, hatch=hatch, zorder=2)
                y0 += v
            top = max(top, y0)
    ax.set_ylim(0, top * 1.08)
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.1f"))
    ax.set_xticks(range(len(xs))); ax.set_xticklabels(xt)
    ax.set_xlim(-0.55, len(xs) - 0.45); ax.tick_params(axis="x", length=0)
    ax.set_xlabel(xl, labelpad=5)
    ST.grid(ax)
axs[0].set_ylabel(r"time per marker ($\mu$s)")

leg = [Patch(facecolor=c, edgecolor=ST.INK, linewidth=ST.EDGE_LW, label=n) for _, n, c in GROUPS]
leg += [Patch(facecolor="white", edgecolor=ST.INK, linewidth=ST.EDGE_LW, label="H100"),
        Patch(facecolor="white", edgecolor=ST.INK, linewidth=ST.EDGE_LW, hatch=ST.MI_HATCH, label="MI300A")]
fig.legend(handles=leg, loc="lower center", bbox_to_anchor=(0.5, axs[0].get_position().y1 + 0.03), ncol=8,
           handlelength=1.3, handletextpad=0.4, columnspacing=1.0)
ST.save(fig, os.path.join(FIG, "fig7_kernel_time"), DISPLAY)
