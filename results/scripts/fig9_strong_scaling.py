#!/usr/bin/env python3
"""Figure 9: strong scaling of the HIP implementation from 4 to 32 nodes of Pitagora (H100) and Viper (MI300A), JET case,
n_tor 15, 1.6e8 markers: speedup over 4 nodes of the RE particle step (filled) and of the full time step (open); dashed = ideal.
Inputs: data/summary_pitagora.json (key strong), data/scp_break.json (key strong; full step = particle step + fluid step).
Writes figures/fig9_strong_scaling.{png,pdf}."""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
DATA, FIG = HERE.parent / "data", HERE.parent / "figures"
sys.path.insert(0, str(HERE))
import paper_style as ST
ST.apply()
L = lambda f: json.load(open(DATA / f))
P, S = L("summary_pitagora.json"), L("scp_break.json")

tot = lambda d: d["T_step"] if "T_step" in d else d["T_particle"] + d["T_fluid"]
SERIES = [("particle", ST.MAIN, ST.MAIN, "particle step"), ("full", ST.INK, "white", "full time step")]
IDEAL = ST.GREY

MACH = [("H100", P["strong"]), ("MI300A", S["strong"])]
fig, axs = plt.subplots(1, 2, figsize=(7.1, 3.3), sharey=True, gridspec_kw={"wspace": 0.14})
top = 0.0
for ax, (m, D) in zip(axs, MACH):
    xs = sorted(D, key=int); xi = list(range(len(xs))); n0 = int(xs[0])
    ideal = [int(x) / n0 for x in xs]
    ax.plot(xi, ideal, color=IDEAL, ls=(0, (5, 3)), lw=1.1, zorder=2)
    top = max(top, max(ideal))
    h = {x: D[x]["HIP"] for x in xs if "HIP" in D[x]}
    for key, c, fc, lab in SERIES:
        t = {x: tot(d) if key == "full" else d["T_particle"] for x, d in h.items()}
        y = [t[xs[0]] / t[x] if x in t else float("nan") for x in xs]
        top = max([top] + [v for v in y if v == v])
        ax.plot(xi, y, color=c, marker="o", ms=ST.MS, lw=ST.LINE_LW, mec=c, mfc=fc, mew=1.3, zorder=4 if fc == "white" else 3)
        print(m, lab, " ".join(f"{x}:{v:.2f}" for x, v in zip(xs, y)))
    ax.set_xticks(xi); ax.set_xticklabels(xs); ax.set_xlabel("nodes")
    ax.margins(x=0.06)
    ST.grid(ax)
axs[0].set_ylim(0, top * 1.08)
axs[0].yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(2))
axs[0].set_ylabel("speed-up vs 4 nodes")
fig.canvas.draw()
for ax, (m, _) in zip(axs, MACH):                         # machine header over each panel
    p = ax.get_position()
    fig.text(0.5 * (p.x0 + p.x1), p.y1 + 0.03, m, ha="center", va="bottom", fontsize=ST.FS_TITLE)
# legend on top, above the machine headers (style of figures 2 / 7)
leg = [Line2D([], [], color=c, marker="o", ms=ST.MS, lw=ST.LINE_LW, mec=c, mfc=fc, mew=1.3, label=lab) for _, c, fc, lab in SERIES]
leg += [Line2D([], [], color=IDEAL, ls=(0, (5, 3)), lw=1.1, label="ideal")]
fig.legend(handles=leg, loc="lower center", bbox_to_anchor=(0.5, axs[0].get_position().y1 + 0.10), ncol=3,
           handlelength=1.5, columnspacing=1.0, handletextpad=0.4)
ST.save(fig, str(FIG / "fig9_strong_scaling"), ST.COLUMN_IN)
