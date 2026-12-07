#!/usr/bin/env python3
"""Figure 6: speedup of the RE particle step of the four GPU implementations over the Fortran CPU version, 4 GPU nodes of
Pitagora (H100, top) and Viper (MI300A, bottom) against 4 CPU nodes of TOK. Left: JET, 1e7 markers, against n_tor. Centre: JET,
n_tor 15, against the number of markers. Right: TM case, n_tor 15, 4e7 markers, against the number of poloidal elements.
Inputs: data/summary_{pitagora,viper}.json, data/cpu_tok4n.json. Writes figures/fig6_speedup_scans.{png,pdf}."""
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
L = lambda f: json.load(open(DATA / f))
P, V, CPU = L("summary_pitagora.json"), L("summary_viper.json"), L("cpu_tok4n.json")
CPU["grid4e7"] = {g: 40.0 * t for g, t in CPU["grid"].items()}

IMPL = ["HIP", "alpaka", "Kokkos", "OpenMP"]
COLS = [("ntor", ["1", "3", "7", "15"], ["1", "3", "7", "15"], "toroidal modes"),
        ("particles", ["2.5e6", "1e7", "4e7", "1.6e8"], ["2.5", "10", "40", "160"], r"markers ($\mathbf{\times 10^6}$)"),
        ("grid4e7", ["G1", "G2", "G4", "G5"], ["640", "2.6k", "10k", "13k"], "grid elements")]
MACH = [("H100", P), ("MI300A", V)]
COL = ST.IMPL_COL
MK = {"HIP": "o", "alpaka": "s", "Kokkos": "^", "OpenMP": "D"}

ST.apply()

fig, axs = plt.subplots(2, 3, figsize=(7.0, 6.0), sharey="row",
                        gridspec_kw={"width_ratios": [4, 4, 4], "wspace": 0.14, "hspace": 0.85})
for r, (m, D) in enumerate(MACH):
    top = 0.0
    for c, (key, xs, xt, xl) in enumerate(COLS):
        ax = axs[r, c]; xi = list(range(len(xs)))
        for be in IMPL:
            y = [CPU[key][x] / D[key][x][be]["T_particle"] if be in D[key].get(x, {}) else float("nan") for x in xs]
            top = max([top] + [v for v in y if v == v])
            ax.plot(xi, y, color=COL[be], marker=MK[be], ms=ST.MS if MK[be] != "D" else 5.6, lw=ST.LINE_LW, mec=COL[be],
                    zorder=5 if be == "HIP" else 3)                # HIP (main colour) on top of alpaka, which matches it
        ax.set_xticks(xi); ax.set_xticklabels(xt); ax.set_xlabel(xl)
        ax.margins(x=0.1)
        ST.grid(ax)
    axs[r, 0].set_ylim(0, top * 1.08)                     # one y range per row (sharey="row")
    axs[r, 0].yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(20 if m == "H100" else 10))
fig.canvas.draw()
rend = fig.canvas.get_renderer()
for r in range(len(MACH)):
    lab0 = axs[r, 0].xaxis.label
    _, _, d = rend.get_text_width_height_descent(lab0.get_text(), lab0.get_fontproperties(), ismath=False)
    ybase = lab0.get_window_extent(rend).y0 + d                 # display coords of the baseline
    for ax in axs[r]:
        yb = ax.transAxes.inverted().transform((0, ybase))[1]
        ax.xaxis.set_label_coords(0.5, yb)
        ax.xaxis.label.set_va("baseline")
leg = [Line2D([], [], color=COL[b], marker=MK[b], ms=ST.MS, lw=ST.LINE_LW, label=b) for b in IMPL]
fig.canvas.draw()
for r, (m, _) in enumerate(MACH):                         # one machine header per row, centred over its three panels
    p0, p2 = axs[r, 0].get_position(), axs[r, 2].get_position()
    fig.text(0.5 * (p0.x0 + p2.x1), p0.y1 + 0.02, m, ha="center", va="bottom", fontsize=ST.FS_TITLE)
fig.supylabel("speed-up vs 4 CPU nodes", fontsize=ST.FS_LABEL, x=0.035)   # one y label for both rows
# legend on top, above the H100 header (style of figures 2 / 7)
fig.legend(handles=leg, loc="lower center", bbox_to_anchor=(0.5, axs[0, 0].get_position().y1 + 0.065), ncol=4,
           handlelength=1.5, handletextpad=0.4, columnspacing=1.2)
ST.save(fig, str(FIG / "fig6_speedup_scans"), ST.COLUMN_IN)
