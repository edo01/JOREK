#!/usr/bin/env python3
"""Figure 2: time of one fluid step split into the RE particle loop, the MHD fluid step and the particle projection, on 4 CPU nodes
(TOK, Fortran), 4 H100 nodes (Pitagora) and 4 MI300A nodes (Viper), HIP implementation; JET case, n_tor 15. The GPU particle loops
are hatched and labelled with their speedup over the CPU. Usage: fig2_breakdown.py [N] (number of markers, default 1e7).
CPU: data/cpu_tok_jet_n15.json (step 2 at 1e7 markers; particle loop = slowest rank, scaled by N / 1e7; projection = its rank mean
minus the wait for the slowest rank). GPU: data/summary_{pitagora,viper}.json, key particles/<N>/HIP (rank means)."""
import json, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data"); FIG = os.path.join(HERE, "..", "figures")
sys.path.insert(0, HERE)
import paper_style as ST

NKEY = sys.argv[1] if len(sys.argv) > 1 else "1e7"; N = float(NKEY)
c = json.load(open(os.path.join(DATA, "cpu_tok_jet_n15.json")))
pmean, pmax, proj, fluid = c["particle_mean"], c["particle_max"], c["projection_mean"], c["fluid_mean"]
rows = [("4 CPU nodes - TOK", dict(particle=pmax * N / 1e7, projection=proj - (pmax - pmean), fluid=fluid), False)]
for fn, lab in (("summary_pitagora.json", "4 GPU nodes - H100 Pitagora"), ("summary_viper.json", "4 GPU nodes - MI300A Viper")):
    h = json.load(open(os.path.join(DATA, fn)))["particles"][NKEY]["HIP"]
    rows.append((lab, dict(particle=h["T_particle"], projection=h["T_projection"], fluid=h["T_fluid"]), True))
def pct(v): return r"$\mathbf{<}$0.01%" if v < 0.01 else (f"{v:.2f}%" if v < 0.1 else f"{v:.1f}%")
def sec(v): return f"{v:,.0f} s" if v >= 100 else f"{v:.1f} s"

ST.apply()                                                      # after the import: plot_breakdown_circles.py sets its own rcParams
INK = ST.INK
IMPL = {0: ("4 CPU nodes - TOK", ST.MACH_COL["CPU"]), 1: ("4 GPU nodes - H100 Pitagora", ST.MACH_COL["H100"]),
        2: ("4 GPU nodes - MI300A Viper", ST.MACH_COL["MI300A"])}
PARTS = [("particle", "RE particle loop"), ("fluid", "MHD fluid step"), ("projection", "particle projection")]
fig, ax = plt.subplots(figsize=(6.85, 4.7))
W = 0.27
YMIN = 0.1
for g, (k, name) in enumerate(PARTS):
    for i, (lab, d, gpu) in enumerate(rows):
        x = g + (i - 1) * (W + 0.02); v = d[k]; tot = sum(d.values())
        ax.bar(x, v, W, color=IMPL[i][1], edgecolor=INK, linewidth=ST.EDGE_LW, hatch="//" if gpu and k == "particle" else None,
               zorder=2)
        ax.text(x, v * 1.12, f"{sec(v)}\n{pct(100 * v / tot)}", ha="center", va="bottom", fontsize=ST.FS_ANNOT, linespacing=1.05)
        if gpu and k == "particle":               # speed-up of the offloaded part against the CPU, in the main colour, on top
            su = rows[0][1][k] / v
            ax.text(x, v * 1.12 * 3.1, (f"{su:.0f}" if su >= 10 else f"{su:.1f}") + r"$\times$", ha="center", va="bottom",
                    fontsize=ST.FS_ANNOT + 1, color=ST.MAIN)
            ax.text(x, (YMIN * v) ** 0.5, "GPU", rotation=90, ha="center", va="center", fontsize=ST.FS_ANNOT, zorder=4,
                    bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=INK, linewidth=ST.EDGE_LW))
YMAX = 7 * max(max(d.values()) for _, d, _ in rows)          # headroom for the labels, scaled to this N
ax.set_yscale("log"); ax.set_ylim(YMIN, YMAX)
TICKS = [t for t in (0.1, 1, 10, 100, 1e3, 1e4, 1e5) if t <= YMAX]
ax.set_yticks(TICKS); ax.set_yticklabels([f"{t:,.0f}" if t >= 1 else f"{t:g}" for t in TICKS])
ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xticks(range(len(PARTS))); ax.set_xticklabels([n for _, n in PARTS])
ax.tick_params(axis="x", length=0)
ax.set_ylabel("seconds per fluid step")
ST.grid(ax)
leg = [Patch(facecolor=c, edgecolor=INK, linewidth=ST.EDGE_LW, label=n) for n, c in IMPL.values()]
ax.legend(handles=leg, loc="upper right", ncol=1, handlelength=1.5, borderaxespad=0.1)
ST.save(fig, os.path.join(FIG, f"fig2_breakdown_N{NKEY}"), ST.COLUMN_IN)
