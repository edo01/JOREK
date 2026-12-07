#!/usr/bin/env python3
"""Figure 5: speedup of each kernel of the RE particle step over the Fortran CPU version (4 TOK nodes), for the four GPU
implementations on 4 Pitagora nodes (16 H100) and 4 Viper nodes (8 MI300A); JET case, n_tor 15, 1e7 markers. Left panel: share
of each kernel in the CPU particle step. OpenMP fuses p_field and p_search_2 into one kernel, compared with the sum of the two on
the CPU. Inputs: data/summary_{pitagora,viper}.json (key particles/1e7), data/kern_split_{pitagora,viper}.json (per-kernel split
of p_field = s2a + s2b and p_search_2 = s3 + s3_general, rank 0); the CPU times per phase are in CPU below (TOK, same case).
Writes figures/fig5_kernel_speedup.{png,pdf}."""
# ---- begin copy of plot_phase_table_paper.py (data) ----
import json, os, re
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data"); FIG = os.path.join(HERE, "..", "figures")
L = lambda f: json.load(open(os.path.join(DATA, f)))
IMPL = ["HIP", "alpaka", "Kokkos", "OpenMP"]
MACH = [("H100", L("summary_pitagora.json")["particles"]["1e7"], "kern_split_pitagora.json"),
        ("MI300A", L("summary_viper.json")["particles"]["1e7"], "kern_split_viper.json")]
CPU = {"stage": 246.68, "accumulate": 77.07, "s1": 40.78, "s2": 224.79 + 12.20, "s3": 35.98, "s2-s3": 272.97,
       "sort": None, "other": 32.54, "projection": 0.49, "fluid": 7.32}
CPU_STEP = 677.85


# --- s2 / s3 split ---------------------------------------------------------------------------------------------------------------
# Measured per-kernel times exist locally only for HIP; alpaka / Kokkos use the HIP ratio of the same machine (their s2-s3 totals are
# within 1-4 % of HIP's, same s2a / s2b / s3 kernels). OpenMP runs s2+s3 as one fused kernel (push2): not splittable.
#  H100: nsys rank 0, CL_pack_2783846_179_mk_jet_n15_N5e6_r1_tr (perfdb.sqlite kernels; CL build = CLnc's parent; 5e6 markers on 8 H100 =
#        6.25e5 / GPU = the paper point's load), ms per fluid step: s2a 2970.5, s2b 687.3, s3 925.4, s3_general 128.0
#        (cross-check: ncu5 2818863 on the paper's HIP build, s2 share 76.8 % at 4e7 and 76 % at 1.6e8; CL_pack 1e7 / 8 GPUs 76.3 %).
#  MI300A HIP: measured on the paper run itself (report tok4ph): s2a 5.66, s2b 0.65, s3 1.35 s.
#  If kern_split_{pitagora,viper}.json (kern_split_*.py on the clusters) are beside this script, they replace all of this.
H100_S2 = (2970.5 + 687.3) / (2970.5 + 687.3 + 925.4 + 128.0)
MI_HIP = {"s2": 5.66 + 0.65, "s3": 1.35}
MI_S2 = MI_HIP["s2"] / (MI_HIP["s2"] + MI_HIP["s3"])


def split_file(path):
    p = os.path.join(DATA, path)
    if not os.path.exists(p):
        return None
    out = {}
    for be, ks in json.load(open(p)).items():
        d = {"s2": 0.0, "s3": 0.0, "fused": 0.0}
        for k, v in ks.items():
            if re.search(r"push2|nvkernel__ZN.*INTERNAL", k): d["fused"] += v
            elif re.search(r"s2a|s2b", k): d["s2"] += v
            elif re.search(r"s3_(kernel|general)|push_s3", k): d["s3"] += v
        out[be] = d
    return out


FILES = {m: split_file(f) for m, _, f in MACH}


def split(mname, be, h):
    """(s2, s3, estimated?) in s per fluid step; s3 None = fused into s2."""
    f = (FILES.get(mname) or {}).get(be)
    if f:
        return (f["fused"] + f["s2"], None, False) if f["fused"] > 0 else (f["s2"], f["s3"], False)
    if be == "OpenMP":
        return h["s2-s3"], None, False
    if mname == "MI300A" and be == "HIP":
        return MI_HIP["s2"], MI_HIP["s3"], False
    r = H100_S2 if mname == "H100" else MI_S2
    return r * h["s2-s3"], (1 - r) * h["s2-s3"], True


PH = ["stage", "accumulate", "s1", "s2", "s3", "sort / other", "projection", "fluid"]
LABEL = {}
CPU["sort / other"] = CPU["other"]       # CPU: no sort; thread / rank imbalance + feedback merge (report)


def gpu_rows(mname, be, h):
    """phase -> (seconds, note) for one implementation; 'sort / other' = particle step minus the physics phases
    (sort, scatter, small kernels, host side)."""
    r = {k: (h[k], None) for k in ("stage", "accumulate", "s1")}
    s2, s3, est = split(mname, be, h)
    if s3 is None:
        r["s2"], r["s3"] = (s2, "s2+s3"), (None, "fused")
    else:
        r["s2"], r["s3"] = (s2, "*" if est else None), (s3, "*" if est else None)
    r["sort / other"] = (h["T_particle"] - h["stage"] - h["accumulate"] - h["s1"] - h["s2-s3"], None)
    r["projection"] = (h["T_projection"], None)
    r["fluid"] = (h["T_fluid"], None)
    return r


# ---- end copy ----
import math
import matplotlib.ticker
from matplotlib.lines import Line2D

import sys
sys.path.insert(0, HERE)
import paper_style as ST
ST.apply()
COL = ST.IMPL_COL

PHB = ["stage", "accumulate", "s1", "s2", "s3"]
H, STEP, SP = 0.21, 0.225, 1.3                         # bar height, offset between implementations, distance between phases
CPU_GREY = ST.CPU_COL
fig, (axc, *axs) = plt.subplots(1, 3, figsize=(6.55, 5.6), sharey=True,
                                gridspec_kw={"wspace": 0.12, "width_ratios": [0.62, 1, 1]})
cpu_part = CPU_STEP - CPU["projection"] - CPU["fluid"]
for i, p in enumerate(PHB):
    sh = 100 * CPU[p] / cpu_part
    axc.barh(SP * i, sh, height=4 * STEP - (STEP - H), color=CPU_GREY, edgecolor=ST.INK, linewidth=ST.EDGE_LW, zorder=3)
    axc.text(sh + 1.5, SP * i, f"{sh:.1f}%", ha="left", va="center", fontsize=12, color=ST.INK, zorder=4)
    print(f"CPU    {p:12s} {sh:5.1f} %  ({CPU[p]:.1f} s of {cpu_part:.1f} s)")
axc.set_xlim(0, 60); axc.set_xticks([0, 20, 40])
axc.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))   # % in the axis label (ticks were crowded)
ST.grid(axc, "x")
axc.tick_params(axis="y", length=0)
axc.set_xlabel("share (%)")
axs[1].sharex(axs[0])
lo, hi = 1e9, 0.0
for ax, (mname, data, _) in zip(axs, MACH):
    rows = {be: gpu_rows(mname, be, data[be]) for be in IMPL}
    for j, be in enumerate(IMPL):
        off = (j - 1.5) * STEP
        for i, p in enumerate(PHB):
            v, note = rows[be][p]
            if v is None:                               # s3 of a fused implementation: drawn with s2
                continue
            if note == "s2+s3":
                ref, yc = CPU["s2-s3"], SP * (PHB.index("s2") + PHB.index("s3")) / 2   # in the gap between the s2 and s3 groups
            else:
                ref, yc = CPU[p], SP * i + off
            su = ref / v
            lo, hi = min(lo, su), max(hi, su)
            ax.barh(yc, su, height=H, color=COL[be], edgecolor=ST.INK, linewidth=ST.EDGE_LW, zorder=3)
            ax.text(su * 1.06, yc, (f"{su:.0f}" if su >= 10 else f"{su:.1f}") + r"$\times$", ha="left", va="center",
                    fontsize=12, color=ST.INK, zorder=4)
            print(f"{mname:6s} {be:7s} {p:12s} {su:7.1f}" + (" (s2+s3)" if note == "s2+s3" else "") + (" *" if note == "*" else ""))
    ax.set_xscale("log")
    ST.grid(ax, "x")
    ax.tick_params(axis="y", length=0)
NAME = {"s1": r"p$\_$search$\_$1", "s2": r"p$\_$field", "s3": r"p$\_$search$\_$2"}   # cmb10 has no "_" glyph: mathtext underscore
axc.set_yticks([SP * i for i in range(len(PHB))]); axc.set_yticklabels([NAME.get(p, p) for p in PHB])
axc.set_ylim(SP * (len(PHB) - 1) + 0.55, -0.55)                   # stage on top
axs[0].set_xlim(1, 500)
axs[0].set_xticks([1, 10, 100])
axs[0].xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}" + r"$\times$"))
axs[0].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
for ax in axs:
    ax.set_xlabel("speed-up vs CPU")
fig.canvas.draw()
for ax, m in zip([axc] + axs, ["CPU"] + [mm for mm, _, _ in MACH]):
    p = ax.get_position()
    fig.text(0.5 * (p.x0 + p.x1), p.y1 + 0.02, m, ha="center", va="bottom", fontsize=ST.FS_TITLE)
leg = [matplotlib.patches.Patch(facecolor=COL[b], edgecolor=ST.INK, linewidth=ST.EDGE_LW, label=b) for b in IMPL]
# legend on top, above the panel headers (style of figures 2 / 7)
fig.legend(handles=leg, loc="lower center", bbox_to_anchor=(0.5, axs[0].get_position().y1 + 0.07), ncol=4, handlelength=1.2,
           handletextpad=0.4, columnspacing=1.2)
ST.save(fig, os.path.join(FIG, "fig5_kernel_speedup"), ST.COLUMN_IN)
print("min/max", round(lo, 2), round(hi, 1))
