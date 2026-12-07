# Results of the PASC paper

Every figure of the paper, with the data it is drawn from and the script that draws it. The scripts need only Python 3 and
matplotlib (tested with matplotlib 3.9) and read nothing outside this folder:

```bash
cd results
./plot_all.sh            # writes figures/*.png and figures/*.pdf
```

| folder | content |
|---|---|
| `data/` | the measured times, reduced to one value per run and phase (JSON) or kernel (CSV); every GPU point keeps the name of its run |
| `scripts/` | one script per figure, `paper_style.py` (palette, fonts, sizes) |
| `figures/` | the figures as PNG and PDF |

## Setup of the measurements

- **GPU:** 4 nodes of Pitagora (CINECA, 4 NVIDIA H100 per node, one MPI task per GPU, 16 tasks) and 4 nodes of Viper-GPU
  (MPCDF, 2 AMD MI300A APUs per node, one MPI task per APU, 8 tasks), unless the figure says otherwise.
- **CPU reference:** the Fortran particle loop of JOREK on 4 nodes of TOK (IPP, 2 AMD EPYC 9754 per node, 4 MPI tasks x 64 OpenMP
  threads per node).
- **Cases:** JET runaway-electron case (10 240 elements, `n_tor` = 1, 3, 7, 15, from 1.25e6 to 1.6e8 markers), and the tearing-mode
  (TM) case with runaway electrons with treated magnetic axis (640 to 12 960 elements). 4 fluid steps per run, steps 2 to 4 timed;
  times are per fluid step, means over the MPI tasks; kernel times are of task 0.
- **Time of the particle step** = the "Particle evolution loop" timer of JOREK; the projection and the MHD fluid step are timed by
  JOREK as well. Kernel times come from Nsight Systems (H100) and rocprofv3 (MI300A), the roofline counters from Nsight Compute
  (H100) and rocprof (MI300A).
- **Builds:** this branch, `-O3`, CUDA 12.6 / HIP 7.0 / Kokkos 5.2.2 / alpaka3 / nvc++ 25.11 on the H100, ROCm 7.2.4 for every backend
  on the MI300A (see the top-level README).

## Figures

### Figure 1: one fluid step of a hybrid fluid-kinetic RE simulation
![kinetic cycle](figures/fig1_kinetic_cycle.png)

A drawing (no data): in every kinetic step the fields are interpolated at the markers (1) and the moments of the markers are
accumulated on their element (2); the VPA pusher advances the markers in two half-steps, each followed by a global and a local
search (3-7). After the last kinetic step the moments are projected on the finite-element grid (8) and the fluid step advances
the MHD equations (9).

### Figure 2: where the time of a fluid step goes
![breakdown](figures/fig2_breakdown_N1e7.png)

JET, `n_tor` = 15, 1e7 markers, HIP. The RE particle loop runs 52x faster on 4 H100 nodes and 33x faster on 4 MI300A nodes than on
4 CPU nodes; the MHD fluid step, still on the CPU, then takes about half of the fluid step.

```bash
python3 scripts/fig2_breakdown.py 1e7
```
Data: `data/cpu_tok_jet_n15.json` (TOK run `tokcpu_5248474_03_tok_jet_n15_FH32`, step 2), `data/summary_pitagora.json` and
`data/summary_viper.json`, key `particles/1e7/HIP`.

### Figure 3: the layers of JGX
![JGX overview](figures/fig3_jgx_overview.png)

A drawing (no data): the Fortran, C++ and device layers, joined by C interfaces; each ported routine is a Fortran facade, a C bridge
and a C++ body shared by the CPU and the GPU drivers.

### Figure 4: the record registry
![record registry](figures/fig4_jgx_record.png)

A drawing (no data): Fortran measures the layout of each derived type and passes it through the C ABI to C++, which keeps one
record descriptor per type.

### Figure 5: speedup of each kernel over the CPU
![kernel speedup](figures/fig5_kernel_speedup.png)

JET, `n_tor` = 15, 1e7 markers. Left: share of each kernel in the CPU particle step. Centre and right: speedup of each kernel over
the CPU for the four implementations on the H100 and the MI300A. OpenMP fuses `p_field` and `p_search_2` into one kernel.

```bash
python3 scripts/fig5_kernel_speedup.py
```
Data: `data/summary_{pitagora,viper}.json` (`particles/1e7`), `data/kern_split_{pitagora,viper}.json` (time of every kernel of
task 0 per fluid step, used to split `p_field` = `push_s2a` + `push_s2b` from `p_search_2` = `push_s3` + `push_s3_general`). The CPU
times per phase are written in the script (TOK, same case and layout).

### Figure 6: speedup of the four implementations over the CPU
![speedup scans](figures/fig6_speedup_scans.png)

Speedup of the RE particle step, 4 GPU nodes against 4 CPU nodes. Left: JET, 1e7 markers, against `n_tor`. Centre: JET, `n_tor` =
15, against the markers. Right: TM, `n_tor` = 15, 4e7 markers, against the poloidal elements. alpaka matches HIP on both machines
and Kokkos stays within about 10 %; OpenMP offloading is close to HIP on the MI300A and 2.3-3.2x slower on the H100 with nvc++.

```bash
python3 scripts/fig6_speedup_scans.py
```
Data: `data/summary_{pitagora,viper}.json` (keys `ntor`, `particles`, `grid4e7`), `data/cpu_tok4n.json` (CPU times; the CPU time at
8e7 and 1.6e8 markers is extrapolated linearly, the CPU time per marker being constant from 1.25e6 to 4e7).

### Figure 7: time of each kernel per marker
![kernel time](figures/fig7_kernel_time.png)

HIP, time of each kernel group per marker over one fluid step (12 966 kinetic steps), H100 plain, MI300A hatched; scans in
`n_tor`, markers and poloidal elements as in Figure 6.

```bash
python3 scripts/fig7_kernel_time.py
```
Data: `data/summary_{pitagora,viper}.json` (kernel groups of task 0 per fluid step).

### Figure 8: FP64 roofline of the HIP kernels on the H100
![roofline H100](figures/fig8_roofline_h100.png)

JET, `n_tor` = 15, 4e7 markers on 4 Pitagora nodes, Nsight Compute on task 0. The roof is the nominal one (FP64 peak at the boost
clock, 33.5 TFLOP/s; HBM 2.45 TB/s); the kernels reach 23-54 % of it.

```bash
python3 scripts/fig8_roofline_h100.py
```
Data: `data/roof_h100.csv` (run `ncu5_2818863_01_ncu_jet_n15_N4e7_hip`), `data/probe_h100.txt` (machine probe: clocks, SMs).

### Figure 9: strong scaling
![strong scaling](figures/fig9_strong_scaling.png)

HIP, JET, `n_tor` = 15, 1.6e8 markers, 4 to 32 nodes: speedup over 4 nodes of the particle step (filled) and of the full time step
(open). At 32 nodes the particle step reaches 6.7x on the H100 and 7.8x on the MI300A.

```bash
python3 scripts/fig9_strong_scaling.py
```
Data: `data/summary_pitagora.json` (key `strong`), `data/scp_break.json` (key `strong`). The MI300A scaling runs predate the
accumulate tile of 64 on AMD (they used tiles of 128); every other MI300A number uses this branch.

### Not in the paper: FP64 roofline on the H100 and the MI300A
![roofline both](figures/extra_roofline_h100_mi300a.png)

HIP, JET, `n_tor` = 15, 2.5e6 markers per GPU. On the MI300A the FLOP come from rocprof counters, which count the masked-off lanes
too (an upper bound under divergence); the bandwidth roofs are the measured STREAM triad.

```bash
python3 scripts/extra_roofline_h100_mi300a.py
```
Data: `data/roof_h100.csv`, `data/roof_mi300a.csv`, `data/probe_{h100,mi300a}.txt`.

## Data files

| file | content |
|---|---|
| `summary_pitagora.json`, `summary_viper.json` | per scan point (`ntor`, `particles`, `grid`, `grid4e7`, and `strong`/`weak` on Pitagora) and implementation: `T_particle`, `T_projection`, `T_fluid`, `T_step` (s per fluid step, mean over tasks), kernel groups of task 0 (`stage`, `accumulate`, `s1` = `p_search_1`, `s2-s3` = `p_field` + `p_search_2`, `s2`, `s3`, `sort/other`), and `run`, the run it comes from |
| `cpu_tok4n.json` | particle step of the Fortran CPU version on 4 TOK nodes for the same points |
| `cpu_tok_jet_n15.json` | particle loop, projection and fluid step of the CPU run of Figure 2 |
| `kern_split_pitagora.json`, `kern_split_viper.json` | every kernel of task 0, s per fluid step, JET `n_tor` = 15, 1e7 markers |
| `scp_break.json` | MI300A strong and weak scaling, 4-32 nodes |
| `roof_h100.csv` | Nsight Compute metrics per kernel: time, FLOP/s, DRAM bytes/s, peaks, registers, occupancy |
| `roof_mi300a.csv` | rocprof FLOP and bytes per kernel launch on the MI300A |
| `probe_h100.txt`, `probe_mi300a.txt` | machine probes: SMs or CUs, clocks, STREAM triad |
