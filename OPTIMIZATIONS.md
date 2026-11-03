# JGX runaway-electron kernel: optimizations

**Branch `perf/jgx-clean`** (base `653b6a72f`): the kept optimizations, one commit each, in this order:
1. scatter;
2. the factored basis;
3. the psi-only B;
4. accg;
5. fold;
6. slots and the split push;
7. the deferral, smreg and the 64-register caps;
8. the accumulate fill and block.

**Status (2026-11-03): built and validated on pitagora** (jobs 2770957 GPU, 2770958 CPU; perfdb rung `CL`).
- **n15:** bitwise L16 = L24 `sc_pf2` (particle state, 0 rows differing; step-1 energies identical).
- **n1/n3/n7 vs L13:** 837 of 1e7 particles differ, up to 1e-8 relative in `st`, with identical energies. The same particles
  differ at every n_tor, which points at the split push's search path against L13's monolithic push; the origin is not yet
  verified.

The measured series is on `perf/jgx-optimized` (up to `shmamd`), plus the laptop patches `memory/perfdb/series/0018..0027`. The long
version of this file, with every rung, the Viper table and the kernel breakdowns, is in laptop
`memory/perfdb/report/OPTIMIZATIONS-full-2026-11-03.md`.

**Setup.**
- pitagora: 2 nodes, 8 ranks, H100, model600.
- JET: 1e7 markers, 10 240 elements. TM-ax: 1e6 markers, 640 elements.
- T_c = particle-coupling time per fluid step, mean of steps 2–4.
- `find_RZ_nearby_iter = 32` from L1 on.
- Allocation spread ≈ 0.15 %.

## Result (JET, T_c in s per fluid step)

| build | n_tor 1 | 3 | 7 | 15 |
|---|---|---|---|---|
| base C0 (`653b6a72f`, iter 16) | 25.32 | 28.45 | 43.02 | 71.41 |
| L10 (lb … facproj + launch-bound settings) | 15.55 | 18.73 | 24.32 | 37.95 |
| L12 (+ accg) | 15.41 | 17.37 | 21.06 | 32.13 |
| L13 (+ fold) | ≈ 14.62 ¹ | ≈ 15.29 ¹ | 17.82 | 27.41 |
| L16 (+ slots, NSHM 0, cap 128) | — | — | 17.87 | 23.19 |
| L17 (+ deferral, smreg bit 0, cap 64) | not run | not run | not run | 21.64 (3.30× C0) |
| **kept set, branch `perf/jgx-clean`** | **12.75** | **13.78** | **15.85** | **19.86** (3.60× C0) |
| kept set vs best previous, same allocation | −12.8 % vs L13 | −9.9 % vs L13 | −11.0 % vs L13 | −8.3 % vs L17 |

¹ Derived: L12 × the fold change measured in the same campaign (−5.1 / −12.0 %).

The kept set at n15 (19.86 s) is 5.3 % faster than L22 graph tf1 (20.98 s, another allocation), the best double-precision build
of the series, and level with L24 graph tf1 `sc_pf2` (19.75 s) without the graph and the tor-first stage. In job 2770957 the
two repeats agree to 0.2 % (19.88 / 19.84 s).

- **TM-ax** (C0 → L10): 2.461 → 1.413, 2.791 → 1.834, 4.291 → 2.480, 7.167 → 3.916 s. Fold vs L12: +1 / −11 / −15 / −18 %. Nothing
  after L14 was run on TM-ax.
- **Kept set, JET n15, nsys µs per substep (rank 0):**

  | kernel | µs |
  |---|---|
  | stage | 222 |
  | accumulate | 339 |
  | s1 (search) | 182 |
  | s2a (fields) | 373 |
  | s2b (velocity update) | 98 |
  | s3 (search) | 130 |
  | sort + resort | 109 |
  | scatter | 141 |
  | deferred general searches | 32 |
  | total | 1626 |

## Kept

| optimisation | what it does | gain (where measured) | exactness |
|---|---|---|---|
| `iter 32` (namelist) | `find_RZ_nearby_iter = 32` | JET −4.4 / −1.9 / −0.3 / −0.0 % | changes results (fallback path) |
| `scatter` | post-sort record move, one thread per record, typed copies (`jgx_pack_hip.hip.cpp`) | −9.8 / −8.7 / −6.9 / −4.1 % | bitwise (moves) |
| `fac` / `facproj` | cubic basis as a tensor product of 1-D factors (16 live numbers instead of 48); one function in `basisfunctions.h`, used by the CPU and the device | L3 −14 / −9 / −19 / −25 %, L9 −7 / −2 / −2 / −4 % | round-off vs the 48-entry basis, also for the CPU and the Fortran `interp_*_1` facades (CPU host vs C0: median 1e-14, step-1 energies identical) |
| psi-only B (`bonly`) | the projection evaluates psi only (`calc_B_reduced`) | neutral alone (L4) | bitwise (B) |
| launch bounds | per-kernel caps (stage, s2a, Newton s1/s3); 64 registers at n15 | L2 −2 / −4 / −9 / −1 %; part of L17 | bitwise (caps 64–128 all = L16) |
| `accg`, KT 1 | accumulate as a register-tiled outer product; element-contiguous device feedback buffer | −0.9 / −7.2 / −13.3 / −15.2 % (accumulate −57 % at n15) | bitwise (0 differing cells) |
| `fold` | time interpolation folded into the coefficients once per call (`C = values − df·deltas`, harmonics contiguous) | −5 / −12 / −16 / −15 % | round-off (field rel ≤ 1.1e-16) |
| `slots` | split push (s1, s2a, s2b, s3); per-element geometry rows G/V for the Newton searches; psi slots in the stage and full field slots in s2a (shared memory); index resort before s2a; warp vote | n15 −13.4 % vs L13 mono (with the cap); resort 6.3 %, vote 3.2 % of it | = L13 (0 mismatches / 1e12 evaluations) |
| accumulate fill + block (`accvar` subset) | one `sincos` per mode in the tile fill; KT 2 at n15 (128-thread block, ~6 blocks/SM); L2 prefetch of the sizes and old feedback values (NVIDIA) | bench −36 % accumulate; T_c −5.8 % on L22 (−5.2 % without the prefetch) | bitwise (pcheck + step-1 @energies) |
| deferral + `smreg` bit 0 | `find_RZ_general` moved out of s1/s3 into two rerun kernels; toroidal cos/sin in a per-thread shared-memory column; cap 64 → 4 blocks/SM | n15 −6.7 % vs L16 (s1 −27 %, s3 −36 %) | = L16 (pcheck 0 rows) |

**Only together:**
- slots needs the cap: +7.7 % uncapped, −13.4 % capped.
- smreg needs the deferral and the cap:
  - deferral alone −1.7 %;
  - deferral + cap −0.3 %;
  - smreg alone +2.3 %;
  - all three −6.7 %.
- The best cap moved with each rung, so launch-bound gains do not add.

**Shared code touched:**
- `elements/mod_basisfunctions/basisfunctions.h` (the factored basis);
- `elements/mod_interp/interp.h` (calls it);
- `particles/mod_fields/fields_set.h` (`calc_B_reduced`);
- `particles/mod_runaway_evolution/runaway_evolution.h` (calls it);
- `grids/grid_utils/mod_find_rz_nearby/find_rz_nearby.h` (geometry source, deferral);
- `particles/pushers/mod_kinetic_relativistic/kinetic_relativistic.h` (`find_particle_st` dispatch);
- `jgx/cpp/backends/hip/jgx_pack_hip.hip.cpp`.

Everything else is in `runaway_evolution_device.hip.cpp`. The two places where the device deliberately rounds differently
from the host are tagged `JGX-DEVICE-DIFF:` there (the fold, the accumulate's tile sums).

## Dropped

| optimisation | reason |
|---|---|
| `inst` (split env var, counters, profile window, timing line) | instrumentation only; use nsys / ncu |
| `fuse` (values + deltas in one walk) | made obsolete by fold (−6 % at L5) |
| `modes` (cos/sin pairs in `interp_PRZ_1`) | 0 % alone; it only enabled `acc`. The pair form now lives in the device TU |
| `acc` (capped one-cell accumulate) | replaced by accg |
| `recur` (de Moivre recurrence) | changes results; never measured after L10 (L11 −2 … −5 %) |
| `hostrhs` (CPU per-thread feedback buffer) | CPU-only, changes the CPU summation order; stays on this branch (CPU n15 −81 %) |
| `shm` L14 (stage fused into the accumulate, push staging) | slower: JET +15 … +23 % |
| Newton geometry in shared memory (`NSHM`) | s3 +9 %; contiguous G rows suffice (−3.6 %) |
| `ktu` (harmonic-loop unroll control) | KTU 1 +20.7 %, KTU 4 +15 % |
| smreg bits 1/2 (basis in shared memory), `JGX_BLOCK 128` | worse or equal (sm3 +1.3 % vs sm1 at the same cap; bit 2 s1 +18 %; b128 = b256) |
| `brc` (basis formed per vertex) | slower: +3.8 … +9.8 % (s2a spills) |
| `ovl` + `graph` (accumulate on a second stream, 2 substeps per graph) | −1.1 % at n15, not worth the code |
| `torfirst` / `torfmask` (toroidal-first sums) | stage −17.7 %, T_c −1.9 % at double; not worth the code; s2a ×3 slower at double |
| `fp32` (stage, accumulate, s2a in float) | −10.9 % (−15.7 % with torfirst), but changes results and the feedback is run-to-run non-deterministic at ~1e-9 |
| `accbench`, `accvar` LANES / PREF 1 / VW4 | bench tools and variants: LANES ≤ 1 % on top (not run in production), PREF 1 +3.2 % (74 regs), VW4 −0.3 % |

## Build switches

| switch | default | meaning |
|---|---|---|
| `JGX_LB_STAGE`, `JGX_LB_PUSH`, `JGX_LB_NEWTON` | NVIDIA 4 / 4 / 4 (64 registers, measured at n15; n_tor ≤ 7 to be checked); AMD 0 (block size only) | second `__launch_bounds__` argument: blocks per SM on NVIDIA, minimum waves per SIMD on ROCm (2 is a no-op on gfx942); 0 = none |

Every other former `-D` knob is a constant.

## AMD MI300A (Viper)

Viper ran only L0–L10, with the same cases.
- **Overall:** L10 vs L0 is −60 … −70 %, against −34 … −47 % on pitagora.
- **`lb` is the big step there** (−45 … −53 % at n_tor ≤ 7). Without launch bounds every kernel compiles at 128 VGPRs and the push
  spills.
- **`facproj` is slower at n_tor 3 / 7** (+1.6 … +2.6 %).
- **The launch-bound settings differ from pitagora's.**
- **No Viper data from accg (L12) on.** Details are in the long version.

## TODO

- **Low n_tor:** done, no monolithic push needed. The kept set beats L13's monolithic push by 10–13 % at n1/n3/n7.
- **837 particles vs L13 at n1/n3/n7:** locate the difference. First pcheck L13 vs L16 at n15 to see whether it comes from the
  split push itself.
- **CPU bitwise:** the perfdb CPU builds use Intel's default fp-model (fast), so the CPU path is round-off against both L9 and C0.
  A bitwise check needs `-fp-model precise` builds.
- **Accumulate:** check KT 2 at n_tor ≤ 7. After the sincos change the sum (shared-load bound) is the largest share.
- **Stage and s2a:** one `sincos` per mode there as well (not measured).
- **Stage:** it loses 4 % with the shared-memory harmonics. Try a per-kernel smreg.
- **Viper:** run L12 and later.
