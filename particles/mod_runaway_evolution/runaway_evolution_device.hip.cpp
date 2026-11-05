/* particles/mod_runaway_evolution/runaway_evolution_device.hip.cpp -- the
 * device launcher of the runaway-electron kernel.
 *
 * The per-particle physics is not duplicated here: re_project, re_deposit and
 * the push's half steps and searches come from the headers the host arm uses.
 * What is here is the decomposition -- which thread does which piece of one step.
 *
 * Once per call: fold_kernel (the coefficients at the stage's and the push's
 * time) and geo_kernel (per-element geometry rows). One step is then:
 *
 *   1. count_bins / scan_bins / assign_slots  -- a counting sort of the
 *      particles by element index, producing the run start and length of every
 *      element and the destination slot of every particle;
 *   2. jgx_c_scatter                          -- the move itself, every field of
 *      the record, driven by the descriptor;
 *   3. proj_stage_kernel                      -- thread per particle: the three
 *      velocity moments, staged;
 *   4. proj_accumulate_kernel                 -- block per element, thread per
 *      (n, m) and harmonic: the outer product summed over the element's run;
 *   5. push_s1 / resort / push_s2a / push_s2b / push_s3 -- the push in four
 *      kernels, thread per particle, in place.
 *
 *
 * The particle order is restored before the download: the sort permutes the
 * device copy, and the host arm does not, so an `orig` index rides along and the
 * last scatter puts every record back where Fortran had it. A device build must
 * not be observable in the array that comes home.
 */
#include "particles/mod_runaway_evolution/runaway_evolution_device.h"
#include "particles/mod_runaway_evolution/runaway_evolution.h"
#include "particles/mod_fields_linear/fields_linear.h"
#include "particles/particle_types/particle_set.h"

#include "jgx/data/device_pack.h"
#include "jgx/data/device_buffer.h"
#include "jgx/common/device_sort.h"
#include "jgx/jgx_c_api.h"
#include "jgx/macros.h"
#include "jgx/device.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <utility>

#include "particles/mod_runaway_evolution/runaway_evolution_folded.h"

namespace {

using namespace re_device;

/* Launch bounds of the per-particle kernels: the stage, the push's field kernels
 * (s2a, s2b) and its two searches (s1, s3). The second argument is the minimum
 * number of resident blocks per SM on NVIDIA, 4 blocks of 256 threads = 64
 * registers on an H100 (measured at n_tor = 15). On AMD it is the minimum number
 * of waves per SIMD, and the block size alone (0: no second argument) is what
 * removed the default 128-VGPR cap's spills on MI300A. The best cap depends on
 * the kernel, n_tor and the vendor (perfdb); none of them changes the results. */
#if defined(__HIP_PLATFORM_AMD__)
#define JGX_LB_DEFAULT 0
#else
#define JGX_LB_DEFAULT 4
#endif
#ifndef JGX_LB_STAGE
#define JGX_LB_STAGE JGX_LB_DEFAULT
#endif
#ifndef JGX_LB_PUSH
#define JGX_LB_PUSH JGX_LB_DEFAULT
#endif
#ifndef JGX_LB_NEWTON
#define JGX_LB_NEWTON JGX_LB_PUSH
#endif
#if JGX_LB_STAGE > 0
#define JGX_BOUNDS_STAGE  __launch_bounds__(kBlock, JGX_LB_STAGE)
#else
#define JGX_BOUNDS_STAGE  __launch_bounds__(kBlock)
#endif
#if JGX_LB_PUSH > 0
#define JGX_BOUNDS_PUSH   __launch_bounds__(kBlock, JGX_LB_PUSH)
#else
#define JGX_BOUNDS_PUSH   __launch_bounds__(kBlock)
#endif
#if JGX_LB_NEWTON > 0
#define JGX_BOUNDS_NEWTON __launch_bounds__(kBlock, JGX_LB_NEWTON)
#else
#define JGX_BOUNDS_NEWTON __launch_bounds__(kBlock)
#endif

/* Where the stage and s2a keep the toroidal harmonics.
 *
 * NVIDIA: in shared memory. Under the 64-register cap the 2*kNMode doubles (28
 * registers at n_tor = 15) would spill. Each thread owns column threadIdx.x of a
 * [k][kBlock] array in dynamic shared memory, so a warp reads 32 consecutive
 * doubles, conflict-free. It is written once per evaluation and read through
 * volatile, so the reads stay at their use instead of being hoisted back into
 * registers.
 *
 * AMD: in registers. No launch bound caps them there, and the column's 28 KB of
 * dynamic LDS held the stage and s2a to one block per CU at n_tor = 15 (MI300A:
 * -37 % on JET n_tor = 15 together with kKT = 1 and the LDS pointers). */
#if defined(__HIP_PLATFORM_AMD__)
using harm_col = no_col;
constexpr std::size_t kSmFld = 0;
__device__ inline harm_col my_col() { return no_col{}; }
#else
/* One thread's column: element k at p[k*kBlock]. */
struct sm_col {
  double* p = nullptr;
  JGX_HD void put(const int k, const double x) const { p[k * static_cast<int>(kBlock)] = x; }
  JGX_HD double get(const int k) const {
    return *static_cast<const volatile double*>(p + k * static_cast<int>(kBlock));
  }
};

/* cos and sin of every mode in a column. */
struct tor_modes_sm {
  sm_col col;
  JGX_HD tor_modes_sm(const double phi, const sm_col c) : col(c) {
    for (int i = 1; i <= kNMode; ++i) {
      const double phase = static_cast<double>(JGX_N_PERIOD*i)*phi;
      col.put(2*i - 2, cos(phase));
      col.put(2*i - 1, sin(phase));
    }
  }
  JGX_HD double cm(const int i) const { return col.get(2*i - 2); }
  JGX_HD double sm(const int i) const { return col.get(2*i - 1); }
};

JGX_HD inline tor_modes_sm make_modes(const double phi, const sm_col c) { return tor_modes_sm(phi, c); }

using harm_col = sm_col;
constexpr std::size_t kSmFld = std::size_t(kSmTorN) * kBlock * sizeof(double);
__device__ inline harm_col my_col() {
  extern __shared__ double jgx_smreg[];
  return sm_col{jgx_smreg + threadIdx.x};
}
#endif

/* The warp vote eval_slot takes. */
struct warp_vote {
  __device__ bool operator()(const bool p) const {
#if defined(__HIP_PLATFORM_AMD__)
    return __all(p);
#else
    return __all_sync(__activemask(), p);
#endif
  }
};

using fields_stg_d = fields_stg<warp_vote, harm_col>;
using fields_s2a_d = fields_s2a<warp_vote, harm_col>;

/* C and psi's deltas, once per call; see fold_one. */
__global__ void fold_kernel(const nd_set_t nd, const decltype(fields_set::interp) in,
                            const double t, double* __restrict__ C, double* __restrict__ D,
                            const std::size_t n_nodes) {
  const std::size_t idx = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  if (idx >= n_nodes * kNFold * kNDeg * kNTor) return;
  fold_one(nd, in, t, C, D, idx);
}

/* G and V, once per call; see geo_one. */
__global__ void geo_kernel(const el_set_t el, const nd_set_t nd, double* __restrict__ G,
                           int* __restrict__ V, const std::size_t n_el) {
  const std::size_t idx = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  if (idx >= n_el * kGeo) return;
  geo_one(el, nd, G, V, idx);
}

/* The prologue's bookkeeping, every thread of the block: thread k holds element
 * e (-1 for none) and its predecessor's, prev. A run starts where they differ;
 * runs are ranked in thread order by a block scan of the start flags, and run
 * r < maxe gets slot r, ids[r] = its element. Returns this thread's slot (-1:
 * no element, or its run is past the capacity); n_staged = staged runs. */
__device__ inline int block_runs(const long long e, const long long prev, int* ids, int* wcnt,
                                 const int maxe, int& n_staged) {
  const bool start = (e >= 0 && e != prev);
  const int  lane  = static_cast<int>(threadIdx.x) % jgx::kWarp;
  const int  w     = static_cast<int>(threadIdx.x) / jgx::kWarp;
  const unsigned long long b = jgx::warp_ballot(start);
  if (lane == 0) wcnt[w] = __popcll(b);
  __syncthreads();
  int before = 0, total = 0;
  for (int i = 0; i < static_cast<int>(blockDim.x) / jgx::kWarp; ++i) {
    const int c = wcnt[i];
    if (i < w) before += c;
    total += c;
  }
  const unsigned long long upto = lane == 63 ? ~0ull : (2ull << lane) - 1ull;
  const int r = before + __popcll(b & upto) - 1;
  if (start && r < maxe) ids[r] = static_cast<int>(e);
  n_staged = total < maxe ? total : maxe;
  __syncthreads();
  return (e >= 0 && r < maxe) ? r : -1;
}

/* s2a's prologue, every thread of the block before any early return: the full
 * slots of the elements its block's runs start in. */
__device__ inline fields_s2a_d stage_s2a_block(const part_set& part, const int* perm,
                                               const fields_folded& f,
                                               fld_slot* sl, int* ids, int* wcnt) {
  const std::size_t it = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  int ns;
  const int j = block_runs(elm_of(part, perm, it),
                           threadIdx.x > 0 ? elm_of(part, perm, it - 1) : -1,
                           ids, wcnt, kShmMaxE, ns);
  stage_fld(sl, ids, ns, f, want_deltas(f), static_cast<int>(threadIdx.x), static_cast<int>(blockDim.x));
  __syncthreads();
  return fields_s2a_d{f, sl, j, my_col(), warp_vote{}};
}

/* Queue particle ip for the rerun of its search. */
__device__ inline void defer(const defer_queue& dq, const std::size_t ip, const double* rzphi) {
  dq.put(atomicAdd(dq.cnt, 1), ip, rzphi);
}

/* perm[slot[j]] = j: the particles in the resort's order. */
__global__ void perm_from_slot(const std::int32_t* __restrict__ slot, int* __restrict__ perm,
                               const std::size_t n) {
  const std::size_t j = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  if (j < n) perm[slot[j]] = static_cast<int>(j);
}

/* The counting sort, the warp primitives and the two riders are
 * jgx/common/device_sort.h; brought into this namespace so the launches below
 * read as they did when the definitions were here. */
using jgx::assign_slots;
using jgx::count_bins;
using jgx::iota_index;
using jgx::kScanThreads;
using jgx::scan_bins;
using jgx::scatter_index;

/* ------------------------------------------------------------------------- */
/*  the physics kernels                                                       */
/* ------------------------------------------------------------------------- */

/* Projection, phase one: the field evaluation, thread per particle.
 *
 * The weight is folded in here so a lost particle stages three zeros and phase
 * two needs no branch for it -- though it never reads one anyway, the lost run
 * being past the last element bin.
 */
__global__ JGX_BOUNDS_STAGE void proj_stage_kernel(part_set part, fields_folded fields,
                                                   double mass, double time,
                                                   double* __restrict__ stg_Ppar,
                                                   double* __restrict__ stg_Pperp,
                                                   double* __restrict__ stg_jPhi) {
  const std::size_t ip = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  __shared__ psi_slot sh_sl[kStgMaxE];
  __shared__ int      sh_ids[kStgMaxE];
  __shared__ int      sh_w[kBlock / 32];
  int ns;
  const int j = block_runs(elm_of(part, nullptr, ip),
                           threadIdx.x > 0 ? elm_of(part, nullptr, ip - 1) : -1,
                           sh_ids, sh_w, kStgMaxE, ns);
  stage_psi(sh_sl, sh_ids, ns, fields, static_cast<int>(threadIdx.x), static_cast<int>(blockDim.x));
  __syncthreads();
  const fields_stg_d fs{fields, sh_sl, j, my_col(), warp_vote{}};
  if (ip >= part.n_records) return;

  const jorek::re_projection pr = jorek::re_project(part, ip, fs, mass, time);
  stg_Ppar [ip] = pr.m_Ppar  * pr.weight;
  stg_Pperp[ip] = pr.m_Pperp * pr.weight;
  stg_jPhi [ip] = pr.m_jPhi  * pr.weight;
}

/* Projection, phase two: one block per element, one thread per (nm, chunk of
 * kKT harmonics).
 *
 * The projection factorises per particle,
 *
 *   F[n,m,it,var] = size(ie,m,n) * SUM_p HH(s_p,t_p)[n,m] * HZ(phi_p)[it] * v_var(p)
 *
 * so each particle's three small factor vectors are worked out once, into shared
 * memory, and every thread then sums cheap products out of shared memory. The
 * basis functions and the toroidal harmonics are evaluated once per particle
 * rather than once per particle per cell, and no cell is written by more than one
 * thread.
 *
 * The running sum spans the whole run, which can be thousands of particles, while
 * one tile contributes a small slice of it -- so the tile partials go in with
 * Kahan compensation rather than a plain +=.
 *
 * JGX-DEVICE-DIFF: the host deposits every particle into the cells directly, so
 * the tile sums round differently from the host's feedback.
 */
__global__ void proj_accumulate_kernel(part_set part, fields_set fields,
                                       const int* __restrict__ run_start,
                                       const int* __restrict__ run_len,
                                       const double* __restrict__ stg_Ppar,
                                       const double* __restrict__ stg_Pperp,
                                       const double* __restrict__ stg_jPhi,
                                       rhs_view_acc rhs,
                                       jorek::re_projection_indices idx) {
  const std::size_t ie = blockIdx.x;

  __shared__ double sh_bf[kProjTile][kShBF];
  __shared__ double sh_hz[kProjTile][kShHZ];
  __shared__ double sh_vw[kProjTile][kShVW];

  const int start = run_start[ie];
  const int cnt   = run_len[ie];

  /* unit u = l + kNM*chunk, l = n + kNDeg*m */
  const int  u    = static_cast<int>(threadIdx.x);
  const bool mine = (u < kUnits);
  const int  l    = u % kNM;
  const int  n    = l % kNDeg;
  const int  m    = l / kNDeg;
  const int  nm   = n * kNVtx + m;
  const int  it0  = (u / kNM) * kKT;

  double acc[kKT][kNVar], cmp[kKT][kNVar];
#pragma unroll
  for (int k = 0; k < kKT; ++k)
#pragma unroll
    for (int v = 0; v < kNVar; ++v) { acc[k][v] = 0.0; cmp[k][v] = 0.0; }

  /* What the final += reads, brought to L2 before the tile loop hides its latency. */
  if (mine) {
    prefetch_l2(&fields.element_list.size(ie, static_cast<std::size_t>(m), static_cast<std::size_t>(n)));
#pragma unroll
    for (int k = 0; k < kKT; ++k) {
      if (it0 + k >= kNTor) continue;
      prefetch_l2(&rhs(n, m, ie, it0 + k, idx.P_par));
      prefetch_l2(&rhs(n, m, ie, it0 + k, idx.P_perp));
      prefetch_l2(&rhs(n, m, ie, it0 + k, idx.j_Phi));
    }
  }

  for (int base = 0; base < cnt; base += kProjTile) {
    const int tile = min(kProjTile, cnt - base);

    /* (a) one lane per tile particle works out its factor vectors, once. */
    for (int q = static_cast<int>(threadIdx.x); q < tile;
         q += static_cast<int>(blockDim.x)) {
      const std::size_t p = static_cast<std::size_t>(start + base + q);

      const std::size_t bf_ext[2] = { kNDeg, 4 };
      const std::size_t hz_ext[1] = { kNTor };
      const jgx::view<double, 2, jgx::layout_right> HH(&sh_bf[q][0], bf_ext);
      const jgx::view<double, 1> HZ(&sh_hz[q][0], hz_ext);

      /* HH is (degree, vertex) with a vertex stride of 4 = n_vertex_max, which
       * is the nm ordering phase (b) indexes, so the row is filled in place. */
      basisfunctions::basisfunctions_2D_0_T(part.st(p, 0), part.st(p, 1), HH);
      sh_vw[q][0] = stg_Ppar [p];
      sh_vw[q][1] = stg_Pperp[p];
      sh_vw[q][2] = stg_jPhi [p];
      HZ(0) = 1.0;
      acc_modes(part.x(p, 2), HZ);
    }
    __syncthreads();

    /* (b) the tile's outer product into this thread's 3*kKT cells. */
    if (mine) {
      double s[kKT][kNVar];
#pragma unroll
      for (int k = 0; k < kKT; ++k)
#pragma unroll
        for (int v = 0; v < kNVar; ++v) s[k][v] = 0.0;
      for (int q = 0; q < tile; ++q) {
        const double b  = sh_bf[q][nm];
        const double v0 = sh_vw[q][0];
        const double v1 = sh_vw[q][1];
        const double v2 = sh_vw[q][2];
#pragma unroll
        for (int k = 0; k < kKT; ++k) {
          if (it0 + k < kNTor) {
            const double t = b * sh_hz[q][it0 + k];
            s[k][0] += t * v0;
            s[k][1] += t * v1;
            s[k][2] += t * v2;
          }
        }
      }
#pragma unroll
      for (int k = 0; k < kKT; ++k)
#pragma unroll
        for (int v = 0; v < kNVar; ++v) {
          const double y  = s[k][v] - cmp[k][v];
          const double tt = acc[k][v] + y;
          cmp[k][v] = (tt - acc[k][v]) - y;
          acc[k][v] = tt;
        }
    }
    __syncthreads();  /* the tile's rows are read; the next tile may overwrite */
  }

  if (!mine) return;
  const double sz = fields.element_list.size(ie, static_cast<std::size_t>(m),
                                             static_cast<std::size_t>(n));
#pragma unroll
  for (int k = 0; k < kKT; ++k) {
    if (it0 + k >= kNTor) continue;
    rhs(n, m, ie, it0 + k, idx.P_par)  += acc[k][0] * sz;
    rhs(n, m, ie, it0 + k, idx.P_perp) += acc[k][1] * sz;
    rhs(n, m, ie, it0 + k, idx.j_Phi)  += acc[k][2] * sz;
  }
}

/* --- the push in four kernels: the stages of runaway_evolution_folded.h ---- */

/* First occurrence wins, as it does under the host launcher's critical section
 * -- and which occurrence that is depends on the schedule there too. The
 * compare-and-swap is what elects the writer: whoever flips the flag from zero
 * owns the fields that go with it. */
__device__ inline void reduce_diag(diagnostics* diag, const diagnostics& my_diag) {
  if (my_diag.not_found != 0 &&
      atomicCAS(&diag->not_found, 0, my_diag.not_found) == 0) {
    diag->nf_R = my_diag.nf_R;
    diag->nf_Z = my_diag.nf_Z;
  }
  if (my_diag.bad_i_to != 0 &&
      atomicCAS(&diag->bad_i_to, 0, my_diag.bad_i_to) == 0) {
    diag->bad_i_from = my_diag.bad_i_from;
  }
}

/* ifail is written by every push and read by none of them, here as in the
 * Fortran -- a lost particle shows up as i_elm <= 0. */
__global__ JGX_BOUNDS_NEWTON void push_s1_kernel(part_set part, fields_folded fields, double mass,
                                                 double timestep, double phi_search,
                                                 double* cx, double* csf, diagnostics* diag,
                                                 defer_queue dq) {
  const std::size_t ip = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  const fields_newton fs = newton_set(part, nullptr, fields, ip);
  if (ip >= part.n_records) return;
  const std::size_t n = part.n_records;

  int ifail = 0;
  diagnostics my_diag;
  double xyz[3], sf, rz_def[3];
  vpp_stage1(part, ip, fs, mass, timestep, phi_search, ifail, my_diag, xyz, sf, rz_def);

  for (int k = 0; k < 3; ++k) cx[k*n + ip] = xyz[k];
  csf[ip] = sf;
  if (ifail == find_rz_nearby::kIfailDeferred) defer(dq, ip, rz_def);
  reduce_diag(diag, my_diag);
}

/* s1's deferred searches, one warp per queued particle (a lane each would run
 * the scans of 32 particles in lockstep), grid-stride over the queue. */
__global__ void push_s1_general_kernel(part_set part, fields_folded fields, double phi_search,
                                       double* cx, diagnostics* diag, defer_queue dq) {
  const std::size_t w0 = (blockIdx.x * std::size_t(blockDim.x) + threadIdx.x);
  if (w0 % jgx::kWarp) return;
  const std::size_t nw = gridDim.x * std::size_t(blockDim.x) / jgx::kWarp;
  const std::size_t nq = static_cast<std::size_t>(*dq.cnt);
  for (std::size_t i = w0 / jgx::kWarp; i < nq; i += nw) {
    diagnostics my_diag;
    s1_general_one(part, fields, phi_search, cx, dq, i, my_diag);
    reduce_diag(diag, my_diag);
  }
}

__global__ JGX_BOUNDS_PUSH void push_s2a_kernel(part_set part, fields_folded fields,
                                                double time, double timestep,
                                                double* cE, double* cB, const int* perm) {
  const std::size_t it = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  __shared__ fld_slot sh_sl[kShmMaxE];
  __shared__ int      sh_ids[kShmMaxE];
  __shared__ int      sh_w[kBlock / 32];
  const fields_s2a_d fs = stage_s2a_block(part, perm, fields, sh_sl, sh_ids, sh_w);
  if (it >= part.n_records) return;
  const std::size_t ip = static_cast<std::size_t>(perm[it]);
  const std::size_t n = part.n_records;

  double E_cart[3], B_cart[3];
  vpp_stage2a(part, ip, fs, time, timestep, E_cart, B_cart);

  for (int k = 0; k < 3; ++k) { cE[k*n + ip] = E_cart[k]; cB[k*n + ip] = B_cart[k]; }
}

__global__ JGX_BOUNDS_PUSH void push_s2b_kernel(part_set part, double mass, double timestep,
                                                const double* cx, const double* csf,
                                                const double* cE, const double* cB, double* crz) {
  const std::size_t ip = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  if (ip >= part.n_records) return;
  const std::size_t n = part.n_records;

  double xyz[3], E_cart[3], B_cart[3];
  for (int k = 0; k < 3; ++k) {
    xyz[k]    = cx[k*n + ip];
    E_cart[k] = cE[k*n + ip];
    B_cart[k] = cB[k*n + ip];
  }

  double rzphi[3];
  vpp_stage2b(part, ip, mass, timestep, xyz, csf[ip], E_cart, B_cart, rzphi);

  for (int k = 0; k < 3; ++k) crz[k*n + ip] = rzphi[k];
}

__global__ JGX_BOUNDS_NEWTON void push_s3_kernel(part_set part, fields_folded fields,
                                                 double phi_search, const double* crz,
                                                 diagnostics* diag, const int* perm,
                                                 defer_queue dq) {
  const std::size_t it = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  const fields_newton fs = newton_set(part, perm, fields, it);
  if (it >= part.n_records) return;
  const std::size_t ip = static_cast<std::size_t>(perm[it]);
  const std::size_t n = part.n_records;

  double rzphi[3];
  for (int k = 0; k < 3; ++k) rzphi[k] = crz[k*n + ip];

  int ifail = 0;
  diagnostics my_diag;
  vpp_stage3(part, ip, fs, phi_search, rzphi, ifail, my_diag);
  if (ifail == find_rz_nearby::kIfailDeferred) defer(dq, ip, nullptr);
  reduce_diag(diag, my_diag);
}

/* s3's deferred searches, as push_s1_general_kernel. */
__global__ void push_s3_general_kernel(part_set part, fields_folded fields, double phi_search,
                                       const double* crz, diagnostics* diag, defer_queue dq) {
  const std::size_t w0 = (blockIdx.x * std::size_t(blockDim.x) + threadIdx.x);
  if (w0 % jgx::kWarp) return;
  const std::size_t nw = gridDim.x * std::size_t(blockDim.x) / jgx::kWarp;
  const std::size_t nq = static_cast<std::size_t>(*dq.cnt);
  for (std::size_t i = w0 / jgx::kWarp; i < nq; i += nw) {
    diagnostics my_diag;
    s3_general_one(part, fields, phi_search, crz, dq, i, my_diag);
    reduce_diag(diag, my_diag);
  }
}

using jgx::device_buffer;
using jgx::grid_for;

} /* anonymous namespace */


extern "C" void jgx_device_runaway_evolution_evolve_REs(
    void* part_base, const jgx_record_desc* part_desc, size_t n_particles,
    void* el_base,   const jgx_record_desc* el_desc,   size_t n_elements,
    void* nd_base,   const jgx_record_desc* nd_desc,   size_t n_nodes,
    const void* interp_base, const jgx_record_desc* interp_desc,
    double* rhs_data, const size_t* rhs_ext, const size_t* idx,
    double mass, double time, double timestep, int32_t nstep, double phi_search,
    int32_t* not_found, double* nf_R, double* nf_Z,
    int32_t* bad_i_from, int32_t* bad_i_to) {

  if (n_particles == 0 || n_elements == 0) return;

  /* --- the packs: one contiguous H2D each, then a transpose on the device --- */
  const jgx::data::device_pack part_pk(*part_desc, n_particles);
  const jgx::data::device_pack el_pk(*el_desc, n_elements);
  const jgx::data::device_pack nd_pk(*nd_desc, n_nodes);
  part_pk.upload(part_base);
  el_pk.upload(el_base);
  nd_pk.upload(nd_base);

  /* The sort's destination. Only the packed block, not a second staging buffer:
   * nothing uploads or downloads through this one, the two blocks just take
   * turns being the live copy. */
  const device_buffer alt_blk(jgx::data::soa_block_bytes(*part_desc, n_particles));

  void* curr_base = part_pk.base();
  void* alt_base  = alt_blk.get();

  /* The interpolator is a record of count 1 -- six scalars read where they lie,
   * on the host, and carried into the kernel inside the set. */
  const fields_set fields = jorek::make_fields_set(
      jorek::element_set_soa::from_soa(el_pk.base(), *el_desc, n_elements),
      jorek::node_set_soa::from_soa(nd_pk.base(), *nd_desc, n_nodes),
      jorek::make_fields_interp_linear_set<double>(interp_base, *interp_desc));

  /* --- the folded coefficients: once per call, the stage's time and the push's
   * half-step time, constant over the substeps ---------------------------- */
  const double t_push = time + 5.0e-1*timestep;   /* as the pusher's calc_EBpsiU_reduced */
  const std::size_t n_fold = n_nodes * kNFold * kNDeg * kNTor;
  const device_buffer fold_stage(n_fold * sizeof(double));
  const device_buffer fold_push (n_fold * sizeof(double));
  const device_buffer fold_dpsi (n_nodes * kNDeg * kNTor * sizeof(double));
  fold_kernel<<<grid_for(n_fold, kBlock), kBlock>>>(fields.node_list, fields.interp, time,
                                                    fold_stage.as<double>(), nullptr, n_nodes);
  fold_kernel<<<grid_for(n_fold, kBlock), kBlock>>>(fields.node_list, fields.interp, t_push,
                                                    fold_push.as<double>(), fold_dpsi.as<double>(), n_nodes);
  /* the per-element geometry rows and vertex indices */
  const device_buffer geo_G(n_elements * kGeo * sizeof(double));
  const device_buffer geo_V(n_elements * kNVtx * sizeof(int));
  geo_kernel<<<grid_for(n_elements * kGeo, kBlock), kBlock>>>(fields.element_list, fields.node_list,
                                                              geo_G.as<double>(), geo_V.as<int>(), n_elements);
  const fields_folded f_stage{fields.element_list, fields.node_list, fields.interp,
                              fold_stage.as<double>(), fold_dpsi.as<double>(),
                              geo_G.as<double>(), geo_V.as<int>()};
  const fields_folded f_push {fields.element_list, fields.node_list, fields.interp,
                              fold_push.as<double>(),  fold_dpsi.as<double>(),
                              geo_G.as<double>(), geo_V.as<int>()};

  /* --- the feedback array ------------------------------------------------- */
  /*
   * Zeroed rather than uploaded: the Fortran array is accumulated into across
   * groups, so what comes back is this call's contribution and the host adds it.
   * That is also what frees the layout: rhs_view_acc, element-contiguous.
   */
  std::size_t rhs_size = 1;
  for (int d = 0; d < 5; ++d) rhs_size *= rhs_ext[d];

  const device_buffer rhs_buf(rhs_size * sizeof(double));
  const rhs_view_acc rhs(rhs_buf.as<double>(), rhs_ext);
  const jorek::re_projection_indices proj = { idx[0], idx[1], idx[2] };

  const device_buffer diag_buf(sizeof(diagnostics));

  /* --- the sort's working set --------------------------------------------- */
  const int n_bins = static_cast<int>(n_elements) + 1;
  const device_buffer hist(std::size_t(n_bins) * sizeof(int));     /* zeroed here, and by every scan */
  const device_buffer offsets(std::size_t(n_bins) * sizeof(int));
  const device_buffer cursors(std::size_t(n_bins) * sizeof(int));
  const device_buffer run_len(std::size_t(n_bins) * sizeof(int));
  const device_buffer slot(n_particles * sizeof(std::int32_t));

  const device_buffer orig_a(n_particles * sizeof(std::int32_t));
  const device_buffer orig_b(n_particles * sizeof(std::int32_t));
  std::int32_t* orig_curr = orig_a.as<std::int32_t>();
  std::int32_t* orig_alt  = orig_b.as<std::int32_t>();

  /* --- the projection staging --------------------------------------------- */
  /* Three arrays, not seven: (s, t, phi) are read straight from the sorted
   * particle set, which phase two holds anyway. */
  const device_buffer stg_Ppar (n_particles * sizeof(double));
  const device_buffer stg_Pperp(n_particles * sizeof(double));
  const device_buffer stg_jPhi (n_particles * sizeof(double));

  /* --- the push's carries: seven doubles per particle across s1 -> s2b -> s3,
   * E and B across s2a -> s2b; the resort's permutation ------------------- */
  const device_buffer car_xyz  (3 * n_particles * sizeof(double));
  const device_buffer car_sf   (n_particles * sizeof(double));
  const device_buffer car_rzphi(3 * n_particles * sizeof(double));
  const device_buffer car_E    (3 * n_particles * sizeof(double));
  const device_buffer car_B    (3 * n_particles * sizeof(double));
  const device_buffer perm_buf (n_particles * sizeof(int));
  diagnostics* const diag_dev = static_cast<diagnostics*>(diag_buf.get());

  /* --- the deferred searches' queue; 8 warps per block, 4 blocks per SM of an
   * H100: more warps than queued particles ---------------------------------- */
  const device_buffer dq_cnt (sizeof(int));
  const device_buffer dq_list(n_particles * sizeof(int));
  const device_buffer dq_rz  (3 * n_particles * sizeof(double));
  const defer_queue dq{dq_cnt.as<int>(), dq_list.as<int>(), dq_rz.as<double>(), n_particles};
  const unsigned grid_def = 4 * 132;

  /* --- the stage's and s2a's shared columns of harmonics (NVIDIA; none on
   * AMD), dynamic shared memory per block; past 48 KB a kernel has to opt in,
   * static and dynamic together ------------------------------------------------ */
  const std::size_t sm_fld = kSmFld;
  {
    static bool done = false;
    if (!done && sm_fld > 0) {
      done = true;
      const auto opt_in = [](const void* k, const std::size_t b, const char* name) {
        if (hipFuncSetAttribute(k, hipFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(b)) != hipSuccess)
          std::fprintf(stderr, " jgx: shared-memory opt-in of %zu B failed for %s\n", b, name);
      };
      opt_in(reinterpret_cast<const void*>(&proj_stage_kernel), sm_fld, "proj_stage_kernel");
      opt_in(reinterpret_cast<const void*>(&push_s2a_kernel),   sm_fld, "push_s2a_kernel");
    }
  }

  const unsigned grid_p = grid_for(n_particles, kBlock);
  const unsigned grid_e = static_cast<unsigned>(n_elements);

  iota_index<<<grid_p, kBlock>>>(orig_curr, n_particles);

  /* --- the step loop ------------------------------------------------------ */
  for (int k = 0; k < nstep; ++k) {
    part_set curr = part_set::from_soa(curr_base, *part_desc, n_particles);

    /* (1) sort by element. Nothing here is synchronous: the whole loop is queued
     * and the host does not wait on it until the jgx_c_synchronize below. */
    count_bins<<<grid_p, kBlock>>>(curr.i_elm.data, n_particles, n_bins,
                                   hist.as<int>());
    scan_bins<<<1, kScanThreads>>>(hist.as<int>(), offsets.as<int>(),
                                   cursors.as<int>(), run_len.as<int>(), n_bins);
    assign_slots<<<grid_p, kBlock>>>(curr.i_elm.data, n_particles, n_bins,
                                     cursors.as<int>(), slot.as<std::int32_t>());

    /* (2) move the records, and the original index with them */
    jgx_c_scatter(alt_base, curr_base, part_desc, n_particles,
                  slot.as<std::int32_t>());
    scatter_index<<<grid_p, kBlock>>>(orig_alt, orig_curr,
                                      slot.as<std::int32_t>(), n_particles);
    std::swap(curr_base, alt_base);
    std::swap(orig_curr, orig_alt);
    curr = part_set::from_soa(curr_base, *part_desc, n_particles);

    /* (3, 4) project: stage, then accumulate atomic-free */
    proj_stage_kernel<<<grid_p, kBlock, sm_fld>>>(curr, f_stage, mass, time,
                                          stg_Ppar.as<double>(),
                                          stg_Pperp.as<double>(),
                                          stg_jPhi.as<double>());
    proj_accumulate_kernel<<<grid_e, kAccGBlock>>>(
        curr, fields, offsets.as<int>(), run_len.as<int>(),
        stg_Ppar.as<double>(), stg_Pperp.as<double>(), stg_jPhi.as<double>(),
        rhs, proj);

    /* (5) push */
    (void)hipMemsetAsync(dq.cnt, 0, sizeof(int));
    push_s1_kernel<<<grid_p, kBlock>>>(curr, f_push, mass, timestep, phi_search,
                                       car_xyz.as<double>(), car_sf.as<double>(), diag_dev, dq);
    push_s1_general_kernel<<<grid_def, kBlock>>>(curr, f_push, phi_search,
                                                 car_xyz.as<double>(), diag_dev, dq);
    /* the resort: the particles in the order of the element search #1 found, for
     * s2a's slots and s3. Index only; the sort's buffers are free again, the
     * accumulate has read them. */
    count_bins<<<grid_p, kBlock>>>(curr.i_elm.data, n_particles, n_bins, hist.as<int>());
    scan_bins<<<1, kScanThreads>>>(hist.as<int>(), offsets.as<int>(),
                                   cursors.as<int>(), run_len.as<int>(), n_bins);
    assign_slots<<<grid_p, kBlock>>>(curr.i_elm.data, n_particles, n_bins,
                                     cursors.as<int>(), slot.as<std::int32_t>());
    perm_from_slot<<<grid_p, kBlock>>>(slot.as<std::int32_t>(), perm_buf.as<int>(), n_particles);
    push_s2a_kernel<<<grid_p, kBlock, sm_fld>>>(curr, f_push, time, timestep,
                                        car_E.as<double>(), car_B.as<double>(), perm_buf.as<int>());
    push_s2b_kernel<<<grid_p, kBlock>>>(curr, mass, timestep,
                                        car_xyz.as<double>(), car_sf.as<double>(),
                                        car_E.as<double>(), car_B.as<double>(),
                                        car_rzphi.as<double>());
    (void)hipMemsetAsync(dq.cnt, 0, sizeof(int));
    push_s3_kernel<<<grid_p, kBlock>>>(curr, f_push, phi_search, car_rzphi.as<double>(),
                                       diag_dev, perm_buf.as<int>(), dq);
    push_s3_general_kernel<<<grid_def, kBlock>>>(curr, f_push, phi_search,
                                                 car_rzphi.as<double>(), diag_dev, dq);
  }

  /* Undo the sorts: record rec goes back to the slot Fortran gave it. */
  jgx_c_scatter(alt_base, curr_base, part_desc, n_particles, orig_curr);
  std::swap(curr_base, alt_base);

  /* Both the launch error and the completion error, so nothing below reads a
   * buffer a failed kernel never wrote. */
  jgx_c_synchronize();

  /* --- back to the host --------------------------------------------------- */
  /* Both views over the same five extents, differing only in stride order, so
   * the un-permute is the identity in index space. Half a million elements once
   * per group-step, against a kernel that ran nstep times over every particle. */
  double* rhs_dev = new double[rhs_size];
  jgx_c_pull(rhs_dev, rhs_buf.get(), rhs_buf.bytes());
  const rhs_view_acc              src(rhs_dev, rhs_ext);
  const jorek::re_rhs_view        dst(rhs_data, rhs_ext);
  for (std::size_t v = 0; v < rhs_ext[4]; ++v)
    for (std::size_t it = 0; it < rhs_ext[3]; ++it)
      for (std::size_t ie = 0; ie < rhs_ext[2]; ++ie)
        for (std::size_t m = 0; m < rhs_ext[1]; ++m)
          for (std::size_t n = 0; n < rhs_ext[0]; ++n)
            dst(n, m, ie, it, v) += src(n, m, ie, it, v);
  delete[] rhs_dev;

  /* Only the particles were written; the mesh comes home unchanged and is
   * dropped with the packs. The unpack reads whichever block the swaps left the
   * restored copy in, which is not necessarily the pack's own. */
  part_pk.download(part_base, curr_base);

  diagnostics diag;
  jgx_c_pull(&diag, diag_buf.get(), sizeof(diagnostics));
  *not_found  = static_cast<int32_t>(diag.not_found);
  *nf_R       = diag.nf_R;
  *nf_Z       = diag.nf_Z;
  *bad_i_from = static_cast<int32_t>(diag.bad_i_from);
  *bad_i_to   = static_cast<int32_t>(diag.bad_i_to);
}
