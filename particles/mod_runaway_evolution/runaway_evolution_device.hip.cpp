/* particles/mod_runaway_evolution/runaway_evolution_device.hip.cpp -- the
 * device launcher of the runaway-electron kernel.
 *
 * The per-particle physics is not duplicated here: re_project, re_deposit and
 * volume_preserving_push_jorek come from the headers the host arm uses. What is
 * here is the decomposition -- which thread does which piece of one step.
 *
 * One step is five launches:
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
 *   5. push_kernel                            -- thread per particle, in place.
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
#include <utility>

/* Same switch as the host shim: find_RZ_nearby takes the DEBUG build as a
 * template parameter rather than reading the preprocessor itself. */
#ifdef DEBUG
static constexpr bool kFindRZNearbyDebug = true;
#else
static constexpr bool kFindRZNearbyDebug = false;
#endif

namespace {

using part_set    = jorek::particle_kin_rel_set_soa;
using fields_set  = jorek::fields_linear_set_soa;
using diagnostics = kinetic_relativistic::push_diagnostics;

constexpr int kNDeg = JGX_N_DEGREES;
constexpr int kNVtx = JGX_N_VERTEX_MAX;
constexpr int kNTor = JGX_N_TOR;
constexpr int kNVar = 3;                     /* P_par, P_perp, j_Phi */

constexpr unsigned kBlock = 256;             /* the per-particle kernels */

/* The pusher takes all 254 registers sm_90 allows -- two inlined find_RZ_nearby
 * Newton loops and a field evaluation, each with its own 48-double basis-function
 * scratch -- which leaves 8 warps per SM. Capping it with __launch_bounds__ was
 * measured and does not pay: 170 registers (12 warps, 40 bytes of spill) came out
 * 10% SLOWER and 128 (16 warps, 460 bytes) came out level. The pusher is not
 * short of warps; it is a long dependent chain and a divergent neighbour walk.
 * Do not re-propose a register cap without a measurement that says otherwise. */

/* Particles whose factor vectors are held in shared memory at once. The runs are
 * n_particles/n_elements long, about a hundred per rank at production sizes, so
 * one tile usually covers a whole run. */
constexpr int kProjTile = 128;

/* Row widths padded to an odd number of doubles. In the cooperative store one
 * lane owns a tile particle and writes its whole row, so for a fixed column the
 * per-lane address stride is the row length: a length sharing a factor with the
 * 32 banks serialises the store (n_degrees*n_vertex_max = 16 gives a 16-way
 * conflict). An odd width is coprime with the bank count, so the lanes land on
 * distinct banks. The reads are at a loop-uniform row, which broadcasts either
 * way. */
constexpr int kShBF = (kNDeg * kNVtx) | 1;
constexpr int kShHZ = (kNTor) | 1;
constexpr int kShVW = (kNVar) | 1;

/* The accumulate as an outer product. Per element the cells are
 *
 *   F[nm, it, var] = SUM_p bf_p[nm] * hz_p[it] * vw_p[var],
 *
 * a (16 x run) by (run x n_tor*3) product. A thread owns one nm and kKT toroidal
 * harmonics with all three moments: per particle it loads bf once, kKT hz and
 * three vw for 3*kKT products, where one thread per cell would load three per
 * product. Every cell sums its particles in the same order with the same
 * association, (bf*hz)*vw, then one Kahan step per tile.
 *
 * The 16 nm of one chunk are 16 consecutive lanes, n fastest, and the device
 * feedback buffer is element-contiguous (rhs_view_acc), so the final += of a
 * half warp is 16 consecutive doubles. Threads past kUnits only help fill the
 * tile; the block is at least kAccGMin wide so that the fill keeps one lane per
 * particle.
 */
constexpr int      kNM        = kNDeg * kNVtx;
constexpr int      kKT        = 1;
constexpr int      kChunks    = (kNTor + kKT - 1) / kKT;
constexpr int      kUnits     = kNM * kChunks;
constexpr unsigned kAccGMin   = 128;
constexpr unsigned kAccGBlock = ((kUnits + 31) / 32) * 32 > kAccGMin
                              ? ((kUnits + 31) / 32) * 32 : kAccGMin;

/* (n, m, i_tor, var) fastest-first inside one element, elements outermost. */
using rhs_view_acc = jgx::view<double, 5, jgx::layout_perm<0, 1, 3, 4, 2>>;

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
/*  the three physics kernels                                                 */
/* ------------------------------------------------------------------------- */

/* Projection, phase one: the field evaluation, thread per particle.
 *
 * The weight is folded in here so a lost particle stages three zeros and phase
 * two needs no branch for it -- though it never reads one anyway, the lost run
 * being past the last element bin.
 */
__global__ void proj_stage_kernel(part_set part, fields_set fields,
                                  double mass, double time,
                                  double* __restrict__ stg_Ppar,
                                  double* __restrict__ stg_Pperp,
                                  double* __restrict__ stg_jPhi) {
  const std::size_t ip = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  if (ip >= part.n_records) return;

  const jorek::re_projection pr = jorek::re_project(part, ip, fields, mass, time);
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
      interp::mode_moivre_explicit(part.x(p, 2), HZ, JGX_N_TOR, JGX_N_PERIOD);

      sh_vw[q][0] = stg_Ppar [p];
      sh_vw[q][1] = stg_Pperp[p];
      sh_vw[q][2] = stg_jPhi [p];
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

/* The pusher, thread per particle, in place.
 *
 * In place rather than into a second buffer: the projection has already been
 * accumulated by the time this launches, so there is no reader left to protect,
 * and the sort's own destination block is the only spare copy needed.
 */
__global__ void push_kernel(part_set part, fields_set fields, double mass,
                            double time, double timestep, double phi_search,
                            diagnostics* diag) {
  const std::size_t ip = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  if (ip >= part.n_records) return;

  /* ifail is written by every push and read by none of them, here as in the
   * Fortran -- a lost particle shows up as i_elm <= 0. */
  int ifail = 0;
  diagnostics my_diag;
  kinetic_relativistic::volume_preserving_push_jorek<kFindRZNearbyDebug>(
      part, ip, fields, mass, time, timestep, phi_search, ifail, my_diag);

  /* First occurrence wins, as it does under the host launcher's critical
   * section -- and which occurrence that is depends on the schedule there too.
   * The compare-and-swap is what elects the writer: whoever flips the flag from
   * zero owns the fields that go with it. */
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
    proj_stage_kernel<<<grid_p, kBlock>>>(curr, fields, mass, time,
                                          stg_Ppar.as<double>(),
                                          stg_Pperp.as<double>(),
                                          stg_jPhi.as<double>());
    proj_accumulate_kernel<<<grid_e, kAccGBlock>>>(
        curr, fields, offsets.as<int>(), run_len.as<int>(),
        stg_Ppar.as<double>(), stg_Pperp.as<double>(), stg_jPhi.as<double>(),
        rhs, proj);

    /* (5) push */
    push_kernel<<<grid_p, kBlock>>>(curr, fields, mass, time, timestep,
                                    phi_search,
                                    static_cast<diagnostics*>(diag_buf.get()));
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
