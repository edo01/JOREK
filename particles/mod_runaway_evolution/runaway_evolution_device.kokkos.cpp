/* particles/mod_runaway_evolution/runaway_evolution_device.kokkos.cpp -- the
 * Kokkos device launcher of the runaway-electron kernel.
 *
 * The decomposition of runaway_evolution_device.hip.cpp, kernel for kernel, with
 * the physics of runaway_evolution_folded.h. Kokkos exposes no warp ballot, vote
 * or shuffle, so the three places the HIP launcher uses them are written with
 * team-level operations instead:
 *
 *   block_runs  the ballot and popcount that rank a block's runs become a
 *               team_scan of the run-start flags (team_runs);
 *   warp vote   eval_slot's vote asks whether every evaluating lane of a
 *               wavefront holds a slot. The slot is fixed by the prologue, so the
 *               prologue answers it once, per wavefront, in team scratch, under
 *               the barrier it has anyway (pre_vote);
 *   the sort    runs of equal bins in place of the warp-aggregated atomics
 *               (jgx/common/device_sort_kokkos.h).
 *
 * Launch bounds are per kernel (Kokkos::LaunchBounds), so all the kernels share
 * one unit. Each kernel is a named functor, which a kernel trace shows.
 *
 * The particle order is restored before the download, as in the HIP launcher.
 */
#include "particles/mod_runaway_evolution/runaway_evolution_device.h"
#include "particles/mod_runaway_evolution/runaway_evolution_folded.h"

#include "jgx/data/device_pack.h"
#include "jgx/data/device_buffer.h"
#include "jgx/common/device_sort_kokkos.h"
#include "jgx/cpp/backends/kokkos/kokkos_device.h"
#include "jgx/jgx_c_api.h"
#include "jgx/macros.h"
#include "jgx/device.h"

#include <cstddef>
#include <cstdint>
#include <utility>

namespace {

using namespace re_device;
namespace kb = jgx::kokkos_backend;

/* The per-particle kernels' bounds: kBlock threads, and the minimum number of
 * waves per SIMD on AMD (0: the block size alone, as the HIP launcher). Kokkos'
 * launch wrapper costs registers (s2b: the same body is 75 VGPRs in a bare HIP
 * kernel, 122 under Kokkos), so where that would cost a wave against the HIP
 * kernel the bound restores HIP's occupancy. Measured on MI300A (JET, TM),
 * per n_tor: a bound that spills more than it gains is left at 0.
 *
 * On CUDA W is the minimum number of resident blocks per SM, as the HIP
 * launcher's: 4 = 64 registers, 2 = 128 on an H100. The stage and the field
 * kernels (s2a, s2b) keep the harmonics in registers and spill under 64 at
 * n_tor >= 7 (s2a 3.1x slower, pitagora 11-09), so they get 2 there; the
 * searches (PUSH: s1, s3) and every kernel at n_tor <= 3 get 4. */
#if defined(KOKKOS_ENABLE_CUDA)
#ifndef JGX_KK_WAVES_STAGE
#define JGX_KK_WAVES_STAGE (JGX_N_TOR >= 7 ? 2 : 4)
#endif
#ifndef JGX_KK_WAVES_S2A
#define JGX_KK_WAVES_S2A (JGX_N_TOR >= 7 ? 2 : 4)
#endif
#ifndef JGX_KK_WAVES_S2B
#define JGX_KK_WAVES_S2B (JGX_N_TOR >= 7 ? 2 : 4)
#endif
#ifndef JGX_KK_WAVES_PUSH
#define JGX_KK_WAVES_PUSH 4
#endif
#endif
#ifndef JGX_KK_WAVES_STAGE
#define JGX_KK_WAVES_STAGE ((JGX_N_TOR > 1 && JGX_N_TOR <= 3) ? 0 : 3)
#endif
#ifndef JGX_KK_WAVES_S2A
#define JGX_KK_WAVES_S2A (JGX_N_TOR == 1 ? 2 : JGX_N_TOR <= 3 ? 0 : JGX_N_TOR <= 7 ? 4 : 0)
#endif
#ifndef JGX_KK_WAVES_S2B
#define JGX_KK_WAVES_S2B 0
#endif
#ifndef JGX_KK_WAVES_PUSH
#define JGX_KK_WAVES_PUSH 0
#endif

using bounded  = kb::bounded_team<kBlock>;     /* the HIP launcher's __launch_bounds__(kBlock) */
using bmember  = bounded::member_type;
using fmember  = kb::free_team::member_type;   /* unbounded, as HIP's accumulate and general kernels */

constexpr int kWaves = static_cast<int>(kBlock) / kb::kWarp;

/* eval_slot's vote, decided by the prologue: true when every lane of this
 * thread's wavefront that evaluates holds a slot. `&& p` keeps it exact for a
 * lane the prologue did not count. */
struct pre_vote {
  bool all;
  KOKKOS_FUNCTION bool operator()(const bool p) const { return all && p; }
};

/* The prologue's team scratch: the slots, their elements, the run count and the
 * per-wavefront vote. */
template<class Slot, int MaxE>
struct prologue_shm {
  Slot sl[MaxE];
  int  ids[MaxE];
  int  total;
  int  all[kWaves];
};

/* block_runs of the HIP launcher, every thread of the team: thread k holds
 * element e (-1 for none) and its predecessor's, prev. A run starts where they
 * differ; runs are ranked in thread order by a team scan of the start flags, and
 * run r < maxe gets slot r, ids[r] = its element. Returns this thread's slot (-1:
 * no element, or its run past the capacity); n_staged = staged runs. A lane with
 * an element and no slot clears its wavefront's vote, read after the staging
 * barrier. */
template<class Member, class Shm>
KOKKOS_INLINE_FUNCTION int team_runs(const Member& t, Shm& sh, const long long e,
                                     const long long prev, const int maxe, int& n_staged) {
  const int tid = t.team_rank();
  if (tid % kb::kWarp == 0) sh.all[tid / kb::kWarp] = 1;
  const int start = (e >= 0 && e != prev) ? 1 : 0;
  const int r = t.team_scan(start) + start - 1;   /* the scan opens with a barrier */
  if (tid == t.team_size() - 1) sh.total = r + 1;
  if (start && r < maxe) sh.ids[r] = static_cast<int>(e);
  const int j = (e >= 0 && r < maxe) ? r : -1;
  t.team_barrier();
  if (e >= 0 && j < 0) sh.all[tid / kb::kWarp] = 0;
  n_staged = sh.total < maxe ? sh.total : maxe;
  return j;
}

template<class Shm, class Member>
KOKKOS_INLINE_FUNCTION Shm& shm_of(const Member& t) {
  return *static_cast<Shm*>(t.team_scratch(0).get_shmem(sizeof(Shm)));
}

KOKKOS_INLINE_FUNCTION std::size_t particle_of(const bmember& t) {
  return static_cast<std::size_t>(t.league_rank()) * kBlock + static_cast<std::size_t>(t.team_rank());
}

/* First occurrence wins, elected by the compare-and-swap, as in the HIP
 * launcher. */
KOKKOS_INLINE_FUNCTION void reduce_diag(diagnostics* diag, const diagnostics& my_diag) {
  if (my_diag.not_found != 0 &&
      Kokkos::atomic_compare_exchange(&diag->not_found, decltype(diag->not_found)(0),
                                      my_diag.not_found) == 0) {
    diag->nf_R = my_diag.nf_R;
    diag->nf_Z = my_diag.nf_Z;
  }
  if (my_diag.bad_i_to != 0 &&
      Kokkos::atomic_compare_exchange(&diag->bad_i_to, decltype(diag->bad_i_to)(0),
                                      my_diag.bad_i_to) == 0) {
    diag->bad_i_from = my_diag.bad_i_from;
  }
}

/* Queue particle ip for the rerun of its search. */
KOKKOS_INLINE_FUNCTION void defer(const defer_queue& dq, const std::size_t ip, const double* rzphi) {
  dq.put(Kokkos::atomic_fetch_add(dq.cnt, 1), ip, rzphi);
}

/* --- once per call ---------------------------------------------------------- */

struct fold_kernel {
  nd_set_t nd;
  decltype(fields_set::interp) in;
  double t;
  double* C;
  double* D;
  KOKKOS_FUNCTION void operator()(const std::int64_t i) const {
    fold_one(nd, in, t, C, D, static_cast<std::size_t>(i));
  }
};

struct geo_kernel {
  el_set_t el;
  nd_set_t nd;
  double* G;
  int* V;
  KOKKOS_FUNCTION void operator()(const std::int64_t i) const {
    geo_one(el, nd, G, V, static_cast<std::size_t>(i));
  }
};

/* --- per step: the bookkeeping ---------------------------------------------- */

/* perm[slot[j]] = j: the particles in the resort's order. */
struct perm_from_slot {
  const std::int32_t* slot;
  int* perm;
  KOKKOS_FUNCTION void operator()(const std::int64_t j) const { perm[slot[j]] = static_cast<int>(j); }
};

struct zero_count {
  int* cnt;
  KOKKOS_FUNCTION void operator()(const std::int64_t) const { *cnt = 0; }
};

/* --- the projection --------------------------------------------------------- */

/* Phase one, thread per particle: the three velocity moments, with the weight. */
struct stage_kernel {
  part_set      part;
  fields_folded fields;
  double        mass;
  double        time;
  double*       stg_Ppar;
  double*       stg_Pperp;
  double*       stg_jPhi;
  using shm = prologue_shm<psi_slot, kStgMaxE>;

  KOKKOS_FUNCTION void operator()(const bmember& t) const {
    shm& sh = shm_of<shm>(t);
    const int tid = t.team_rank();
    const std::size_t ip = particle_of(t);
    int ns;
    const int j = team_runs(t, sh, elm_of(part, nullptr, ip),
                            tid > 0 ? elm_of(part, nullptr, ip - 1) : -1, kStgMaxE, ns);
    stage_psi(sh.sl, sh.ids, ns, fields, tid, static_cast<int>(kBlock));
    t.team_barrier();
    const fields_stg<pre_vote, no_col> fs{fields, sh.sl, j, no_col{},
                                          pre_vote{sh.all[tid / kb::kWarp] != 0}};
    if (ip >= part.n_records) return;

    const jorek::re_projection pr = jorek::re_project(part, ip, fs, mass, time);
    stg_Ppar [ip] = pr.m_Ppar  * pr.weight;
    stg_Pperp[ip] = pr.m_Pperp * pr.weight;
    stg_jPhi [ip] = pr.m_jPhi  * pr.weight;
  }
};

/* Phase two, team per element, thread per (nm, kKT harmonics): the HIP
 * proj_accumulate_kernel. The tiles are team scratch; phase (b) reads them
 * through LDS pointers (a scratch pointer is generic).
 *
 * Kokkos adds (team + 2) doubles of its own to every team's LDS, which at n_tor
 * = 1 would cost a team per CU against HIP (three fit there, two here). So the
 * moments share the basis row, in its padding (an odd 16 + 3 doubles), and at
 * n_tor = 1 there is no harmonic tile: the one harmonic is 1, and b * 1 is b.
 * Same values in the same order as the HIP tiles. */
constexpr int  kShBV    = (kNM + kNVar) | 1;
constexpr bool kHzTile  = kNTor > 1;

template<bool H> struct acc_shm_t {
  double bv[kProjTile][kShBV];        /* the basis row, then the three moments */
  double hz[kProjTile][kShHZ];
};
template<> struct acc_shm_t<false> {
  double bv[kProjTile][kShBV];
};
using acc_shm = acc_shm_t<kHzTile>;

template<class Shm>
KOKKOS_INLINE_FUNCTION void fill_hz(Shm& sh, const int q, const double phi) {
  if constexpr (kHzTile) {
    const std::size_t hz_ext[1] = { kNTor };
    const jgx::view<double, 1> HZ(&sh.hz[q][0], hz_ext);
    HZ(0) = 1.0;
    acc_modes(phi, HZ);
  } else {
    (void)sh; (void)q; (void)phi;
  }
}

template<class Shm>
KOKKOS_INLINE_FUNCTION double hz_at(const JGX_LDS Shm& sh, const int q, const int it) {
  if constexpr (kHzTile) return sh.hz[q][it];
  else { (void)sh; (void)q; (void)it; return 1.0; }
}

struct accumulate_kernel {
  part_set      part;
  fields_set    fields;
  const int*    run_start;
  const int*    run_len;
  const double* stg_Ppar;
  const double* stg_Pperp;
  const double* stg_jPhi;
  rhs_view_acc  rhs;
  jorek::re_projection_indices idx;

  KOKKOS_FUNCTION void operator()(const fmember& tm) const {
    acc_shm& sh = shm_of<acc_shm>(tm);
    const JGX_LDS acc_shm& shl = *(const JGX_LDS acc_shm*)&sh;
    const std::size_t ie = static_cast<std::size_t>(tm.league_rank());
    const int start = run_start[ie];
    const int cnt   = run_len[ie];

    /* unit u = l + kNM*chunk, l = n + kNDeg*m */
    const int  u    = tm.team_rank();
    const int  nthr = tm.team_size();
    const bool mine = (u < kUnits);
    const int  l    = u % kNM;
    const int  n    = l % kNDeg;
    const int  m    = l / kNDeg;
    const int  nm   = n * kNVtx + m;
    const int  it0  = (u / kNM) * kKT;

    double acc[kKT][kNVar], cmp[kKT][kNVar];
    for (int k = 0; k < kKT; ++k)
      for (int v = 0; v < kNVar; ++v) { acc[k][v] = 0.0; cmp[k][v] = 0.0; }

    for (int base = 0; base < cnt; base += kProjTile) {
      const int tile = (cnt - base < kProjTile) ? cnt - base : kProjTile;

      /* (a) one lane per tile particle works out its factor vectors, once. */
      for (int q = u; q < tile; q += nthr) {
        const std::size_t p = static_cast<std::size_t>(start + base + q);
        const std::size_t bf_ext[2] = { kNDeg, 4 };
        const jgx::view<double, 2, jgx::layout_right> HH(&sh.bv[q][0], bf_ext);
        basisfunctions::basisfunctions_2D_0_T(part.st(p, 0), part.st(p, 1), HH);
        sh.bv[q][kNM + 0] = stg_Ppar [p];
        sh.bv[q][kNM + 1] = stg_Pperp[p];
        sh.bv[q][kNM + 2] = stg_jPhi [p];
        fill_hz(sh, q, part.x(p, 2));
      }
      tm.team_barrier();

      /* (b) the tile's outer product into this thread's 3*kKT cells. */
      if (mine) {
        double s[kKT][kNVar];
        for (int k = 0; k < kKT; ++k)
          for (int v = 0; v < kNVar; ++v) s[k][v] = 0.0;
        for (int q = 0; q < tile; ++q) {
          const double b  = shl.bv[q][nm];
          const double v0 = shl.bv[q][kNM + 0];
          const double v1 = shl.bv[q][kNM + 1];
          const double v2 = shl.bv[q][kNM + 2];
          for (int k = 0; k < kKT; ++k) {
            if (it0 + k < kNTor) {
              const double tt = b * hz_at<acc_shm>(shl, q, it0 + k);
              s[k][0] += tt * v0;
              s[k][1] += tt * v1;
              s[k][2] += tt * v2;
            }
          }
        }
        for (int k = 0; k < kKT; ++k)
          for (int v = 0; v < kNVar; ++v) {
            const double y  = s[k][v] - cmp[k][v];
            const double tt = acc[k][v] + y;
            cmp[k][v] = (tt - acc[k][v]) - y;
            acc[k][v] = tt;
          }
      }
      tm.team_barrier();  /* the tile's rows are read; the next tile may overwrite */
    }

    if (!mine) return;
    const double sz = fields.element_list.size(ie, static_cast<std::size_t>(m),
                                               static_cast<std::size_t>(n));
    for (int k = 0; k < kKT; ++k) {
      if (it0 + k >= kNTor) continue;
      rhs(n, m, ie, it0 + k, idx.P_par)  += acc[k][0] * sz;
      rhs(n, m, ie, it0 + k, idx.P_perp) += acc[k][1] * sz;
      rhs(n, m, ie, it0 + k, idx.j_Phi)  += acc[k][2] * sz;
    }
  }
};

/* --- the push in four kernels: the stages of runaway_evolution_folded.h ---- */

struct s1_kernel {
  part_set      part;
  fields_folded fields;
  double        mass;
  double        timestep;
  double        phi_search;
  double*       cx;
  double*       csf;
  diagnostics*  diag;
  defer_queue   dq;

  KOKKOS_FUNCTION void operator()(const bmember& t) const {
    const std::size_t ip = particle_of(t);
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
};

/* The deferred searches, one wavefront per queued particle (lane 0 works; a lane
 * each would run the scans of a wavefront's particles in lockstep), striding
 * over the queue. */
struct general_stride {
  std::size_t i0, nw, nq;
  bool lead;
};

KOKKOS_INLINE_FUNCTION general_stride stride_of(const fmember& t, const defer_queue& dq) {
  const std::size_t w0 = static_cast<std::size_t>(t.league_rank()) * kBlock +
                         static_cast<std::size_t>(t.team_rank());
  const std::size_t nt = static_cast<std::size_t>(t.league_size()) * kBlock;
  return general_stride{w0 / kb::kWarp, nt / kb::kWarp, static_cast<std::size_t>(*dq.cnt),
                        w0 % kb::kWarp == 0};
}

struct s1_general_kernel {
  part_set      part;
  fields_folded fields;
  double        phi_search;
  double*       cx;
  diagnostics*  diag;
  defer_queue   dq;

  KOKKOS_FUNCTION void operator()(const fmember& t) const {
    const general_stride ws = stride_of(t, dq);
    if (!ws.lead) return;
    for (std::size_t i = ws.i0; i < ws.nq; i += ws.nw) {
      diagnostics my_diag;
      s1_general_one(part, fields, phi_search, cx, dq, i, my_diag);
      reduce_diag(diag, my_diag);
    }
  }
};

struct s2a_kernel {
  part_set      part;
  fields_folded fields;
  double        time;
  double        timestep;
  double*       cE;
  double*       cB;
  const int*    perm;
  using shm = prologue_shm<fld_slot, kShmMaxE>;

  KOKKOS_FUNCTION void operator()(const bmember& t) const {
    shm& sh = shm_of<shm>(t);
    const int tid = t.team_rank();
    const std::size_t it = particle_of(t);
    int ns;
    const int j = team_runs(t, sh, elm_of(part, perm, it),
                            tid > 0 ? elm_of(part, perm, it - 1) : -1, kShmMaxE, ns);
    stage_fld(sh.sl, sh.ids, ns, fields, want_deltas(fields), tid, static_cast<int>(kBlock));
    t.team_barrier();
    const fields_s2a<pre_vote, no_col> fs{fields, sh.sl, j, no_col{},
                                          pre_vote{sh.all[tid / kb::kWarp] != 0}};
    if (it >= part.n_records) return;
    const std::size_t ip = static_cast<std::size_t>(perm[it]);
    const std::size_t n = part.n_records;

    double E_cart[3], B_cart[3];
    vpp_stage2a(part, ip, fs, time, timestep, E_cart, B_cart);

    for (int k = 0; k < 3; ++k) { cE[k*n + ip] = E_cart[k]; cB[k*n + ip] = B_cart[k]; }
  }
};

struct s2b_kernel {
  part_set      part;
  double        mass;
  double        timestep;
  const double* cx;
  const double* csf;
  const double* cE;
  const double* cB;
  double*       crz;

  KOKKOS_FUNCTION void operator()(const bmember& t) const {
    const std::size_t ip = particle_of(t);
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
};

struct s3_kernel {
  part_set      part;
  fields_folded fields;
  double        phi_search;
  const double* crz;
  diagnostics*  diag;
  const int*    perm;
  defer_queue   dq;

  KOKKOS_FUNCTION void operator()(const bmember& t) const {
    const std::size_t it = particle_of(t);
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
};

struct s3_general_kernel {
  part_set      part;
  fields_folded fields;
  double        phi_search;
  const double* crz;
  diagnostics*  diag;
  defer_queue   dq;

  KOKKOS_FUNCTION void operator()(const fmember& t) const {
    const general_stride ws = stride_of(t, dq);
    if (!ws.lead) return;
    for (std::size_t i = ws.i0; i < ws.nq; i += ws.nw) {
      diagnostics my_diag;
      s3_general_one(part, fields, phi_search, crz, dq, i, my_diag);
      reduce_diag(diag, my_diag);
    }
  }
};

/* The launches, in the HIP launcher's geometry. */
template<unsigned W = JGX_KK_WAVES_PUSH, class F>
void per_particle(const char* name, const int grid, const F& f, const std::size_t scratch = 0) {
  static_assert(sizeof(F) < 4096, "the functor travels as a kernel argument");
  Kokkos::parallel_for(name, kb::teams<kb::bounded_team<kBlock, W>>(grid, static_cast<int>(kBlock), scratch), f);
}

template<class F>
void per_team(const char* name, const int grid, const int block, const F& f,
              const std::size_t scratch = 0) {
  static_assert(sizeof(F) < 4096, "the functor travels as a kernel argument");
  Kokkos::parallel_for(name, kb::teams<kb::free_team>(grid, block, scratch), f);
}

using jgx::device_buffer;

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

  /* --- the packs ------------------------------------------------------------ */
  const jgx::data::device_pack part_pk(*part_desc, n_particles);
  const jgx::data::device_pack el_pk(*el_desc, n_elements);
  const jgx::data::device_pack nd_pk(*nd_desc, n_nodes);
  part_pk.upload(part_base);
  el_pk.upload(el_base);
  nd_pk.upload(nd_base);

  const device_buffer alt_blk(jgx::data::soa_block_bytes(*part_desc, n_particles));
  void* curr_base = part_pk.base();
  void* alt_base  = alt_blk.get();

  const fields_set fields = jorek::make_fields_set(
      jorek::element_set_soa::from_soa(el_pk.base(), *el_desc, n_elements),
      jorek::node_set_soa::from_soa(nd_pk.base(), *nd_desc, n_nodes),
      jorek::make_fields_interp_linear_set<double>(interp_base, *interp_desc));

  /* --- the folded coefficients and the geometry rows, once per call ---------- */
  const double t_push = time + 5.0e-1*timestep;   /* as the pusher's calc_EBpsiU_reduced */
  const std::size_t n_fold = n_nodes * kNFold * kNDeg * kNTor;
  const device_buffer fold_stage(n_fold * sizeof(double));
  const device_buffer fold_push (n_fold * sizeof(double));
  const device_buffer fold_dpsi (n_nodes * kNDeg * kNTor * sizeof(double));
  kb::for_n("jorek::re_fold", n_fold,
            fold_kernel{fields.node_list, fields.interp, time, fold_stage.as<double>(), nullptr});
  kb::for_n("jorek::re_fold", n_fold,
            fold_kernel{fields.node_list, fields.interp, t_push, fold_push.as<double>(),
                        fold_dpsi.as<double>()});
  const device_buffer geo_G(n_elements * kGeo * sizeof(double));
  const device_buffer geo_V(n_elements * kNVtx * sizeof(int));
  kb::for_n("jorek::re_geo", n_elements * kGeo,
            geo_kernel{fields.element_list, fields.node_list, geo_G.as<double>(), geo_V.as<int>()});
  const fields_folded f_stage{fields.element_list, fields.node_list, fields.interp,
                              fold_stage.as<double>(), fold_dpsi.as<double>(),
                              geo_G.as<double>(), geo_V.as<int>()};
  const fields_folded f_push {fields.element_list, fields.node_list, fields.interp,
                              fold_push.as<double>(),  fold_dpsi.as<double>(),
                              geo_G.as<double>(), geo_V.as<int>()};

  /* --- the feedback array: this call's contribution, added on the host ------- */
  std::size_t rhs_size = 1;
  for (int d = 0; d < 5; ++d) rhs_size *= rhs_ext[d];
  const device_buffer rhs_buf(rhs_size * sizeof(double));
  const rhs_view_acc rhs(rhs_buf.as<double>(), rhs_ext);
  const jorek::re_projection_indices proj = { idx[0], idx[1], idx[2] };

  const device_buffer diag_buf(sizeof(diagnostics));
  diagnostics* const diag_dev = static_cast<diagnostics*>(diag_buf.get());

  /* --- the sort's working set ----------------------------------------------- */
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

  /* --- the projection staging and the push's carries ------------------------ */
  const device_buffer stg_Ppar (n_particles * sizeof(double));
  const device_buffer stg_Pperp(n_particles * sizeof(double));
  const device_buffer stg_jPhi (n_particles * sizeof(double));
  const device_buffer car_xyz  (3 * n_particles * sizeof(double));
  const device_buffer car_sf   (n_particles * sizeof(double));
  const device_buffer car_rzphi(3 * n_particles * sizeof(double));
  const device_buffer car_E    (3 * n_particles * sizeof(double));
  const device_buffer car_B    (3 * n_particles * sizeof(double));
  const device_buffer perm_buf (n_particles * sizeof(int));

  /* --- the deferred searches' queue ------------------------------------------ */
  const device_buffer dq_cnt (sizeof(int));
  const device_buffer dq_list(n_particles * sizeof(int));
  const device_buffer dq_rz  (3 * n_particles * sizeof(double));
  const defer_queue dq{dq_cnt.as<int>(), dq_list.as<int>(), dq_rz.as<double>(), n_particles};
  const int grid_def = 4 * 132;

  const int grid_p = static_cast<int>((n_particles + kBlock - 1) / kBlock);
  const int grid_e = static_cast<int>(n_elements);
  const std::size_t sh_stage = sizeof(stage_kernel::shm);
  const std::size_t sh_s2a   = sizeof(s2a_kernel::shm);
  const std::size_t sh_acc   = sizeof(acc_shm);

  jgx::iota_index(orig_curr, n_particles);

  /* --- the step loop: queued, not synchronised until after the loop ---------- */
  for (int k = 0; k < nstep; ++k) {
    part_set curr = part_set::from_soa(curr_base, *part_desc, n_particles);

    /* (1) sort by element */
    jgx::count_bins(curr.i_elm.data, n_particles, n_bins, hist.as<int>());
    jgx::scan_bins(hist.as<int>(), offsets.as<int>(), cursors.as<int>(), run_len.as<int>(), n_bins);
    jgx::assign_slots(curr.i_elm.data, n_particles, n_bins, cursors.as<int>(),
                      slot.as<std::int32_t>());

    /* (2) move the records, and the original index with them */
    jgx_c_scatter(alt_base, curr_base, part_desc, n_particles, slot.as<std::int32_t>());
    jgx::scatter_index(orig_alt, orig_curr, slot.as<std::int32_t>(), n_particles);
    std::swap(curr_base, alt_base);
    std::swap(orig_curr, orig_alt);
    curr = part_set::from_soa(curr_base, *part_desc, n_particles);

    /* (3, 4) project */
    per_particle<JGX_KK_WAVES_STAGE>("jorek::re_stage", grid_p,
                 stage_kernel{curr, f_stage, mass, time, stg_Ppar.as<double>(),
                              stg_Pperp.as<double>(), stg_jPhi.as<double>()},
                 sh_stage);
    per_team("jorek::re_accumulate", grid_e, static_cast<int>(kAccGBlock),
             accumulate_kernel{curr, fields, offsets.as<int>(), run_len.as<int>(),
                               stg_Ppar.as<double>(), stg_Pperp.as<double>(),
                               stg_jPhi.as<double>(), rhs, proj},
             sh_acc);

    /* (5) push */
    kb::for_n("jorek::re_zero_count", 1, zero_count{dq.cnt});
    per_particle("jorek::re_s1", grid_p,
                 s1_kernel{curr, f_push, mass, timestep, phi_search, car_xyz.as<double>(),
                           car_sf.as<double>(), diag_dev, dq});
    per_team("jorek::re_s1_general", grid_def, static_cast<int>(kBlock),
             s1_general_kernel{curr, f_push, phi_search, car_xyz.as<double>(), diag_dev, dq});
    /* the resort, index only */
    jgx::count_bins(curr.i_elm.data, n_particles, n_bins, hist.as<int>());
    jgx::scan_bins(hist.as<int>(), offsets.as<int>(), cursors.as<int>(), run_len.as<int>(), n_bins);
    jgx::assign_slots(curr.i_elm.data, n_particles, n_bins, cursors.as<int>(),
                      slot.as<std::int32_t>());
    kb::for_n("jorek::re_perm", n_particles, perm_from_slot{slot.as<std::int32_t>(), perm_buf.as<int>()});
    per_particle<JGX_KK_WAVES_S2A>("jorek::re_s2a", grid_p,
                 s2a_kernel{curr, f_push, time, timestep, car_E.as<double>(), car_B.as<double>(),
                            perm_buf.as<int>()},
                 sh_s2a);
    per_particle<JGX_KK_WAVES_S2B>("jorek::re_s2b", grid_p,
                 s2b_kernel{curr, mass, timestep, car_xyz.as<double>(), car_sf.as<double>(),
                            car_E.as<double>(), car_B.as<double>(), car_rzphi.as<double>()});
    kb::for_n("jorek::re_zero_count", 1, zero_count{dq.cnt});
    per_particle("jorek::re_s3", grid_p,
                 s3_kernel{curr, f_push, phi_search, car_rzphi.as<double>(), diag_dev,
                           perm_buf.as<int>(), dq});
    per_team("jorek::re_s3_general", grid_def, static_cast<int>(kBlock),
             s3_general_kernel{curr, f_push, phi_search, car_rzphi.as<double>(), diag_dev, dq});
  }

  /* Undo the sorts. */
  jgx_c_scatter(alt_base, curr_base, part_desc, n_particles, orig_curr);
  std::swap(curr_base, alt_base);

  jgx_c_synchronize();

  /* --- back to the host: un-permute the element-contiguous feedback ----------- */
  double* rhs_dev = new double[rhs_size];
  jgx_c_pull(rhs_dev, rhs_buf.get(), rhs_buf.bytes());
  const rhs_view_acc       src(rhs_dev, rhs_ext);
  const jorek::re_rhs_view dst(rhs_data, rhs_ext);
  for (std::size_t v = 0; v < rhs_ext[4]; ++v)
    for (std::size_t it = 0; it < rhs_ext[3]; ++it)
      for (std::size_t ie = 0; ie < rhs_ext[2]; ++ie)
        for (std::size_t m = 0; m < rhs_ext[1]; ++m)
          for (std::size_t n = 0; n < rhs_ext[0]; ++n)
            dst(n, m, ie, it, v) += src(n, m, ie, it, v);
  delete[] rhs_dev;

  part_pk.download(part_base, curr_base);

  diagnostics diag;
  jgx_c_pull(&diag, diag_buf.get(), sizeof(diagnostics));
  *not_found  = static_cast<int32_t>(diag.not_found);
  *nf_R       = diag.nf_R;
  *nf_Z       = diag.nf_Z;
  *bad_i_from = static_cast<int32_t>(diag.bad_i_from);
  *bad_i_to   = static_cast<int32_t>(diag.bad_i_to);
}
