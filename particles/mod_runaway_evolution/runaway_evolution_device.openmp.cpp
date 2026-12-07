/* particles/mod_runaway_evolution/runaway_evolution_device.openmp.cpp -- the
 * OpenMP offload launcher of the runaway-electron kernel.
 *
 * The decomposition of runaway_evolution_device.hip.cpp, kernel for kernel, with
 * the physics of runaway_evolution_folded.h. A HIP block is a team, threadIdx.x
 * the thread number of its parallel region (jgx/cpp/backends/openmp/
 * openmp_device.h). OpenMP has no warp ballot, vote or shuffle, so the places
 * the HIP launcher uses them are written with team memory instead:
 *
 *   block_runs  the ballot of the run starts becomes one 64-bit mask per
 *               wavefront in team memory, set with an atomic OR; the ranks are
 *               the same popcounts;
 *   warp vote   eval_slot's vote asks whether every evaluating lane of a
 *               wavefront holds a slot. The slot is fixed by the prologue, so the
 *               prologue answers it once, per wavefront, in team memory (pre_vote);
 *   the sort    key groups in team memory in place of warp_bin_add
 *               (jgx/common/device_sort_openmp.h).
 *
 * A target region is synchronous: the device idles ~15 us between two launches on
 * MI300A, where a HIP launch queues behind the running kernel (nowait + depend
 * does not help). So the launcher fuses whatever a thread can finish on its own
 * data, 8 launches per step against HIP's 19:
 *
 *   sort         the count runs in the tail of the kernel that settles the
 *                elements (s1 for the resort, the push for the next step), the
 *                assign moves the records itself;
 *   s1           with the deferred searches rerun in place (JGX_OMP_INLINE_GENERAL);
 *   push         s2a, s2b and s3 of particle perm[it] in one thread, E, B and the
 *                new position in registers, the deferred searches in place.
 *
 * The rerun of a deferred search is the search the inline one would have run,
 * so the results are those of the HIP launcher. With JGX_OMP_INLINE_GENERAL=0 the
 * searches go to queues and kernels of their own, and the counts are launches.
 *
 * Every kernel's functor is uploaded once per call and read back through the
 * constant address space (openmp_device.h): a firstprivate struct would be copied
 * by every launch. The particle order is restored before the download, as in the
 * HIP launcher.
 */
#include "particles/mod_runaway_evolution/runaway_evolution_device.h"
#include "particles/mod_runaway_evolution/runaway_evolution_folded.h"

#include "jgx/data/device_pack.h"
#include "jgx/data/device_buffer.h"
#include "jgx/common/device_sort_openmp.h"
#include "jgx/cpp/backends/openmp/openmp_device.h"
#include "jgx/jgx_c_api.h"
#include "jgx/macros.h"
#include "jgx/device.h"

#include <cstddef>
#include <cstdint>
#include <utility>

#ifndef JGX_OMP_INLINE_GENERAL
#define JGX_OMP_INLINE_GENERAL 1
#endif

namespace {

using namespace re_device;
namespace ob = jgx::openmp_backend;

constexpr int kWaves = static_cast<int>(kBlock) / ob::kWarp;

/* eval_slot's vote, decided by the prologue: true when every lane of this
 * thread's wavefront that evaluates holds a slot. `&& p` keeps it exact for a
 * lane the prologue did not count. */
struct pre_vote {
  bool all;
  bool operator()(const bool p) const { return all && p; }
};

/* The prologue's team memory: the slots, their elements, the run starts of each
 * wavefront and its vote. */
template<class Slot, int MaxE>
struct prologue_shm {
  Slot               sl[MaxE];
  int                ids[MaxE];
  unsigned long long mask[kWaves];
  int                all[kWaves];
};

/* block_runs of the HIP launcher, every thread of the team: thread k holds
 * element e (-1 for none) and its predecessor's, prev. A run starts where they
 * differ; runs are ranked in thread order from the wavefronts' masks of run
 * starts, and run r < maxe gets slot r, ids[r] = its element. Returns this
 * thread's slot (-1: no element, or its run past the capacity); n_staged = staged
 * runs. A lane with an element and no slot clears its wavefront's vote. */
template<class Shm>
inline int block_runs(Shm& sh, const int tid, const long long e, const long long prev,
                      const int maxe, int& n_staged) {
  const int lane = tid % ob::kWarp;
  const int w    = tid / ob::kWarp;
  if (lane == 0) { sh.mask[w] = 0ull; sh.all[w] = 1; }
  ob::block_sync();
  const bool start = (e >= 0 && e != prev);
  if (start) ob::block_fetch_or(&sh.mask[w], 1ull << lane);
  ob::block_sync();
  int before = 0, total = 0;
  for (int i = 0; i < kWaves; ++i) {
    const int c = __builtin_popcountll(sh.mask[i]);
    if (i < w) before += c;
    total += c;
  }
  const unsigned long long upto = lane == 63 ? ~0ull : (2ull << lane) - 1ull;
  const int r = before + __builtin_popcountll(sh.mask[w] & upto) - 1;
  if (start && r < maxe) sh.ids[r] = static_cast<int>(e);
  n_staged = total < maxe ? total : maxe;
  const int j = (e >= 0 && r < maxe) ? r : -1;
  if (e >= 0 && j < 0) sh.all[w] = 0;
  ob::block_sync();
  return j;
}

/* First occurrence wins, elected by the compare-and-swap, as in the HIP
 * launcher. */
inline void reduce_diag(diagnostics* diag, const diagnostics& my_diag) {
  if (my_diag.not_found != 0 && ob::cas(&diag->not_found, 0, my_diag.not_found)) {
    diag->nf_R = my_diag.nf_R;
    diag->nf_Z = my_diag.nf_Z;
  }
  if (my_diag.bad_i_to != 0 && ob::cas(&diag->bad_i_to, 0, my_diag.bad_i_to)) {
    diag->bad_i_from = my_diag.bad_i_from;
  }
}

/* Queue particle ip for the rerun of its search. */
inline void defer(const defer_queue& dq, const std::size_t ip, const double* rzphi) {
  dq.put(ob::fetch_add(dq.cnt, 1), ip, rzphi);
}

/* --- once per call ---------------------------------------------------------- */

struct fold_kernel {
  nd_set_t nd;
  decltype(fields_set::interp) in;
  double t;
  double* C;
  double* D;
  void operator()(const std::size_t i) const { fold_one(nd, in, t, C, D, i); }
};

struct geo_kernel {
  el_set_t el;
  nd_set_t nd;
  double* G;
  int* V;
  void operator()(const std::size_t i) const { geo_one(el, nd, G, V, i); }
};

/* --- the projection --------------------------------------------------------- */

/* Phase one, thread per particle: the three velocity moments, with the weight.
 * Also empties the deferred queues of s1 and s3, when there are queues. */
struct stage_kernel {
  part_set      part;
  fields_folded fields;
  double        mass;
  double        time;
  double*       stg_Ppar;
  double*       stg_Pperp;
  double*       stg_jPhi;
  int*          dq_cnt;    /* two counters, s1's and s3's */
  using shm = prologue_shm<psi_slot, kStgMaxE>;

  void operator()(const int b, const int tid, shm& sh) const {
    const std::size_t ip = static_cast<std::size_t>(b) * kBlock + static_cast<std::size_t>(tid);
    if (!JGX_OMP_INLINE_GENERAL && b == 0 && tid < 2) dq_cnt[tid] = 0;
    int ns;
    const int j = block_runs(sh, tid, elm_of(part, nullptr, ip),
                             tid > 0 ? elm_of(part, nullptr, ip - 1) : -1, kStgMaxE, ns);
    stage_psi(sh.sl, sh.ids, ns, fields, tid, static_cast<int>(kBlock));
    ob::block_sync();
    const fields_stg<pre_vote, no_col> fs{fields, sh.sl, j, no_col{}, pre_vote{sh.all[tid / ob::kWarp] != 0}};
    if (ip >= part.n_records) return;

    const jorek::re_projection pr = jorek::re_project(part, ip, fs, mass, time);
    stg_Ppar [ip] = pr.m_Ppar  * pr.weight;
    stg_Pperp[ip] = pr.m_Pperp * pr.weight;
    stg_jPhi [ip] = pr.m_jPhi  * pr.weight;
  }
};

/* Phase two, team per element, thread per (nm, kKT harmonics): the HIP
 * proj_accumulate_kernel, tiles in team memory. */
struct acc_shm {
  double bf[kProjTile][kShBF];
  double hz[kProjTile][kShHZ];
  double vw[kProjTile][kShVW];
};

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

  void operator()(const int b, const int u, acc_shm& sh) const {
    const std::size_t ie = static_cast<std::size_t>(b);
    const int start = run_start[ie];
    const int cnt   = run_len[ie];

    /* unit u = l + kNM*chunk, l = n + kNDeg*m */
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
      const int tile = (cnt - base < kProjTile) ? cnt - base : kProjTile;

      /* (a) one lane per tile particle works out its factor vectors, once. */
      for (int q = u; q < tile; q += static_cast<int>(kAccGBlock)) {
        const std::size_t p = static_cast<std::size_t>(start + base + q);
        const std::size_t bf_ext[2] = { kNDeg, 4 };
        const std::size_t hz_ext[1] = { kNTor };
        const jgx::view<double, 2, jgx::layout_right> HH(&sh.bf[q][0], bf_ext);
        const jgx::view<double, 1> HZ(&sh.hz[q][0], hz_ext);
        basisfunctions::basisfunctions_2D_0_T(part.st(p, 0), part.st(p, 1), HH);
        sh.vw[q][0] = stg_Ppar [p];
        sh.vw[q][1] = stg_Pperp[p];
        sh.vw[q][2] = stg_jPhi [p];
        HZ(0) = 1.0;
        acc_modes(part.x(p, 2), HZ);
      }
      ob::block_sync();

      /* (b) the tile's outer product into this thread's 3*kKT cells. */
      if (mine) {
        double s[kKT][kNVar];
#pragma unroll
        for (int k = 0; k < kKT; ++k)
#pragma unroll
          for (int v = 0; v < kNVar; ++v) s[k][v] = 0.0;
        for (int q = 0; q < tile; ++q) {
          const double bq = sh.bf[q][nm];
          const double v0 = sh.vw[q][0];
          const double v1 = sh.vw[q][1];
          const double v2 = sh.vw[q][2];
#pragma unroll
          for (int k = 0; k < kKT; ++k) {
            if (it0 + k < kNTor) {
              const double t = bq * sh.hz[q][it0 + k];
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
      ob::block_sync();  /* the tile's rows are read; the next tile may overwrite */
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
};

/* --- the push: s1, then s2a + s2b + s3 in one kernel ----------------------- */

/* The deferred searches' reruns for one particle, in its own thread: s1_general_one
 * and s3_general_one of runaway_evolution_folded.h with the queue entry in hand. */
inline void s1_rerun(part_set& part, const fields_folded& f, const double phi_search, double* cx,
                     const std::size_t ip, const double rz[3], diagnostics& diag) {
  const std::size_t n = part.n_records;
  const fields_newton fs = general_set(part, f, ip);
  int ifail = 0;
  kinetic_relativistic::find_particle_st<kFindRZNearbyDebug>(part, ip, fs, rz[0], rz[1], phi_search,
                                                             ifail, diag);
  if (part.i_elm(ip) <= 0) {
    for (int k = 0; k < 3; ++k) cx[k*n + ip] = 0.0;   /* lost: the carry vpp_stage1 leaves */
  } else {
    for (int k = 0; k < 3; ++k) part.x(ip, k) = rz[k];
  }
}

inline void s3_rerun(part_set& part, const fields_folded& f, const double phi_search,
                     const std::size_t ip, const double rzphi[3], diagnostics& diag) {
  const fields_newton fs = general_set(part, f, ip);
  int ifail = 0;
  kinetic_relativistic::find_particle_st<kFindRZNearbyDebug>(part, ip, fs, rzphi[0], rzphi[1],
                                                             phi_search, ifail, diag);
  for (int k = 0; k < 3; ++k) part.x(ip, k) = rzphi[k];
}

/* The count of the sort that follows, in a kernel's tail: kBlock keys. */
struct count_shm {
  int keys[kBlock];
};

/* s1: the first half step and search #1; then, with the searches inline, the
 * count of the resort by the element it found. */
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
  int*          hist;
  int           n_bins;
  using shm = count_shm;

  void operator()(const int b, const int tid, shm& sh) const {
    const std::size_t ip = static_cast<std::size_t>(b) * kBlock + static_cast<std::size_t>(tid);
    const std::size_t n = part.n_records;
    const bool have = ip < n;
    if (have) {
      const fields_newton fs = newton_set(part, nullptr, fields, ip);
      int ifail = 0;
      diagnostics my_diag;
      double xyz[3], sf, rz_def[3];
      part_set p = part;
      vpp_stage1(p, ip, fs, mass, timestep, phi_search, ifail, my_diag, xyz, sf, rz_def);
      for (int k = 0; k < 3; ++k) cx[k*n + ip] = xyz[k];
      csf[ip] = sf;
      reduce_diag(diag, my_diag);
      if (ifail == find_rz_nearby::kIfailDeferred) {
        if (JGX_OMP_INLINE_GENERAL) {
          diagnostics g_diag;
          s1_rerun(p, fields, phi_search, cx, ip, rz_def, g_diag);
          reduce_diag(diag, g_diag);
        } else {
          defer(dq, ip, rz_def);
        }
      }
    }
    if (JGX_OMP_INLINE_GENERAL)
      jgx::block_count(sh.keys, tid, have, have ? static_cast<int>(part.i_elm(ip)) : 0, n_bins, hist);
  }
};

/* The deferred searches, one wavefront per queued particle (lane 0 works; a lane
 * each would run the scans of a wavefront's particles in lockstep), striding
 * over the queue. Only without JGX_OMP_INLINE_GENERAL. */
struct s1_general_kernel {
  part_set      part;
  fields_folded fields;
  double        phi_search;
  double*       cx;
  diagnostics*  diag;
  defer_queue   dq;
  int           grid;

  void operator()(const int b, const int tid) const {
    const std::size_t w0 = static_cast<std::size_t>(b) * kBlock + static_cast<std::size_t>(tid);
    if (w0 % ob::kWarp) return;
    const std::size_t nw = static_cast<std::size_t>(grid) * kBlock / ob::kWarp;
    const std::size_t nq = static_cast<std::size_t>(*dq.cnt);
    for (std::size_t i = w0 / ob::kWarp; i < nq; i += nw) {
      diagnostics my_diag;
      part_set p = part;
      s1_general_one(p, fields, phi_search, cx, dq, i, my_diag);
      reduce_diag(diag, my_diag);
    }
  }
};

/* s2a, s2b and s3 of particle perm[it]: the field evaluation from the block's
 * slots (s2a's prologue), the second half step, search #2; then, with the searches
 * inline, the count of the next step's sort. Particle ip is this thread's from the
 * prologue on, so the stages need no carries between them. */
struct push2_shm {
  prologue_shm<fld_slot, kShmMaxE> pro;
  int keys[kBlock];
};

struct push2_kernel {
  part_set      part;
  fields_folded fields;
  double        mass;
  double        time;
  double        timestep;
  double        phi_search;
  const double* cx;
  const double* csf;
  diagnostics*  diag;
  const int*    perm;
  defer_queue   dq;
  double*       crz;       /* the queued particles' positions (no inline searches) */
  int*          hist;
  int           n_bins;
  using shm = push2_shm;

  void operator()(const int b, const int tid, shm& sh) const {
    const std::size_t it = static_cast<std::size_t>(b) * kBlock + static_cast<std::size_t>(tid);
    const std::size_t n = part.n_records;
    int ns;
    const int j = block_runs(sh.pro, tid, elm_of(part, perm, it),
                             tid > 0 ? elm_of(part, perm, it - 1) : -1, kShmMaxE, ns);
    stage_fld(sh.pro.sl, sh.pro.ids, ns, fields, want_deltas(fields), tid, static_cast<int>(kBlock));
    ob::block_sync();
    const bool have = it < n;
    std::size_t ip = 0;
    if (have) {
      ip = static_cast<std::size_t>(perm[it]);
      part_set p = part;
      const fields_s2a<pre_vote, no_col> fs{fields, sh.pro.sl, j, no_col{},
                                            pre_vote{sh.pro.all[tid / ob::kWarp] != 0}};
      double E_cart[3], B_cart[3];
      vpp_stage2a(p, ip, fs, time, timestep, E_cart, B_cart);

      double xyz[3];
      for (int k = 0; k < 3; ++k) xyz[k] = cx[k*n + ip];
      double rzphi[3];
      vpp_stage2b(p, ip, mass, timestep, xyz, csf[ip], E_cart, B_cart, rzphi);

      const fields_newton fn = newton_set(p, perm, fields, it);
      int ifail = 0;
      diagnostics my_diag;
      vpp_stage3(p, ip, fn, phi_search, rzphi, ifail, my_diag);
      reduce_diag(diag, my_diag);
      if (ifail == find_rz_nearby::kIfailDeferred) {
        if (JGX_OMP_INLINE_GENERAL) {
          diagnostics g_diag;
          s3_rerun(p, fields, phi_search, ip, rzphi, g_diag);
          reduce_diag(diag, g_diag);
        } else {
          for (int k = 0; k < 3; ++k) crz[k*n + ip] = rzphi[k];
          defer(dq, ip, nullptr);
        }
      }
    }
    if (JGX_OMP_INLINE_GENERAL)
      jgx::block_count(sh.keys, tid, have, have ? static_cast<int>(part.i_elm(ip)) : 0, n_bins, hist);
  }
};

struct s3_general_kernel {
  part_set      part;
  fields_folded fields;
  double        phi_search;
  const double* crz;
  diagnostics*  diag;
  defer_queue   dq;
  int           grid;

  void operator()(const int b, const int tid) const {
    const std::size_t w0 = static_cast<std::size_t>(b) * kBlock + static_cast<std::size_t>(tid);
    if (w0 % ob::kWarp) return;
    const std::size_t nw = static_cast<std::size_t>(grid) * kBlock / ob::kWarp;
    const std::size_t nq = static_cast<std::size_t>(*dq.cnt);
    for (std::size_t i = w0 / ob::kWarp; i < nq; i += nw) {
      diagnostics my_diag;
      part_set p = part;
      s3_general_one(p, fields, phi_search, crz, dq, i, my_diag);
      reduce_diag(diag, my_diag);
    }
  }
};

using jgx::device_buffer;
using ob::arg;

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

  /* The sort's destination: the two blocks take turns being the live copy. */
  const device_buffer alt_blk(jgx::data::soa_block_bytes(*part_desc, n_particles));
  void* const blk[2] = { part_pk.base(), alt_blk.get() };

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
  {
    const arg<fold_kernel> fs(fold_kernel{fields.node_list, fields.interp, time,
                                          fold_stage.as<double>(), nullptr});
    const arg<fold_kernel> fp(fold_kernel{fields.node_list, fields.interp, t_push,
                                          fold_push.as<double>(), fold_dpsi.as<double>()});
    ob::for_n(n_fold, fs.get());
    ob::for_n(n_fold, fp.get());
  }
  const device_buffer geo_G(n_elements * kGeo * sizeof(double));
  const device_buffer geo_V(n_elements * kNVtx * sizeof(int));
  {
    const arg<geo_kernel> g(geo_kernel{fields.element_list, fields.node_list,
                                       geo_G.as<double>(), geo_V.as<int>()});
    ob::for_n(n_elements * kGeo, g.get());
  }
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
  /* (no slot array: the assign moves each record as it finds its slot) */
  const device_buffer offsets(std::size_t(n_bins) * sizeof(int));
  const device_buffer cursors(std::size_t(n_bins) * sizeof(int));
  const device_buffer run_len(std::size_t(n_bins) * sizeof(int));

  const device_buffer orig_a(n_particles * sizeof(std::int32_t));
  const device_buffer orig_b(n_particles * sizeof(std::int32_t));
  std::int32_t* orig_curr = orig_a.as<std::int32_t>();
  std::int32_t* orig_alt  = orig_b.as<std::int32_t>();

  /* --- the projection staging and the push's carries: xyz and the scaling
   * factor across s1 -> push; the resort's permutation --------------------- */
  const device_buffer stg_Ppar (n_particles * sizeof(double));
  const device_buffer stg_Pperp(n_particles * sizeof(double));
  const device_buffer stg_jPhi (n_particles * sizeof(double));
  const device_buffer car_xyz  (3 * n_particles * sizeof(double));
  const device_buffer car_sf   (n_particles * sizeof(double));
  const device_buffer perm_buf (n_particles * sizeof(int));

  /* --- the deferred searches' queues, s1's and s3's (no inline searches) ----- */
  const std::size_t n_q = JGX_OMP_INLINE_GENERAL ? 1 : n_particles;
  const device_buffer dq_cnt (2 * sizeof(int));
  const device_buffer dq_list(n_q * sizeof(int));
  const device_buffer dq_rz  (3 * n_q * sizeof(double));
  const device_buffer car_rzphi(3 * n_q * sizeof(double));
  const defer_queue dq1{dq_cnt.as<int>(),     dq_list.as<int>(), dq_rz.as<double>(), n_particles};
  const defer_queue dq3{dq_cnt.as<int>() + 1, dq_list.as<int>(), dq_rz.as<double>(), n_particles};
  const int grid_def = 4 * 132;

  const int grid_p = static_cast<int>(jgx::grid_for(n_particles, kBlock));
  const int grid_e = static_cast<int>(n_elements);

  /* --- the kernels' functors, one per live block (the sort swaps them) ------- */
  const auto part_in = [&](const int c) { return part_set::from_soa(blk[c], *part_desc, n_particles); };
  const auto stage_of = [&](const int c) {
    return stage_kernel{part_in(c), f_stage, mass, time, stg_Ppar.as<double>(), stg_Pperp.as<double>(),
                        stg_jPhi.as<double>(), dq_cnt.as<int>()};
  };
  const auto acc_of = [&](const int c) {
    return accumulate_kernel{part_in(c), fields, offsets.as<int>(), run_len.as<int>(),
                             stg_Ppar.as<double>(), stg_Pperp.as<double>(), stg_jPhi.as<double>(),
                             rhs, proj};
  };
  const auto s1_of = [&](const int c) {
    return s1_kernel{part_in(c), f_push, mass, timestep, phi_search, car_xyz.as<double>(),
                     car_sf.as<double>(), diag_dev, dq1, hist.as<int>(), n_bins};
  };
  const auto s1g_of = [&](const int c) {
    return s1_general_kernel{part_in(c), f_push, phi_search, car_xyz.as<double>(), diag_dev, dq1, grid_def};
  };
  const auto push2_of = [&](const int c) {
    return push2_kernel{part_in(c), f_push, mass, time, timestep, phi_search, car_xyz.as<double>(),
                        car_sf.as<double>(), diag_dev, perm_buf.as<int>(), dq3, car_rzphi.as<double>(),
                        hist.as<int>(), n_bins};
  };
  const auto s3g_of = [&](const int c) {
    return s3_general_kernel{part_in(c), f_push, phi_search, car_rzphi.as<double>(), diag_dev, dq3, grid_def};
  };
  const arg<stage_kernel>      a_stage[2] = {arg<stage_kernel>(stage_of(0)), arg<stage_kernel>(stage_of(1))};
  const arg<accumulate_kernel> a_acc[2]   = {arg<accumulate_kernel>(acc_of(0)), arg<accumulate_kernel>(acc_of(1))};
  const arg<s1_kernel>         a_s1[2]    = {arg<s1_kernel>(s1_of(0)), arg<s1_kernel>(s1_of(1))};
  const arg<s1_general_kernel> a_s1g[2]   = {arg<s1_general_kernel>(s1g_of(0)), arg<s1_general_kernel>(s1g_of(1))};
  const arg<push2_kernel>      a_push2[2] = {arg<push2_kernel>(push2_of(0)), arg<push2_kernel>(push2_of(1))};
  const arg<s3_general_kernel> a_s3g[2]   = {arg<s3_general_kernel>(s3g_of(0)), arg<s3_general_kernel>(s3g_of(1))};

  jgx::iota_index(orig_curr, n_particles);

  /* --- the step loop: each launch synchronous ------------------------------- */
  int c = 0;   /* the live block */
  if (JGX_OMP_INLINE_GENERAL)   /* afterwards the push's tail counts for the next step */
    jgx::count_bins(part_in(c).i_elm.data, n_particles, n_bins, hist.as<int>());
  for (int k = 0; k < nstep; ++k) {
    /* (1, 2) sort by element: the records move in the assign, the original
     * index with them */
    if (!JGX_OMP_INLINE_GENERAL)
      jgx::count_bins(part_in(c).i_elm.data, n_particles, n_bins, hist.as<int>());
    jgx::scan_bins(hist.as<int>(), offsets.as<int>(), cursors.as<int>(), run_len.as<int>(), n_bins);
    jgx::assign_scatter(part_in(c).i_elm.data, n_particles, n_bins, cursors.as<int>(),
                        blk[1 - c], blk[c], *part_desc, orig_alt, orig_curr);
    c = 1 - c;
    std::swap(orig_curr, orig_alt);

    /* (3, 4) project */
    ob::blocks_shm<kBlock, stage_kernel::shm>(grid_p, a_stage[c].get());
    ob::blocks_shm<kAccGBlock, acc_shm>(grid_e, a_acc[c].get());

    /* (5) push: s1 (counts the resort), the resort, then s2a + s2b + s3 (counts
     * the next step's sort) */
    ob::blocks_shm<kBlock, s1_kernel::shm>(grid_p, a_s1[c].get());
    if (!JGX_OMP_INLINE_GENERAL) {
      ob::blocks<kBlock>(grid_def, a_s1g[c].get());
      jgx::count_bins(part_in(c).i_elm.data, n_particles, n_bins, hist.as<int>());
    }
    jgx::scan_bins(hist.as<int>(), offsets.as<int>(), cursors.as<int>(), run_len.as<int>(), n_bins);
    jgx::assign_perm(part_in(c).i_elm.data, n_particles, n_bins, cursors.as<int>(), perm_buf.as<std::int32_t>());
    ob::blocks_shm<kBlock, push2_kernel::shm>(grid_p, a_push2[c].get());
    if (!JGX_OMP_INLINE_GENERAL)
      ob::blocks<kBlock>(grid_def, a_s3g[c].get());
  }

  /* Undo the sorts. */
  jgx_c_scatter(blk[1 - c], blk[c], part_desc, n_particles, orig_curr);
  c = 1 - c;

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

  part_pk.download(part_base, blk[c]);

  diagnostics diag;
  jgx_c_pull(&diag, diag_buf.get(), sizeof(diagnostics));
  *not_found  = static_cast<int32_t>(diag.not_found);
  *nf_R       = diag.nf_R;
  *nf_Z       = diag.nf_Z;
  *bad_i_from = static_cast<int32_t>(diag.bad_i_from);
  *bad_i_to   = static_cast<int32_t>(diag.bad_i_to);
}
