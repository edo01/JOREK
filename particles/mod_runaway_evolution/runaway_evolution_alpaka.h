/* particles/mod_runaway_evolution/runaway_evolution_alpaka.h -- what the alpaka
 * units of the runaway-electron kernel share: the block-level primitives the
 * kernels need beyond runaway_evolution_folded.h, and one enqueue function per
 * kernel group.
 *
 * The kernels live in separate translation units by register budget, because
 * alpaka has no launch bounds: the budget can only be given per unit, as a
 * compile option (cmake/JgxDevice.cmake). The groups follow the HIP launcher's
 * three bounds:
 *
 *   runaway_evolution_stage.alpaka.cpp       stage          (JGX_LB_STAGE)
 *   runaway_evolution_push.alpaka.cpp        s2a, s2b       (JGX_LB_PUSH)
 *   runaway_evolution_search.alpaka.cpp      s1, s3         (JGX_LB_NEWTON)
 *   runaway_evolution_accumulate.alpaka.cpp  accumulate     (unbounded)
 *   runaway_evolution_general.alpaka.cpp     the deferred general searches (unbounded)
 *   runaway_evolution_device.alpaka.cpp      the launcher, fold, geo, the sort
 *
 * Each enqueue function puts its kernel on the backend's queue, asynchronously.
 *
 * TODO(edocarr): design to be verified (TU split, runaway_evolution_folded.h
 * shared with HIP, CLnc on AMD in the HIP unit); NVIDIA path not compiled.
 */
#ifndef PARTICLES_RUNAWAY_EVOLUTION_ALPAKA_H
#define PARTICLES_RUNAWAY_EVOLUTION_ALPAKA_H

#include "particles/mod_runaway_evolution/runaway_evolution_folded.h"

#include "jgx/device.h"
#include "jgx/cpp/backends/alpaka/alpaka_device.h"

#include <cstddef>
#include <cstdint>

namespace re_alpaka {

using namespace re_device;

/* The warp vote eval_slot takes: true when p holds on every active lane. */
template<class Acc>
struct warp_vote {
  const Acc* acc;
  ALPAKA_FN_ACC bool operator()(const bool p) const { return alpaka::onAcc::warp::all(*acc, p); }
};

/* The prologue's bookkeeping, every thread of the block: thread k holds element
 * e (-1 for none) and its predecessor's, prev. A run starts where they differ;
 * runs are ranked in thread order by a block scan of the start flags, and run
 * r < maxe gets slot r, ids[r] = its element. Returns this thread's slot (-1:
 * no element, or its run is past the capacity); n_staged = staged runs. wcnt
 * holds one int per warp. */
template<class Acc>
ALPAKA_FN_ACC inline int block_runs(const Acc& acc, const long long e, const long long prev,
                                    int* ids, int* wcnt, const int maxe, int& n_staged) {
  const bool start = (e >= 0 && e != prev);
  const int  nw    = static_cast<int>(alpaka::onAcc::warp::getSize(acc));
  const int  tid   = static_cast<int>(acc[alpaka::layer::thread].idx().x());
  const int  nthr  = static_cast<int>(acc[alpaka::layer::thread].count().x());
  const int  lane  = tid % nw;
  const int  w     = tid / nw;
  const std::uint64_t b = alpaka::onAcc::warp::ballot(acc, start);
  if (lane == 0) wcnt[w] = alpaka::popcount(b);
  alpaka::onAcc::syncBlockThreads(acc);
  int before = 0, total = 0;
  for (int i = 0; i < nthr / nw; ++i) {
    const int c = wcnt[i];
    if (i < w) before += c;
    total += c;
  }
  const std::uint64_t upto = lane == 63 ? ~0ull : (2ull << lane) - 1ull;
  const int r = before + alpaka::popcount(b & upto) - 1;
  if (start && r < maxe) ids[r] = static_cast<int>(e);
  n_staged = total < maxe ? total : maxe;
  alpaka::onAcc::syncBlockThreads(acc);
  return (e >= 0 && r < maxe) ? r : -1;
}

/* First occurrence wins, elected by the compare-and-swap, as in the HIP
 * launcher. */
template<class Acc>
ALPAKA_FN_ACC inline void reduce_diag(const Acc& acc, diagnostics* diag, const diagnostics& my_diag) {
  using flag_type = decltype(diag->not_found);
  if (my_diag.not_found != 0 &&
      alpaka::onAcc::atomicCas(acc, &diag->not_found, flag_type(0), my_diag.not_found) == 0) {
    diag->nf_R = my_diag.nf_R;
    diag->nf_Z = my_diag.nf_Z;
  }
  using to_type = decltype(diag->bad_i_to);
  if (my_diag.bad_i_to != 0 &&
      alpaka::onAcc::atomicCas(acc, &diag->bad_i_to, to_type(0), my_diag.bad_i_to) == 0) {
    diag->bad_i_from = my_diag.bad_i_from;
  }
}

/* Queue particle ip for the rerun of its search. */
template<class Acc>
ALPAKA_FN_ACC inline void defer(const Acc& acc, const defer_queue& dq, const std::size_t ip,
                                const double* rzphi) {
  dq.put(alpaka::onAcc::atomicAdd(acc, dq.cnt, 1), ip, rzphi);
}

/* --- one enqueue per kernel group; block kBlock unless said ---------------- */

void enqueue_stage(unsigned grid, const part_set& part, const fields_folded& f,
                   double mass, double time,
                   double* stg_Ppar, double* stg_Pperp, double* stg_jPhi);

/* block kAccGBlock, one per element */
void enqueue_accumulate(unsigned grid, const part_set& part, const fields_set& fields,
                        const int* run_start, const int* run_len,
                        const double* stg_Ppar, const double* stg_Pperp, const double* stg_jPhi,
                        const rhs_view_acc& rhs, const jorek::re_projection_indices& idx);

void enqueue_s1(unsigned grid, const part_set& part, const fields_folded& f, double mass,
                double timestep, double phi_search, double* cx, double* csf,
                diagnostics* diag, const defer_queue& dq);

void enqueue_s2a(unsigned grid, const part_set& part, const fields_folded& f,
                 double time, double timestep, double* cE, double* cB, const int* perm);

void enqueue_s2b(unsigned grid, const part_set& part, double mass, double timestep,
                 const double* cx, const double* csf, const double* cE, const double* cB,
                 double* crz);

void enqueue_s3(unsigned grid, const part_set& part, const fields_folded& f,
                double phi_search, const double* crz, diagnostics* diag, const int* perm,
                const defer_queue& dq);

void enqueue_s1_general(unsigned grid, const part_set& part, const fields_folded& f,
                        double phi_search, double* cx, diagnostics* diag, const defer_queue& dq);

void enqueue_s3_general(unsigned grid, const part_set& part, const fields_folded& f,
                        double phi_search, const double* crz, diagnostics* diag,
                        const defer_queue& dq);

} /* namespace re_alpaka */

#endif /* PARTICLES_RUNAWAY_EVOLUTION_ALPAKA_H */
