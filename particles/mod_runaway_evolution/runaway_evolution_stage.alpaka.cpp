/* particles/mod_runaway_evolution/runaway_evolution_stage.alpaka.cpp -- the
 * projection's stage on the alpaka backend: the field evaluation, thread per
 * particle, B from the block's psi slots. Its own unit for its register budget
 * (runaway_evolution_alpaka.h).
 */
#include "particles/mod_runaway_evolution/runaway_evolution_alpaka.h"

namespace re_alpaka {
namespace {

using jgx::alpaka_backend::queue;
using jgx::alpaka_backend::thread_index;
using jgx::alpaka_backend::thread_spec;

/* The weight is folded in here so a lost particle stages three zeros. */
struct stage_kernel {
  part_set      part;
  fields_folded fields;
  double        mass;
  double        time;
  double*       stg_Ppar;
  double*       stg_Pperp;
  double*       stg_jPhi;

  ALPAKA_FN_ACC void operator()(alpaka::onAcc::concepts::Acc auto const& acc) const {
    using Acc = ALPAKA_TYPEOF(acc);
    const std::size_t ip = thread_index(acc);
    auto& sh_sl  = alpaka::onAcc::declareSharedVar<psi_slot[kStgMaxE], alpaka::uniqueId()>(acc);
    auto& sh_ids = alpaka::onAcc::declareSharedVar<int[kStgMaxE], alpaka::uniqueId()>(acc);
    auto& sh_w   = alpaka::onAcc::declareSharedVar<int[kBlock / 32], alpaka::uniqueId()>(acc);
    const int tid  = static_cast<int>(acc[alpaka::layer::thread].idx().x());
    const int nthr = static_cast<int>(acc[alpaka::layer::thread].count().x());
    int ns;
    const int j = block_runs(acc, elm_of(part, nullptr, ip),
                             tid > 0 ? elm_of(part, nullptr, ip - 1) : -1,
                             sh_ids, sh_w, kStgMaxE, ns);
    stage_psi(sh_sl, sh_ids, ns, fields, tid, nthr);
    alpaka::onAcc::syncBlockThreads(acc);
    const fields_stg<warp_vote<Acc>, no_col> fs{fields, sh_sl, j, no_col{}, warp_vote<Acc>{&acc}};
    if (ip >= part.n_records) return;

    const jorek::re_projection pr = jorek::re_project(part, ip, fs, mass, time);
    stg_Ppar [ip] = pr.m_Ppar  * pr.weight;
    stg_Pperp[ip] = pr.m_Pperp * pr.weight;
    stg_jPhi [ip] = pr.m_jPhi  * pr.weight;
  }
};

} /* anonymous namespace */

void enqueue_stage(const unsigned grid, const part_set& part, const fields_folded& f,
                   const double mass, const double time,
                   double* stg_Ppar, double* stg_Pperp, double* stg_jPhi) {
  queue().enqueue(thread_spec(grid, kBlock),
                  stage_kernel{part, f, mass, time, stg_Ppar, stg_Pperp, stg_jPhi});
}

} /* namespace re_alpaka */
