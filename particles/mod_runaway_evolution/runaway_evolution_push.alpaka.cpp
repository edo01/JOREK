/* particles/mod_runaway_evolution/runaway_evolution_push.alpaka.cpp -- the push's
 * field kernels on the alpaka backend: s2a (E, B from the block's field slots,
 * in the resort's order) and s2b (the second half step). Their own unit for
 * their register budget (runaway_evolution_alpaka.h).
 */
#include "particles/mod_runaway_evolution/runaway_evolution_alpaka.h"

namespace re_alpaka {
namespace {

using jgx::alpaka_backend::queue;
using jgx::alpaka_backend::thread_index;
using jgx::alpaka_backend::thread_spec;

struct s2a_kernel {
  part_set      part;
  fields_folded fields;
  double        time;
  double        timestep;
  double*       cE;
  double*       cB;
  const int*    perm;

  ALPAKA_FN_ACC void operator()(alpaka::onAcc::concepts::Acc auto const& acc) const {
    using Acc = ALPAKA_TYPEOF(acc);
    const std::size_t it = thread_index(acc);
    auto& sh_sl  = alpaka::onAcc::declareSharedVar<fld_slot[kShmMaxE], alpaka::uniqueId()>(acc);
    auto& sh_ids = alpaka::onAcc::declareSharedVar<int[kShmMaxE], alpaka::uniqueId()>(acc);
    auto& sh_w   = alpaka::onAcc::declareSharedVar<int[kBlock / 32], alpaka::uniqueId()>(acc);
    const int tid  = static_cast<int>(acc[alpaka::layer::thread].idx().x());
    const int nthr = static_cast<int>(acc[alpaka::layer::thread].count().x());

    /* the prologue, every thread before any early return: the full slots of the
     * elements the block's runs start in */
    int ns;
    const int j = block_runs(acc, elm_of(part, perm, it),
                             tid > 0 ? elm_of(part, perm, it - 1) : -1,
                             sh_ids, sh_w, kShmMaxE, ns);
    stage_fld(sh_sl, sh_ids, ns, fields, want_deltas(fields), tid, nthr);
    alpaka::onAcc::syncBlockThreads(acc);
    const fields_s2a<warp_vote<Acc>, no_col> fs{fields, sh_sl, j, no_col{}, warp_vote<Acc>{&acc}};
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

  ALPAKA_FN_ACC void operator()(alpaka::onAcc::concepts::Acc auto const& acc) const {
    const std::size_t ip = thread_index(acc);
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

} /* anonymous namespace */

void enqueue_s2a(const unsigned grid, const part_set& part, const fields_folded& f,
                 const double time, const double timestep, double* cE, double* cB,
                 const int* perm) {
  queue().enqueue(thread_spec(grid, kBlock), s2a_kernel{part, f, time, timestep, cE, cB, perm});
}

void enqueue_s2b(const unsigned grid, const part_set& part, const double mass,
                 const double timestep, const double* cx, const double* csf,
                 const double* cE, const double* cB, double* crz) {
  queue().enqueue(thread_spec(grid, kBlock),
                  s2b_kernel{part, mass, timestep, cx, csf, cE, cB, crz});
}

} /* namespace re_alpaka */
