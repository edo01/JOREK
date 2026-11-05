/* particles/mod_runaway_evolution/runaway_evolution_search.alpaka.cpp -- the
 * push's two searches on the alpaka backend: s1 (cyl->cart, first half step,
 * search #1) and s3 (search #2, in the resort's order). A search that would fall
 * back to find_RZ_general is queued for runaway_evolution_general.alpaka.cpp.
 * Their own unit for their register budget (runaway_evolution_alpaka.h).
 *
 * ifail is written by every push and read by none of them, here as in the
 * Fortran -- a lost particle shows up as i_elm <= 0.
 */
#include "particles/mod_runaway_evolution/runaway_evolution_alpaka.h"

namespace re_alpaka {
namespace {

using jgx::alpaka_backend::queue;
using jgx::alpaka_backend::thread_index;
using jgx::alpaka_backend::thread_spec;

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

  ALPAKA_FN_ACC void operator()(alpaka::onAcc::concepts::Acc auto const& acc) const {
    const std::size_t ip = thread_index(acc);
    const fields_newton fs = newton_set(part, nullptr, fields, ip);
    if (ip >= part.n_records) return;
    const std::size_t n = part.n_records;

    int ifail = 0;
    diagnostics my_diag;
    double xyz[3], sf, rz_def[3];
    vpp_stage1(part, ip, fs, mass, timestep, phi_search, ifail, my_diag, xyz, sf, rz_def);

    for (int k = 0; k < 3; ++k) cx[k*n + ip] = xyz[k];
    csf[ip] = sf;
    if (ifail == find_rz_nearby::kIfailDeferred) defer(acc, dq, ip, rz_def);
    reduce_diag(acc, diag, my_diag);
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

  ALPAKA_FN_ACC void operator()(alpaka::onAcc::concepts::Acc auto const& acc) const {
    const std::size_t it = thread_index(acc);
    const fields_newton fs = newton_set(part, perm, fields, it);
    if (it >= part.n_records) return;
    const std::size_t ip = static_cast<std::size_t>(perm[it]);
    const std::size_t n = part.n_records;

    double rzphi[3];
    for (int k = 0; k < 3; ++k) rzphi[k] = crz[k*n + ip];

    int ifail = 0;
    diagnostics my_diag;
    vpp_stage3(part, ip, fs, phi_search, rzphi, ifail, my_diag);
    if (ifail == find_rz_nearby::kIfailDeferred) defer(acc, dq, ip, nullptr);
    reduce_diag(acc, diag, my_diag);
  }
};

} /* anonymous namespace */

void enqueue_s1(const unsigned grid, const part_set& part, const fields_folded& f,
                const double mass, const double timestep, const double phi_search,
                double* cx, double* csf, diagnostics* diag, const defer_queue& dq) {
  queue().enqueue(thread_spec(grid, kBlock),
                  s1_kernel{part, f, mass, timestep, phi_search, cx, csf, diag, dq});
}

void enqueue_s3(const unsigned grid, const part_set& part, const fields_folded& f,
                const double phi_search, const double* crz, diagnostics* diag,
                const int* perm, const defer_queue& dq) {
  queue().enqueue(thread_spec(grid, kBlock),
                  s3_kernel{part, f, phi_search, crz, diag, perm, dq});
}

} /* namespace re_alpaka */
