/* particles/mod_runaway_evolution/runaway_evolution_general.alpaka.cpp -- the
 * deferred searches on the alpaka backend: the particles s1 and s3 queued rerun
 * their search in full, find_RZ_general included, then the tail of their stage.
 * One warp per queued particle (a lane each would run the scans of a warp's
 * particles in lockstep), grid-stride over the queue. Their own unit so that no
 * register budget meant for s1/s3 caps them (runaway_evolution_alpaka.h).
 */
#include "particles/mod_runaway_evolution/runaway_evolution_alpaka.h"

namespace re_alpaka {
namespace {

using jgx::alpaka_backend::queue;
using jgx::alpaka_backend::thread_index;
using jgx::alpaka_backend::thread_spec;

/* The queue positions warp w0/kWarp takes, every nw-th; lanes other than 0 idle. */
struct warp_stride {
  std::size_t i0, nw, nq;
  bool lead;
};

ALPAKA_FN_ACC inline warp_stride warp_stride_of(alpaka::onAcc::concepts::Acc auto const& acc,
                                                 const defer_queue& dq) {
  const std::size_t kw = alpaka::onAcc::warp::getSize(acc);
  const std::size_t w0 = thread_index(acc);
  const std::size_t nt = std::size_t(acc[alpaka::layer::block].count().x()) *
                         std::size_t(acc[alpaka::layer::thread].count().x());
  return warp_stride{w0 / kw, nt / kw, static_cast<std::size_t>(*dq.cnt), w0 % kw == 0};
}

struct s1_general_kernel {
  part_set      part;
  fields_folded fields;
  double        phi_search;
  double*       cx;
  diagnostics*  diag;
  defer_queue   dq;

  ALPAKA_FN_ACC void operator()(alpaka::onAcc::concepts::Acc auto const& acc) const {
    const warp_stride ws = warp_stride_of(acc, dq);
    if (!ws.lead) return;
    for (std::size_t i = ws.i0; i < ws.nq; i += ws.nw) {
      diagnostics my_diag;
      s1_general_one(part, fields, phi_search, cx, dq, i, my_diag);
      reduce_diag(acc, diag, my_diag);
    }
  }
};

struct s3_general_kernel {
  part_set      part;
  fields_folded fields;
  double        phi_search;
  const double* crz;
  diagnostics*  diag;
  defer_queue   dq;

  ALPAKA_FN_ACC void operator()(alpaka::onAcc::concepts::Acc auto const& acc) const {
    const warp_stride ws = warp_stride_of(acc, dq);
    if (!ws.lead) return;
    for (std::size_t i = ws.i0; i < ws.nq; i += ws.nw) {
      diagnostics my_diag;
      s3_general_one(part, fields, phi_search, crz, dq, i, my_diag);
      reduce_diag(acc, diag, my_diag);
    }
  }
};

} /* anonymous namespace */

void enqueue_s1_general(const unsigned grid, const part_set& part, const fields_folded& f,
                        const double phi_search, double* cx, diagnostics* diag,
                        const defer_queue& dq) {
  queue().enqueue(thread_spec(grid, kBlock),
                  s1_general_kernel{part, f, phi_search, cx, diag, dq});
}

void enqueue_s3_general(const unsigned grid, const part_set& part, const fields_folded& f,
                        const double phi_search, const double* crz, diagnostics* diag,
                        const defer_queue& dq) {
  queue().enqueue(thread_spec(grid, kBlock),
                  s3_general_kernel{part, f, phi_search, crz, diag, dq});
}

} /* namespace re_alpaka */
