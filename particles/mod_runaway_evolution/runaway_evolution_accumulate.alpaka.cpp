/* particles/mod_runaway_evolution/runaway_evolution_accumulate.alpaka.cpp -- the
 * projection's accumulate on the alpaka backend: one block per element, one
 * thread per (nm, chunk of kKT harmonics), the outer product of the run's factor
 * vectors out of block-shared tiles. As proj_accumulate_kernel of the HIP
 * launcher, operation for operation; see runaway_evolution_folded.h for the
 * decomposition.
 *
 * JGX-DEVICE-DIFF: the host deposits every particle into the cells directly, so
 * the tile sums round differently from the host's feedback.
 */
#include "particles/mod_runaway_evolution/runaway_evolution_alpaka.h"

namespace re_alpaka {
namespace {

using jgx::alpaka_backend::queue;
using jgx::alpaka_backend::thread_spec;

struct accumulate_kernel {
  part_set                     part;
  fields_set                   fields;
  const int*                   run_start;
  const int*                   run_len;
  const double*                stg_Ppar;
  const double*                stg_Pperp;
  const double*                stg_jPhi;
  rhs_view_acc                 rhs;
  jorek::re_projection_indices idx;

  ALPAKA_FN_ACC void operator()(alpaka::onAcc::concepts::Acc auto const& acc) const {
    const std::size_t ie = acc[alpaka::layer::block].idx().x();
    const int tid  = static_cast<int>(acc[alpaka::layer::thread].idx().x());
    const int nthr = static_cast<int>(acc[alpaka::layer::thread].count().x());

    auto& sh_bf = alpaka::onAcc::declareSharedVar<double[kProjTile][kShBF], alpaka::uniqueId()>(acc);
    auto& sh_hz = alpaka::onAcc::declareSharedVar<double[kProjTile][kShHZ], alpaka::uniqueId()>(acc);
    auto& sh_vw = alpaka::onAcc::declareSharedVar<double[kProjTile][kShVW], alpaka::uniqueId()>(acc);

    const int start = run_start[ie];
    const int cnt   = run_len[ie];

    /* unit u = l + kNM*chunk, l = n + kNDeg*m */
    const int  u    = tid;
    const bool mine = (u < kUnits);
    const int  l    = u % kNM;
    const int  n    = l % kNDeg;
    const int  m    = l / kNDeg;
    const int  nm   = n * kNVtx + m;
    const int  it0  = (u / kNM) * kKT;

    double acc_[kKT][kNVar], cmp[kKT][kNVar];
#pragma unroll
    for (int k = 0; k < kKT; ++k)
#pragma unroll
      for (int v = 0; v < kNVar; ++v) { acc_[k][v] = 0.0; cmp[k][v] = 0.0; }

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
      const int tile = cnt - base < kProjTile ? cnt - base : kProjTile;

      /* (a) one lane per tile particle works out its factor vectors, once. */
      for (int q = tid; q < tile; q += nthr) {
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
      alpaka::onAcc::syncBlockThreads(acc);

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
            const double tt = acc_[k][v] + y;
            cmp[k][v] = (tt - acc_[k][v]) - y;
            acc_[k][v] = tt;
          }
      }
      alpaka::onAcc::syncBlockThreads(acc);  /* the tile's rows are read; the next tile may overwrite */
    }

    if (!mine) return;
    const double sz = fields.element_list.size(ie, static_cast<std::size_t>(m),
                                               static_cast<std::size_t>(n));
#pragma unroll
    for (int k = 0; k < kKT; ++k) {
      if (it0 + k >= kNTor) continue;
      rhs(n, m, ie, it0 + k, idx.P_par)  += acc_[k][0] * sz;
      rhs(n, m, ie, it0 + k, idx.P_perp) += acc_[k][1] * sz;
      rhs(n, m, ie, it0 + k, idx.j_Phi)  += acc_[k][2] * sz;
    }
  }
};

} /* anonymous namespace */

void enqueue_accumulate(const unsigned grid, const part_set& part, const fields_set& fields,
                        const int* run_start, const int* run_len,
                        const double* stg_Ppar, const double* stg_Pperp, const double* stg_jPhi,
                        const rhs_view_acc& rhs, const jorek::re_projection_indices& idx) {
  queue().enqueue(thread_spec(grid, kAccGBlock),
                  accumulate_kernel{part, fields, run_start, run_len,
                                    stg_Ppar, stg_Pperp, stg_jPhi, rhs, idx});
}

} /* namespace re_alpaka */
