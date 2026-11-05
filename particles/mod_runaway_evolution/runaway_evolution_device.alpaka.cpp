/* particles/mod_runaway_evolution/runaway_evolution_device.alpaka.cpp -- the
 * alpaka device launcher of the runaway-electron kernel.
 *
 * Same decomposition as runaway_evolution_device.hip.cpp, launch for launch.
 * Once per call: fold (the coefficients at the stage's and the push's time) and
 * geo (per-element geometry rows). One step is then:
 *
 *   1. count_bins / scan_bins / assign_slots  -- the counting sort by element;
 *   2. jgx_c_scatter                          -- the move itself;
 *   3. stage                                  -- thread per particle: the three
 *      velocity moments, staged;
 *   4. accumulate                             -- block per element, thread per
 *      (n, m) and harmonic: the outer product summed over the element's run;
 *   5. s1 / resort / s2a / s2b / s3           -- the push in four kernels, thread
 *      per particle, in place, each search followed by its deferred reruns.
 *
 * The kernels of 3-5 are in their own units (runaway_evolution_alpaka.h); the
 * ones here take no register budget. The harmonics stay in registers on both
 * vendors: alpaka cannot opt a kernel in to more than 48 KB of shared memory,
 * which the HIP launcher's shared column needs at n_tor = 15 on NVIDIA.
 *
 * The particle order is restored before the download.
 */
#include "particles/mod_runaway_evolution/runaway_evolution_device.h"
#include "particles/mod_runaway_evolution/runaway_evolution_alpaka.h"

#include "jgx/data/device_pack.h"
#include "jgx/data/device_buffer.h"
#include "jgx/common/device_sort_alpaka.h"
#include "jgx/jgx_c_api.h"
#include "jgx/macros.h"
#include "jgx/device.h"

#include "jgx/cpp/backends/alpaka/alpaka_device.h"

#include <cstddef>
#include <cstdint>
#include <utility>

namespace {

using namespace re_alpaka;

using jgx::alpaka_backend::queue;
using jgx::alpaka_backend::thread_index;
using jgx::alpaka_backend::thread_spec;

/* C and psi's deltas, once per call; see fold_one. */
struct fold_kernel {
  nd_set_t                     nd;
  decltype(fields_set::interp) in;
  double                       t;
  double*                      C;
  double*                      D;
  std::size_t                  n_nodes;

  ALPAKA_FN_ACC void operator()(alpaka::onAcc::concepts::Acc auto const& acc) const {
    const std::size_t idx = thread_index(acc);
    if (idx >= n_nodes * kNFold * kNDeg * kNTor) return;
    fold_one(nd, in, t, C, D, idx);
  }
};

/* G and V, once per call; see geo_one. */
struct geo_kernel {
  el_set_t    el;
  nd_set_t    nd;
  double*     G;
  int*        V;
  std::size_t n_el;

  ALPAKA_FN_ACC void operator()(alpaka::onAcc::concepts::Acc auto const& acc) const {
    const std::size_t idx = thread_index(acc);
    if (idx >= n_el * kGeo) return;
    geo_one(el, nd, G, V, idx);
  }
};

/* perm[slot[j]] = j: the particles in the resort's order. */
struct perm_from_slot {
  const std::int32_t* slot;
  int*                perm;
  std::size_t         n;

  ALPAKA_FN_ACC void operator()(alpaka::onAcc::concepts::Acc auto const& acc) const {
    const std::size_t j = thread_index(acc);
    if (j < n) perm[slot[j]] = static_cast<int>(j);
  }
};

/* The deferral queue emptied, on the queue (the C ABI's memset is synchronous). */
struct zero_count {
  int* cnt;

  ALPAKA_FN_ACC void operator()(alpaka::onAcc::concepts::Acc auto const& acc) const {
    if (thread_index(acc) == 0) *cnt = 0;
  }
};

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

  /* The sort's destination: the two blocks take turns being the live copy. */
  const device_buffer alt_blk(jgx::data::soa_block_bytes(*part_desc, n_particles));

  void* curr_base = part_pk.base();
  void* alt_base  = alt_blk.get();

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
  queue().enqueue(thread_spec(grid_for(n_fold, kBlock), kBlock),
                  fold_kernel{fields.node_list, fields.interp, time,
                              fold_stage.as<double>(), nullptr, n_nodes});
  queue().enqueue(thread_spec(grid_for(n_fold, kBlock), kBlock),
                  fold_kernel{fields.node_list, fields.interp, t_push,
                              fold_push.as<double>(), fold_dpsi.as<double>(), n_nodes});
  /* the per-element geometry rows and vertex indices */
  const device_buffer geo_G(n_elements * kGeo * sizeof(double));
  const device_buffer geo_V(n_elements * kNVtx * sizeof(int));
  queue().enqueue(thread_spec(grid_for(n_elements * kGeo, kBlock), kBlock),
                  geo_kernel{fields.element_list, fields.node_list,
                             geo_G.as<double>(), geo_V.as<int>(), n_elements});
  const fields_folded f_stage{fields.element_list, fields.node_list, fields.interp,
                              fold_stage.as<double>(), fold_dpsi.as<double>(),
                              geo_G.as<double>(), geo_V.as<int>()};
  const fields_folded f_push {fields.element_list, fields.node_list, fields.interp,
                              fold_push.as<double>(),  fold_dpsi.as<double>(),
                              geo_G.as<double>(), geo_V.as<int>()};

  /* --- the feedback array, zeroed; the host adds this call's contribution.
   * Element-contiguous on the device (rhs_view_acc). ------------------------ */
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
  const device_buffer stg_Ppar (n_particles * sizeof(double));
  const device_buffer stg_Pperp(n_particles * sizeof(double));
  const device_buffer stg_jPhi (n_particles * sizeof(double));

  /* --- the push's carries and the resort's permutation --------------------- */
  const device_buffer car_xyz  (3 * n_particles * sizeof(double));
  const device_buffer car_sf   (n_particles * sizeof(double));
  const device_buffer car_rzphi(3 * n_particles * sizeof(double));
  const device_buffer car_E    (3 * n_particles * sizeof(double));
  const device_buffer car_B    (3 * n_particles * sizeof(double));
  const device_buffer perm_buf (n_particles * sizeof(int));
  diagnostics* const diag_dev = static_cast<diagnostics*>(diag_buf.get());

  /* --- the deferred searches' queue, as the HIP launcher's ------------------ */
  const device_buffer dq_cnt (sizeof(int));
  const device_buffer dq_list(n_particles * sizeof(int));
  const device_buffer dq_rz  (3 * n_particles * sizeof(double));
  const defer_queue dq{dq_cnt.as<int>(), dq_list.as<int>(), dq_rz.as<double>(), n_particles};
  const unsigned grid_def = 4 * 132;

  const unsigned grid_p = grid_for(n_particles, kBlock);
  const unsigned grid_e = static_cast<unsigned>(n_elements);

  queue().enqueue(thread_spec(grid_p, kBlock), jgx::iota_index{orig_curr, n_particles});

  /* --- the step loop, queued without a synchronisation --------------------- */
  for (int k = 0; k < nstep; ++k) {
    part_set curr = part_set::from_soa(curr_base, *part_desc, n_particles);

    /* (1) sort by element */
    queue().enqueue(thread_spec(grid_p, kBlock),
                    jgx::count_bins{curr.i_elm.data, n_particles, n_bins, hist.as<int>()});
    queue().enqueue(thread_spec(1, jgx::kScanThreads),
                    jgx::scan_bins{hist.as<int>(), offsets.as<int>(),
                                   cursors.as<int>(), run_len.as<int>(), n_bins});
    queue().enqueue(thread_spec(grid_p, kBlock),
                    jgx::assign_slots{curr.i_elm.data, n_particles, n_bins,
                                      cursors.as<int>(), slot.as<std::int32_t>()});

    /* (2) move the records, and the original index with them */
    jgx_c_scatter(alt_base, curr_base, part_desc, n_particles,
                  slot.as<std::int32_t>());
    queue().enqueue(thread_spec(grid_p, kBlock),
                    jgx::scatter_index{orig_alt, orig_curr,
                                       slot.as<std::int32_t>(), n_particles});
    std::swap(curr_base, alt_base);
    std::swap(orig_curr, orig_alt);
    curr = part_set::from_soa(curr_base, *part_desc, n_particles);

    /* (3, 4) project: stage, then accumulate atomic-free */
    enqueue_stage(grid_p, curr, f_stage, mass, time,
                  stg_Ppar.as<double>(), stg_Pperp.as<double>(), stg_jPhi.as<double>());
    enqueue_accumulate(grid_e, curr, fields, offsets.as<int>(), run_len.as<int>(),
                       stg_Ppar.as<double>(), stg_Pperp.as<double>(), stg_jPhi.as<double>(),
                       rhs, proj);

    /* (5) push */
    queue().enqueue(thread_spec(1, kBlock), zero_count{dq.cnt});
    enqueue_s1(grid_p, curr, f_push, mass, timestep, phi_search,
               car_xyz.as<double>(), car_sf.as<double>(), diag_dev, dq);
    enqueue_s1_general(grid_def, curr, f_push, phi_search, car_xyz.as<double>(), diag_dev, dq);
    /* the resort: the particles in the order of the element search #1 found, for
     * s2a's slots and s3. Index only; the accumulate has read the sort's buffers. */
    queue().enqueue(thread_spec(grid_p, kBlock),
                    jgx::count_bins{curr.i_elm.data, n_particles, n_bins, hist.as<int>()});
    queue().enqueue(thread_spec(1, jgx::kScanThreads),
                    jgx::scan_bins{hist.as<int>(), offsets.as<int>(),
                                   cursors.as<int>(), run_len.as<int>(), n_bins});
    queue().enqueue(thread_spec(grid_p, kBlock),
                    jgx::assign_slots{curr.i_elm.data, n_particles, n_bins,
                                      cursors.as<int>(), slot.as<std::int32_t>()});
    queue().enqueue(thread_spec(grid_p, kBlock),
                    perm_from_slot{slot.as<std::int32_t>(), perm_buf.as<int>(), n_particles});
    enqueue_s2a(grid_p, curr, f_push, time, timestep,
                car_E.as<double>(), car_B.as<double>(), perm_buf.as<int>());
    enqueue_s2b(grid_p, curr, mass, timestep, car_xyz.as<double>(), car_sf.as<double>(),
                car_E.as<double>(), car_B.as<double>(), car_rzphi.as<double>());
    queue().enqueue(thread_spec(1, kBlock), zero_count{dq.cnt});
    enqueue_s3(grid_p, curr, f_push, phi_search, car_rzphi.as<double>(), diag_dev,
               perm_buf.as<int>(), dq);
    enqueue_s3_general(grid_def, curr, f_push, phi_search, car_rzphi.as<double>(), diag_dev, dq);
  }

  /* Undo the sorts: record rec goes back to the slot Fortran gave it. */
  jgx_c_scatter(alt_base, curr_base, part_desc, n_particles, orig_curr);
  std::swap(curr_base, alt_base);

  jgx_c_synchronize();

  /* --- back to the host: the un-permute of the element-contiguous buffer ---- */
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
