/* particles/mod_runaway_evolution/runaway_evolution_device.hip.cpp -- the
 * device launcher of the runaway-electron kernel.
 *
 * The per-particle physics is not duplicated here: re_project, re_deposit and
 * the push's half steps and searches come from the headers the host arm uses.
 * What is here is the decomposition -- which thread does which piece of one step.
 *
 * Once per call: fold_kernel (the coefficients at the stage's and the push's
 * time) and geo_kernel (per-element geometry rows). One step is then:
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
 *   5. push_s1 / resort / push_s2a / push_s2b / push_s3 -- the push in four
 *      kernels, thread per particle, in place.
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
#include <cstdio>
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

/* Launch bounds of the per-particle kernels: the stage, the push's field kernels
 * (s2a, s2b) and its two searches (s1, s3). The second argument is the minimum
 * number of resident blocks per SM on NVIDIA and of waves per SIMD on AMD; it
 * caps the registers, 4 blocks of 256 threads = 64 registers on an H100. The
 * best cap depends on the kernel, n_tor and the vendor (perfdb; 4 measured at
 * n_tor = 15 on H100), and none of them changes the results. */
#ifndef JGX_LB_STAGE
#define JGX_LB_STAGE 4
#endif
#ifndef JGX_LB_PUSH
#define JGX_LB_PUSH 4
#endif
#ifndef JGX_LB_NEWTON
#define JGX_LB_NEWTON JGX_LB_PUSH
#endif
#define JGX_BOUNDS_STAGE  __launch_bounds__(kBlock, JGX_LB_STAGE)
#define JGX_BOUNDS_PUSH   __launch_bounds__(kBlock, JGX_LB_PUSH)
#define JGX_BOUNDS_NEWTON __launch_bounds__(kBlock, JGX_LB_NEWTON)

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
 *
 * Two harmonics per thread at n_tor >= 15: a 128-thread block instead of 256,
 * so more blocks share an SM and one block's barriers hide behind the others'
 * (measured at n_tor = 15 only; more than two lose on registers).
 */
constexpr int      kNM        = kNDeg * kNVtx;
constexpr int      kKT        = kNTor >= 15 ? 2 : 1;
constexpr int      kChunks    = (kNTor + kKT - 1) / kKT;
constexpr int      kUnits     = kNM * kChunks;
constexpr unsigned kAccGMin   = 128;
constexpr unsigned kAccGBlock = ((kUnits + 31) / 32) * 32 > kAccGMin
                              ? ((kUnits + 31) / 32) * 32 : kAccGMin;

/* (n, m, i_tor, var) fastest-first inside one element, elements outermost. */
using rhs_view_acc = jgx::view<double, 5, jgx::layout_perm<0, 1, 3, 4, 2>>;

/* --- the time interpolation folded into the coefficients ------------------
 *
 * Every field evaluation interpolates linearly in time between the two restart
 * files: P(t) = SUM values*basis - df(t) * SUM deltas*basis, with df a function
 * of t alone. Within one call t never changes -- the stage evaluates at `time`
 * and the push at `time + dt/2` for every substep (evolve_RE, as the Fortran) --
 * so the launcher folds C = values - df*deltas once per call for each of the two
 * times, and the evaluations read C instead of values and deltas: half the
 * coefficient loads, and two running sums per harmonic instead of four. psi's
 * deltas stay, repacked, for psi_time.
 *
 * C is (kt, kf, v, iv) fastest-first, v in {psi, U}: one vertex's harmonics are
 * contiguous, where the node set has them n_nodes apart.
 *
 * JGX-DEVICE-DIFF: (a - df*d)*z rounds differently from the host's
 * a*z - df*(d*z), so the device fields differ from the host's in the last bits.
 */
static_assert(JGX_N_ORDER == 3, "the folded evaluation uses the factored cubic basis");
constexpr int kNFold = 2;   /* psi, U: variables 0 and 1, as calc_EBpsiU_reduced's i_v */

/* The toroidal harmonics in shared memory instead of registers. cos and sin of
 * n*phi for every mode are loop-invariant across the whole vertex walk of an
 * evaluation, 2*kNMode doubles (28 registers at n_tor = 15). Each thread owns
 * column threadIdx.x of a [k][kBlock] array in dynamic shared memory, so a warp
 * reads 32 consecutive doubles, conflict-free. It is written once per evaluation
 * and read through volatile, so the reads stay at their use instead of being
 * hoisted back into registers. Same values in the same order as
 * sincosperiod_moivre_explicit. */
constexpr int kNMode  = (kNTor - 1) / 2;
constexpr int kSmTorN = 2 * kNMode;   /* cos, sin of modes 1..kNMode; mode 0 is 1, 0 */

/* One thread's column: element k at p[k*kBlock]. */
struct sm_col {
  double* p = nullptr;
  JGX_HD void put(const int k, const double x) const { p[k * static_cast<int>(kBlock)] = x; }
  JGX_HD double get(const int k) const {
    return *static_cast<const volatile double*>(p + k * static_cast<int>(kBlock));
  }
};

/* cos and sin of every mode in a column. */
struct tor_modes_sm {
  sm_col col;
  JGX_HD tor_modes_sm(const double phi, const sm_col c) : col(c) {
    for (int i = 1; i <= kNMode; ++i) {
      const double phase = static_cast<double>(JGX_N_PERIOD*i)*phi;
      col.put(2*i - 2, cos(phase));
      col.put(2*i - 1, sin(phase));
    }
  }
  JGX_HD double cm(const int i) const { return col.get(2*i - 2); }
  JGX_HD double sm(const int i) const { return col.get(2*i - 1); }
};

/* f(kt, hz(kt), dhz(kt)) for kt = 0, 1, ..., kNTor-1 in that order, each pair
 * read once: HZ(kt) and dHZ(kt) of sincosperiod_moivre_explicit. */
template<class F>
JGX_HD inline void for_modes(const tor_modes_sm& tm, F f) {
  f(0, 1.0, 0.0);
#pragma unroll
  for (int i = 1; i <= kNMode; ++i) {
    const double c = tm.cm(i), s = tm.sm(i);
    const double n = static_cast<double>(JGX_N_PERIOD*i);
    f(2*i - 1, c, -n*s);
    f(2*i,     s,  n*c);
  }
}

using el_set_t = decltype(fields_set::element_list);
using nd_set_t = decltype(fields_set::node_list);

/* Where an evaluation reads its element's coefficients. vertex(kv) returns the
 * handle the other accessors take; geo() gives the size and the geometry already
 * multiplied by it, x*size, the product every reader forms. */
struct coef_global {
  const el_set_t& el;
  const nd_set_t& nd;
  const double*   C;
  const double*   D;
  std::size_t     ie;
  JGX_HD std::size_t vertex(const int kv) const {
    return static_cast<std::size_t>(el.vertex(ie, kv)) - 1;   /* 1-based in the mesh */
  }
  JGX_HD void geo(const std::size_t iv, const int kv, const int kf,
                  double& sz, double& xR, double& xZ) const {
    sz = el.size(ie, kv, kf);
    xR = nd.x(iv, 0, kf, 0) * sz;
    xZ = nd.x(iv, 0, kf, 1) * sz;
  }
  JGX_HD const double* c(const std::size_t iv, const int v, const int kf) const {
    return C + ((iv*kNFold + static_cast<std::size_t>(v))*kNDeg + static_cast<std::size_t>(kf))*kNTor;
  }
  JGX_HD const double* d(const std::size_t iv, const int kf) const {
    return D + (iv*kNDeg + static_cast<std::size_t>(kf))*kNTor;
  }
};

/* The vertex/degree walk both evaluations share: geometry, then the per-variable
 * toroidal sums through `body(vh, kf, sz, h, hs, ht)`. */
template<class Src, class Body>
JGX_HD inline void folded_walk(const Src& src, const double s, const double t,
                               double& R, double& R_s, double& R_t,
                               double& Z, double& Z_s, double& Z_t, Body body) {
  const basisfunctions::basisfunctions_2D_1_factored H(s, t);
  R = R_s = R_t = Z = Z_s = Z_t = 0.0;
  for (int kv = 0; kv < kNVtx; ++kv) {
    const auto vh = src.vertex(kv);
    for (int kf = 0; kf < kNDeg; ++kf) {
      double sz, xR, xZ;
      src.geo(vh, kv, kf, sz, xR, xZ);
      double h, hs, ht;
      H(kv, kf, h, hs, ht);
      R += xR * h;   R_s += xR * hs;  R_t += xR * ht;
      Z += xZ * h;   Z_s += xZ * hs;  Z_t += xZ * ht;
      body(vh, kf, sz, h, hs, ht);
    }
  }
}

/* calc_B_reduced from folded coefficients: psi's s/t derivatives only. col is
 * the thread's shared column for the harmonics. */
template<class Src, class OutView>
JGX_HD inline void folded_B(const Src& src, const double s, const double t, const double phi,
                            OutView B, const sm_col col) {
  double R, R_s, R_t, Z, Z_s, Z_t, ps = 0.0, pt = 0.0;
  const tor_modes_sm tm(phi, col);
  folded_walk(src, s, t, R, R_s, R_t, Z, Z_s, Z_t,
       [&](auto vh, int kf, double sz, double, double hs, double ht) {
         const double* c = src.c(vh, 0, kf);
         double v = 0.0;
         for_modes(tm, [&](const int kt, const double z, double) { v += c[kt] * z; });
         v *= sz;
         ps += v * hs;  pt += v * ht;
       });
  const double inv = 1.0/jorek::jac(R_s, R_t, Z_s, Z_t);
  const double P_R = (  ps*Z_t - pt*Z_s ) * inv;
  const double P_Z = (- ps*R_t + pt*R_s ) * inv;
  const double R_inv = 1.0/R;
  B(0) =  P_Z*R_inv;
  B(1) = -P_R*R_inv;
  B(2) =  jorek::phys().F0*R_inv;
}

/* calc_EBpsiU_reduced from folded coefficients. */
template<class Src, class Interp, class OutView>
JGX_HD inline void folded_EB(const Src& src, const Interp& interp,
                             const double s, const double t, const double phi,
                             OutView E, OutView B, double& psi, double& U, const sm_col col) {
  const double t_jorek = jorek::phys().t_jorek;
  const bool   want_pt = t_jorek > 0.0 && !interp.flag_zero_dpsidt;
  double R, R_s, R_t, Z, Z_s, Z_t;
  double p0 = 0.0, p0s = 0.0, p0t = 0.0, pd0 = 0.0;
  double p1 = 0.0, p1s = 0.0, p1t = 0.0, p1p = 0.0;
  /* psi's time sum shares the harmonic pass; each sum keeps its own order */
  const tor_modes_sm tm(phi, col);
  folded_walk(src, s, t, R, R_s, R_t, Z, Z_s, Z_t,
       [&](auto vh, int kf, double sz, double h, double hs, double ht) {
         const double* c0 = src.c(vh, 0, kf);
         const double* c1 = src.c(vh, 1, kf);
         const double* d0 = want_pt ? src.d(vh, kf) : nullptr;
         double v0 = 0.0, v1 = 0.0, vp1 = 0.0, w0 = 0.0;
         for_modes(tm, [&](const int kt, const double z, const double dz) {
           v0  += c0[kt] * z;
           v1  += c1[kt] * z;
           vp1 += c1[kt] * dz;
           if (want_pt) w0 += d0[kt] * z;
         });
         v0 *= sz; v1 *= sz; vp1 *= sz;
         p0 += v0 * h;  p0s += v0 * hs;  p0t += v0 * ht;
         p1 += v1 * h;  p1s += v1 * hs;  p1t += v1 * ht;  p1p += vp1 * h;
         if (want_pt) pd0 += (w0 * sz) * h;
       });
  double psi_time = 0.0;
  if (want_pt) {
    const double dt = (fabs(interp.time_now - interp.time_prev) > 1e-10 && !interp.is_static)
                    ? 1.0/(interp.time_now - interp.time_prev) : 1.0/t_jorek;
    psi_time = pd0*dt;
  }
  const double inv = 1.0/jorek::jac(R_s, R_t, Z_s, Z_t);
  const double t_norm = jorek::phys().t_norm;
  psi = p0;
  U   = p1/t_norm;
  jorek::EB_from_psiU(1.0/R, jorek::phys().F0, t_norm,
                      (  p0s*Z_t - p0t*Z_s ) * inv, (- p0s*R_t + p0t*R_s ) * inv,
                      (  p1s*Z_t - p1t*Z_s ) * inv, (- p1s*R_t + p1t*R_s ) * inv,
                      p1p, psi_time, E, B);
}

/* The mesh, plus the coefficients folded at this set's time and the geometry
 * rows; the kernels evaluate through fields_stg / fields_s2a / fields_newton. */
struct fields_folded {
  el_set_t                     element_list;
  nd_set_t                     node_list;
  decltype(fields_set::interp) interp;
  const double* C = nullptr;   /* folded at this set's time */
  const double* D = nullptr;   /* psi's deltas, (kt, kf, iv) */
  const double* G = nullptr;   /* per-element geometry rows, see geo_kernel */
  const int*    V = nullptr;   /* per-element vertex node indices, 0-based */

  JGX_HD coef_global at(const std::size_t ie) const {
    return coef_global{element_list, node_list, C, D, ie};
  }
};

/* C = values - df*deltas for psi and U at time t (df as interp_PRZ computes it),
 * and, when D is given, psi's deltas repacked (kt, kf, iv). Once per call. */
__global__ void fold_kernel(const nd_set_t nd, const decltype(fields_set::interp) in,
                            const double t, double* __restrict__ C, double* __restrict__ D,
                            const std::size_t n_nodes) {
  const std::size_t idx = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  if (idx >= n_nodes * kNFold * kNDeg * kNTor) return;
  std::size_t r = idx;
  const int kt = static_cast<int>(r % kNTor); r /= kNTor;
  const int kf = static_cast<int>(r % kNDeg); r /= kNDeg;
  const int v  = static_cast<int>(r % kNFold);
  const std::size_t iv = r / kNFold;
  const double a = nd.values(iv, kt, kf, v);
  const double d = nd.deltas(iv, kt, kf, v);
  double c = a;
  if (jorek::phys().t_jorek > 0.0 && fabs(in.time_now - in.time_prev) > 1e-10 && !in.is_static) {
    const double dt = 1.0/(in.time_now - in.time_prev);
    const double df = (in.time_now - t)*dt;
    c = a - df*d;
  }
  C[idx] = c;
  if (D != nullptr && v == 0) D[(iv*kNDeg + static_cast<std::size_t>(kf))*kNTor + kt] = d;
}

/* --- slots: the elements a block reads, staged in shared memory -------------
 *
 * Particles are sorted by element, so the threads of a block read the folded
 * coefficients of very few elements -- about two per 256 at JET. Per substep:
 *
 *   stage  the block stages the psi slot of each element its sorted particles'
 *          runs start in (<= kStgMaxE) and evaluates B from there;
 *   s1     search #1; its Newton iterations read the geometry rows G;
 *   resort an index-only counting sort by the element search #1 found, giving
 *          perm, the particles in new-element order (records do not move);
 *   s2a    thread it pushes particle perm[it]: the block stages the full field
 *          slot of each of its (new) elements (<= kShmMaxE) and evaluates E, B
 *          from there;
 *   s2b    the second half step;
 *   s3     search #2, in perm order, from the rows G.
 *
 * geo_kernel builds two arrays once per call: G, each element's geometry as one
 * contiguous row [c][kv][kf] = x_R*size, x_Z*size, size (kGeo doubles), and V,
 * its four vertex node indices. Every staging copy and every global read then
 * takes contiguous rows, where the mesh keeps each value n_elements or n_nodes
 * apart (one 32-byte sector per double).
 *
 * A thread knows its slot from the prologue: the rank of its run among the
 * block's run starts. Particles past the capacity read the global rows. A warp
 * whose lanes are all staged takes a body whose loads the compiler sees are
 * shared; any other warp takes one generic body where each lane reads its own
 * slot or row, so a warp never runs both. All paths give the same numbers in the
 * same order: bitwise the folded evaluation of the mesh, and interp_RZP_1.
 */
static_assert(JGX_N_COORD_TOR == 1, "the geometry rows hold the axisymmetric coordinates only");
static_assert(kNVtx == 4, "the vertex indices are read as one int4");

constexpr int kGeoRZ   = 2 * kNVtx * kNDeg;          /* x_R*size, x_Z*size: what Newton reads */
constexpr int kGeo     = kGeoRZ + kNVtx * kNDeg;     /* + size */
constexpr int kDV      = kNDeg * kNTor;              /* one vertex's psi block, or its deltas */
constexpr int kCV      = kNFold * kDV;               /* one vertex's folded block, psi and U */
constexpr int kStgMaxE = 4;                          /* psi slots per stage block */
constexpr int kShmMaxE = 4;                          /* field slots per s2a block */

/* One double of padding per slot: slot j then starts 2j banks further on, so a
 * warp whose lanes read the same offset in two slots does not conflict. */
struct psi_slot { double C[kNVtx][kNDeg][kNTor]; double g[kGeo]; double pad; };
struct fld_slot { double C[kNVtx][kNFold][kNDeg][kNTor]; double D[kNVtx][kNDeg][kNTor];
                  double g[kGeo]; double pad; };

/* G and V, once per call. The products are formed as interp_RZP_1 and
 * folded_walk form them, x*size, so reading them back is bitwise the same. */
__global__ void geo_kernel(const el_set_t el, const nd_set_t nd, double* __restrict__ G,
                           int* __restrict__ V, const std::size_t n_el) {
  const std::size_t idx = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  if (idx >= n_el * kGeo) return;
  const std::size_t ie = idx / kGeo;
  const int q  = static_cast<int>(idx % kGeo);
  const int kf = q % kNDeg, kv = (q / kNDeg) % kNVtx, c = q / (kNDeg * kNVtx);
  const double sz = el.size(ie, kv, kf);
  if (c == 2) {
    G[idx] = sz;
  } else {
    const std::size_t iv = static_cast<std::size_t>(el.vertex(ie, kv)) - 1;
    G[idx] = nd.x(iv, 0, kf, c) * sz;
  }
  if (q < kNVtx) V[ie * kNVtx + q] = static_cast<int>(el.vertex(ie, q)) - 1;
}

/* interp_RZP_1 at n_coord_tor = 1 from a geometry row: its x*size*HZ_coord[0] is
 * x*size, then the same products in the same order. */
JGX_HD inline void geo_rz(const double* g, const double s, const double t,
                          double& R, double& R_s, double& R_t,
                          double& Z, double& Z_s, double& Z_t) {
  const basisfunctions::basisfunctions_2D_1_factored H(s, t);
  R = R_s = R_t = Z = Z_s = Z_t = 0.0;
  for (int kv = 0; kv < kNVtx; ++kv) {
    for (int kf = 0; kf < kNDeg; ++kf) {
      double h, hs, ht;
      H(kv, kf, h, hs, ht);
      const double xR = g[kv*kNDeg + kf];
      const double xZ = g[(kNVtx + kv)*kNDeg + kf];
      R += xR * h;  R_s += xR * hs;  R_t += xR * ht;
      Z += xZ * h;  Z_s += xZ * hs;  Z_t += xZ * ht;
    }
  }
}

/* A coefficient source by pointers, global rows or a slot alike: vertex kv's
 * folded block at C + off[kv] (v, kf, kt), its psi deltas at D + off[kv]/kNFold
 * (kf, kt) -- the global array and the full slot both stride kCV and kDV -- and
 * the geometry row g. A psi slot strides kDV and has no deltas; folded_B reads
 * neither U nor D. The offsets are four scalars, not an array: the vertex loop
 * is not unrolled, and an array indexed by kv would put the source on the stack. */
struct coef_ptr {
  const double* C;
  const double* D;
  const double* g;
  int           o0, o1, o2, o3;
  JGX_HD int vertex(const int kv) const { return kv == 0 ? o0 : kv == 1 ? o1 : kv == 2 ? o2 : o3; }
  JGX_HD void geo(const int, const int kv, const int kf, double& sz, double& xR, double& xZ) const {
    xR = g[kv*kNDeg + kf];
    xZ = g[(kNVtx + kv)*kNDeg + kf];
    sz = g[(2*kNVtx + kv)*kNDeg + kf];
  }
  JGX_HD const double* c(const int vh, const int v, const int kf) const {
    return C + vh + (v*kNDeg + kf)*kNTor;
  }
  JGX_HD const double* d(const int vh, const int kf) const { return D + vh/kNFold + kf*kNTor; }
};

__device__ inline coef_ptr cp_global(const fields_folded& f, const std::size_t ie) {
  const int4 v = *reinterpret_cast<const int4*>(f.V + ie*kNVtx);
  return coef_ptr{f.C, f.D, f.G + ie*kGeo, v.x*kCV, v.y*kCV, v.z*kCV, v.w*kCV};
}
__device__ inline coef_ptr cp_slot(const fld_slot& s) {
  return coef_ptr{&s.C[0][0][0][0], &s.D[0][0][0], s.g, 0, kCV, 2*kCV, 3*kCV};
}
__device__ inline coef_ptr cp_slot(const psi_slot& s) {
  return coef_ptr{&s.C[0][0][0], nullptr, s.g, 0, kDV, 2*kDV, 3*kDV};
}

__device__ inline bool warp_all(const bool p) {
#if defined(__HIP_PLATFORM_AMD__)
  return __all(p);
#else
  return __all_sync(__activemask(), p);
#endif
}

/* body(src) from slot j, or from the global rows when j < 0. */
template<class Slot, class Body>
__device__ inline void eval_slot(const Slot* sl, const int j, const fields_folded& f,
                                 const std::size_t ie, Body body) {
  if (warp_all(j >= 0)) { body(cp_slot(sl[j])); return; }
  body(j >= 0 ? cp_slot(sl[j]) : cp_global(f, ie));
}

/* The element (0-based) of the particle at position it, -1 past the end or lost. */
__device__ inline long long elm_of(const part_set& part, const int* perm, const std::size_t it) {
  if (it >= part.n_records) return -1;
  const std::size_t ip = perm ? static_cast<std::size_t>(perm[it]) : it;
  const long long e = part.i_elm(ip);
  return e > 0 ? e - 1 : -1;
}

/* The prologue's bookkeeping, every thread of the block: thread k holds element
 * e (-1 for none) and its predecessor's, prev. A run starts where they differ;
 * runs are ranked in thread order by a block scan of the start flags, and run
 * r < maxe gets slot r, ids[r] = its element. Returns this thread's slot (-1:
 * no element, or its run is past the capacity); n_staged = staged runs. */
__device__ inline int block_runs(const long long e, const long long prev, int* ids, int* wcnt,
                                 const int maxe, int& n_staged) {
  const bool start = (e >= 0 && e != prev);
  const int  lane  = static_cast<int>(threadIdx.x) % jgx::kWarp;
  const int  w     = static_cast<int>(threadIdx.x) / jgx::kWarp;
  const unsigned long long b = jgx::warp_ballot(start);
  if (lane == 0) wcnt[w] = __popcll(b);
  __syncthreads();
  int before = 0, total = 0;
  for (int i = 0; i < static_cast<int>(blockDim.x) / jgx::kWarp; ++i) {
    const int c = wcnt[i];
    if (i < w) before += c;
    total += c;
  }
  const unsigned long long upto = lane == 63 ? ~0ull : (2ull << lane) - 1ull;
  const int r = before + __popcll(b & upto) - 1;
  if (start && r < maxe) ids[r] = static_cast<int>(e);
  n_staged = total < maxe ? total : maxe;
  __syncthreads();
  return (e >= 0 && r < maxe) ? r : -1;
}

/* The copies, by all threads of the block; consecutive threads read consecutive
 * doubles of one vertex's block or one geometry row. */
__device__ inline void stage_psi(psi_slot* sl, const int* ids, const int n, const fields_folded& f,
                                 const int tid, const int nthr) {
  constexpr int S = kNVtx*kDV + kGeo;
  for (int i = tid; i < n*S; i += nthr) {
    const int r = i / S, q = i % S;
    const std::size_t ie = static_cast<std::size_t>(ids[r]);
    if (q < kNVtx*kDV) {
      const std::size_t iv = static_cast<std::size_t>(f.V[ie*kNVtx + q/kDV]);
      (&sl[r].C[0][0][0])[q] = f.C[iv*kCV + q%kDV];
    } else {
      sl[r].g[q - kNVtx*kDV] = f.G[ie*kGeo + (q - kNVtx*kDV)];
    }
  }
}

__device__ inline void stage_fld(fld_slot* sl, const int* ids, const int n, const fields_folded& f,
                                 const bool want_d, const int tid, const int nthr) {
  const int nD = want_d ? kNVtx*kDV : 0;
  const int S  = kNVtx*kCV + nD + kGeo;
  for (int i = tid; i < n*S; i += nthr) {
    const int r = i / S, q = i % S;
    const std::size_t ie = static_cast<std::size_t>(ids[r]);
    if (q < kNVtx*kCV) {
      const std::size_t iv = static_cast<std::size_t>(f.V[ie*kNVtx + q/kCV]);
      (&sl[r].C[0][0][0][0])[q] = f.C[iv*kCV + q%kCV];
    } else if (q < kNVtx*kCV + nD) {
      const int k = q - kNVtx*kCV;
      const std::size_t iv = static_cast<std::size_t>(f.V[ie*kNVtx + k/kDV]);
      (&sl[r].D[0][0][0])[k] = f.D[iv*kDV + k%kDV];
    } else {
      sl[r].g[q - kNVtx*kCV - nD] = f.G[ie*kGeo + (q - kNVtx*kCV - nD)];
    }
  }
}

/* The stage's field set: B from this thread's psi slot j. */
struct fields_stg {
  fields_folded   f;
  const psi_slot* sl;
  int             j;
  sm_col          col;   /* this thread's shared column */
  template<class OutView>
  JGX_HD void calc_B_reduced(const double, const std::size_t ie,
                             const double s, const double t, const double phi,
                             OutView B) const {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    eval_slot(sl, j, f, ie, [&](const coef_ptr& src) { folded_B(src, s, t, phi, B, col); });
#else
    folded_B(f.at(ie), s, t, phi, B, col);   /* device kernels only; keeps the host pass compiling */
#endif
  }
};

/* s2a's field set: E, B, psi, U from this thread's full slot j. */
struct fields_s2a {
  fields_folded   f;
  const fld_slot* sl;
  int             j;
  sm_col          col;   /* this thread's shared column */
  template<class OutView>
  JGX_HD void calc_EBpsiU_reduced(const double, const std::size_t ie,
                                  const double s, const double t, const double phi,
                                  OutView E, OutView B, double& psi, double& U) const {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    eval_slot(sl, j, f, ie, [&](const coef_ptr& src) {
      folded_EB(src, f.interp, s, t, phi, E, B, psi, U, col);
    });
#else
    folded_EB(f.at(ie), f.interp, s, t, phi, E, B, psi, U, col);
#endif
  }
};

/* The Newton geometry from the rows G. The row of the last element asked for is
 * kept, so an iteration that stays in its element does not recompute it. */
struct geo_rows {
  const double*         G;
  mutable long long     ie_c;
  mutable const double* g_c;
  JGX_HD void operator()(const std::size_t ie, const double s, const double t, const double,
                         double& R, double& R_s, double& R_t,
                         double& Z, double& Z_s, double& Z_t) const {
    if (static_cast<long long>(ie) != ie_c) {
      ie_c = static_cast<long long>(ie);
      g_c  = G + ie*kGeo;
    }
    geo_rz(g_c, s, t, R, R_s, R_t, Z, Z_s, Z_t);
  }
};

/* s1/s3's field set: the mesh for the neighbour walk and the global fallback,
 * the rows G for the Newton iteration. my_e seeds the row cache with the element
 * the search starts in. */
struct fields_newton {
  el_set_t      element_list;
  nd_set_t      node_list;
  const double* G;
  long long     my_e;
  JGX_HD geo_rows geometry() const {
    return geo_rows{G, my_e, my_e < 0 ? nullptr : G + my_e*kGeo};
  }
};

/* Thread it handles particle perm[it] (it when perm is null). */
__device__ inline fields_newton newton_set(const part_set& part, const int* perm,
                                           const fields_folded& f) {
  const std::size_t it = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  return fields_newton{f.element_list, f.node_list, f.G, elm_of(part, perm, it)};
}

/* The global fallback out of the push's searches. find_RZ_general scans the whole
 * mesh with a Newton solve per element and runs for ~1e-4 of the particles per
 * step, but inlined it sets the peak register count of s1 and s3 and takes most
 * of their spills. So the searches in s1/s3 stop where it would run, leave the
 * particle untouched and queue it; a kernel after each reruns those searches in
 * full, fallback included, from the same state: the result the inline search
 * gives. */
/* cnt[0] queued particles, list[i] their indices; rz (3 x n, component-major) the
 * (R, Z, phi) s1 searched for */
struct defer_queue {
  int*    cnt  = nullptr;
  int*    list = nullptr;
  double* rz   = nullptr;
  std::size_t n = 0;
  __device__ void push(const std::size_t ip, const double* rzphi) const {
    const int k = atomicAdd(cnt, 1);
    list[k] = static_cast<int>(ip);
    if (rzphi) for (int c = 0; c < 3; ++c) rz[c*n + static_cast<std::size_t>(k)] = rzphi[c];
  }
};

/* s2a's prologue, every thread of the block before any early return: the full
 * slots of the elements its block's runs start in. */
__device__ inline fields_s2a stage_s2a_block(const part_set& part, const int* perm,
                                             const fields_folded& f,
                                             fld_slot* sl, int* ids, int* wcnt,
                                             const sm_col col) {
  const std::size_t it = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  int ns;
  const int j = block_runs(elm_of(part, perm, it),
                           threadIdx.x > 0 ? elm_of(part, perm, it - 1) : -1,
                           ids, wcnt, kShmMaxE, ns);
  /* psi's deltas only when folded_EB will read them (its want_pt) */
  const bool want_d = jorek::phys().t_jorek > 0.0 && !f.interp.flag_zero_dpsidt;
  stage_fld(sl, ids, ns, f, want_d, static_cast<int>(threadIdx.x), static_cast<int>(blockDim.x));
  __syncthreads();
  return fields_s2a{f, sl, j, col};
}

/* perm[slot[j]] = j: the particles in the resort's order. */
__global__ void perm_from_slot(const std::int32_t* __restrict__ slot, int* __restrict__ perm,
                               const std::size_t n) {
  const std::size_t j = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  if (j < n) perm[slot[j]] = static_cast<int>(j);
}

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
/*  the physics kernels                                                       */
/* ------------------------------------------------------------------------- */

/* Projection, phase one: the field evaluation, thread per particle.
 *
 * The weight is folded in here so a lost particle stages three zeros and phase
 * two needs no branch for it -- though it never reads one anyway, the lost run
 * being past the last element bin.
 */
__global__ JGX_BOUNDS_STAGE void proj_stage_kernel(part_set part, fields_folded fields,
                                                   double mass, double time,
                                                   double* __restrict__ stg_Ppar,
                                                   double* __restrict__ stg_Pperp,
                                                   double* __restrict__ stg_jPhi) {
  const std::size_t ip = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  __shared__ psi_slot sh_sl[kStgMaxE];
  __shared__ int      sh_ids[kStgMaxE];
  __shared__ int      sh_w[kBlock / 32];
  int ns;
  const int j = block_runs(elm_of(part, nullptr, ip),
                           threadIdx.x > 0 ? elm_of(part, nullptr, ip - 1) : -1,
                           sh_ids, sh_w, kStgMaxE, ns);
  stage_psi(sh_sl, sh_ids, ns, fields, static_cast<int>(threadIdx.x), static_cast<int>(blockDim.x));
  __syncthreads();
  extern __shared__ double jgx_smreg[];
  const fields_stg fs{fields, sh_sl, j, sm_col{jgx_smreg + threadIdx.x}};
  if (ip >= part.n_records) return;

  const jorek::re_projection pr = jorek::re_project(part, ip, fs, mass, time);
  stg_Ppar [ip] = pr.m_Ppar  * pr.weight;
  stg_Pperp[ip] = pr.m_Pperp * pr.weight;
  stg_jPhi [ip] = pr.m_jPhi  * pr.weight;
}

/* The toroidal harmonics of interp::mode_moivre_explicit for modes 1..kNMode,
 * each pair from one sincos: the values cos and sin give. */
template<class View>
__device__ inline void acc_modes(const double phi, View HZ) {
  for (int i = 1; i <= kNMode; ++i) {
    const double phase = static_cast<double>(JGX_N_PERIOD*i)*phi;
    double s, c;
    sincos(phase, &s, &c);
    HZ(2*i - 1) = c;
    HZ(2*i    ) = s;
  }
}

/* A line brought to L2 without a register to hold it (NVIDIA; a no-op elsewhere). */
__device__ inline void prefetch_l2(const void* p) {
#if defined(__HIP_PLATFORM_NVIDIA__) && defined(__CUDA_ARCH__)
  asm volatile("prefetch.L2 [%0];" :: "l"(p));
#else
  (void)p;
#endif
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
 *
 * JGX-DEVICE-DIFF: the host deposits every particle into the cells directly, so
 * the tile sums round differently from the host's feedback.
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
      sh_vw[q][0] = stg_Ppar [p];
      sh_vw[q][1] = stg_Pperp[p];
      sh_vw[q][2] = stg_jPhi [p];
      HZ(0) = 1.0;
      acc_modes(part.x(p, 2), HZ);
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

/* --- the push in four kernels ----------------------------------------------
 *
 * volume_preserving_push_jorek cut where the dataflow is narrowest; everything
 * the next stage needs that the particle set does not already hold rides in the
 * carries:
 *
 *   s1   cyl->cart, first half-step, search #1   -> xyz, scaling_factor
 *   s2a  the field evaluation                    -> E, B (cartesian)
 *   s2b  the second half-step                    -> rzphi
 *   s3   search #2
 *
 * A particle lost on entry or by search #1 has i_elm <= 0, and that is the gate
 * at the head of the later stages: the same two early returns the whole push
 * takes, with ifail left as whichever stage lost it wrote it. Between s1 and s2b
 * particle%p is dimensionless, as in the middle of volume_preserving_push_jorek.
 * The carries are SoA, component-major, so a warp reads one contiguous run per
 * component.
 *
 * diag is per stage where the whole push merges both searches; which occurrence
 * wins was already a function of the schedule, so each stage reduces into the
 * same global struct and the message that survives is still "some occurrence".
 */
template<class PS, class FS>
JGX_HD inline void vpp_stage1(PS& part, const std::size_t ip, const FS& fields,
                              const double mass, const double timestep,
                              const double phi_search,
                              int& ifail, diagnostics& diag,
                              double xyz[3], double& scaling_factor,
                              double rzphi_deferred[3]) {
  diag = diagnostics{};

  /* Set before the gate: a gated-out thread still stores its carry, and the
   * stages downstream gate on i_elm rather than on the carry's contents. */
  for (int k = 0; k < 3; ++k) xyz[k] = 0.0;
  scaling_factor = 0.0;

  if (part.i_elm(ip) <= 0) return;

  // half_position: 0:x, 1:y, 2:z, 3:R, 4:Z, 5:phi
  double half_position[6];

  const double x_cyl[3] = { part.x(ip, 0), part.x(ip, 1), part.x(ip, 2) };
  coordinate_transforms::cylindrical_to_cartesian(x_cyl, half_position);

  kinetic_relativistic::volume_preserving_first_half_step_jorek(part, ip, half_position, mass,
                                                                timestep, scaling_factor);

  coordinate_transforms::cartesian_to_cylindrical(half_position, half_position + 3);

  kinetic_relativistic::find_particle_st<kFindRZNearbyDebug, true>(
      part, ip, fields, half_position[3], half_position[4], phi_search, ifail, diag);

  /* deferred: the rerun of the search finishes this tail; it gets the position
   * searched for, and the carry as if found */
  if (ifail == find_rz_nearby::kIfailDeferred) {
    for (int k = 0; k < 3; ++k) { xyz[k] = half_position[k]; rzphi_deferred[k] = half_position[3 + k]; }
    return;
  }

  if (part.i_elm(ip) <= 0) return;

  // copy RZPHI coordinates in particles -- s3 reads this back as (R,Z)_old
  for (int k = 0; k < 3; ++k) part.x(ip, k) = half_position[3 + k];

  for (int k = 0; k < 3; ++k) xyz[k] = half_position[k];
}

template<class PS, class FS>
JGX_HD inline void vpp_stage2a(PS& part, const std::size_t ip, const FS& fields,
                               const double time, const double timestep,
                               double E_cart[3], double B_cart[3]) {
  for (int k = 0; k < 3; ++k) { E_cart[k] = 0.0; B_cart[k] = 0.0; }

  if (part.i_elm(ip) <= 0) return;

  double E_[3], B_[3], psi, U;
  const std::size_t ve[1] = { 3 };
  const jgx::view<double, 1> E(E_, ve), B(B_, ve);
  fields.calc_EBpsiU_reduced(time + 5.0e-1*timestep,
                             static_cast<std::size_t>(part.i_elm(ip)) - 1,
                             part.st(ip, 0), part.st(ip, 1), part.x(ip, 2),
                             E, B, psi, U);

  coordinate_transforms::vector_cylindrical_to_cartesian(part.x(ip, 2), E_, E_cart);
  coordinate_transforms::vector_cylindrical_to_cartesian(part.x(ip, 2), B_, B_cart);
}

template<class PS>
JGX_HD inline void vpp_stage2b(PS& part, const std::size_t ip,
                               const double mass, const double timestep,
                               const double xyz[3], const double scaling_factor,
                               const double E_cart[3], const double B_cart[3],
                               double rzphi[3]) {
  for (int k = 0; k < 3; ++k) rzphi[k] = 0.0;

  if (part.i_elm(ip) <= 0) return;

  double half_position[6];
  for (int k = 0; k < 3; ++k) half_position[k] = xyz[k];

  kinetic_relativistic::volume_preserving_second_half_step_jorek(part, ip, half_position,
                                                                 scaling_factor, E_cart, B_cart,
                                                                 mass, timestep);

  coordinate_transforms::cartesian_to_cylindrical(half_position, half_position + 3);

  for (int k = 0; k < 3; ++k) rzphi[k] = half_position[3 + k];
}

template<class PS, class FS>
JGX_HD inline void vpp_stage3(PS& part, const std::size_t ip, const FS& fields,
                              const double phi_search, const double rzphi[3],
                              int& ifail, diagnostics& diag) {
  diag = diagnostics{};

  if (part.i_elm(ip) <= 0) return;

  kinetic_relativistic::find_particle_st<kFindRZNearbyDebug, true>(
      part, ip, fields, rzphi[0], rzphi[1], phi_search, ifail, diag);
  if (ifail == find_rz_nearby::kIfailDeferred) return;   /* rerun later */

  // copy new RZPHI position into particle
  for (int k = 0; k < 3; ++k) part.x(ip, k) = rzphi[k];
}

/* First occurrence wins, as it does under the host launcher's critical section
 * -- and which occurrence that is depends on the schedule there too. The
 * compare-and-swap is what elects the writer: whoever flips the flag from zero
 * owns the fields that go with it. */
__device__ inline void reduce_diag(diagnostics* diag, const diagnostics& my_diag) {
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

/* ifail is written by every push and read by none of them, here as in the
 * Fortran -- a lost particle shows up as i_elm <= 0. */
__global__ JGX_BOUNDS_NEWTON void push_s1_kernel(part_set part, fields_folded fields, double mass,
                                                 double timestep, double phi_search,
                                                 double* cx, double* csf, diagnostics* diag,
                                                 defer_queue dq) {
  const std::size_t ip = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  const fields_newton fs = newton_set(part, nullptr, fields);
  if (ip >= part.n_records) return;
  const std::size_t n = part.n_records;

  int ifail = 0;
  diagnostics my_diag;
  double xyz[3], sf, rz_def[3];
  vpp_stage1(part, ip, fs, mass, timestep, phi_search, ifail, my_diag, xyz, sf, rz_def);

  for (int k = 0; k < 3; ++k) cx[k*n + ip] = xyz[k];
  csf[ip] = sf;
  if (ifail == find_rz_nearby::kIfailDeferred) dq.push(ip, rz_def);
  reduce_diag(diag, my_diag);
}

/* One warp per queued particle (a lane each would run the scans of 32 particles in
 * lockstep), grid-stride over the queue; the Newton geometry as s1/s3 read it. */
__device__ inline fields_newton general_set(const part_set& part, const fields_folded& f,
                                            const std::size_t ip) {
  const long long e = part.i_elm(ip) > 0 ? part.i_elm(ip) - 1 : -1;
  return fields_newton{f.element_list, f.node_list, f.G, e};
}

/* s1's deferred searches, then vpp_stage1's tail. */
__global__ void push_s1_general_kernel(part_set part, fields_folded fields, double phi_search,
                                       double* cx, diagnostics* diag, defer_queue dq) {
  const std::size_t w0 = (blockIdx.x * std::size_t(blockDim.x) + threadIdx.x);
  if (w0 % jgx::kWarp) return;
  const std::size_t nw = gridDim.x * std::size_t(blockDim.x) / jgx::kWarp;
  const std::size_t n  = part.n_records, nq = static_cast<std::size_t>(*dq.cnt);
  for (std::size_t i = w0 / jgx::kWarp; i < nq; i += nw) {
    const std::size_t ip = static_cast<std::size_t>(dq.list[i]);
    const fields_newton fs = general_set(part, fields, ip);
    int ifail = 0;
    diagnostics my_diag;
    kinetic_relativistic::find_particle_st<kFindRZNearbyDebug>(
        part, ip, fs, dq.rz[i], dq.rz[n + i], phi_search, ifail, my_diag);
    if (part.i_elm(ip) <= 0) {
      for (int k = 0; k < 3; ++k) cx[k*n + ip] = 0.0;   /* lost: the carry vpp_stage1 leaves */
    } else {
      for (int k = 0; k < 3; ++k) part.x(ip, k) = dq.rz[k*n + i];
    }
    reduce_diag(diag, my_diag);
  }
}

__global__ JGX_BOUNDS_PUSH void push_s2a_kernel(part_set part, fields_folded fields,
                                                double time, double timestep,
                                                double* cE, double* cB, const int* perm) {
  const std::size_t it = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  __shared__ fld_slot sh_sl[kShmMaxE];
  __shared__ int      sh_ids[kShmMaxE];
  __shared__ int      sh_w[kBlock / 32];
  extern __shared__ double jgx_smreg[];
  const fields_s2a fs = stage_s2a_block(part, perm, fields, sh_sl, sh_ids, sh_w,
                                        sm_col{jgx_smreg + threadIdx.x});
  if (it >= part.n_records) return;
  const std::size_t ip = static_cast<std::size_t>(perm[it]);
  const std::size_t n = part.n_records;

  double E_cart[3], B_cart[3];
  vpp_stage2a(part, ip, fs, time, timestep, E_cart, B_cart);

  for (int k = 0; k < 3; ++k) { cE[k*n + ip] = E_cart[k]; cB[k*n + ip] = B_cart[k]; }
}

__global__ JGX_BOUNDS_PUSH void push_s2b_kernel(part_set part, double mass, double timestep,
                                                const double* cx, const double* csf,
                                                const double* cE, const double* cB, double* crz) {
  const std::size_t ip = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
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

__global__ JGX_BOUNDS_NEWTON void push_s3_kernel(part_set part, fields_folded fields,
                                                 double phi_search, const double* crz,
                                                 diagnostics* diag, const int* perm,
                                                 defer_queue dq) {
  const std::size_t it = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  const fields_newton fs = newton_set(part, perm, fields);
  if (it >= part.n_records) return;
  const std::size_t ip = static_cast<std::size_t>(perm[it]);
  const std::size_t n = part.n_records;

  double rzphi[3];
  for (int k = 0; k < 3; ++k) rzphi[k] = crz[k*n + ip];

  int ifail = 0;
  diagnostics my_diag;
  vpp_stage3(part, ip, fs, phi_search, rzphi, ifail, my_diag);
  if (ifail == find_rz_nearby::kIfailDeferred) dq.push(ip, nullptr);
  reduce_diag(diag, my_diag);
}

/* s3's deferred searches, then vpp_stage3's tail. */
__global__ void push_s3_general_kernel(part_set part, fields_folded fields, double phi_search,
                                       const double* crz, diagnostics* diag, defer_queue dq) {
  const std::size_t w0 = (blockIdx.x * std::size_t(blockDim.x) + threadIdx.x);
  if (w0 % jgx::kWarp) return;
  const std::size_t nw = gridDim.x * std::size_t(blockDim.x) / jgx::kWarp;
  const std::size_t n  = part.n_records, nq = static_cast<std::size_t>(*dq.cnt);
  for (std::size_t i = w0 / jgx::kWarp; i < nq; i += nw) {
    const std::size_t ip = static_cast<std::size_t>(dq.list[i]);
    const fields_newton fs = general_set(part, fields, ip);
    double rzphi[3];
    for (int k = 0; k < 3; ++k) rzphi[k] = crz[k*n + ip];
    int ifail = 0;
    diagnostics my_diag;
    kinetic_relativistic::find_particle_st<kFindRZNearbyDebug>(
        part, ip, fs, rzphi[0], rzphi[1], phi_search, ifail, my_diag);
    for (int k = 0; k < 3; ++k) part.x(ip, k) = rzphi[k];
    reduce_diag(diag, my_diag);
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

  /* --- the folded coefficients: once per call, the stage's time and the push's
   * half-step time, constant over the substeps ---------------------------- */
  const double t_push = time + 5.0e-1*timestep;   /* as the pusher's calc_EBpsiU_reduced */
  const std::size_t n_fold = n_nodes * kNFold * kNDeg * kNTor;
  const device_buffer fold_stage(n_fold * sizeof(double));
  const device_buffer fold_push (n_fold * sizeof(double));
  const device_buffer fold_dpsi (n_nodes * kNDeg * kNTor * sizeof(double));
  fold_kernel<<<grid_for(n_fold, kBlock), kBlock>>>(fields.node_list, fields.interp, time,
                                                    fold_stage.as<double>(), nullptr, n_nodes);
  fold_kernel<<<grid_for(n_fold, kBlock), kBlock>>>(fields.node_list, fields.interp, t_push,
                                                    fold_push.as<double>(), fold_dpsi.as<double>(), n_nodes);
  /* the per-element geometry rows and vertex indices */
  const device_buffer geo_G(n_elements * kGeo * sizeof(double));
  const device_buffer geo_V(n_elements * kNVtx * sizeof(int));
  geo_kernel<<<grid_for(n_elements * kGeo, kBlock), kBlock>>>(fields.element_list, fields.node_list,
                                                              geo_G.as<double>(), geo_V.as<int>(), n_elements);
  const fields_folded f_stage{fields.element_list, fields.node_list, fields.interp,
                              fold_stage.as<double>(), fold_dpsi.as<double>(),
                              geo_G.as<double>(), geo_V.as<int>()};
  const fields_folded f_push {fields.element_list, fields.node_list, fields.interp,
                              fold_push.as<double>(),  fold_dpsi.as<double>(),
                              geo_G.as<double>(), geo_V.as<int>()};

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

  /* --- the push's carries: seven doubles per particle across s1 -> s2b -> s3,
   * E and B across s2a -> s2b; the resort's permutation ------------------- */
  const device_buffer car_xyz  (3 * n_particles * sizeof(double));
  const device_buffer car_sf   (n_particles * sizeof(double));
  const device_buffer car_rzphi(3 * n_particles * sizeof(double));
  const device_buffer car_E    (3 * n_particles * sizeof(double));
  const device_buffer car_B    (3 * n_particles * sizeof(double));
  const device_buffer perm_buf (n_particles * sizeof(int));
  diagnostics* const diag_dev = static_cast<diagnostics*>(diag_buf.get());

  /* --- the deferred searches' queue; 8 warps per block, 4 blocks per SM of an
   * H100: more warps than queued particles ---------------------------------- */
  const device_buffer dq_cnt (sizeof(int));
  const device_buffer dq_list(n_particles * sizeof(int));
  const device_buffer dq_rz  (3 * n_particles * sizeof(double));
  const defer_queue dq{dq_cnt.as<int>(), dq_list.as<int>(), dq_rz.as<double>(), n_particles};
  const unsigned grid_def = 4 * 132;

  /* --- the stage's and s2a's shared columns of harmonics, dynamic shared
   * memory per block; past 48 KB a kernel has to opt in, static and dynamic
   * together ------------------------------------------------------------------ */
  const std::size_t sm_fld = std::size_t(kSmTorN) * kBlock * sizeof(double);
  {
    static bool done = false;
    if (!done && sm_fld > 0) {
      done = true;
      const auto opt_in = [](const void* k, const std::size_t b, const char* name) {
        if (hipFuncSetAttribute(k, hipFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(b)) != hipSuccess)
          std::fprintf(stderr, " jgx: shared-memory opt-in of %zu B failed for %s\n", b, name);
      };
      opt_in(reinterpret_cast<const void*>(&proj_stage_kernel), sm_fld, "proj_stage_kernel");
      opt_in(reinterpret_cast<const void*>(&push_s2a_kernel),   sm_fld, "push_s2a_kernel");
    }
  }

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
    proj_stage_kernel<<<grid_p, kBlock, sm_fld>>>(curr, f_stage, mass, time,
                                          stg_Ppar.as<double>(),
                                          stg_Pperp.as<double>(),
                                          stg_jPhi.as<double>());
    proj_accumulate_kernel<<<grid_e, kAccGBlock>>>(
        curr, fields, offsets.as<int>(), run_len.as<int>(),
        stg_Ppar.as<double>(), stg_Pperp.as<double>(), stg_jPhi.as<double>(),
        rhs, proj);

    /* (5) push */
    hipMemsetAsync(dq.cnt, 0, sizeof(int));
    push_s1_kernel<<<grid_p, kBlock>>>(curr, f_push, mass, timestep, phi_search,
                                       car_xyz.as<double>(), car_sf.as<double>(), diag_dev, dq);
    push_s1_general_kernel<<<grid_def, kBlock>>>(curr, f_push, phi_search,
                                                 car_xyz.as<double>(), diag_dev, dq);
    /* the resort: the particles in the order of the element search #1 found, for
     * s2a's slots and s3. Index only; the sort's buffers are free again, the
     * accumulate has read them. */
    count_bins<<<grid_p, kBlock>>>(curr.i_elm.data, n_particles, n_bins, hist.as<int>());
    scan_bins<<<1, kScanThreads>>>(hist.as<int>(), offsets.as<int>(),
                                   cursors.as<int>(), run_len.as<int>(), n_bins);
    assign_slots<<<grid_p, kBlock>>>(curr.i_elm.data, n_particles, n_bins,
                                     cursors.as<int>(), slot.as<std::int32_t>());
    perm_from_slot<<<grid_p, kBlock>>>(slot.as<std::int32_t>(), perm_buf.as<int>(), n_particles);
    push_s2a_kernel<<<grid_p, kBlock, sm_fld>>>(curr, f_push, time, timestep,
                                        car_E.as<double>(), car_B.as<double>(), perm_buf.as<int>());
    push_s2b_kernel<<<grid_p, kBlock>>>(curr, mass, timestep,
                                        car_xyz.as<double>(), car_sf.as<double>(),
                                        car_E.as<double>(), car_B.as<double>(),
                                        car_rzphi.as<double>());
    hipMemsetAsync(dq.cnt, 0, sizeof(int));
    push_s3_kernel<<<grid_p, kBlock>>>(curr, f_push, phi_search, car_rzphi.as<double>(),
                                       diag_dev, perm_buf.as<int>(), dq);
    push_s3_general_kernel<<<grid_def, kBlock>>>(curr, f_push, phi_search,
                                                 car_rzphi.as<double>(), diag_dev, dq);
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
