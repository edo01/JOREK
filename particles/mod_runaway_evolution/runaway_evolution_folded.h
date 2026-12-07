/* particles/mod_runaway_evolution/runaway_evolution_folded.h -- the pieces of the
 * device runaway-electron kernel that do not depend on the backend: the folded
 * field evaluation, the element slots, the geometry rows, the Newton field set and
 * the push's four stages. Every backend's launcher includes it; the
 * kernels, the block-level bookkeeping (vote, scan, barriers) and the atomics are
 * each backend's.
 */
#ifndef PARTICLES_RUNAWAY_EVOLUTION_FOLDED_H
#define PARTICLES_RUNAWAY_EVOLUTION_FOLDED_H

#include "particles/mod_runaway_evolution/runaway_evolution.h"
#include "particles/mod_fields_linear/fields_linear.h"
#include "particles/particle_types/particle_set.h"

#include "jgx/macros.h"

#include <cstddef>

/* The vendor and the compilation pass, whichever compiler builds the backend:
 * HIP, and Kokkos and alpaka on HIP, say it with the HIP macros; OpenMP offload
 * with its device target (clang) or not at all (nvc++, one pass for both). */
#if defined(__HIP_PLATFORM_AMD__) || defined(JGX_OPENMP_AMD)
#define JGX_RE_AMD 1
#endif
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__) || \
    (defined(JGX_DEVICE_OPENMP) && (defined(__AMDGCN__) || defined(__NVPTX__) || defined(__NVCOMPILER)))
#define JGX_RE_DEVICE_PASS 1
#endif
#if defined(JGX_RE_AMD) && defined(JGX_RE_DEVICE_PASS)
#define JGX_RE_AMD_DEVICE 1
#endif

namespace re_device {

#if defined(JGX_DEVICE_OPENMP)
/* The vertex indices' load, as HIP's vector type. */
struct alignas(16) int4 { int x, y, z, w; };
#endif

/* Same switch as the host shim: find_RZ_nearby takes the DEBUG build as a
 * template parameter rather than reading the preprocessor itself. */
#ifdef DEBUG
inline constexpr bool kFindRZNearbyDebug = true;
#else
inline constexpr bool kFindRZNearbyDebug = false;
#endif

using part_set    = jorek::particle_kin_rel_set_soa;
using fields_set  = jorek::fields_linear_set_soa;
using diagnostics = kinetic_relativistic::push_diagnostics;

constexpr int kNDeg = JGX_N_DEGREES;
constexpr int kNVtx = JGX_N_VERTEX_MAX;
constexpr int kNTor = JGX_N_TOR;
constexpr int kNVar = 3;                     /* P_par, P_perp, j_Phi */

constexpr unsigned kBlock = 256;             /* the per-particle kernels */

/* Particles whose factor vectors are held in shared memory at once. The runs are
 * n_particles/n_elements long, about a hundred per rank at production sizes, so
 * one tile usually covers a whole run. On MI300A (64 KB LDS per CU) a tile of
 * 128 takes 35 KB at n_tor = 15 and leaves one accumulate block per CU; 64 fits
 * three and is faster (measured at n_tor = 15 only). */
#if defined(JGX_RE_AMD)
constexpr int kProjTile = 64;
#else
constexpr int kProjTile = 128;
#endif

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
 * Two harmonics per thread at n_tor >= 15 on NVIDIA: a 128-thread block instead
 * of 256, so more blocks share an SM and one block's barriers hide behind the
 * others' (measured at n_tor = 15 only; more than two lose on registers). On
 * MI300A the 128-thread block with its 35 KB of tiles leaves 2 waves per CU, and
 * one harmonic per thread is faster.
 */
constexpr int      kNM        = kNDeg * kNVtx;
#if defined(JGX_RE_AMD)
constexpr int      kKT        = 1;
#else
constexpr int      kKT        = kNTor >= 15 ? 2 : 1;
#endif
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

/* The toroidal harmonics: cos and sin of n*phi for modes 1..kNMode, loop-invariant
 * across the whole vertex walk of an evaluation. Same values in the same order as
 * sincosperiod_moivre_explicit. */
constexpr int kNMode  = (kNTor - 1) / 2;
constexpr int kSmTorN = 2 * kNMode;   /* cos, sin of modes 1..kNMode; mode 0 is 1, 0 */

/* Where an evaluation keeps the harmonics. no_col: in registers. A backend may
 * define its own column type and a make_modes for it, found by argument-dependent
 * lookup (the HIP launcher's shared-memory column on NVIDIA). */
struct no_col {};

struct tor_modes {
  double c_[kNMode + 1], s_[kNMode + 1];
  JGX_HD explicit tor_modes(const double phi) {
    for (int i = 1; i <= kNMode; ++i) {
      const double phase = static_cast<double>(JGX_N_PERIOD*i)*phi;
      c_[i] = cos(phase);
      s_[i] = sin(phase);
    }
  }
  JGX_HD double cm(const int i) const { return c_[i]; }
  JGX_HD double sm(const int i) const { return s_[i]; }
};

JGX_HD inline tor_modes make_modes(const double phi, no_col) { return tor_modes(phi); }

/* f(kt, hz(kt), dhz(kt)) for kt = 0, 1, ..., kNTor-1 in that order, each pair
 * read once: HZ(kt) and dHZ(kt) of sincosperiod_moivre_explicit. */
template<class TM, class F>
JGX_HD inline void for_modes(const TM& tm, F f) {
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

/* LDS-qualified pointers on AMD: a read through a generic pointer compiles to
 * flat_load, which waits on the vector-memory counter. */
#if defined(JGX_RE_AMD_DEVICE)
#define JGX_LDS __attribute__((address_space(3)))
#else
#define JGX_LDS
#endif

/* The vertex/degree walk both evaluations share: geometry, then the per-variable
 * toroidal sums through `body(vh, kf, sz, h, hs, ht)`. On AMD a compiler barrier
 * per (vertex, degree) keeps the coefficient reads at their use. */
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
#if defined(JGX_RE_AMD_DEVICE)
      __asm__ __volatile__("" ::: "memory");
#endif
    }
  }
}

/* calc_B_reduced from folded coefficients: psi's s/t derivatives only. col says
 * where the harmonics live. Lambdas here list their captures: nvc++ 25.11 device
 * code reads garbage through a default [&] closure passed to a template. */
template<class Src, class OutView, class Col>
JGX_HD inline void folded_B(const Src& src, const double s, const double t, const double phi,
                            OutView B, const Col col) {
  double R, R_s, R_t, Z, Z_s, Z_t, ps = 0.0, pt = 0.0;
  const auto tm = make_modes(phi, col);
  folded_walk(src, s, t, R, R_s, R_t, Z, Z_s, Z_t,
       [&src, &tm, &ps, &pt](auto vh, int kf, double sz, double, double hs, double ht) {
         const auto c = src.c(vh, 0, kf);
         double v = 0.0;
         for_modes(tm, [&v, c](const int kt, const double z, double) { v += c[kt] * z; });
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
template<class Src, class Interp, class OutView, class Col>
JGX_HD inline void folded_EB(const Src& src, const Interp& interp,
                             const double s, const double t, const double phi,
                             OutView E, OutView B, double& psi, double& U, const Col col) {
  const double t_jorek = jorek::phys().t_jorek;
  const bool   want_pt = t_jorek > 0.0 && !interp.flag_zero_dpsidt;
  double R, R_s, R_t, Z, Z_s, Z_t;
  double p0 = 0.0, p0s = 0.0, p0t = 0.0, pd0 = 0.0;
  double p1 = 0.0, p1s = 0.0, p1t = 0.0, p1p = 0.0;
  /* psi's time sum shares the harmonic pass; each sum keeps its own order */
  const auto tm = make_modes(phi, col);
  folded_walk(src, s, t, R, R_s, R_t, Z, Z_s, Z_t,
       [&src, &tm, want_pt, &p0, &p0s, &p0t, &p1, &p1s, &p1t, &p1p, &pd0]
       (auto vh, int kf, double sz, double h, double hs, double ht) {
         const auto c0 = src.c(vh, 0, kf);
         const auto c1 = src.c(vh, 1, kf);
         const auto d0 = want_pt ? src.d(vh, kf) : decltype(src.d(vh, kf))(nullptr);
         double v0 = 0.0, v1 = 0.0, vp1 = 0.0, w0 = 0.0;
         for_modes(tm, [&v0, &v1, &vp1, &w0, c0, c1, d0, want_pt](const int kt, const double z, const double dz) {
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
  const double* G = nullptr;   /* per-element geometry rows, see geo_one */
  const int*    V = nullptr;   /* per-element vertex node indices, 0-based */
};

/* Entry idx of C = values - df*deltas for psi and U at time t (df as interp_PRZ
 * computes it), and, when D is given, psi's deltas repacked (kt, kf, iv). One
 * thread per entry, once per call. */
JGX_HD inline void fold_one(const nd_set_t& nd, const decltype(fields_set::interp)& in,
                            const double t, double* C, double* D, const std::size_t idx) {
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
 * geo_one builds two arrays once per call: G, each element's geometry as one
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

/* Entry idx of G and V, once per call. The products are formed as interp_RZP_1
 * and folded_walk form them, x*size, so reading them back is bitwise the same. */
JGX_HD inline void geo_one(const el_set_t& el, const nd_set_t& nd, double* G, int* V,
                           const std::size_t idx) {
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
 * is not unrolled, and an array indexed by kv would put the source on the stack.
 * P is a generic pointer, or an LDS one on the all-staged path (coef_lds). */
template<class P>
struct coef_ptr_t {
  P C;
  P D;
  P g;
  int           o0, o1, o2, o3;
  JGX_HD int vertex(const int kv) const { return kv == 0 ? o0 : kv == 1 ? o1 : kv == 2 ? o2 : o3; }
  JGX_HD void geo(const int, const int kv, const int kf, double& sz, double& xR, double& xZ) const {
    xR = g[kv*kNDeg + kf];
    xZ = g[(kNVtx + kv)*kNDeg + kf];
    sz = g[(2*kNVtx + kv)*kNDeg + kf];
  }
  JGX_HD P c(const int vh, const int v, const int kf) const {
    return C + vh + (v*kNDeg + kf)*kNTor;
  }
  JGX_HD P d(const int vh, const int kf) const { return D + vh/kNFold + kf*kNTor; }
};
using coef_ptr = coef_ptr_t<const double*>;
using lds_cd   = const JGX_LDS double*;
using coef_lds = coef_ptr_t<lds_cd>;

JGX_HD inline coef_ptr cp_global(const fields_folded& f, const std::size_t ie) {
  const int4 v = *reinterpret_cast<const int4*>(f.V + ie*kNVtx);
  return coef_ptr{f.C, f.D, f.G + ie*kGeo, v.x*kCV, v.y*kCV, v.z*kCV, v.w*kCV};
}
JGX_HD inline coef_ptr cp_slot(const fld_slot& s) {
  return coef_ptr{&s.C[0][0][0][0], &s.D[0][0][0], s.g, 0, kCV, 2*kCV, 3*kCV};
}
JGX_HD inline coef_ptr cp_slot(const psi_slot& s) {
  return coef_ptr{&s.C[0][0][0], nullptr, s.g, 0, kDV, 2*kDV, 3*kDV};
}
JGX_HD inline coef_lds cp_lds(const fld_slot& s) {
  return coef_lds{(lds_cd)&s.C[0][0][0][0], (lds_cd)&s.D[0][0][0], (lds_cd)s.g, 0, kCV, 2*kCV, 3*kCV};
}
JGX_HD inline coef_lds cp_lds(const psi_slot& s) {
  return coef_lds{(lds_cd)&s.C[0][0][0], (lds_cd)nullptr, (lds_cd)s.g, 0, kDV, 2*kDV, 3*kDV};
}

/* body(src) from slot j, or from the global rows when j < 0. all(p) is the
 * backend's warp vote: true when p holds on every active lane. */
template<class Vote, class Slot, class Body>
JGX_HD inline void eval_slot(const Vote& all, const Slot* sl, const int j, const fields_folded& f,
                             const std::size_t ie, Body body) {
  if (all(j >= 0)) { body(cp_lds(sl[j])); return; }
  body(j >= 0 ? cp_slot(sl[j]) : cp_global(f, ie));
}

/* The element (0-based) of the particle at position it, -1 past the end or lost. */
JGX_HD inline long long elm_of(const part_set& part, const int* perm, const std::size_t it) {
  if (it >= part.n_records) return -1;
  const std::size_t ip = perm ? static_cast<std::size_t>(perm[it]) : it;
  const long long e = part.i_elm(ip);
  return e > 0 ? e - 1 : -1;
}

/* The copies, by all threads of the block; consecutive threads read consecutive
 * doubles of one vertex's block or one geometry row. */
JGX_HD inline void stage_psi(psi_slot* sl, const int* ids, const int n, const fields_folded& f,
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

JGX_HD inline void stage_fld(fld_slot* sl, const int* ids, const int n, const fields_folded& f,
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

/* psi's deltas are staged only when folded_EB will read them (its want_pt). */
JGX_HD inline bool want_deltas(const fields_folded& f) {
  return jorek::phys().t_jorek > 0.0 && !f.interp.flag_zero_dpsidt;
}

/* The stage's field set: B from this thread's psi slot j. */
template<class Vote, class Col>
struct fields_stg {
  fields_folded   f;
  const psi_slot* sl;
  int             j;
  Col             col;    /* where the harmonics live */
  Vote            vote;   /* the backend's warp vote */
  template<class OutView>
  JGX_HD void calc_B_reduced(const double, const std::size_t ie,
                             const double s, const double t, const double phi,
                             OutView B) const {
#if defined(JGX_RE_DEVICE_PASS)
    eval_slot(vote, sl, j, f, ie, [this, s, t, phi, B](const auto& src) { folded_B(src, s, t, phi, B, col); });
#else
    (void)ie; (void)s; (void)t; (void)phi; (void)B;   /* device kernels only */
#endif
  }
};

/* s2a's field set: E, B, psi, U from this thread's full slot j. */
template<class Vote, class Col>
struct fields_s2a {
  fields_folded   f;
  const fld_slot* sl;
  int             j;
  Col             col;
  Vote            vote;
  template<class OutView>
  JGX_HD void calc_EBpsiU_reduced(const double, const std::size_t ie,
                                  const double s, const double t, const double phi,
                                  OutView E, OutView B, double& psi, double& U) const {
#if defined(JGX_RE_DEVICE_PASS)
    eval_slot(vote, sl, j, f, ie, [this, s, t, phi, E, B, &psi, &U](const auto& src) {
      folded_EB(src, f.interp, s, t, phi, E, B, psi, U, col);
    });
#else
    (void)ie; (void)s; (void)t; (void)phi; (void)E; (void)B; (void)psi; (void)U;   /* device kernels only */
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
JGX_HD inline fields_newton newton_set(const part_set& part, const int* perm,
                                       const fields_folded& f, const std::size_t it) {
  return fields_newton{f.element_list, f.node_list, f.G, elm_of(part, perm, it)};
}

/* A deferred search's set: the Newton geometry as s1/s3 read it. */
JGX_HD inline fields_newton general_set(const part_set& part, const fields_folded& f,
                                        const std::size_t ip) {
  const long long e = part.i_elm(ip) > 0 ? part.i_elm(ip) - 1 : -1;
  return fields_newton{f.element_list, f.node_list, f.G, e};
}

/* The global fallback out of the push's searches. find_RZ_general scans the whole
 * mesh with a Newton solve per element and runs for ~1e-4 of the particles per
 * step, but inlined it sets the peak register count of s1 and s3 and takes most
 * of their spills. So the searches in s1/s3 stop where it would run, leave the
 * particle untouched and queue it; a kernel after each reruns those searches in
 * full, fallback included, from the same state: the result the inline search
 * gives.
 *
 * cnt[0] queued particles, list[i] their indices; rz (3 x n, component-major) the
 * (R, Z, phi) s1 searched for. The backend reserves k with an atomic increment of
 * cnt[0]. */
struct defer_queue {
  int*    cnt  = nullptr;
  int*    list = nullptr;
  double* rz   = nullptr;
  std::size_t n = 0;
  JGX_HD void put(const int k, const std::size_t ip, const double* rzphi) const {
    list[k] = static_cast<int>(ip);
    if (rzphi) for (int c = 0; c < 3; ++c) rz[c*n + static_cast<std::size_t>(k)] = rzphi[c];
  }
};

/* The toroidal harmonics of interp::mode_moivre_explicit for modes 1..kNMode,
 * each pair from one sincos: the values cos and sin give. */
template<class View>
JGX_HD inline void acc_modes(const double phi, View HZ) {
#if defined(JGX_RE_DEVICE_PASS)
  for (int i = 1; i <= kNMode; ++i) {
    const double phase = static_cast<double>(JGX_N_PERIOD*i)*phi;
    double s, c;
    sincos(phase, &s, &c);
    HZ(2*i - 1) = c;
    HZ(2*i    ) = s;
  }
#else
  (void)phi; (void)HZ;   /* device kernels only */
#endif
}

/* A line brought to L2 without a register to hold it (NVIDIA; a no-op elsewhere). */
JGX_HD inline void prefetch_l2(const void* p) {
#if defined(__CUDA_ARCH__)
  asm volatile("prefetch.L2 [%0];" :: "l"(p));
#else
  (void)p;
#endif
}

/* --- the push in four stages ------------------------------------------------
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

/* The deferred searches' tails, one queued particle each: s1's rerun from the
 * position s1 searched for, then vpp_stage1's tail. */
template<class PS>
JGX_HD inline void s1_general_one(PS& part, const fields_folded& f, const double phi_search,
                                  double* cx, const defer_queue& dq, const std::size_t i,
                                  diagnostics& diag) {
  const std::size_t n  = part.n_records;
  const std::size_t ip = static_cast<std::size_t>(dq.list[i]);
  const fields_newton fs = general_set(part, f, ip);
  int ifail = 0;
  kinetic_relativistic::find_particle_st<kFindRZNearbyDebug>(
      part, ip, fs, dq.rz[i], dq.rz[n + i], phi_search, ifail, diag);
  if (part.i_elm(ip) <= 0) {
    for (int k = 0; k < 3; ++k) cx[k*n + ip] = 0.0;   /* lost: the carry vpp_stage1 leaves */
  } else {
    for (int k = 0; k < 3; ++k) part.x(ip, k) = dq.rz[k*n + i];
  }
}

/* s3's rerun, then vpp_stage3's tail. */
template<class PS>
JGX_HD inline void s3_general_one(PS& part, const fields_folded& f, const double phi_search,
                                  const double* crz, const defer_queue& dq, const std::size_t i,
                                  diagnostics& diag) {
  const std::size_t n  = part.n_records;
  const std::size_t ip = static_cast<std::size_t>(dq.list[i]);
  const fields_newton fs = general_set(part, f, ip);
  double rzphi[3];
  for (int k = 0; k < 3; ++k) rzphi[k] = crz[k*n + ip];
  int ifail = 0;
  kinetic_relativistic::find_particle_st<kFindRZNearbyDebug>(
      part, ip, fs, rzphi[0], rzphi[1], phi_search, ifail, diag);
  for (int k = 0; k < 3; ++k) part.x(ip, k) = rzphi[k];
}

} /* namespace re_device */

#endif /* PARTICLES_RUNAWAY_EVOLUTION_FOLDED_H */
