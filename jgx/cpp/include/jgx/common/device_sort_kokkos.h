/* jgx/common/device_sort_kokkos.h -- the counting sort of jgx/common/device_sort.h
 * for Kokkos, which has no warp ballot or shuffle.
 *
 * A caller runs, per step:
 *
 *   count_bins / scan_bins / assign_slots  -- the run start and length of every
 *      element, and the destination slot of every particle;
 *   jgx_c_scatter                          -- the move itself;
 *   scatter_index                          -- the original index, alongside.
 *
 * The particles arrive nearly sorted, so the HIP sort aggregates the lanes of a
 * warp that share a bin into one atomic. Here the aggregation is by runs of
 * equal bins instead, which the sorted input makes long:
 *
 *   count_bins    a maximal run [s, e] of bin b in the whole array adds e+1 at
 *                 its end and -s at its start: two atomics per run, no scratch,
 *                 no barrier;
 *   assign_slots  a team's runs are ranked by a team scan of the run starts; the
 *                 last thread of a run reserves the run's slots with one atomic
 *                 and every thread takes base + its offset in the run.
 *
 * The order within a bin is that of the reservations, unspecified as in HIP.
 */
#ifndef JGX_COMMON_DEVICE_SORT_KOKKOS_H
#define JGX_COMMON_DEVICE_SORT_KOKKOS_H

#include "jgx/device.h"
#include "jgx/macros.h"

#if defined(JGX_DEVICE_KOKKOS)

#include "jgx/cpp/backends/kokkos/kokkos_device.h"

#include <cstddef>
#include <cstdint>

namespace jgx {

/* Bins are the elements plus one for "lost": a valid 1-based i_elm goes to
 * i_elm-1, anything else to the last bin. */
KOKKOS_INLINE_FUNCTION int bin_of(int i_elm, int n_bins) {
  const int n_elements = n_bins - 1;
  return (i_elm >= 1 && i_elm <= n_elements) ? i_elm - 1 : n_elements;
}

namespace sort_detail {

#ifndef JGX_KK_SORT_TEAM
#define JGX_KK_SORT_TEAM 256
#endif
constexpr int kSortTeam = JGX_KK_SORT_TEAM;   /* assign_slots */
constexpr int kScanTeam = 1024;  /* scan_bins, one team */

/* 0: aggregation by runs (count: two atomics per run, assign: team scan);
 * 1: aggregation by key within each group of kGroup lanes, as warp_bin_add. */
#ifndef JGX_KK_SORT_MODE
#define JGX_KK_SORT_MODE 1
#endif

constexpr int kBinTeam = 256;
constexpr int kGroup   = kokkos_backend::kWarp;

/* warp_bin_add without the ballot: a team of kBinTeam particles in groups of
 * kGroup consecutive lanes. The keys go to scratch; each lane walks its group's
 * keys (one broadcast read per step) for the first lane with its key, its rank
 * among them and their number. The first lane reserves that many with one
 * atomic; with slots, each lane then takes base + rank -- the order warp_bin_add
 * gives within a warp. */
template<bool kSlots>
struct bin_group_kernel {
  const int* i_elm;
  std::size_t n;
  int n_bins;
  int* counter;
  std::int32_t* dst_slot;
  using member = kokkos_backend::bounded_team<kBinTeam>::member_type;
  KOKKOS_FUNCTION void operator()(const member& t) const {
    int* sk   = static_cast<int*>(t.team_scratch(0).get_shmem(kBinTeam * sizeof(int)));
    int* base = static_cast<int*>(t.team_scratch(0).get_shmem(kBinTeam * sizeof(int)));
    const JGX_KK_LDS int* skl = (const JGX_KK_LDS int*)sk;
    const int r = t.team_rank();
    const std::size_t j = static_cast<std::size_t>(t.league_rank()) * kBinTeam + r;
    const bool have = j < n;
    const int key = have ? bin_of(i_elm[j], n_bins) : -1;
    sk[r] = key;
    t.team_barrier();
    const int g0 = r - r % kGroup;
    int first = r, before = 0, total = 0;
#pragma unroll 8
    for (int q = g0 + kGroup - 1; q >= g0; --q) {
      const bool eq = (skl[q] == key);
      first   = eq ? q : first;
      before += (eq && q < r) ? 1 : 0;
      total  += eq ? 1 : 0;
    }
    if constexpr (kSlots) {
      if (have && first == r) base[r] = Kokkos::atomic_fetch_add(&counter[key], total);
      t.team_barrier();
      if (have) dst_slot[j] = static_cast<std::int32_t>(base[first] + before);
    } else {
      if (have && first == r) Kokkos::atomic_add(&counter[key], total);
    }
  }
};

struct count_kernel {
  const int* i_elm;
  std::size_t n;
  int n_bins;
  int* hist;
  KOKKOS_FUNCTION void operator()(const std::int64_t i) const {
    const std::size_t j = static_cast<std::size_t>(i);
    const int key = bin_of(i_elm[j], n_bins);
    const bool first = (j == 0)     || bin_of(i_elm[j - 1], n_bins) != key;
    const bool last  = (j + 1 == n) || bin_of(i_elm[j + 1], n_bins) != key;
    if (first && last) Kokkos::atomic_add(&hist[key], 1);
    else if (first)    Kokkos::atomic_add(&hist[key], -static_cast<int>(j));
    else if (last)     Kokkos::atomic_add(&hist[key], static_cast<int>(j) + 1);
  }
};

/* The exclusive scan of the histogram, one team, chunk by chunk; emits what the
 * HIP scan_bins emits and zeroes hist behind the read. */
struct scan_kernel {
  int* hist;
  int* offsets;
  int* cursors;
  int* run_len;
  int n_bins;
  using member = kokkos_backend::bounded_team<kScanTeam>::member_type;
  KOKKOS_FUNCTION void operator()(const member& t) const {
    int* carry = static_cast<int*>(t.team_scratch(0).get_shmem(sizeof(int)));
    const int r = t.team_rank(), nt = t.team_size();
    if (r == 0) *carry = 0;
    for (int base = 0; base < n_bins; base += nt) {
      const int i = base + r;
      const int v = (i < n_bins) ? hist[i] : 0;
      const int excl = t.team_scan(v);  /* starts with a barrier: carry is set */
      const int c = *carry;
      if (i < n_bins) {
        offsets[i] = c + excl;
        cursors[i] = c + excl;
        run_len[i] = v;
        hist[i]    = 0;
      }
      t.team_barrier();
      if (r == nt - 1) *carry = c + excl + v;
    }
  }
};

struct assign_kernel {
  const int* i_elm;
  std::size_t n;
  int n_bins;
  int* cursors;
  std::int32_t* dst_slot;
  using member = kokkos_backend::bounded_team<kSortTeam>::member_type;
  KOKKOS_FUNCTION void operator()(const member& t) const {
    int* head = static_cast<int*>(t.team_scratch(0).get_shmem(kSortTeam * sizeof(int)));
    int* base = static_cast<int*>(t.team_scratch(0).get_shmem(kSortTeam * sizeof(int)));
    const int r = t.team_rank();
    const std::size_t j = static_cast<std::size_t>(t.league_rank()) * kSortTeam + r;
    const bool have = j < n;
    const int key = have ? bin_of(i_elm[j], n_bins) : -1;
    const bool start = have && (r == 0 || bin_of(i_elm[j - 1], n_bins) != key);
    const bool end   = have && (r == kSortTeam - 1 || j + 1 == n || bin_of(i_elm[j + 1], n_bins) != key);
    const int run = t.team_scan(start ? 1 : 0) + (start ? 1 : 0) - 1;
    if (start) head[run] = r;
    t.team_barrier();
    if (end) base[run] = Kokkos::atomic_fetch_add(&cursors[key], r - head[run] + 1) - head[run];
    t.team_barrier();
    if (have) dst_slot[j] = static_cast<std::int32_t>(base[run] + r);
  }
};

struct scatter_index_kernel {
  std::int32_t* dst;
  const std::int32_t* src;
  const std::int32_t* dst_slot;
  KOKKOS_FUNCTION void operator()(const std::int64_t j) const { dst[dst_slot[j]] = src[j]; }
};

struct iota_kernel {
  std::int32_t* v;
  KOKKOS_FUNCTION void operator()(const std::int64_t j) const { v[j] = static_cast<std::int32_t>(j); }
};

} /* namespace sort_detail */

inline void count_bins(const int* i_elm, std::size_t n, int n_bins, int* hist) {
#if JGX_KK_SORT_MODE == 1
  using sort_detail::kBinTeam;
  const int league = static_cast<int>((n + kBinTeam - 1) / kBinTeam);
  Kokkos::parallel_for("jgx::count_bins",
                       kokkos_backend::teams<kokkos_backend::bounded_team<kBinTeam>>(
                           league, kBinTeam, 2 * kBinTeam * sizeof(int)),
                       sort_detail::bin_group_kernel<false>{i_elm, n, n_bins, hist, nullptr});
#else
  kokkos_backend::for_n("jgx::count_bins", n, sort_detail::count_kernel{i_elm, n, n_bins, hist});
#endif
}

inline void scan_bins(int* hist, int* offsets, int* cursors, int* run_len, int n_bins) {
  using sort_detail::kScanTeam;
  Kokkos::parallel_for("jgx::scan_bins",
                       kokkos_backend::teams<kokkos_backend::bounded_team<kScanTeam>>(1, kScanTeam, sizeof(int)),
                       sort_detail::scan_kernel{hist, offsets, cursors, run_len, n_bins});
}

inline void assign_slots(const int* i_elm, std::size_t n, int n_bins, int* cursors,
                         std::int32_t* dst_slot) {
#if JGX_KK_SORT_MODE == 1
  using sort_detail::kBinTeam;
  const int league_g = static_cast<int>((n + kBinTeam - 1) / kBinTeam);
  Kokkos::parallel_for("jgx::assign_slots",
                       kokkos_backend::teams<kokkos_backend::bounded_team<kBinTeam>>(
                           league_g, kBinTeam, 2 * kBinTeam * sizeof(int)),
                       sort_detail::bin_group_kernel<true>{i_elm, n, n_bins, cursors, dst_slot});
  return;
#endif
  using sort_detail::kSortTeam;
  const int league = static_cast<int>((n + kSortTeam - 1) / kSortTeam);
  Kokkos::parallel_for("jgx::assign_slots",
                       kokkos_backend::teams<kokkos_backend::bounded_team<kSortTeam>>(
                           league, kSortTeam, 2 * kSortTeam * sizeof(int)),
                       sort_detail::assign_kernel{i_elm, n, n_bins, cursors, dst_slot});
}

/* An index rides the same permutation as the record it belongs to. */
inline void scatter_index(std::int32_t* dst, const std::int32_t* src,
                          const std::int32_t* dst_slot, std::size_t n) {
  kokkos_backend::for_n("jgx::scatter_index", n, sort_detail::scatter_index_kernel{dst, src, dst_slot});
}

inline void iota_index(std::int32_t* v, std::size_t n) {
  kokkos_backend::for_n("jgx::iota_index", n, sort_detail::iota_kernel{v});
}

} /* namespace jgx */

#endif /* JGX_DEVICE_KOKKOS */

#endif /* JGX_COMMON_DEVICE_SORT_KOKKOS_H */
