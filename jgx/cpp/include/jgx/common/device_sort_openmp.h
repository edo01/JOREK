/* jgx/common/device_sort_openmp.h -- the counting sort of jgx/common/device_sort.h
 * for OpenMP offload, which has no warp ballot or shuffle.
 *
 * A caller runs, per step:
 *
 *   count_bins / scan_bins / assign_slots -- the run start and length of every
 *      element, and the destination slot of every particle;
 *   jgx_c_scatter                         -- the move itself.
 *
 * The particles arrive nearly sorted, so the HIP sort aggregates the lanes of a
 * warp that share a bin into one atomic (warp_bin_add). Here the keys of a group
 * of kGroup consecutive threads go to team memory, and each thread walks its
 * group's keys for the first thread with its key, its rank among them and their
 * number; the first reserves that many with one atomic. Same aggregation, same
 * order within a group as warp_bin_add.
 *
 * Every launch is synchronous, so the sort takes as few as it can: the count can
 * run in the tail of the kernel that settles the elements (block_count), and the
 * assign moves the records itself (assign_scatter) with the original index
 * riding along, or, for an index-only sort, writes the permutation
 * (assign_perm).
 */
#ifndef JGX_COMMON_DEVICE_SORT_OPENMP_H
#define JGX_COMMON_DEVICE_SORT_OPENMP_H

#include "jgx/device.h"
#include "jgx/macros.h"

#if defined(JGX_DEVICE_OPENMP)

#include "jgx/cpp/backends/openmp/openmp_scatter.h"

#include <cstddef>
#include <cstdint>

namespace jgx {

/* Bins are the elements plus one for "lost": a valid 1-based i_elm goes to
 * i_elm-1, anything else to the last bin. */
inline int bin_of(int i_elm, int n_bins) {
  const int n_elements = n_bins - 1;
  return (i_elm >= 1 && i_elm <= n_elements) ? i_elm - 1 : n_elements;
}

namespace sort_detail {

constexpr int kBinTeam = 256;
constexpr int kGroup   = openmp_backend::kWarp;

enum bin_mode { kCount, kSlot, kPerm };

/* A group's keys are in sk (kGroup consecutive threads, -1 for none): the first
 * thread with this thread's key, its rank among them and their number. */
inline void group_of(const int* sk, const int r, const int key, int& first, int& before, int& total) {
  const int g0 = r - r % kGroup;
  first = r; before = 0; total = 0;
#pragma unroll 8
  for (int q = g0 + kGroup - 1; q >= g0; --q) {
    const bool eq = (sk[q] == key);
    first   = eq ? q : first;
    before += (eq && q < r) ? 1 : 0;
    total  += eq ? 1 : 0;
  }
}

/* kCount: counter[key] += group total. kSlot: out[j] = slot when out is given,
 * idx_dst[slot] = idx_src[j] when idx_dst is, and record j moved to the slot of
 * the block dst when plan is. kPerm: out[slot] = j. */
template<bin_mode M>
void bin_groups(const int* i_elm, const std::size_t n, const int n_bins, int* counter,
                std::int32_t* out, std::int32_t* idx_dst, const std::int32_t* idx_src,
                const openmp_backend::scatter_plan* plan, char* dst, const char* src) {
  const int league = static_cast<int>((n + kBinTeam - 1) / kBinTeam);
#pragma omp target teams num_teams(league) thread_limit(kBinTeam) \
    is_device_ptr(i_elm, counter, out, idx_dst, idx_src, plan, dst, src)
  {
#if defined(__NVCOMPILER)
    int sk[kBinTeam];     /* nvc++: teams-region locals are team memory */
    int base[kBinTeam];
#else
    static int sk[kBinTeam];
#pragma omp allocate(sk) allocator(omp_pteam_mem_alloc)
    static int base[kBinTeam];
#pragma omp allocate(base) allocator(omp_pteam_mem_alloc)
#endif
#pragma omp parallel num_threads(kBinTeam)
    {
      const int r = omp_get_thread_num();
      const std::size_t j = static_cast<std::size_t>(omp_get_team_num()) * kBinTeam + r;
      const bool have = j < n;
      const int key = have ? bin_of(i_elm[j], n_bins) : -1;
      sk[r] = key;
      openmp_backend::block_sync();
      int first, before, total;
      group_of(sk, r, key, first, before, total);
      if constexpr (M == kCount) {
        if (have && first == r) openmp_backend::fetch_add(&counter[key], total);
      } else {
        if (have && first == r) base[r] = openmp_backend::fetch_add(&counter[key], total);
        openmp_backend::block_sync();
        if (have) {
          const int pos = base[first] + before;
          if constexpr (M == kSlot) {
            if (out != nullptr) out[j] = static_cast<std::int32_t>(pos);
            if (idx_dst != nullptr) idx_dst[pos] = idx_src[j];
            if (plan != nullptr) openmp_backend::scatter_one(plan, dst, src, n, j, static_cast<std::size_t>(pos));
          } else {
            out[pos] = static_cast<std::int32_t>(j);
          }
        }
      }
    }
  }
}

} /* namespace sort_detail */

inline void count_bins(const int* i_elm, std::size_t n, int n_bins, int* hist) {
  sort_detail::bin_groups<sort_detail::kCount>(i_elm, n, n_bins, hist, nullptr, nullptr, nullptr,
                                               nullptr, nullptr, nullptr);
}

/* count_bins inside another kernel, every thread of a kBinTeam-thread block, once
 * its particle's element is final (have: the thread holds one). sk: kBinTeam ints
 * of team memory. */
inline void block_count(int* sk, const int r, const bool have, const int i_elm, const int n_bins,
                        int* hist) {
  const int key = have ? bin_of(i_elm, n_bins) : -1;
  sk[r] = key;
  openmp_backend::block_sync();
  int first, before, total;
  sort_detail::group_of(sk, r, key, first, before, total);
  if (have && first == r) openmp_backend::fetch_add(&hist[key], total);
}

/* The threads of the one-team scan over the bins. */
constexpr int kScanThreads = 1024;

/* Exclusive scan of the histogram, one team, chunk by chunk, as the HIP
 * scan_bins: the run starts twice (offsets for the accumulate, cursors for
 * assign_slots), the counts, and the histogram zeroed behind the read. */
inline void scan_bins(int* hist, int* offsets, int* cursors, int* run_len, int n_bins) {
#pragma omp target teams num_teams(1) thread_limit(kScanThreads) \
    is_device_ptr(hist, offsets, cursors, run_len)
  {
#if defined(__NVCOMPILER)
    int buf[kScanThreads];
    int carry;
#else
    static int buf[kScanThreads];
#pragma omp allocate(buf) allocator(omp_pteam_mem_alloc)
    static int carry;
#pragma omp allocate(carry) allocator(omp_pteam_mem_alloc)
#endif
#pragma omp parallel num_threads(kScanThreads)
    {
      const int t = omp_get_thread_num();
#if defined(__NVCOMPILER)
      /* the threads the team got: nvc++ may give fewer than asked (352 of 1024
       * measured on an H100), so the stride and the carry follow nt */
      const int nt = omp_get_num_threads();
#else
      constexpr int nt = static_cast<int>(kScanThreads);
#endif
#if defined(__NVCOMPILER)
      /* nvc++ barriers are slow (~0.7 us): a blocked scan, ~2 log2(nt) barriers
       * instead of 2 log2(nt) per chunk of nt bins. Thread t owns a segment. */
      {
        const int seg = (n_bins + nt - 1) / nt;
        const int lo = t * seg < n_bins ? t * seg : n_bins;
        const int hi = lo + seg < n_bins ? lo + seg : n_bins;
        int sum = 0;
        for (int i = lo; i < hi; ++i) sum += hist[i];
        buf[t] = sum;
        openmp_backend::block_sync();
        for (int off = 1; off < nt; off <<= 1) {
          const int x = (t >= off) ? buf[t - off] : 0;
          openmp_backend::block_sync();
          buf[t] += x;
          openmp_backend::block_sync();
        }
        int run = buf[t] - sum;   /* exclusive start of this segment */
        for (int i = lo; i < hi; ++i) {
          const int v = hist[i];
          offsets[i] = run;
          cursors[i] = run;
          run_len[i] = v;
          hist[i]    = 0;
          run += v;
        }
      }
#else
      if (t == 0) carry = 0;
      openmp_backend::block_sync();
      for (int base = 0; base < n_bins; base += nt) {
        const int i = base + t;
        const int v = (i < n_bins) ? hist[i] : 0;
        buf[t] = v;
        openmp_backend::block_sync();
        for (int off = 1; off < nt; off <<= 1) {
          const int x = (t >= off) ? buf[t - off] : 0;
          openmp_backend::block_sync();
          buf[t] += x;
          openmp_backend::block_sync();
        }
        if (i < n_bins) {
          const int excl = carry + buf[t] - v;  /* inclusive -> exclusive */
          offsets[i] = excl;
          cursors[i] = excl;
          run_len[i] = v;
          hist[i]    = 0;
        }
        openmp_backend::block_sync();
        if (t == nt - 1) carry += buf[nt - 1];
        openmp_backend::block_sync();
      }
#endif
    }
  }
}

/* Where each particle goes; with idx_dst, the index idx_src rides along
 * (idx_dst[slot] = idx_src[j]). */
inline void assign_slots(const int* i_elm, std::size_t n, int n_bins, int* cursors,
                         std::int32_t* dst_slot, std::int32_t* idx_dst = nullptr,
                         const std::int32_t* idx_src = nullptr) {
  sort_detail::bin_groups<sort_detail::kSlot>(i_elm, n, n_bins, cursors, dst_slot, idx_dst, idx_src,
                                              nullptr, nullptr, nullptr);
}

/* assign_slots and jgx_c_scatter in one launch: record j of the packed block src
 * goes to its slot in dst as soon as the slot is known; the index rides along. */
inline void assign_scatter(const int* i_elm, std::size_t n, int n_bins, int* cursors,
                           void* dst, const void* src, const jgx_record_desc& desc,
                           std::int32_t* idx_dst, const std::int32_t* idx_src) {
  sort_detail::bin_groups<sort_detail::kSlot>(i_elm, n, n_bins, cursors, nullptr, idx_dst, idx_src,
                                              openmp_backend::device_plan(desc, n),
                                              static_cast<char*>(dst), static_cast<const char*>(src));
}

/* An index-only sort: perm[slot] = j, the particles in bin order. */
inline void assign_perm(const int* i_elm, std::size_t n, int n_bins, int* cursors,
                        std::int32_t* perm) {
  sort_detail::bin_groups<sort_detail::kPerm>(i_elm, n, n_bins, cursors, perm, nullptr, nullptr,
                                              nullptr, nullptr, nullptr);
}

/* An index rides the same permutation as the record it belongs to. */
inline void scatter_index(std::int32_t* dst, const std::int32_t* src,
                          const std::int32_t* dst_slot, std::size_t n) {
  const int grid = static_cast<int>((n + 255) / 256);
#pragma omp target teams distribute parallel for num_teams(grid) thread_limit(256) \
    is_device_ptr(dst, src, dst_slot)
  for (std::size_t j = 0; j < n; ++j) dst[dst_slot[j]] = src[j];
}

inline void iota_index(std::int32_t* v, std::size_t n) {
  const int grid = static_cast<int>((n + 255) / 256);
#pragma omp target teams distribute parallel for num_teams(grid) thread_limit(256) is_device_ptr(v)
  for (std::size_t j = 0; j < n; ++j) v[j] = static_cast<std::int32_t>(j);
}

} /* namespace jgx */

#endif /* JGX_DEVICE_OPENMP */

#endif /* JGX_COMMON_DEVICE_SORT_OPENMP_H */
