/* jgx/cpp/backends/openmp/openmp_device.h -- what the OpenMP offload device units
 * share: the wavefront width, block launches with team memory, the barrier and
 * the atomics.
 *
 * A HIP kernel of T threads is `target teams num_teams(grid) thread_limit(T)`
 * around one `parallel num_threads(T)`: the team is the block, the thread number
 * threadIdx.x, and an orphaned `omp barrier` __syncthreads. Nothing else may sit
 * in the teams region but static declarations, so the kernel stays in SPMD mode.
 * Team memory is a static variable allocated with omp_pteam_mem_alloc (LDS on
 * AMD), one per kernel.
 *
 * Kernel arguments: a struct passed firstprivate is copied to the device by
 * every launch (+23 us per launch on MI300A, against 10 us for the whole launch
 * otherwise). So the launcher uploads each kernel's functor once per call, and
 * the kernel reads it back through the constant address space, as a HIP kernel
 * reads its arguments: scalar loads into SGPRs.
 */
#ifndef JGX_BACKENDS_OPENMP_OPENMP_DEVICE_H
#define JGX_BACKENDS_OPENMP_OPENMP_DEVICE_H

#include <omp.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>

#if defined(JGX_OPENMP_AMD) && defined(__AMDGCN__)
#define JGX_OMP_AMD_DEVICE 1
/* Read-only kernel data read like kernel arguments: uniform loads are scalar. */
#define JGX_OMP_CONST __attribute__((address_space(4)))
#else
#define JGX_OMP_CONST
#endif

namespace jgx {
namespace openmp_backend {

/* Lanes per wavefront; only grouping decisions depend on it, never results. */
#if defined(JGX_OPENMP_AMD)
constexpr int kWarp = 64;
#else
constexpr int kWarp = 32;
#endif

/* __syncthreads: binds to the kernel's parallel region. */
inline void block_sync() {
#pragma omp barrier
}

/* Relaxed atomics at the scope HIP's take: the device for global memory, the
 * block for team memory. Plain OpenMP atomics are system scope. */
#if defined(__clang__)
#define JGX_OMP_SCOPE_DEVICE __MEMORY_SCOPE_DEVICE
#define JGX_OMP_SCOPE_BLOCK  __MEMORY_SCOPE_WRKGRP
template<class T>
inline T fetch_add(T* p, const T v) { return __scoped_atomic_fetch_add(p, v, __ATOMIC_RELAXED, JGX_OMP_SCOPE_DEVICE); }
template<class T>
inline void block_fetch_or(T* p, const T v) { (void)__scoped_atomic_fetch_or(p, v, __ATOMIC_RELAXED, JGX_OMP_SCOPE_BLOCK); }
/* old value == expected: this thread wrote desired. */
template<class T>
inline bool cas(T* p, T expected, const T desired) {
  return __scoped_atomic_compare_exchange_n(p, &expected, desired, false, __ATOMIC_RELAXED,
                                            __ATOMIC_RELAXED, JGX_OMP_SCOPE_DEVICE);
}
#else
template<class T>
inline T fetch_add(T* p, const T v) {
  T old;
#pragma omp atomic capture
  { old = *p; *p += v; }
  return old;
}
template<class T>
inline void block_fetch_or(T* p, const T v) {
#pragma omp atomic update
  *p |= v;
}
#if defined(__NVCOMPILER)
/* nvc++ 25.11 has no atomic compare: exchange, and a loser puts the old value
 * back. Used only to elect the first error diagnostic. */
template<class T>
inline bool cas(T* p, T expected, const T desired) {
  T old;
#pragma omp atomic capture
  { old = *p; *p = desired; }
  if (old != expected) {
#pragma omp atomic write
    *p = old;
  }
  return old == expected;
}
#else
template<class T>
inline bool cas(T* p, T expected, const T desired) {
  T old;
#pragma omp atomic compare capture
  { old = *p; if (*p == expected) { *p = desired; } }
  return old == expected;
}
#endif
#endif

/* A functor in device memory, read back in the kernel. On AMD the words go
 * through the constant address space, so the uniform loads are scalar. */
template<class F>
inline F load_args(const F* p) {
#if defined(JGX_OMP_AMD_DEVICE)
  static_assert(sizeof(F) % 4 == 0, "a functor is read as 32-bit words");
  struct words { std::uint32_t w[sizeof(F) / 4]; } a;
  using cw = const JGX_OMP_CONST std::uint32_t;
  cw* q = (cw*)p;
#pragma unroll
  for (std::size_t i = 0; i < sizeof(F) / 4; ++i) a.w[i] = q[i];
  return __builtin_bit_cast(F, a);
#else
  return *p;
#endif
}

/* f(block, thread) over grid blocks of T threads. */
template<unsigned T, class F>
void blocks(const int grid, const F* fd) {
#pragma omp target teams num_teams(grid) thread_limit(T) is_device_ptr(fd)
  { /* braces: nvc++ 25.11 gives a parallel region nested directly in teams one
     * warp less (224 of 256 threads); inside a block it gives all T */
#pragma omp parallel num_threads(T)
    {
      const F f = load_args(fd);
#if defined(__NVCOMPILER) && defined(JGX_OMP_CHECK_THREADS)
      if (omp_get_team_num() == 0 && omp_get_thread_num() == 0 && omp_get_num_threads() != (int)T)
        printf("jgx omp: blocks got %d of %d threads\n", omp_get_num_threads(), (int)T);
#endif
      f(omp_get_team_num(), omp_get_thread_num());
    }
  }
}

/* The same with team memory Shm: f(block, thread, shm). */
template<unsigned T, class Shm, class F>
void blocks_shm(const int grid, const F* fd) {
#pragma omp target teams num_teams(grid) thread_limit(T) is_device_ptr(fd)
  {
#if defined(__NVCOMPILER)
    Shm sh;   /* nvc++: declared in the teams region = team (CUDA shared) memory */
#else
    static Shm sh;
#pragma omp allocate(sh) allocator(omp_pteam_mem_alloc)
#endif
#pragma omp parallel num_threads(T)
    {
      const F f = load_args(fd);
#if defined(__NVCOMPILER) && defined(JGX_OMP_CHECK_THREADS)
      if (omp_get_team_num() == 0 && omp_get_thread_num() == 0 && omp_get_num_threads() != (int)T)
        printf("jgx omp: blocks_shm got %d of %d threads\n", omp_get_num_threads(), (int)T);
#endif
      f(omp_get_team_num(), omp_get_thread_num(), sh);
    }
  }
}

/* f(i) for i in [0, n), 256 threads per team. */
template<class F>
void for_n(const std::size_t n, const F* fd) {
#if defined(__NVCOMPILER)
  /* nvc++ may run a team short of the threads asked for; no barrier here, so
   * the combined construct, which covers every i whatever the team size. */
#pragma omp target teams distribute parallel for thread_limit(256) is_device_ptr(fd)
  for (std::size_t i = 0; i < n; ++i) {
    const F f = load_args(fd);
    f(i);
  }
  return;
#endif
  const int grid = static_cast<int>((n + 255) / 256);
#pragma omp target teams num_teams(grid) thread_limit(256) is_device_ptr(fd)
  { /* braces: see blocks */
#pragma omp parallel num_threads(256)
    {
      const F f = load_args(fd);
      const std::size_t i = static_cast<std::size_t>(omp_get_team_num()) * 256 +
                            static_cast<std::size_t>(omp_get_thread_num());
      if (i < n) f(i);
    }
  }
}

/* A functor uploaded once, launched many times. */
template<class F>
class arg {
 public:
  explicit arg(const F& f) {
    p_ = static_cast<F*>(omp_target_alloc(sizeof(F), omp_get_default_device()));
    omp_target_memcpy(p_, &f, sizeof(F), 0, 0, omp_get_default_device(), omp_get_initial_device());
  }
  ~arg() { omp_target_free(p_, omp_get_default_device()); }
  arg(const arg&) = delete;
  arg& operator=(const arg&) = delete;
  const F* get() const { return p_; }

 private:
  F* p_ = nullptr;
};

} /* namespace openmp_backend */
} /* namespace jgx */

#endif /* JGX_BACKENDS_OPENMP_OPENMP_DEVICE_H */
