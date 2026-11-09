/* jgx/cpp/backends/kokkos/kokkos_device.h -- what the Kokkos device units share:
 * the wavefront width and the launch policies.
 *
 * Every launch is HintLightWeight: the functor travels as a kernel argument (up
 * to 4 KB). Past 512 B Kokkos would otherwise copy it to constant memory, and a
 * constant-memory launch waits on the previous one's event, so the host would
 * stop queueing ahead of the device.
 */
#ifndef JGX_BACKENDS_KOKKOS_KOKKOS_DEVICE_H
#define JGX_BACKENDS_KOKKOS_KOKKOS_DEVICE_H

#include <Kokkos_Core.hpp>

#include <cstddef>
#include <cstdint>

/* A pointer into team scratch qualified as LDS on AMD: a scratch pointer is
 * generic, and a read through a generic pointer compiles to flat_load. */
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)
#define JGX_KK_LDS __attribute__((address_space(3)))
#else
#define JGX_KK_LDS
#endif

namespace jgx {
namespace kokkos_backend {

/* Lanes per wavefront; only grouping decisions depend on it, never results. */
#if defined(KOKKOS_ENABLE_HIP)
constexpr int kWarp = 64;
#else
constexpr int kWarp = 32;
#endif

template<class Policy>
inline auto light(const Policy& p) {
  return Kokkos::Experimental::require(p, Kokkos::Experimental::WorkItemProperty::HintLightWeight);
}

/* Bounded (JGX_KK_RANGE_BLOCK threads), or Kokkos picks 1024-thread blocks
 * for a light functor (0). */
#ifndef JGX_KK_RANGE_BLOCK
#define JGX_KK_RANGE_BLOCK 256
#endif
#if JGX_KK_RANGE_BLOCK > 0
using range_policy = Kokkos::RangePolicy<Kokkos::LaunchBounds<JGX_KK_RANGE_BLOCK, 0>,
                                         Kokkos::IndexType<std::int64_t>>;
#else
using range_policy = Kokkos::RangePolicy<Kokkos::IndexType<std::int64_t>>;
#endif

/* f(i) for i in [0, n). */
template<class F>
inline void for_n(const char* name, const std::size_t n, const F& f) {
  Kokkos::parallel_for(name, light(range_policy(0, static_cast<std::int64_t>(n))), f);
}

/* A team per block of T threads, bounded like __launch_bounds__(T, W): on AMD,
 * W is the minimum number of waves per SIMD the register allocation must allow.
 * W = 0 is __launch_bounds__(T) alone; W = 1 is not the same, it tells the
 * scheduler one wave is enough (amdgpu-waves-per-eu=1) and it trades registers
 * for latency hiding. */
template<unsigned T, unsigned W = 0>
using bounded_team = Kokkos::TeamPolicy<Kokkos::LaunchBounds<T, W>, Kokkos::IndexType<int>>;
using free_team    = Kokkos::TeamPolicy<Kokkos::IndexType<int>>;

template<class Policy>
inline auto teams(const int league, const int size, const std::size_t scratch = 0) {
  Policy p(league, size);
  if (scratch > 0) p.set_scratch_size(0, Kokkos::PerTeam(scratch));
  return light(p);
}

} /* namespace kokkos_backend */
} /* namespace jgx */

#endif /* JGX_BACKENDS_KOKKOS_KOKKOS_DEVICE_H */
