/* jgx/cpp/backends/openmp/openmp_scatter.h -- the move of one record of a packed
 * block to its slot, for jgx_c_scatter and for the sort's assign, which moves
 * every record as it finds its slot (one launch fewer per step).
 *
 * One thread per record walks every field, so the slot is read once and no index
 * is divided (the HIP backend's scatter_record). The field layout is worked out
 * on the host and kept in device memory, uploaded when it changes, and read in
 * the kernel through the constant address space.
 */
#ifndef JGX_BACKENDS_OPENMP_OPENMP_SCATTER_H
#define JGX_BACKENDS_OPENMP_OPENMP_SCATTER_H

#include "jgx/jgx_c_api.h"
#include "jgx/data/record_api.h"
#include "jgx/data/pack.h"
#include "jgx/cpp/backends/openmp/openmp_device.h"

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace jgx {
namespace openmp_backend {

struct scatter_plan {
  int         n_fields;
  std::size_t off[JGX_MAX_RECORD_FIELDS];    /* the field's offset within a packed block */
  int         elems[JGX_MAX_RECORD_FIELDS];  /* elements per record */
  int         size[JGX_MAX_RECORD_FIELDS];   /* bytes per element */
};

inline scatter_plan plan_of(const jgx_record_desc& r, std::size_t n_records) {
  scatter_plan p;
  std::memset(&p, 0, sizeof p);
  p.n_fields = r.n_fields;
  for (int f = 0; f < r.n_fields; ++f) {
    p.off[f]   = jgx::data::soa_field_offset(r, f, n_records);
    p.elems[f] = static_cast<int>(jgx::data::field_elems(r.field[f]));
    p.size[f]  = static_cast<int>(jgx_kind_size(r.field[f].elem_kind));
  }
  return p;
}

/* The plan in device memory: a struct passed to a launch would be copied by
 * every one. */
inline const scatter_plan* device_plan(const jgx_record_desc& r, std::size_t n_records) {
  static scatter_plan  host;
  static scatter_plan* dev = nullptr;
  const scatter_plan p = plan_of(r, n_records);
  if (dev == nullptr || std::memcmp(&p, &host, sizeof p) != 0) {
    if (dev == nullptr)
      dev = static_cast<scatter_plan*>(omp_target_alloc(sizeof p, omp_get_default_device()));
    omp_target_memcpy(dev, &p, sizeof p, 0, 0, omp_get_default_device(), omp_get_initial_device());
    host = p;
  }
  return dev;
}

template<class T>
inline void move_field(char* dst, const char* src, const int elems, const std::size_t n_records,
                       const std::size_t rec, const std::size_t slot) {
  const T* s = reinterpret_cast<const T*>(src);
  T*       d = reinterpret_cast<T*>(dst);
  for (int j = 0; j < elems; ++j)
    d[j * n_records + slot] = s[j * n_records + rec];
}

/* Element j of record rec goes to element j of record slot. */
inline void scatter_one(const scatter_plan* pd, char* dst_base, const char* src_base,
                        const std::size_t n_records, const std::size_t rec, const std::size_t slot) {
  const JGX_OMP_CONST scatter_plan* p = (const JGX_OMP_CONST scatter_plan*)pd;
  for (int f = 0; f < p->n_fields; ++f) {
    char*       dst = dst_base + p->off[f];
    const char* src = src_base + p->off[f];
    const int   ne  = p->elems[f];
    const int   sz  = p->size[f];
    switch (sz) {
      case 8: move_field<std::uint64_t>(dst, src, ne, n_records, rec, slot); break;
      case 4: move_field<std::uint32_t>(dst, src, ne, n_records, rec, slot); break;
      case 2: move_field<std::uint16_t>(dst, src, ne, n_records, rec, slot); break;
      default:
        for (int j = 0; j < ne; ++j)
          for (int b = 0; b < sz; ++b)
            dst[(j * n_records + slot) * sz + b] = src[(j * n_records + rec) * sz + b];
    }
  }
}

} /* namespace openmp_backend */
} /* namespace jgx */

#endif /* JGX_BACKENDS_OPENMP_OPENMP_SCATTER_H */
