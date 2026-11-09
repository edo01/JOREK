/* jgx/cpp/backends/kokkos/jgx_pack_kokkos.kokkos.cpp -- the Kokkos kernels for
 * the AoS<->SoA transposition and the permutation of a packed block.
 */
#include "jgx/jgx_c_api.h"
#include "jgx/data/record_api.h"
#include "jgx/data/pack.h"

#include "jgx/cpp/backends/kokkos/kokkos_device.h"

#include <cstddef>
#include <cstdint>

namespace {

/* The per-field quantities a kernel needs, computed once on the host. */
struct record_spans {
  std::size_t off[JGX_MAX_RECORD_FIELDS];        /* offset within a packed block */
  std::size_t n_elems[JGX_MAX_RECORD_FIELDS];    /* n_records * elements per record */
  std::size_t elem_size[JGX_MAX_RECORD_FIELDS];
  std::size_t widest;
};

record_spans spans_of(const jgx_record_desc& r, std::size_t n_records) {
  record_spans s{};
  for (int f = 0; f < r.n_fields; ++f) {
    s.off[f]       = jgx::data::soa_field_offset(r, f, n_records);
    s.n_elems[f]   = n_records * jgx::data::field_elems(r.field[f]);
    s.elem_size[f] = jgx_kind_size(r.field[f].elem_kind);
    if (s.n_elems[f] > s.widest) s.widest = s.n_elems[f];
  }
  return s;
}

/* One iterate per (field, component element), the second index covering the
 * widest field. */
using record_policy =
    Kokkos::MDRangePolicy<Kokkos::Rank<2>, Kokkos::IndexType<std::int64_t>>;

record_policy record_range(const jgx_record_desc& r, const record_spans& s) {
  return record_policy({0, 0}, {std::int64_t(r.n_fields), std::int64_t(s.widest)});
}

/* Both sides are packed blocks, so the move stays inside each field's buffer:
 * element j of record `rec` goes to element j of record dst_slot[rec]. One
 * thread per record walks every field, so the slot is read once and no index is
 * divided; the field layout is worked out once on the host, as in the HIP
 * backend. */
struct scatter_plan {
  int         n_fields;
  std::size_t off[JGX_MAX_RECORD_FIELDS];    /* the field's offset within a packed block */
  int         elems[JGX_MAX_RECORD_FIELDS];  /* elements per record */
  int         size[JGX_MAX_RECORD_FIELDS];   /* bytes per element */
};

scatter_plan plan_of(const jgx_record_desc& r, std::size_t n_records) {
  scatter_plan p{};
  p.n_fields = r.n_fields;
  for (int f = 0; f < r.n_fields; ++f) {
    p.off[f]   = jgx::data::soa_field_offset(r, f, n_records);
    p.elems[f] = static_cast<int>(jgx::data::field_elems(r.field[f]));
    p.size[f]  = static_cast<int>(jgx_kind_size(r.field[f].elem_kind));
  }
  return p;
}

template<class T>
KOKKOS_INLINE_FUNCTION void move_field(char* dst, const char* src, const int elems,
                                       const std::size_t n_records, const std::size_t rec,
                                       const std::size_t slot) {
  const T* s = reinterpret_cast<const T*>(src);
  T*       d = reinterpret_cast<T*>(dst);
  for (int j = 0; j < elems; ++j)
    d[j * n_records + slot] = s[j * n_records + rec];
}

struct scatter_kernel {
  char* dst_base;
  const char* src_base;
  scatter_plan p;
  std::size_t n_records;
  const std::int32_t* dst_slot;

  KOKKOS_FUNCTION void operator()(const std::int64_t i) const {
    const std::size_t rec = static_cast<std::size_t>(i);
    const std::size_t slot = static_cast<std::size_t>(dst_slot[rec]);
    for (int f = 0; f < p.n_fields; ++f) {
      char*       dst = dst_base + p.off[f];
      const char* src = src_base + p.off[f];
      switch (p.size[f]) {
        case 8: move_field<std::uint64_t>(dst, src, p.elems[f], n_records, rec, slot); break;
        case 4: move_field<std::uint32_t>(dst, src, p.elems[f], n_records, rec, slot); break;
        case 2: move_field<std::uint16_t>(dst, src, p.elems[f], n_records, rec, slot); break;
        default:
          for (int j = 0; j < p.elems[f]; ++j)
            for (int b = 0; b < p.size[f]; ++b)
              dst[(j * n_records + slot) * p.size[f] + b] =
                  src[(j * n_records + rec) * p.size[f] + b];
      }
    }
  }
};

} /* anonymous namespace */

extern "C" {

void jgx_c_pack(void* soa_base, const jgx_record_desc* r,
                const void* aos_base, size_t n_records) {
  if (n_records == 0) return;
  const jgx_record_desc rd = *r;
  const record_spans s = spans_of(rd, n_records);
  const char* aos = static_cast<const char*>(aos_base);
  char* soa = static_cast<char*>(soa_base);
  Kokkos::parallel_for(
      "jgx_c_pack", record_range(rd, s),
      KOKKOS_LAMBDA(const std::int64_t f, const std::int64_t i) {
        if (std::size_t(i) >= s.n_elems[f]) return;
        const std::size_t rec = std::size_t(i) % n_records, j = std::size_t(i) / n_records;
        jgx::data::copy_elem(
            soa + s.off[f] + jgx::data::soa_offset(rd.field[f], n_records, rec, j),
            aos + jgx::data::aos_offset(rd.field[f], rd.record_stride_bytes, rec, j),
            s.elem_size[f]);
      });
}

void jgx_c_unpack(void* aos_base, const void* soa_base,
                  const jgx_record_desc* r, size_t n_records) {
  if (n_records == 0) return;
  const jgx_record_desc rd = *r;
  const record_spans s = spans_of(rd, n_records);
  char* aos = static_cast<char*>(aos_base);
  const char* soa = static_cast<const char*>(soa_base);
  Kokkos::parallel_for(
      "jgx_c_unpack", record_range(rd, s),
      KOKKOS_LAMBDA(const std::int64_t f, const std::int64_t i) {
        if (std::size_t(i) >= s.n_elems[f]) return;
        const std::size_t rec = std::size_t(i) % n_records, j = std::size_t(i) / n_records;
        jgx::data::copy_elem(
            aos + jgx::data::aos_offset(rd.field[f], rd.record_stride_bytes, rec, j),
            soa + s.off[f] + jgx::data::soa_offset(rd.field[f], n_records, rec, j),
            s.elem_size[f]);
      });
}

/* Element j of record `rec` goes to element j of record dst_slot[rec]. */
void jgx_c_scatter(void* dst_soa, const void* src_soa, const jgx_record_desc* r,
                   size_t n_records, const int32_t* dst_slot) {
  if (n_records == 0) return;
  jgx::kokkos_backend::for_n(
      "jgx_c_scatter", n_records,
      scatter_kernel{static_cast<char*>(dst_soa), static_cast<const char*>(src_soa),
                     plan_of(*r, n_records), n_records, dst_slot});
}

} /* extern "C" */
