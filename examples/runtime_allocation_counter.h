// SPDX-License-Identifier: MPL-2.0
#pragma once
// Instrumentation for this single-translation-unit example and its regression
// executable, not part of the public library. These counters measure successful
// C++ new/new[] requests on the calling thread, including aligned and nothrow
// forms. They do not observe direct malloc (including Eigen internals), operating
// system allocations, or allocations performed on other threads. Requested bytes
// are cumulative allocation traffic, not live memory or process peak memory.
#include <cstddef>
#include <cstdlib>
#include <new>
#ifdef _WIN32
#include <malloc.h>
#endif

namespace runtime_allocations {
struct Counts {
  std::size_t calls = 0, requested_bytes = 0;
};
inline thread_local bool active = false;
inline thread_local Counts counts;
inline void record(std::size_t size) noexcept {
  if (active) {
    ++counts.calls;
    counts.requested_bytes += size;
  }
}
class Scope {
public:
  Scope() : previous_(active) {
    counts = {};
    active = true;
  }
  Scope(const Scope &) = delete;
  Scope &operator=(const Scope &) = delete;
  ~Scope() { active = previous_; }
  Counts finish() noexcept {
    active = previous_;
    return counts;
  }

private:
  bool previous_;
};
inline void *allocate(std::size_t size) {
  void *p = std::malloc(size ? size : 1);
  if (!p)
    throw std::bad_alloc();
  record(size);
  return p;
}
inline void *allocate_aligned(std::size_t size, std::size_t alignment) {
  void *p = nullptr;
#ifdef _WIN32
  p = _aligned_malloc(size ? size : 1, alignment);
#else
  if (posix_memalign(&p, alignment, size ? size : 1) != 0)
    p = nullptr;
#endif
  if (!p)
    throw std::bad_alloc();
  record(size);
  return p;
}
inline void free_aligned(void *p) noexcept {
#ifdef _WIN32
  _aligned_free(p);
#else
  std::free(p);
#endif
}
} // namespace runtime_allocations

void *operator new(std::size_t size) {
  return runtime_allocations::allocate(size);
}
void *operator new[](std::size_t size) {
  return runtime_allocations::allocate(size);
}
void operator delete(void *p) noexcept {
  std::free(p);
}
void operator delete[](void *p) noexcept {
  std::free(p);
}
void operator delete(void *p, std::size_t) noexcept {
  std::free(p);
}
void operator delete[](void *p, std::size_t) noexcept {
  std::free(p);
}
void *operator new(std::size_t size, const std::nothrow_t &) noexcept {
  try {
    return ::operator new(size);
  } catch (...) {
    return nullptr;
  }
}
void *operator new[](std::size_t size, const std::nothrow_t &) noexcept {
  try {
    return ::operator new[](size);
  } catch (...) {
    return nullptr;
  }
}
void operator delete(void *p, const std::nothrow_t &) noexcept {
  ::operator delete(p);
}
void operator delete[](void *p, const std::nothrow_t &) noexcept {
  ::operator delete[](p);
}
void *operator new(std::size_t size, std::align_val_t alignment) {
  return runtime_allocations::allocate_aligned(size, std::size_t(alignment));
}
void *operator new[](std::size_t size, std::align_val_t alignment) {
  return runtime_allocations::allocate_aligned(size, std::size_t(alignment));
}
void operator delete(void *p, std::align_val_t) noexcept {
  runtime_allocations::free_aligned(p);
}
void operator delete[](void *p, std::align_val_t) noexcept {
  runtime_allocations::free_aligned(p);
}
void operator delete(void *p, std::size_t, std::align_val_t) noexcept {
  runtime_allocations::free_aligned(p);
}
void operator delete[](void *p, std::size_t, std::align_val_t) noexcept {
  runtime_allocations::free_aligned(p);
}
void *operator new(std::size_t size, std::align_val_t alignment, const std::nothrow_t &) noexcept {
  try {
    return ::operator new(size, alignment);
  } catch (...) {
    return nullptr;
  }
}
void *operator new[](std::size_t size, std::align_val_t alignment,
                     const std::nothrow_t &) noexcept {
  try {
    return ::operator new[](size, alignment);
  } catch (...) {
    return nullptr;
  }
}
void operator delete(void *p, std::align_val_t alignment, const std::nothrow_t &) noexcept {
  ::operator delete(p, alignment);
}
void operator delete[](void *p, std::align_val_t alignment, const std::nothrow_t &) noexcept {
  ::operator delete[](p, alignment);
}
