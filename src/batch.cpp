// SPDX-License-Identifier: MPL-2.0
#include <algorithm>
#include <anima/batch.h>
#include <atomic>
#include <exception>
#include <thread>
namespace anima {
namespace {
template <class F> void parallel_for(std::size_t count, const BatchOptions &o, F f) {
  if (o.workers > 256)
    throw std::invalid_argument("Batch workers must be in [0,256]");
  if (!count)
    return;
  auto workers = std::min(
      count, o.workers ? o.workers
                       : std::min(std::size_t(256),
                                  std::max(std::size_t(1),
                                           std::size_t(std::thread::hardware_concurrency()))));
  std::atomic<std::size_t> next{0};
  std::vector<std::exception_ptr> errors(count);
  auto work = [&] {
    for (;;) {
      auto i = next.fetch_add(1, std::memory_order_relaxed);
      if (i >= count)
        break;
      try {
        f(i);
      } catch (...) {
        errors[i] = std::current_exception();
      }
    }
  };
  std::vector<std::thread> threads;
  threads.reserve(workers - 1);
  try {
    for (std::size_t i = 1; i < workers; ++i)
      threads.emplace_back(work);
  } catch (...) {
    for (auto &t : threads)
      t.join();
    throw;
  }
  work();
  for (auto &t : threads)
    t.join();
  for (auto &e : errors)
    if (e)
      std::rethrow_exception(e);
}
} // namespace
template <class S>
std::vector<BatchFrameT<S>> sample_batch(const std::vector<SamplingRequestT<S>> &requests,
                                         const BatchOptions &o) {
  std::vector<BatchFrameT<S>> out(requests.size());
  parallel_for(requests.size(), o, [&](std::size_t i) {
    const auto &r = requests[i];
    if (r.boundary != Boundary::Clamp && r.boundary != Boundary::Loop)
      throw std::invalid_argument("Invalid batch sample boundary");
    std::visit(
        [&](auto motion) {
          if (!motion)
            throw std::invalid_argument("Null batch motion");
          sample(*motion, r.time, out[i].pose, r.boundary);
        },
        r.motion);
    if (o.globals)
      out[i].globals = forward_kinematics(out[i].pose);
  });
  return out;
}
template <class S>
std::vector<std::vector<Mat4<S>>> forward_kinematics_batch(const std::vector<PoseT<S>> &poses,
                                                           const BatchOptions &o) {
  std::vector<std::vector<Mat4<S>>> out(poses.size());
  parallel_for(poses.size(), o, [&](std::size_t i) { out[i] = forward_kinematics(poses[i]); });
  return out;
}
#define I(S)                                                                                       \
  template std::vector<BatchFrameT<S>> sample_batch(const std::vector<SamplingRequestT<S>> &,      \
                                                    const BatchOptions &);                         \
  template std::vector<std::vector<Mat4<S>>> forward_kinematics_batch(                             \
      const std::vector<PoseT<S>> &, const BatchOptions &);
I(float)
I(double)
#undef I
} // namespace anima
