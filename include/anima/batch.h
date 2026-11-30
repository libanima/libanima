// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "compression.h"
#include "kinematics.h"
#include <variant>
namespace anima {
struct BatchOptions {
  std::size_t workers =
      0; // 0: hardware hint, capped at 256. 1: serial. Maximum explicit value: 256.
  bool globals = true;
};
template <class S> struct SamplingRequestT {
  std::variant<const SampledMotionT<S> *, const CompressedMotionT<S> *> motion;
  double time = 0;
  Boundary boundary = Boundary::Clamp;
};
template <class S> struct BatchFrameT {
  PoseT<S> pose;
  std::vector<Mat4<S>> globals;
};
/// Optional anima::parallel target. Blocking CPU batch; output order matches input.
/// Clips must remain alive and unmodified until return. Each job owns its output,
/// with no shared sampling/IK state or graphics context. Workers join before any
/// failure is rethrown; the first failing input index determines the exception.
/// Empty requests return an empty result. Worker count is a limit, not a speedup claim.
template <class S>
std::vector<BatchFrameT<S>> sample_batch(const std::vector<SamplingRequestT<S>> &requests,
                                         const BatchOptions &options = {});
template <class S>
std::vector<std::vector<Mat4<S>>> forward_kinematics_batch(const std::vector<PoseT<S>> &poses,
                                                           const BatchOptions &options = {});
using SamplingRequest = SamplingRequestT<double>;
using BatchFrame = BatchFrameT<double>;
} // namespace anima
