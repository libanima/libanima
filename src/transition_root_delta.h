// SPDX-License-Identifier: MPL-2.0
#pragma once
#include <algorithm>
#include <anima/types.h>
namespace anima::detail {
template <class S>
TransformT<S> transition_root_delta(const TransformT<S> &source, TransformT<S> destination,
                                    double elapsed, double span, double duration) {
  const double x = elapsed / duration, y = (elapsed + span) / duration;
  // Mean smoothstep over the step, including the zero-length limit.
  const S w = S(std::clamp(
      y * y + x * y + x * x - .5 * (y * y * y + y * y * x + y * x * x + x * x * x), 0., 1.));
  destination.translation = (S(1) - w) * source.translation + w * destination.translation;
  destination.rotation = source.rotation.slerp(w, destination.rotation).normalized();
  return destination;
}
} // namespace anima::detail
