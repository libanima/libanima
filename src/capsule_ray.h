// SPDX-License-Identifier: MPL-2.0
#pragma once
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <optional>
namespace anima::detail {
struct CapsuleHit {
  double distance;
  Eigen::Vector3d normal;
};
// Direction is unit length. Entry-only queries include touching inward motion at the origin.
inline std::optional<CapsuleHit> capsule_ray(const Eigen::Vector3d &a, const Eigen::Vector3d &b,
                                             double radius, const Eigen::Vector3d &origin,
                                             const Eigen::Vector3d &direction, double limit,
                                             bool entering = false) {
  using V = Eigen::Vector3d;
  const V axis = b - a, offset = origin - a;
  const double length = axis.stableNorm();
  const V unit = length > 0 ? V(axis / length) : V::UnitY();
  std::optional<CapsuleHit> result;
  auto accept = [&](double t, const V &relative) {
    if ((entering ? t < 0 : t <= 0) || t > limit || (result && t >= result->distance))
      return;
    const double n = relative.stableNorm();
    if (!(n > 0) || !std::isfinite(n) || (entering && relative.dot(direction) >= 0))
      return;
    result = CapsuleHit{t, relative / n};
  };
  auto cap = [&](const V &center, bool first) {
    const V from = origin - center;
    const double closest = -direction.dot(from);
    const double d2 = (from + closest * direction).squaredNorm();
    if (d2 > radius * radius)
      return;
    const double span = std::sqrt(std::max(0., radius * radius - d2));
    for (double t : {closest - span, closest + span}) {
      const double along = (offset + t * direction).dot(unit);
      if (length == 0 || (first ? along <= 0 : along >= length))
        accept(t, from + t * direction);
    }
  };
  cap(a, true);
  if (length > 0) {
    cap(b, false);
    const V transverse = direction - direction.dot(unit) * unit,
            base = offset - offset.dot(unit) * unit;
    const double speed2 = transverse.squaredNorm();
    if (speed2 > 0) {
      const double closest = -base.dot(transverse) / speed2;
      if (std::isfinite(closest)) {
        const double gap = radius * radius - (base + closest * transverse).squaredNorm();
        if (gap >= 0) {
          const double span = std::sqrt(gap / speed2);
          for (double t : {closest - span, closest + span}) {
            const double z = (offset + t * direction).dot(unit);
            if (z >= 0 && z <= length)
              accept(t, base + t * transverse);
          }
        }
      }
    }
  }
  return result;
}
} // namespace anima::detail
