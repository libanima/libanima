// SPDX-License-Identifier: MPL-2.0
#pragma once
#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <limits>
namespace anima::detail {
using V = Eigen::Vector3d;
inline V triangle_weights(const V &p, const std::array<V, 3> &points) {
  V a = points[1] - points[0], b = points[2] - points[0], w = p - points[0];
  double aa = a.squaredNorm(), ab = a.dot(b), bb = b.squaredNorm(), den = a.cross(b).squaredNorm();
  if (den > 0) {
    double u = (bb * a.dot(w) - ab * b.dot(w)) / den, v = (aa * b.dot(w) - ab * a.dot(w)) / den;
    V bary(1 - u - v, u, v);
    if ((bary.array() >= 0).all())
      return bary;
  }
  double best = std::numeric_limits<double>::infinity();
  V out = V::Zero();
  for (int k = 0; k < 3; ++k) {
    int j = (k + 1) % 3;
    V e = points[j] - points[k];
    double s =
        e.squaredNorm() > 0 ? std::clamp((p - points[k]).dot(e) / e.squaredNorm(), 0., 1.) : 0.;
    double dist = (p - points[k] - s * e).squaredNorm();
    if (dist < best) {
      best = dist;
      out.setZero();
      out[k] = 1 - s;
      out[j] = s;
    }
  }
  return out;
}
inline void segment_pair(const V &a, const V &b, const V &c, const V &d, double &s, double &t) {
  V u = b - a, v = d - c, w = a - c;
  double aa = u.squaredNorm(), bb = u.dot(v), cc = v.squaredNorm(), dd = u.dot(w), ee = v.dot(w),
         den = aa * cc - bb * bb;
  if (aa == 0 || cc == 0) {
    s = aa ? std::clamp(-dd / aa, 0., 1.) : 0.;
    t = cc ? std::clamp(ee / cc, 0., 1.) : 0.;
    return;
  }
  s = den > 1e-14 * aa * cc ? std::clamp((bb * ee - cc * dd) / den, 0., 1.) : 0;
  t = (bb * s + ee) / cc;
  if (t < 0) {
    t = 0;
    s = std::clamp(-dd / aa, 0., 1.);
  } else if (t > 1) {
    t = 1;
    s = std::clamp((bb - dd) / aa, 0., 1.);
  }
}
} // namespace anima::detail
