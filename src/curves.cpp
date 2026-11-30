// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include <algorithm>
#include <anima/curves.h>
#include <cmath>
namespace anima {
template <class S> void validate(const CurveT<S> &c) {
  if (c.times.empty() || c.values.rows() != Eigen::Index(c.times.size()) || c.values.cols() < 1 ||
      !c.values.allFinite())
    throw std::invalid_argument("Invalid curve values");
  for (size_t k = 0; k < c.times.size(); ++k)
    if (!std::isfinite(c.times[k]) ||
        (k && (c.times[k] <= c.times[k - 1] || !std::isfinite(c.times[k] - c.times[k - 1]))))
      throw std::invalid_argument("Curve key times must be finite and strictly increasing");
  if (c.interpolation == Interpolation::CubicSpline) {
    if (c.in_tangents.rows() != c.values.rows() || c.out_tangents.rows() != c.values.rows() ||
        c.in_tangents.cols() != c.values.cols() || c.out_tangents.cols() != c.values.cols() ||
        !c.in_tangents.allFinite() || !c.out_tangents.allFinite())
      throw std::invalid_argument("Invalid cubic tangents");
  } else if (c.interpolation != Interpolation::Step && c.interpolation != Interpolation::Linear)
    throw std::invalid_argument("Unsupported curve interpolation");
}
template <class S>
Eigen::Matrix<S, Eigen::Dynamic, 1> evaluate(const CurveT<S> &c, double time, int derivative) {
  validate(c);
  if (!std::isfinite(time) || derivative < 0 || derivative > 3)
    throw std::invalid_argument("Invalid curve evaluation");
  using V = Eigen::Matrix<S, Eigen::Dynamic, 1>;
  if (c.times.size() == 1 || time < c.times.front() || time > c.times.back()) {
    if (derivative)
      return V::Zero(c.values.cols());
    return c.values.row(time < c.times.front() ? 0 : c.values.rows() - 1).transpose();
  }
  auto upper = std::upper_bound(c.times.begin(), c.times.end(), time);
  size_t a = upper == c.times.end() ? c.times.size() - 2 : size_t(upper - c.times.begin() - 1),
         b = a + 1;
  const double duration = c.times[b] - c.times[a];
  const S u = S((time - c.times[a]) / duration);
  V p = c.values.row(a).transpose(), q = c.values.row(b).transpose();
  if (c.interpolation == Interpolation::Step) {
    if (derivative) {
      auto key = std::lower_bound(c.times.begin(), c.times.end(), time);
      if (key != c.times.end() && *key == time && key != c.times.begin() &&
          !c.values.row(key - c.times.begin())
               .isApprox(c.values.row(key - c.times.begin() - 1), S(0)))
        throw std::domain_error("STEP derivative is undefined at a jump");
      return V::Zero(p.size());
    }
    return time == c.times.back() ? q : p;
  }
  if (c.interpolation == Interpolation::Linear) {
    V out = V::Zero(p.size());
    if (derivative == 0)
      out = (1 - u) * p + u * q;
    if (derivative == 1)
      out = (q - p) / S(duration);
    if (!out.allFinite())
      throw std::domain_error("Curve evaluation overflow");
    return out;
  }
  const V m0 = (c.out_tangents.row(a) * S(duration)).transpose(),
          m1 = (c.in_tangents.row(b) * S(duration)).transpose();
  V out;
  if (derivative == 0)
    out = (2 * u * u * u - 3 * u * u + 1) * p + (u * u * u - 2 * u * u + u) * m0 +
          (-2 * u * u * u + 3 * u * u) * q + (u * u * u - u * u) * m1;
  else if (derivative == 1)
    out = ((6 * u * u - 6 * u) * p + (3 * u * u - 4 * u + 1) * m0 + (-6 * u * u + 6 * u) * q +
           (3 * u * u - 2 * u) * m1) /
          S(duration);
  else if (derivative == 2)
    out = ((12 * u - 6) * p + (6 * u - 4) * m0 + (-12 * u + 6) * q + (6 * u - 2) * m1) /
          S(duration * duration);
  else
    out = (12 * p + 6 * m0 - 12 * q + 6 * m1) / S(duration * duration * duration);
  if (!out.allFinite())
    throw std::domain_error("Curve evaluation overflow");
  return out;
}
template <class S>
CurveT<S> hermite_curve(const std::vector<double> &t, const Matrix<S> &v, const Matrix<S> &d) {
  CurveT<S> c;
  c.times = t;
  c.values = v;
  c.in_tangents = c.out_tangents = d;
  c.interpolation = Interpolation::CubicSpline;
  validate(c);
  return c;
}
template <class S> CurveT<S> bezier_curve(const Matrix<S> &p, double start, double end) {
  if (p.rows() != 4 || p.cols() < 1 || !p.allFinite() || !std::isfinite(start) ||
      !std::isfinite(end) || end <= start)
    throw std::invalid_argument("Bezier requires four control points and positive duration");
  Matrix<S> v(2, p.cols()), d(2, p.cols());
  v.row(0) = p.row(0);
  v.row(1) = p.row(3);
  d.row(0) = S(3 / (end - start)) * (p.row(1) - p.row(0));
  d.row(1) = S(3 / (end - start)) * (p.row(3) - p.row(2));
  return hermite_curve(std::vector<double>{start, end}, v, d);
}
template <class S>
CurveT<S> catmull_rom(const std::vector<double> &times, const Matrix<S> &v, S tension) {
  CurveT<S> c;
  c.times = times;
  c.values = v;
  validate(c);
  if (!std::isfinite(tension) || tension < 0 || tension > 1)
    throw std::invalid_argument("Tension must be in [0,1]");
  Matrix<S> d = Matrix<S>::Zero(v.rows(), v.cols());
  if (times.size() > 1) {
    d.row(0) = (v.row(1) - v.row(0)) / S(times[1] - times[0]);
    d.row(v.rows() - 1) =
        (v.row(v.rows() - 1) - v.row(v.rows() - 2)) / S(times.back() - times[times.size() - 2]);
    for (size_t i = 1; i + 1 < times.size(); ++i) {
      const double a = times[i] - times[i - 1], b = times[i + 1] - times[i];
      d.row(i) = S(b / (a + b)) * (v.row(i) - v.row(i - 1)) / S(a) +
                 S(a / (a + b)) * (v.row(i + 1) - v.row(i)) / S(b);
    }
  }
  d *= 1 - tension;
  return hermite_curve(times, v, d);
}
template <class S>
CurveT<S> insert_key(const CurveT<S> &c, double time, const std::vector<S> &value,
                     const std::vector<S> &incoming, const std::vector<S> &outgoing) {
  validate(c);
  if (!std::isfinite(time) || value.size() != size_t(c.values.cols()))
    throw std::invalid_argument("Invalid inserted key");
  bool cubic = c.interpolation == Interpolation::CubicSpline;
  if (cubic && (incoming.size() != value.size() || outgoing.size() != value.size()))
    throw std::invalid_argument("Cubic insertion requires both tangents");
  auto out = c;
  auto it = std::lower_bound(c.times.begin(), c.times.end(), time);
  size_t k = it - c.times.begin();
  bool replace = it != c.times.end() && *it == time;
  if (!replace) {
    out.times.insert(out.times.begin() + k, time);
    auto insert = [&](const Matrix<S> &a) {
      Matrix<S> b(a.rows() + 1, a.cols());
      b.topRows(k) = a.topRows(k);
      b.bottomRows(a.rows() - k) = a.bottomRows(a.rows() - k);
      return b;
    };
    out.values = insert(c.values);
    if (cubic) {
      out.in_tangents = insert(c.in_tangents);
      out.out_tangents = insert(c.out_tangents);
    }
  }
  for (size_t j = 0; j < value.size(); ++j) {
    out.values(k, j) = value[j];
    if (cubic) {
      out.in_tangents(k, j) = incoming[j];
      out.out_tangents(k, j) = outgoing[j];
    }
  }
  validate(out);
  return out;
}
template <class S> CurveT<S> erase_key(const CurveT<S> &c, size_t k) {
  validate(c);
  if (k >= c.times.size() || c.times.size() == 1)
    throw std::invalid_argument("Cannot erase this curve key");
  auto out = c;
  out.times.erase(out.times.begin() + k);
  auto erase = [&](const Matrix<S> &a) {
    Matrix<S> b(a.rows() - 1, a.cols());
    b.topRows(k) = a.topRows(k);
    b.bottomRows(a.rows() - k - 1) = a.bottomRows(a.rows() - k - 1);
    return b;
  };
  out.values = erase(c.values);
  if (c.interpolation == Interpolation::CubicSpline) {
    out.in_tangents = erase(c.in_tangents);
    out.out_tangents = erase(c.out_tangents);
  }
  validate(out);
  return out;
}
template <class S>
CurveT<S> set_tangents(const CurveT<S> &c, size_t k, const std::vector<S> &a,
                       const std::vector<S> &b) {
  validate(c);
  if (c.interpolation != Interpolation::CubicSpline || k >= c.times.size())
    throw std::invalid_argument("Tangent edit requires a cubic key");
  std::vector<S> v(c.values.row(k).data(), c.values.row(k).data() + c.values.cols());
  return insert_key(c, c.times[k], v, a, b);
}
template <class S> TrajectorySampleT<S> sample_trajectory(const CurveT<S> &c, double t) {
  if (c.values.cols() != 3)
    throw std::invalid_argument("Trajectory requires three components");
  TrajectorySampleT<S> out;
  out.time = t;
  out.position = evaluate(c, t);
  Vec3<S> velocity = evaluate(c, t, 1);
  out.speed = velocity.stableNorm();
  if (!std::isfinite(out.speed))
    throw std::overflow_error("Trajectory speed overflow");
  if (out.speed > 0)
    out.tangent = velocity / out.speed;
  return out;
}
template <class S> ArcLengthTableT<S> arc_length_table(const CurveT<S> &c, int subdivisions) {
  validate(c);
  if (c.values.cols() != 3 || subdivisions < 1 || subdivisions > 100000 ||
      c.times.size() > 10000000 / size_t(subdivisions))
    throw std::invalid_argument("Invalid trajectory/arc-length resolution");
  if (c.interpolation == Interpolation::Step)
    throw std::invalid_argument("Arc length requires a continuous curve");
  ArcLengthTableT<S> out;
  out.curve = c;
  out.times.push_back(c.times.front());
  out.distances.push_back(0);
  Vec3<S> previous = evaluate(c, c.times.front());
  for (size_t i = 1; i < c.times.size(); ++i)
    for (int k = 1; k <= subdivisions; ++k) {
      double t = c.times[i - 1] + (c.times[i] - c.times[i - 1]) * k / subdivisions;
      Vec3<S> p = evaluate(c, t);
      out.times.push_back(t);
      const S distance = out.distances.back() + (p - previous).stableNorm();
      if (!std::isfinite(distance))
        throw std::overflow_error("Trajectory length overflow");
      out.distances.push_back(distance);
      previous = p;
    }
  return out;
}
template <class S>
ArcLengthTableT<S> arc_length_table(const CurveT<S> &c, const ArcLengthOptions &o) {
  validate(c);
  if (c.values.cols() != 3 || c.interpolation == Interpolation::Step ||
      !std::isfinite(o.tolerance) || o.tolerance <= 0 || !o.max_segments)
    throw std::invalid_argument("Invalid adaptive arc-length input");
  ArcLengthTableT<S> out{c, {c.times.front()}, {S(0)}};
  using Point = Eigen::Vector3d;
  struct Segment {
    Point a, b, c, d;
    double first, last, tolerance;
  };
  std::vector<Segment> pending;
  double total = 0;
  for (std::size_t i = 1; i < c.times.size(); ++i) {
    double t = c.times[i - 1], h = c.times[i] - t;
    Point a = c.values.row(i - 1).transpose().template cast<double>(),
          d = c.values.row(i).transpose().template cast<double>();
    Point b = a + (d - a) / 3, v = d - (d - a) / 3;
    if (c.interpolation == Interpolation::CubicSpline) {
      b = a + (h / 3) * c.out_tangents.row(i - 1).transpose().template cast<double>();
      v = d - (h / 3) * c.in_tangents.row(i).transpose().template cast<double>();
    }
    pending.push_back(
        {a, b, v, d, t, c.times[i], o.tolerance * (h / (c.times.back() - c.times.front()))});
    while (!pending.empty()) {
      const auto s = pending.back();
      pending.pop_back();
      const double chord = (s.d - s.a).stableNorm();
      const double upper =
          (s.b - s.a).stableNorm() + (s.c - s.b).stableNorm() + (s.d - s.c).stableNorm();
      const double timing = std::max((s.b - s.a - (s.d - s.a) / 3).stableNorm(),
                                     (s.c - s.d + (s.d - s.a) / 3).stableNorm());
      if (!std::isfinite(upper) || !std::isfinite(timing))
        throw std::overflow_error("Arc length overflow");
      if (out.times.size() - 1 + pending.size() >= o.max_segments)
        throw std::length_error("Adaptive arc-length segment budget exceeded");
      if (upper - chord <= s.tolerance && timing <= o.tolerance) {
        total += chord;
        if (!std::isfinite(S(total)))
          throw std::overflow_error("Arc length overflow");
        out.times.push_back(s.last);
        out.distances.push_back(S(total));
        continue;
      }
      const double mid = s.first + (s.last - s.first) * .5;
      if (mid == s.first || mid == s.last)
        throw std::domain_error("Arc tolerance below time resolution");
      Point ab = (s.a + s.b) * .5, bc = (s.b + s.c) * .5, cd = (s.c + s.d) * .5;
      Point left = (ab + bc) * .5, right = (bc + cd) * .5, center = (left + right) * .5;
      pending.push_back({center, right, cd, s.d, mid, s.last, s.tolerance * .5});
      pending.push_back({s.a, ab, left, center, s.first, mid, s.tolerance * .5});
    }
  }
  return out;
}
template ArcLengthTableT<float> arc_length_table(const CurveT<float> &, const ArcLengthOptions &);
template ArcLengthTableT<double> arc_length_table(const CurveT<double> &, const ArcLengthOptions &);
template <class S>
TrajectorySampleT<S> sample_by_distance(const ArcLengthTableT<S> &a, S distance) {
  validate(a.curve);
  if (!std::isfinite(distance) || a.times.empty() || a.times.size() != a.distances.size() ||
      a.times.front() != a.curve.times.front() || a.times.back() != a.curve.times.back() ||
      a.distances.front() != 0)
    throw std::invalid_argument("Invalid arc-length table");
  for (size_t k = 0; k < a.times.size(); ++k)
    if (!std::isfinite(a.times[k]) || !std::isfinite(a.distances[k]) ||
        (k && (a.times[k] <= a.times[k - 1] || a.distances[k] < a.distances[k - 1])))
      throw std::invalid_argument("Invalid arc-length samples");
  distance = std::clamp(distance, S(0), a.distances.back());
  auto it = std::lower_bound(a.distances.begin(), a.distances.end(), distance);
  size_t k = it - a.distances.begin();
  double t = a.times[k];
  if (k > 0 && a.distances[k] > a.distances[k - 1]) {
    double w = double((distance - a.distances[k - 1]) / (a.distances[k] - a.distances[k - 1]));
    t = a.times[k - 1] + w * (a.times[k] - a.times[k - 1]);
  }
  return sample_trajectory(a.curve, t);
}
#define I(S)                                                                                       \
  template void validate(const CurveT<S> &);                                                       \
  template Eigen::Matrix<S, Eigen::Dynamic, 1> evaluate(const CurveT<S> &, double, int);           \
  template CurveT<S> hermite_curve(const std::vector<double> &, const Matrix<S> &,                 \
                                   const Matrix<S> &);                                             \
  template CurveT<S> bezier_curve(const Matrix<S> &, double, double);                              \
  template CurveT<S> catmull_rom(const std::vector<double> &, const Matrix<S> &, S);               \
  template CurveT<S> insert_key(const CurveT<S> &, double, const std::vector<S> &,                 \
                                const std::vector<S> &, const std::vector<S> &);                   \
  template CurveT<S> erase_key(const CurveT<S> &, size_t);                                         \
  template CurveT<S> set_tangents(const CurveT<S> &, size_t, const std::vector<S> &,               \
                                  const std::vector<S> &);                                         \
  template TrajectorySampleT<S> sample_trajectory(const CurveT<S> &, double);                      \
  template ArcLengthTableT<S> arc_length_table(const CurveT<S> &, int);                            \
  template TrajectorySampleT<S> sample_by_distance(const ArcLengthTableT<S> &, S);
I(float) I(double)
#undef I
} // namespace anima
