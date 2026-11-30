// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include <algorithm>
#include <anima/blend_space.h>
#include <cmath>
#include <limits>
#include <numeric>
#include <set>
namespace anima {
std::vector<double> blend_weights_1d(const std::vector<double> &knots, double x) {
  if (knots.empty() || !std::isfinite(x))
    throw std::invalid_argument("Invalid blend-space parameter");
  for (size_t i = 0; i < knots.size(); ++i)
    if (!std::isfinite(knots[i]) ||
        (i && (knots[i] <= knots[i - 1] || !std::isfinite(knots[i] - knots[i - 1]))))
      throw std::invalid_argument("Blend-space knots must increase");
  std::vector<double> out(knots.size(), 0);
  if (x <= knots.front())
    out.front() = 1;
  else if (x >= knots.back())
    out.back() = 1;
  else {
    size_t k = std::upper_bound(knots.begin(), knots.end(), x) - knots.begin();
    double u = (x - knots[k - 1]) / (knots[k] - knots[k - 1]);
    out[k - 1] = 1 - u;
    out[k] = u;
  }
  return out;
}
BlendWeights2D blend_weights_2d(const std::vector<Eigen::Vector2d> &p,
                                const std::vector<std::array<int, 3>> &triangles,
                                const Eigen::Vector2d &x) {
  if (p.size() < 3 || triangles.empty() || !x.allFinite())
    throw std::invalid_argument("Invalid 2D blend space");
  for (size_t i = 0; i < p.size(); ++i) {
    if (!p[i].allFinite())
      throw std::invalid_argument("Invalid blend-space point");
    for (size_t j = 0; j < i; ++j)
      if ((p[i] - p[j]).stableNorm() < 1e-12)
        throw std::invalid_argument("Duplicate blend-space point");
  }
  auto cross = [](const Eigen::Vector2d &a, const Eigen::Vector2d &b) {
    return a.x() * b.y() - a.y() * b.x();
  };
  BlendWeights2D out;
  out.weights.assign(p.size(), 0);
  bool found = false;
  double best = std::numeric_limits<double>::infinity();
  for (size_t k = 0; k < triangles.size(); ++k) {
    const auto t = triangles[k];
    for (int i : t)
      if (i < 0 || i >= int(p.size()))
        throw std::out_of_range("Triangle vertex");
    if (t[0] == t[1] || t[1] == t[2] || t[0] == t[2])
      throw std::invalid_argument("Repeated triangle vertex");
    Eigen::Vector2d a = p[t[1]] - p[t[0]], b = p[t[2]] - p[t[0]], r = x - p[t[0]];
    double determinant = cross(a, b), scale = std::max(a.squaredNorm(), b.squaredNorm());
    if (!std::isfinite(determinant) || !std::isfinite(scale) ||
        std::abs(determinant) <= 1e-12 * scale)
      throw std::invalid_argument("Degenerate blend-space triangle");
    double v = cross(r, b) / determinant, w = cross(a, r) / determinant, u = 1 - v - w;
    if (!std::isfinite(u) || !std::isfinite(v) || !std::isfinite(w))
      throw std::invalid_argument("Blend-space query overflow");
    if (std::min({u, v, w}) >= -1e-10) {
      std::vector<double> weights(p.size(), 0);
      double sum = std::max(0., u) + std::max(0., v) + std::max(0., w);
      weights[t[0]] = std::max(0., u) / sum;
      weights[t[1]] = std::max(0., v) / sum;
      weights[t[2]] = std::max(0., w) / sum;
      if (found) {
        for (size_t i = 0; i < weights.size(); ++i)
          if (std::abs(weights[i] - out.weights[i]) > 1e-8)
            throw std::invalid_argument("Ambiguous overlapping blend-space triangles");
      } else {
        out.weights = weights;
        out.projected = x;
        out.outside = false;
        out.triangle = k;
        found = true;
      }
      continue;
    }
    if (found)
      continue;
    for (int e = 0; e < 3; ++e) {
      int i = t[e], j = t[(e + 1) % 3];
      Eigen::Vector2d edge = p[j] - p[i];
      double fraction = std::clamp((x - p[i]).dot(edge) / edge.squaredNorm(), 0., 1.);
      Eigen::Vector2d point = p[i] + fraction * edge;
      double distance = (x - point).stableNorm();
      if (!std::isfinite(distance))
        throw std::invalid_argument("Blend-space distance overflow");
      if (distance < best) {
        best = distance;
        out.weights.assign(p.size(), 0);
        out.weights[i] = 1 - fraction;
        out.weights[j] = fraction;
        out.projected = point;
        out.outside = true;
        out.triangle = k;
      }
    }
  }
  return out;
}
namespace {
long double orientation(const Eigen::Vector2d &a, const Eigen::Vector2d &b,
                        const Eigen::Vector2d &c) {
  const long double x = a.x(), y = a.y();
  return (b.x() - x) * (c.y() - y) - (b.y() - y) * (c.x() - x);
}
std::vector<int> ordered_points(const std::vector<Eigen::Vector2d> &p) {
  if (p.empty() || p.size() > std::size_t(std::numeric_limits<int>::max()))
    throw std::invalid_argument("Invalid blend space size");
  for (const auto &v : p)
    if (!v.allFinite())
      throw std::invalid_argument("Invalid blend-space point");
  std::vector<int> order(p.size());
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](int a, int b) {
    return p[a].x() == p[b].x() ? p[a].y() < p[b].y() : p[a].x() < p[b].x();
  });
  for (std::size_t i = 1; i < order.size(); ++i)
    if ((p[order[i]] - p[order[i - 1]]).stableNorm() < 1e-12)
      throw std::invalid_argument("Duplicate blend-space point");
  return order;
}
} // namespace
std::vector<std::array<int, 3>> triangulate_blend_space(const std::vector<Eigen::Vector2d> &p) {
  auto order = ordered_points(p);
  if (order.size() < 3)
    return {};
  auto chain = [&](auto first, auto end) {
    std::vector<int> h;
    for (; first != end; ++first) {
      int v = *first;
      while (h.size() >= 2 && orientation(p[h[h.size() - 2]], p[h.back()], p[v]) <= 0)
        h.pop_back();
      h.push_back(v);
    }
    h.pop_back();
    return h;
  };
  auto hull = chain(order.begin(), order.end());
  auto upper = chain(order.rbegin(), order.rend());
  hull.insert(hull.end(), upper.begin(), upper.end());
  if (hull.size() < 3)
    return {};
  std::set<int> boundary(hull.begin(), hull.end());
  using Triangle = std::array<int, 3>;
  std::vector<Triangle> mesh;
  for (std::size_t i = 2; i < hull.size(); ++i)
    mesh.push_back({hull[0], hull[i - 1], hull[i]});
  for (int v : order) {
    if (boundary.count(v))
      continue;
    std::vector<Triangle> next;
    bool inserted = false;
    for (const auto &t : mesh) {
      std::array<long double, 3> side;
      for (int k = 0; k < 3; ++k)
        side[k] = orientation(p[t[k]], p[t[(k + 1) % 3]], p[v]);
      if (*std::min_element(side.begin(), side.end()) < 0) {
        next.push_back(t);
        continue;
      }
      inserted = true;
      for (int k = 0; k < 3; ++k)
        if (side[k] > 0)
          next.push_back({t[k], t[(k + 1) % 3], v});
    }
    if (!inserted)
      throw std::domain_error("Blend sample could not be located in its hull");
    mesh.swap(next);
  }
  return mesh;
}
BlendWeights2D blend_weights_2d(const std::vector<Eigen::Vector2d> &p, const Eigen::Vector2d &x) {
  if (!x.allFinite())
    throw std::invalid_argument("Invalid blend parameter");
  const auto triangles = triangulate_blend_space(p);
  if (!triangles.empty())
    return blend_weights_2d(p, triangles, x);
  const auto order = ordered_points(p);
  BlendWeights2D out;
  out.weights.assign(p.size(), 0);
  out.projected = p[order.front()];
  if (p.size() == 1)
    out.weights[0] = 1;
  else {
    const auto axis = (p[order.back()] - out.projected).normalized().eval();
    std::vector<double> knots;
    for (auto i : order)
      knots.push_back(axis.dot(p[i] - out.projected));
    const auto t = axis.dot(x - out.projected);
    auto w = blend_weights_1d(knots, t);
    for (std::size_t i = 0; i < w.size(); ++i)
      out.weights[order[i]] = w[i];
    out.projected += axis * std::clamp(t, knots.front(), knots.back());
  }
  out.outside = (out.projected - x).stableNorm() > 1e-12;
  return out;
}
template <class S>
PoseT<S> blend_space_1d(const std::vector<PoseT<S>> &poses, const std::vector<double> &knots,
                        double x) {
  auto w = blend_weights_1d(knots, x);
  return weighted_blend(poses, std::vector<S>(w.begin(), w.end()));
}
template <class S>
PoseT<S> blend_space_2d(const std::vector<PoseT<S>> &poses, const std::vector<Eigen::Vector2d> &p,
                        const std::vector<std::array<int, 3>> &t, const Eigen::Vector2d &x) {
  auto w = blend_weights_2d(p, t, x).weights;
  return weighted_blend(poses, std::vector<S>(w.begin(), w.end()));
}
#define I(S)                                                                                       \
  template PoseT<S> blend_space_1d(const std::vector<PoseT<S>> &, const std::vector<double> &,     \
                                   double);                                                        \
  template PoseT<S> blend_space_2d(                                                                \
      const std::vector<PoseT<S>> &, const std::vector<Eigen::Vector2d> &,                         \
      const std::vector<std::array<int, 3>> &, const Eigen::Vector2d &);
I(float) I(double)
#undef I
} // namespace anima
