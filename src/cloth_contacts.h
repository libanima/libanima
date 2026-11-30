// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "closest_features.h"
#include <anima/dynamics.h>
#include <numeric>
#include <set>
namespace anima::detail {
class ClothContacts {
  using Four = std::array<int, 4>;
  using Coeff = Eigen::Vector4d;
  const DynamicsModel &model;
  const DynamicsOptions &options;
  std::set<std::pair<int, int>> connected;
  struct Box {
    Eigen::AlignedBox3d box;
    int face;
  };
  // A closest pair is affine on each primitive. Its signed coefficients also
  // give the gradient and the mass distribution for the separation impulse.
  static Coeff coordinates(const std::array<V, 4> &p, bool edge) {
    if (edge) {
      double s, t;
      segment_pair(p[0], p[1], p[2], p[3], s, t);
      return {1 - s, s, t - 1, -t};
    }
    const V w = triangle_weights(p[0], {p[1], p[2], p[3]});
    return {1, -w[0], -w[1], -w[2]};
  }
  static V separation(const std::array<V, 4> &p, const Coeff &w) {
    V r = V::Zero();
    for (int k = 0; k < 4; ++k)
      r += w[k] * p[k];
    return r;
  }
  template <class Visitor>
  void pairs(const Matrix<double> &old, const Matrix<double> &positions, Visitor visit) const {
    if (!options.self_collision || !model.cloth_triangles.rows())
      return;
    std::vector<Box> bounds;
    for (int f = 0; f < model.cloth_triangles.rows(); ++f) {
      Box item;
      item.face = f;
      for (int j : model.cloth_triangles.row(f)) {
        const V radius = V::Constant(model.radii[j]), a = old.row(j), b = positions.row(j);
        item.box.extend((a.cwiseMin(b) - radius).eval());
        item.box.extend((a.cwiseMax(b) + radius).eval());
      }
      bounds.push_back(item);
    }
    std::sort(bounds.begin(), bounds.end(), [](const Box &a, const Box &b) {
      return a.box.min().x() == b.box.min().x() ? a.face < b.face
                                                : a.box.min().x() < b.box.min().x();
    });
    size_t pairs = 0;
    for (size_t i = 0; i < bounds.size(); ++i)
      for (size_t j = i + 1; j < bounds.size(); ++j) {
        if (bounds[j].box.min().x() > bounds[i].box.max().x())
          break;
        if (!bounds[i].box.intersects(bounds[j].box))
          continue;
        const auto a = model.cloth_triangles.row(bounds[i].face),
                   b = model.cloth_triangles.row(bounds[j].face);
        if (++pairs > options.max_self_collision_pairs)
          throw std::length_error("Cloth contact pair budget exceeded");
        auto linked = [&](int x, int y) { return x == y || connected.count(std::minmax(x, y)); };
        auto vertex = [&](int v, const auto &face) {
          if (!linked(v, face[0]) && !linked(v, face[1]) && !linked(v, face[2]))
            visit(Four{v, face[0], face[1], face[2]}, false);
        };
        for (int k = 0; k < 3; ++k) {
          vertex(a[k], b);
          vertex(b[k], a);
        }
        for (int k = 0; k < 3; ++k)
          for (int h = 0; h < 3; ++h) {
            int x = a[k], y = a[(k + 1) % 3], u = b[h], v = b[(h + 1) % 3];
            if (!linked(x, u) && !linked(x, v) && !linked(y, u) && !linked(y, v))
              visit(Four{x, y, u, v}, true);
          }
      }
  }
  double thickness(const Four &id, const Coeff &w) const {
    double d = 0;
    for (int k = 0; k < 4; ++k)
      d += std::abs(w[k]) * model.radii[id[k]];
    return d;
  }

public:
  ClothContacts(const DynamicsModel &m, const DynamicsOptions &o) : model(m), options(o) {
    if (options.self_collision)
      for (int f = 0; f < m.cloth_triangles.rows(); ++f)
        for (int k = 0; k < 3; ++k)
          connected.insert(std::minmax(m.cloth_triangles(f, k), m.cloth_triangles(f, (k + 1) % 3)));
  }
  void project(const Matrix<double> &old, Matrix<double> &pos, const std::vector<double> &inv,
               DynamicsStep &report) const {
    pairs(old, pos, [&](const Four &id, bool edge) {
      std::array<V, 4> start, delta, points, final;
      for (int k = 0; k < 4; ++k) {
        start[k] = old.row(id[k]);
        final[k] = pos.row(id[k]);
        delta[k] = final[k] - start[k];
      }
      // Bounding relative speed gives conservative advances to a moving edge or face.
      double speed = 0;
      const int split = edge ? 2 : 1;
      for (int a = 0; a < split; ++a)
        for (int b = split; b < 4; ++b)
          speed = std::max(speed, (delta[a] - delta[b]).norm());
      double t = 0;
      for (int iteration = 0; iteration <= 64; ++iteration) {
        if (iteration == 64)
          t = 1; // Evaluate the endpoint even for grazing trajectories.
        for (int k = 0; k < 4; ++k)
          points[k] = start[k] + t * delta[k];
        const Coeff w = coordinates(points, edge);
        V normal = separation(points, w);
        const double distance = normal.norm(), gap = distance - thickness(id, w);
        if (gap <= 1e-10 * (1 + distance)) {
          if (distance > 1e-13)
            normal /= distance;
          else {
            const V initial = separation(start, w);
            normal = edge ? (points[1] - points[0]).cross(points[3] - points[2])
                          : (points[2] - points[1]).cross(points[3] - points[1]);
            if (initial.norm() > 1e-13)
              normal = initial;
            if (normal.norm() < 1e-13)
              normal = (points[1] - points[0]).norm() > 1e-13
                           ? V((points[1] - points[0]).unitOrthogonal())
                           : V::UnitY();
            normal.normalize();
          }
          const double depth = thickness(id, w) - normal.dot(separation(final, w));
          double denominator = 0;
          for (int k = 0; k < 4; ++k)
            denominator += inv[id[k]] * w[k] * w[k];
          if (depth > 1e-12 && denominator > 0) {
            V shift = depth * normal;
            const V relative = separation(delta, w);
            const V tangent = relative - normal * normal.dot(relative);
            const double slip = tangent.norm();
            if (slip > 0)
              shift -= std::min(1., options.friction * depth / slip) * tangent;
            for (int k = 0; k < 4; ++k)
              pos.row(id[k]) += (inv[id[k]] * w[k] / denominator * shift).transpose();
            ++report.self_contact_projections;
          }
          return;
        }
        if (t >= 1 || speed <= 0 || gap > speed * (1 - t) + 1e-12)
          return;
        t = std::min(1., t + gap / speed);
      }
    });
  }
  void measure(const Matrix<double> &pos, DynamicsStep &report) const {
    pairs(pos, pos, [&](const Four &id, bool edge) {
      std::array<V, 4> points;
      for (int k = 0; k < 4; ++k)
        points[k] = pos.row(id[k]);
      const auto w = coordinates(points, edge);
      report.max_self_penetration =
          std::max(report.max_self_penetration, thickness(id, w) - separation(points, w).norm());
    });
  }
};
} // namespace anima::detail
