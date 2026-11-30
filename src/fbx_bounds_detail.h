// SPDX-License-Identifier: MPL-2.0
#pragma once
#include <anima/character.h>
#include <anima/rotations.h>
#include <array>
#include <limits>
#include <map>
namespace anima::detail {
struct CurveEnvelope {
  double value = 0, speed = 0, acceleration = 0, angular_speed = 0, angular_acceleration = 0;
};
using Bezier = std::array<Eigen::VectorXd, 4>;
inline std::pair<Bezier, Bezier> split_bezier(Bezier b, double u) {
  auto a = ((1 - u) * b[0] + u * b[1]).eval(), c = ((1 - u) * b[1] + u * b[2]).eval(),
       d = ((1 - u) * b[2] + u * b[3]).eval();
  auto e = ((1 - u) * a + u * c).eval(), f = ((1 - u) * c + u * d).eval(),
       g = ((1 - u) * e + u * f).eval();
  return {{{b[0], a, e, g}}, {{g, f, d, b[3]}}};
}
template <class S>
CurveEnvelope channel_envelope(const AnimationChannelT<S> &c, double lo, double hi) {
  CurveEnvelope r;
  for (Eigen::Index k = 0; k < c.values.rows(); ++k)
    r.value = std::max(r.value, double(c.values.row(k).norm()));
  if (c.interpolation == Interpolation::Step) {
    for (std::size_t k = 1; k < c.times.size(); ++k)
      if (c.times[k] > lo && c.times[k] < hi &&
          (c.values.row(k) - c.values.row(k - 1)).norm() > S(0))
        r.acceleration = r.angular_acceleration = std::numeric_limits<double>::infinity();
    return r;
  }
  for (std::size_t i = 0; i + 1 < c.times.size(); ++i) {
    double left = std::max(lo, c.times[i]), right = std::min(hi, c.times[i + 1]);
    if (right <= left)
      continue;
    const double dt = c.times[i + 1] - c.times[i];
    Eigen::VectorXd a = c.values.row(i).template cast<double>().transpose(),
                    b = c.values.row(i + 1).template cast<double>().transpose();
    if (c.property == ChannelProperty::Rotation && c.interpolation == Interpolation::Linear) {
      Eigen::Quaterniond qa(a[3], a[0], a[1], a[2]), qb(b[3], b[0], b[1], b[2]);
      const double angle = double(angular_distance(qa, qb));
      r.angular_speed = std::max(r.angular_speed, angle / dt);
      // Eigen's nearly coincident branch uses normalized linear interpolation.
      // This larger bound also covers that branch without a singular angle division.
      if (std::abs(qa.normalized().dot(qb.normalized())) >
          1 - 8 * std::numeric_limits<S>::epsilon()) {
        double chord = 2 * std::sin(angle / 4), lower = std::max(.5, std::cos(angle / 4));
        r.angular_speed = std::max(r.angular_speed, 2 * chord / (dt * lower));
        r.angular_acceleration =
            std::max(r.angular_acceleration, 8 * chord * chord / (dt * dt * lower * lower));
      }
      continue;
    }
    Bezier controls;
    if (c.interpolation == Interpolation::Linear)
      controls = {a, (2 * a + b) / 3, (a + 2 * b) / 3, b};
    else
      controls = {a, a + dt / 3 * c.out_tangents.row(i).template cast<double>().transpose(),
                  b - dt / 3 * c.in_tangents.row(i + 1).template cast<double>().transpose(), b};
    const double u = (left - c.times[i]) / dt, v = (right - c.times[i]) / dt;
    controls = split_bezier(controls, v).first;
    if (u > 0)
      controls = split_bezier(controls, u / v).second;
    const double h = right - left;
    double speed = 0, accel = 0;
    for (const auto &x : controls)
      r.value = std::max(r.value, x.norm());
    for (int k = 0; k < 3; ++k)
      speed = std::max(speed, 3 * (controls[k + 1] - controls[k]).norm() / h);
    for (int k = 0; k < 2; ++k)
      accel = std::max(accel,
                       6 * (controls[k + 2] - 2 * controls[k + 1] + controls[k]).norm() / (h * h));
    if (c.property == ChannelProperty::Rotation) {
      double lower2 = 0;
      for (int k = 0; k < 4; ++k) {
        double mn = controls[0][k], mx = mn;
        for (const auto &x : controls) {
          mn = std::min(mn, x[k]);
          mx = std::max(mx, x[k]);
        }
        double nearest = mn > 0 ? mn : mx < 0 ? -mx : 0;
        lower2 += nearest * nearest;
      }
      if (lower2 <= 1e-24) {
        r.angular_speed = r.angular_acceleration = std::numeric_limits<double>::infinity();
        continue;
      }
      double q1 = speed / std::sqrt(lower2),
             q2 = accel / std::sqrt(lower2) + 3 * speed * speed / lower2;
      r.angular_speed = std::max(r.angular_speed, 2 * q1);
      r.angular_acceleration = std::max(r.angular_acceleration, 2 * (q2 + q1 * q1));
    } else {
      r.speed = std::max(r.speed, speed);
      r.acceleration = std::max(r.acceleration, accel);
    }
  }
  return r;
}
struct LocalEnvelope {
  CurveEnvelope translation, scale, rotation;
};
struct WorldEnvelope {
  double linear = 1, linear_speed = 0, linear_acceleration = 0, position = 0, position_speed = 0,
         position_acceleration = 0, angular_speed = 0, angular_acceleration = 0;
};
template <class S>
std::vector<WorldEnvelope> world_envelopes(const SkeletonT<S> &s,
                                           const std::vector<LocalEnvelope> &local) {
  std::vector<WorldEnvelope> result(s.size());
  for (int j : s.traversal()) {
    const auto &x = local[j];
    const auto &t = x.translation;
    const auto &scale = x.scale;
    const auto &r = x.rotation;
    WorldEnvelope parent;
    const int p = s.joints()[j].parent;
    if (p >= 0)
      parent = result[p];
    const double l = scale.value, ld = r.angular_speed * l + scale.speed,
                 ldd = (r.angular_acceleration + r.angular_speed * r.angular_speed) * l +
                       2 * r.angular_speed * scale.speed + scale.acceleration;
    auto &w = result[j];
    w.linear = parent.linear * l;
    w.linear_speed = parent.linear_speed * l + parent.linear * ld;
    w.linear_acceleration =
        parent.linear_acceleration * l + 2 * parent.linear_speed * ld + parent.linear * ldd;
    w.position = parent.position + parent.linear * t.value;
    w.position_speed =
        parent.position_speed + parent.linear_speed * t.value + parent.linear * t.speed;
    w.position_acceleration = parent.position_acceleration + parent.linear_acceleration * t.value +
                              2 * parent.linear_speed * t.speed + parent.linear * t.acceleration;
    w.angular_speed = parent.angular_speed + r.angular_speed;
    w.angular_acceleration = parent.angular_acceleration + r.angular_acceleration +
                             parent.angular_speed * r.angular_speed;
  }
  return result;
}
struct ExportEnvelope {
  double position = 0, rotation = 0, scale = 0, morph = 0, vertex = 0, magnitude = 1;
};
template <class S>
ExportEnvelope export_envelope(const CharacterT<S> &character,
                               const std::vector<LocalEnvelope> &local,
                               const std::map<int, CurveEnvelope> &morphs, bool vertices) {
  ExportEnvelope e;
  auto world = world_envelopes(*character.skeleton, local);
  // An unresolved normalized curve must never turn into a finite bound through
  // an indeterminate product (for example, infinity times a collapsed scale).
  auto finite = [](const CurveEnvelope &c) {
    return std::isfinite(c.value) && std::isfinite(c.speed) && std::isfinite(c.acceleration) &&
           std::isfinite(c.angular_speed) && std::isfinite(c.angular_acceleration);
  };
  for (const auto &v : local)
    if (!finite(v.translation) || !finite(v.scale) || !finite(v.rotation)) {
      const double inf = std::numeric_limits<double>::infinity();
      return {inf, inf, inf, inf, inf, inf};
    }
  for (const auto &v : morphs)
    if (!finite(v.second)) {
      const double inf = std::numeric_limits<double>::infinity();
      return {inf, inf, inf, inf, inf, inf};
    }
  for (std::size_t j = 0; j < world.size(); ++j) {
    const auto &w = world[j];
    e.position = std::max(e.position, w.position_acceleration);
    e.rotation = std::max(
        e.rotation, std::sqrt(2.) * (w.angular_acceleration + w.angular_speed * w.angular_speed));
    e.scale = std::max(e.scale, local[j].scale.acceleration);
    e.magnitude = std::max(e.magnitude, w.position);
  }
  for (const auto &entry : morphs)
    e.morph = std::max(e.morph, entry.second.acceleration);
  if (!vertices)
    return e;
  for (const auto &mesh : character.meshes) {
    CurveEnvelope morph;
    auto found = morphs.find(mesh.mesh_node);
    if (found != morphs.end())
      morph = found->second;
    else
      for (S w : mesh.morph_defaults)
        morph.value += std::abs(double(w));
    for (Eigen::Index v = 0; v < mesh.positions.rows(); ++v) {
      double shape = 0;
      for (const auto &t : mesh.morph_targets)
        if (t.positions.size())
          shape += double(t.positions.row(v).norm());
      double x = double(mesh.positions.row(v).norm()) + shape * morph.value,
             xd = shape * morph.speed, xdd = shape * morph.acceleration;
      auto bound = [&](int joint, double b, double shift) {
        const auto &w = world[joint];
        return w.position_acceleration + w.linear_acceleration * (b * x + shift) +
               2 * w.linear_speed * b * xd + w.linear * b * xdd;
      };
      double value = 0;
      if (mesh.joint_nodes.empty())
        value = bound(mesh.mesh_node, 1, 0);
      else
        for (std::size_t k = 0; k < mesh.joint_nodes.size(); ++k) {
          const auto &b = mesh.inverse_bind[k];
          value += double(mesh.weights(v, k)) * bound(mesh.joint_nodes[k],
                                                      double(b.template block<3, 3>(0, 0).norm()),
                                                      double(b.template block<3, 1>(0, 3).norm()));
        }
      e.vertex = std::max(e.vertex, value);
    }
  }
  return e;
}
template <class S>
ExportEnvelope source_envelope(const CharacterT<S> &character, const MotionClipT<S> &clip,
                               double lo, double hi, bool vertices) {
  std::vector<LocalEnvelope> local(character.skeleton->size());
  std::map<int, CurveEnvelope> morphs;
  for (std::size_t j = 0; j < local.size(); ++j) {
    local[j].translation.value = double(character.skeleton->joints()[j].rest.translation.norm());
    local[j].scale.value = double(character.skeleton->joints()[j].rest.scale.cwiseAbs().maxCoeff());
  }
  for (const auto &c : clip.channels) {
    auto value = channel_envelope(c, lo, hi);
    if (c.property == ChannelProperty::Translation)
      local[c.joint].translation = value;
    else if (c.property == ChannelProperty::Scale)
      local[c.joint].scale = value;
    else if (c.property == ChannelProperty::Rotation)
      local[c.joint].rotation = value;
    else
      morphs[c.joint] = value;
  }
  for (const auto &entry : clip.morph_defaults)
    if (!morphs.count(entry.first)) {
      CurveEnvelope v;
      for (auto w : entry.second)
        v.value += std::abs(double(w));
      morphs[entry.first] = v;
    }
  return export_envelope(character, local, morphs, vertices);
}
} // namespace anima::detail
