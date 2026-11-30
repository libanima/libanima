// SPDX-License-Identifier: MPL-2.0
#include <anima/motion_geometry.h>
#include <anima/rotations.h>
#include <limits>
#include <set>
namespace anima {
namespace {
template <class S> Matrix<S> morphed(const SkinnedMeshT<S> &m, const PoseT<S> &p) {
  auto x = m.positions;
  const auto it = p.morph_weights.find(m.mesh_node);
  const auto &w = it == p.morph_weights.end() ? m.morph_defaults : it->second;
  if (w.size() != m.morph_targets.size())
    throw std::invalid_argument("Morph count mismatch");
  for (std::size_t i = 0; i < w.size(); ++i)
    if (m.morph_targets[i].positions.size())
      x += w[i] * m.morph_targets[i].positions;
  return x;
}
// Bound on derivative with respect to interval fraction u, not seconds.
// If x_parent = R(u)x_child + t(u), then |x_parent'| is bounded by
// |x_child'| + angle(R0,R1)*max|x_child| + |t1-t0|.
template <class S>
double point_bound(const PoseT<S> &a, const PoseT<S> &b, int joint, const Eigen::Vector3d &x,
                   const Eigen::Vector3d &y) {
  double radius = std::max(x.norm(), y.norm()), speed = (x - y).norm();
  for (int j = joint; j >= 0; j = a.skeleton->joints()[j].parent) {
    const auto &ta = a.local[j];
    const auto &tb = b.local[j];
    const double scale = std::max(ta.scale.template cast<double>().cwiseAbs().maxCoeff(),
                                  tb.scale.template cast<double>().cwiseAbs().maxCoeff());
    const double scale_rate =
        (ta.scale.template cast<double>() - tb.scale.template cast<double>()).cwiseAbs().maxCoeff();
    speed =
        scale * speed +
        (1.00001 * double(angular_distance(ta.rotation, tb.rotation)) * scale + scale_rate) *
            radius +
        (ta.translation.template cast<double>() - tb.translation.template cast<double>()).norm();
    radius = scale * radius + std::max(ta.translation.template cast<double>().norm(),
                                       tb.translation.template cast<double>().norm());
  }
  return speed + 128. * std::numeric_limits<S>::epsilon() * (1 + radius);
}
template <class S>
double displacement_bound(const CharacterT<S> &c, const PoseT<S> &a, const PoseT<S> &b,
                          const std::vector<std::size_t> &selection) {
  double maximum = 0;
  for (auto i : selection) {
    const auto &m = c.meshes[i];
    auto x = morphed(m, a), y = morphed(m, b);
    for (Eigen::Index v = 0; v < x.rows(); ++v) {
      double speed = 0;
      Eigen::Vector3d xv = x.row(v).template cast<double>(), yv = y.row(v).template cast<double>();
      if (m.joint_nodes.empty())
        speed = point_bound(a, b, m.mesh_node, xv, yv);
      else
        for (std::size_t k = 0; k < m.joint_nodes.size(); ++k)
          if (m.weights(v, k) > S(0)) {
            Eigen::Matrix4d bind = m.inverse_bind[k].template cast<double>();
            Eigen::Vector3d bx = bind.topLeftCorner<3, 3>() * xv + bind.topRightCorner<3, 1>();
            Eigen::Vector3d by = bind.topLeftCorner<3, 3>() * yv + bind.topRightCorner<3, 1>();
            speed += double(m.weights(v, k)) * point_bound(a, b, m.joint_nodes[k], bx, by);
          }
      maximum = std::max(maximum, .5 * speed);
    }
  }
  if (!std::isfinite(maximum))
    throw std::overflow_error("Motion displacement bound overflow");
  return maximum;
}
template <class S> bool violation(const MeshCollisionReportT<S> &r, double clearance) {
  if (r.has_intersections())
    return true;
  for (const auto &p : r.pairs)
    if (double(p.distance) < clearance)
      return true;
  return false;
}
template <class S>
void check_request(const CharacterT<S> &c, const SampledMotionT<S> &m,
                   const std::vector<MotionGeometryPair> &pairs, const MotionCollisionOptions &o) {
  validate(c);
  validate(m);
  if (!compatible(*c.skeleton, *m.skeleton) || m.frames() < 2)
    throw std::invalid_argument("Motion collision needs a compatible motion with >=2 frames");
  if (o.max_depth < 0 || o.max_depth > 30 || !o.max_queries || !(o.minimum_interval > 0) ||
      !std::isfinite(o.minimum_interval) || !(o.collision.clearance >= 0) ||
      !std::isfinite(o.collision.clearance) || !(o.collision.tolerance > 0) ||
      !std::isfinite(o.collision.tolerance) || !o.collision.max_pairs || !o.collision.max_witnesses)
    throw std::invalid_argument("Invalid motion collision options");
  if (pairs.empty())
    throw std::invalid_argument("Select at least one geometry pair");
  for (const auto &p : pairs) {
    if (p.first.empty() || (p.self ? !p.second.empty() : p.second.empty()))
      throw std::invalid_argument("Geometry groups must be explicit and nonempty");
    std::set<std::size_t> selected;
    for (auto i : p.first)
      if (i >= c.meshes.size() || !selected.insert(i).second)
        throw std::invalid_argument("Invalid/repeated first mesh");
    for (auto i : p.second)
      if (i >= c.meshes.size() || !selected.insert(i).second)
        throw std::invalid_argument("Invalid/overlapping second mesh");
    if (!p.self && !o.collision.ignored_mesh_pairs.empty())
      throw std::invalid_argument("Mesh exclusions require self queries");
  }
}
} // namespace
template <class S> bool MotionCollisionReportT<S>::clear() const {
  return !intervals.empty() && std::all_of(intervals.begin(), intervals.end(), [](const auto &i) {
    return i.state == IntervalState::Clear;
  });
}
template <class S> bool MotionCollisionReportT<S>::has_collision() const {
  return std::any_of(intervals.begin(), intervals.end(),
                     [](const auto &i) { return i.state == IntervalState::Collision; });
}
template <class S>
static MotionCollisionReportT<S> collisions_impl(const CharacterT<S> &c, const SampledMotionT<S> &m,
                                                 const std::vector<MotionGeometryPair> &pairs,
                                                 const MotionCollisionOptions &o,
                                                 const DeformationGeometryT<S> *deformation) {
  check_request(c, m, pairs, o);
  MotionCollisionReportT<S> out;
  for (std::size_t pair = 0; pair < pairs.size(); ++pair) {
    const auto &groups = pairs[pair];
    for (std::size_t f = 0; f + 1 < m.frames(); ++f) {
      MotionCollisionIntervalT<S> result;
      result.pair = pair;
      result.begin = m.start + f * m.interval;
      result.end = result.begin + m.interval;
      auto query = [&](double t, double expansion, bool &degenerate) {
        const auto pose = sample(m, t);
        const auto a = deformation ? collision_surface(*deformation, pose, groups.first)
                                   : collision_surface(c, pose, groups.first);
        auto settings = o.collision;
        settings.clearance += expansion;
        ++out.queries;
        degenerate = a.topology().degenerate_triangles > 0;
        if (groups.self)
          return self_mesh_collisions(a, settings);
        const auto b = deformation ? collision_surface(*deformation, pose, groups.second)
                                   : collision_surface(c, pose, groups.second);
        degenerate |= b.topology().degenerate_triangles > 0;
        return mesh_collisions(a, b, settings);
      };
      auto record = [&](double t, MeshCollisionReportT<S> r) {
        result.witness_time = t;
        result.witness = std::move(r);
        return IntervalState::Collision;
      };
      std::function<IntervalState(double, double, int)> visit;
      visit = [&](double t0, double t1, int depth) -> IntervalState {
        if (out.queries >= o.max_queries)
          return IntervalState::Unresolved;
        const auto a = sample(m, t0), b = sample(m, t1);
        const double mid = .5 * (t0 + t1);
        bool bounded = true;
        double expansion = 0;
        if (deformation) {
          auto first = deformation_displacement_bound(*deformation, a, b, groups.first);
          auto second = groups.self
                            ? first
                            : deformation_displacement_bound(*deformation, a, b, groups.second);
          bounded = first.has_value() && second.has_value();
          if (bounded)
            expansion = *first + *second;
        } else {
          expansion = displacement_bound(c, a, b, groups.first);
          expansion += groups.self ? expansion : displacement_bound(c, a, b, groups.second);
        }
        double scale = 1;
        for (const auto &t : a.local)
          scale += t.translation.template cast<double>().norm();
        for (const auto &t : b.local)
          scale += t.translation.template cast<double>().norm();
        for (const auto &mesh : c.meshes)
          scale += mesh.positions.template cast<double>().norm();
        expansion += 64. * std::numeric_limits<S>::epsilon() * scale;
        bool degenerate = false;
        auto r = query(mid, expansion, degenerate);
        if (violation(r, o.collision.clearance))
          return record(mid, std::move(r));
        if (bounded && !degenerate && r.pairs.empty() && r.penetrations.empty())
          return IntervalState::Clear;
        if (depth == o.max_depth || t1 - t0 <= o.minimum_interval)
          return IntervalState::Unresolved;
        auto left = visit(t0, mid, depth + 1);
        if (left == IntervalState::Collision)
          return left;
        auto right = visit(mid, t1, depth + 1);
        if (right == IntervalState::Collision)
          return right;
        return left == IntervalState::Clear && right == IntervalState::Clear
                   ? IntervalState::Clear
                   : IntervalState::Unresolved;
      };
      bool endpoint_unresolved = false, found = false;
      for (double t : {result.begin, result.end}) {
        if (out.queries >= o.max_queries) {
          endpoint_unresolved = true;
          break;
        }
        bool degenerate = false;
        auto r = query(t, 0, degenerate);
        endpoint_unresolved |= degenerate;
        if (violation(r, o.collision.clearance)) {
          result.state = record(t, std::move(r));
          found = true;
          break;
        }
      }
      if (!found) {
        result.state = visit(result.begin, result.end, 0);
        if (endpoint_unresolved && result.state == IntervalState::Clear)
          result.state = IntervalState::Unresolved;
      }
      out.intervals.push_back(std::move(result));
    }
  }
  return out;
}
template <class S>
MotionCollisionReportT<S> motion_collisions(const CharacterT<S> &c, const SampledMotionT<S> &m,
                                            const std::vector<MotionGeometryPair> &pairs,
                                            const MotionCollisionOptions &o) {
  return collisions_impl(c, m, pairs, o, static_cast<const DeformationGeometryT<S> *>(nullptr));
}
template <class S>
MotionCollisionReportT<S>
motion_collisions(const DeformationGeometryT<S> &d, const SampledMotionT<S> &m,
                  const std::vector<MotionGeometryPair> &pairs, const MotionCollisionOptions &o) {
  return collisions_impl(d.character(), m, pairs, o, &d);
}
#define I(S)                                                                                       \
  template struct MotionCollisionReportT<S>;                                                       \
  template MotionCollisionReportT<S> motion_collisions(                                            \
      const CharacterT<S> &, const SampledMotionT<S> &, const std::vector<MotionGeometryPair> &,   \
      const MotionCollisionOptions &);
template MotionCollisionReportT<float> motion_collisions(const DeformationGeometryT<float> &,
                                                         const SampledMotionT<float> &,
                                                         const std::vector<MotionGeometryPair> &,
                                                         const MotionCollisionOptions &);
template MotionCollisionReportT<double> motion_collisions(const DeformationGeometryT<double> &,
                                                          const SampledMotionT<double> &,
                                                          const std::vector<MotionGeometryPair> &,
                                                          const MotionCollisionOptions &);
I(float) I(double)
#undef I
} // namespace anima
