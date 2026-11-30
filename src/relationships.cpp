// SPDX-License-Identifier: MPL-2.0
#include <algorithm>
#include <anima/kinematics.h>
#include <anima/relationships.h>
#include <cmath>
#include <set>
namespace anima {
namespace {
template <class S> void descriptor_ok(const std::vector<SurfaceDescriptorT<S>> &d) {
  if (d.empty())
    throw std::invalid_argument("Empty surface descriptors");
  for (const auto &f : d)
    if (!f.position.allFinite() || !f.axes.allFinite() ||
        (f.axes.transpose() * f.axes - Mat3<S>::Identity()).norm() > S(1e-4) ||
        std::abs(f.axes.determinant() - 1) > S(1e-4))
      throw std::invalid_argument("Descriptor frame must be proper orthonormal");
}
template <class S>
std::vector<int> selected(const SkeletonT<S> &sk, const std::vector<int> &requested) {
  auto joints = requested;
  if (joints.empty())
    for (size_t j = 0; j < sk.size(); ++j)
      if (!sk.joints()[j].end_site)
        joints.push_back(int(j));
  std::set<int> seen;
  for (int j : joints)
    if (j < 0 || size_t(j) >= sk.size() || !seen.insert(j).second)
      throw std::invalid_argument("Invalid relationship joint");
  if (joints.empty())
    throw std::invalid_argument("Empty relationship selection");
  return joints;
}
template <class S> S extent(const std::vector<Vec3<S>> &p) {
  Vec3<S> lo = p.front(), hi = p.front();
  for (auto &v : p) {
    lo = lo.cwiseMin(v);
    hi = hi.cwiseMax(v);
  }
  return (hi - lo).norm();
}
} // namespace
template <class S>
std::vector<SurfaceDescriptorT<S>> surface_descriptors(const CharacterT<S> &c, const PoseT<S> &p,
                                                       const std::vector<MeshLandmark> &landmarks) {
  validate(c);
  validate(p);
  if (!compatible(*c.skeleton, *p.skeleton))
    throw std::invalid_argument("Environment skeleton mismatch");
  std::map<size_t, Matrix<S>> cache;
  std::vector<SurfaceDescriptorT<S>> out;
  for (const auto &l : landmarks) {
    if (l.mesh >= c.meshes.size())
      throw std::out_of_range("Descriptor mesh");
    const auto &m = c.meshes[l.mesh];
    if (l.triangle < 0 || l.triangle >= m.triangles.rows() || !l.barycentric.allFinite() ||
        (l.barycentric.array() < 0).any() || std::abs(l.barycentric.sum() - 1) > 1e-8)
      throw std::invalid_argument("Invalid descriptor landmark");
    if (!cache.count(l.mesh))
      cache[l.mesh] = deform_mesh(m, p).positions;
    const auto &v = cache.at(l.mesh);
    auto t = m.triangles.row(l.triangle);
    Vec3<S> a = v.row(t[0]), b = v.row(t[1]), d = v.row(t[2]);
    Vec3<S> edge = b - a, normal = edge.cross(d - a);
    if (edge.norm() <= S(1e-12) || normal.norm() <= S(1e-12) * edge.norm() * (d - a).norm())
      throw std::invalid_argument("Degenerate descriptor triangle");
    SurfaceDescriptorT<S> frame;
    frame.position = S(l.barycentric[0]) * a + S(l.barycentric[1]) * b + S(l.barycentric[2]) * d;
    frame.axes.col(0) = normal.normalized();
    frame.axes.col(1) = edge.normalized();
    frame.axes.col(2) = frame.axes.col(0).cross(frame.axes.col(1));
    out.push_back(frame);
  }
  descriptor_ok(out);
  return out;
}
template <class S>
std::vector<MeshLandmark>
sample_relationship_surface(const CharacterT<S> &c, const PoseT<S> &p, const SampledMotionT<S> &m,
                            const std::vector<int> &requested, double spacing, int stride) {
  validate(c);
  validate(p);
  validate(m);
  if (!std::isfinite(spacing) || spacing < 0 || stride < 1 || !m.frames())
    throw std::invalid_argument("Invalid descriptor sampling options");
  auto joints = selected(*m.skeleton, requested);
  if (spacing == 0)
    spacing = .025 * double(extent(joint_positions(sample(m, m.start))));
  if (spacing <= 0)
    throw std::invalid_argument("Supply spacing for a zero-size character");
  std::vector<MeshLandmark> out;
  std::vector<Vec3<S>> points;
  for (size_t f = 0; f < m.frames(); f += size_t(stride)) {
    auto positions = joint_positions(sample(m, m.start + f * m.interval));
    for (int j : joints) {
      auto hit = closest_surface_landmark(c, p, positions[size_t(j)]);
      if (!hit)
        continue;
      bool duplicate = false;
      for (size_t k = 0; k < out.size(); ++k)
        if (out[k].mesh == hit->landmark.mesh && out[k].triangle == hit->landmark.triangle &&
            (points[k] - hit->position).norm() <= S(spacing)) {
          duplicate = true;
          break;
        }
      if (!duplicate) {
        out.push_back(hit->landmark);
        points.push_back(hit->position);
      }
    }
  }
  return out;
}
template <class S>
RelationshipEncodingT<S>
encode_relationships(const Matrix<S> &p, const std::vector<SurfaceDescriptorT<S>> &d, S window) {
  descriptor_ok(d);
  if (p.cols() != 3 || !p.allFinite() || !std::isfinite(window) || window <= 0)
    throw std::invalid_argument("Invalid relationship points/window");
  RelationshipEncodingT<S> out;
  out.descriptors = d.size();
  for (Eigen::Index j = 0; j < p.rows(); ++j) {
    RelationshipPointT<S> point;
    point.offsets.resize(d.size(), 3);
    point.weights.resize(d.size());
    std::vector<S> distance(d.size());
    S nearest = std::numeric_limits<S>::infinity();
    size_t coincident = 0;
    for (size_t i = 0; i < d.size(); ++i) {
      Vec3<S> delta = p.row(j).transpose() - d[i].position;
      point.offsets.row(i) = (d[i].axes.transpose() * delta).transpose();
      distance[i] = delta.norm();
      nearest = std::min(nearest, distance[i]);
      if (distance[i] <= window * S(1e-6))
        ++coincident;
    }
    S total = 0;
    for (size_t i = 0; i < d.size(); ++i) {
      S w = 0;
      if (coincident)
        w = distance[i] <= window * S(1e-6) ? S(1) : S(0);
      else
        w = std::max(S(0), point.offsets(i, 0) / distance[i]) *
            std::max(S(0), S(1) - (distance[i] - nearest) / window);
      point.weights[i] = w;
      total += w;
    }
    point.covered = total > S(0);
    if (point.covered)
      for (auto &w : point.weights)
        w /= total;
    if (!point.offsets.allFinite() || !std::isfinite(total))
      throw std::invalid_argument("Relationship encoding overflow");
    out.points.push_back(std::move(point));
  }
  return out;
}
template <class S>
std::vector<std::optional<Vec3<S>>>
decode_relationships(const RelationshipEncodingT<S> &e,
                     const std::vector<SurfaceDescriptorT<S>> &d) {
  descriptor_ok(d);
  if (e.descriptors != d.size())
    throw std::invalid_argument("Descriptor correspondence count changed");
  std::vector<std::optional<Vec3<S>>> out;
  for (const auto &p : e.points) {
    if (p.offsets.rows() != Eigen::Index(d.size()) || p.offsets.cols() != 3 ||
        !p.offsets.allFinite() || p.weights.size() != d.size())
      throw std::invalid_argument("Invalid relationship encoding");
    S sum = 0;
    Vec3<S> x = Vec3<S>::Zero();
    for (size_t i = 0; i < d.size(); ++i) {
      S w = p.weights[i];
      if (!std::isfinite(w) || w < 0)
        throw std::invalid_argument("Invalid relationship weight");
      sum += w;
      x += w * (d[i].position + d[i].axes * Vec3<S>(p.offsets.row(i)));
    }
    if (!std::isfinite(sum) || !x.allFinite() ||
        (p.covered ? std::abs(sum - 1) > S(1e-4) : sum != 0))
      throw std::invalid_argument("Relationship weights are inconsistent");
    if (p.covered)
      out.push_back(x);
    else
      out.push_back(std::nullopt);
  }
  return out;
}
template <class S>
RelationshipAdaptationT<S>
adapt_relationships(const PoseT<S> &source, const PoseT<S> &target,
                    const std::vector<SurfaceDescriptorT<S>> &old_surface,
                    const std::vector<SurfaceDescriptorT<S>> &new_surface,
                    const std::vector<int> &requested, S window, const PriorityIKOptions &o,
                    const std::vector<IKPriorityT<S>> &higher) {
  validate(source);
  validate(target);
  if (!compatible(*source.skeleton, *target.skeleton) || !std::isfinite(window) || window < 0)
    throw std::invalid_argument("Invalid relationship adaptation");
  auto joints = selected(*source.skeleton, requested);
  auto positions = joint_positions(source);
  if (window == 0)
    window = extent(positions) * S(.25);
  Matrix<S> points(joints.size(), 3);
  for (size_t i = 0; i < joints.size(); ++i)
    points.row(i) = positions[size_t(joints[i])];
  auto desired =
      decode_relationships(encode_relationships(points, old_surface, window), new_surface);
  RelationshipAdaptationT<S> out;
  IKPriorityT<S> level;
  for (size_t i = 0; i < joints.size(); ++i)
    if (desired[i]) {
      IKTargetT<S> t;
      t.joint = joints[i];
      t.position = *desired[i];
      level.targets.push_back(t);
    } else
      out.uncovered_joints.push_back(joints[i]);
  out.targets = level.targets;
  auto levels = higher;
  if (!level.targets.empty())
    levels.push_back(level);
  IKPriorityT<S> posture;
  for (const auto &t : target.local)
    posture.reference_rotations.push_back(t.rotation);
  levels.push_back(posture);
  out.result = solve_ik_prioritized(target, levels, o);
  return out;
}
#define INSTANTIATE(S)                                                                             \
  template std::vector<SurfaceDescriptorT<S>> surface_descriptors(                                 \
      const CharacterT<S> &, const PoseT<S> &, const std::vector<MeshLandmark> &);                 \
  template std::vector<MeshLandmark> sample_relationship_surface(                                  \
      const CharacterT<S> &, const PoseT<S> &, const SampledMotionT<S> &,                          \
      const std::vector<int> &, double, int);                                                      \
  template RelationshipEncodingT<S> encode_relationships(                                          \
      const Matrix<S> &, const std::vector<SurfaceDescriptorT<S>> &, S);                           \
  template std::vector<std::optional<Vec3<S>>> decode_relationships(                               \
      const RelationshipEncodingT<S> &, const std::vector<SurfaceDescriptorT<S>> &);               \
  template RelationshipAdaptationT<S> adapt_relationships(                                         \
      const PoseT<S> &, const PoseT<S> &, const std::vector<SurfaceDescriptorT<S>> &,              \
      const std::vector<SurfaceDescriptorT<S>> &, const std::vector<int> &, S,                     \
      const PriorityIKOptions &, const std::vector<IKPriorityT<S>> &);
INSTANTIATE(float)
INSTANTIATE(double)
#undef INSTANTIATE
} // namespace anima
