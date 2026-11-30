// SPDX-License-Identifier: MPL-2.0
#include <Eigen/LU>
#include <algorithm>
#include <anima/kinematics.h>
#include <anima/mesh_collision.h>
#include <anima/skin_binding.h>
#include <anima/skinning.h>
#include <cmath>
#include <numeric>
#include <queue>
#include <set>

namespace anima {
namespace {
using Faces = Eigen::Matrix<int, Eigen::Dynamic, 3, Eigen::RowMajor>;
template <class S> using Weights = Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic>;
template <class S> struct Graph {
  std::vector<std::vector<std::pair<int, S>>> edges;
  std::vector<int> components;
  std::size_t count = 0, isolated = 0;
  S diagonal = 0;
};
template <class S> void check_positions(const Matrix<S> &p) {
  if (p.cols() != 3 || !p.rows() || p.rows() > std::numeric_limits<int>::max() || !p.allFinite())
    throw std::invalid_argument("Skin binding requires finite nonempty N x 3 positions");
}
template <class S> Graph<S> graph(const Matrix<S> &p, const Faces &f) {
  check_positions(p);
  Graph<S> g;
  g.diagonal = (p.colwise().maxCoeff() - p.colwise().minCoeff()).norm();
  if (!std::isfinite(g.diagonal))
    throw std::invalid_argument("Skin geometry exceeds scalar range");
  g.edges.resize(p.rows());
  std::set<std::pair<int, int>> edges;
  for (Eigen::Index i = 0; i < f.rows(); ++i)
    for (int k = 0; k < 3; ++k) {
      int a = f(i, k), b = f(i, (k + 1) % 3);
      if (a < 0 || b < 0 || a >= p.rows() || b >= p.rows())
        throw std::invalid_argument("Skin triangle index outside positions");
      if (a != b)
        edges.emplace(std::min(a, b), std::max(a, b));
    }
  for (const auto &e : edges) {
    const S d = (p.row(e.first) - p.row(e.second)).norm();
    g.edges[e.first].emplace_back(e.second, d);
    g.edges[e.second].emplace_back(e.first, d);
  }
  g.components.assign(p.rows(), -1);
  for (int i = 0; i < p.rows(); ++i) {
    if (g.edges[i].empty())
      ++g.isolated;
    if (g.components[i] >= 0)
      continue;
    std::vector<int> pending{i};
    g.components[i] = static_cast<int>(g.count);
    while (!pending.empty()) {
      const int v = pending.back();
      pending.pop_back();
      for (const auto &e : g.edges[v])
        if (g.components[e.first] < 0) {
          g.components[e.first] = static_cast<int>(g.count);
          pending.push_back(e.first);
        }
    }
    ++g.count;
  }
  return g;
}
template <class S> void check_weights(const Weights<S> &w, Eigen::Index n) {
  if (w.rows() != n || w.cols() < 1 || !w.allFinite() || (w.array() < 0).any())
    throw std::invalid_argument("Invalid skin weight dimensions or values");
  for (Eigen::Index i = 0; i < n; ++i)
    if (!std::isfinite(w.row(i).sum()) || std::abs(w.row(i).sum() - S(1)) > S(1e-5))
      throw std::invalid_argument("Skin weight rows must sum to one");
}
void check_locks(const SkinWeightLocks &l, Eigen::Index n, Eigen::Index m) {
  if ((!l.vertices.empty() && l.vertices.size() != static_cast<std::size_t>(n)) ||
      (l.entries.size() && (l.entries.rows() != n || l.entries.cols() != m)))
    throw std::invalid_argument("Skin weight locks do not match weights");
  if (l.entries.size() && ((l.entries.array() < 0).any() || (l.entries.array() > 1).any()))
    throw std::invalid_argument("Skin influence locks must be zero or one");
}
bool locked(const SkinWeightLocks &l, Eigen::Index i, Eigen::Index j) {
  return (!l.vertices.empty() && l.vertices[i]) || (l.entries.size() && l.entries(i, j));
}
template <class S>
void restore_locks(Weights<S> &proposal, const Weights<S> &initial, const SkinWeightLocks &locks) {
  for (Eigen::Index i = 0; i < proposal.rows(); ++i) {
    if (!locks.vertices.empty() && locks.vertices[i]) {
      proposal.row(i) = initial.row(i);
      continue;
    }
    S fixed = 0, free = 0, old_free = 0;
    int free_count = 0;
    for (Eigen::Index j = 0; j < proposal.cols(); ++j) {
      if (locked(locks, i, j)) {
        proposal(i, j) = initial(i, j);
        fixed += initial(i, j);
      } else {
        free += proposal(i, j);
        old_free += initial(i, j);
        ++free_count;
      }
    }
    if (fixed > S(1))
      throw std::invalid_argument("Locked skin influence mass exceeds one");
    if (!free_count)
      continue; // Preserve all explicitly locked entries exactly.
    const S remaining = S(1) - fixed;
    for (Eigen::Index j = 0; j < proposal.cols(); ++j)
      if (!locked(locks, i, j)) {
        if (remaining == 0)
          proposal(i, j) = 0;
        else if (free > 0)
          proposal(i, j) *= remaining / free;
        else if (old_free > 0)
          proposal(i, j) = remaining * initial(i, j) / old_free;
        else
          proposal(i, j) = remaining / S(free_count);
      }
  }
}
template <class S> void check_transform(const Mat4<S> &t) {
  if (!t.allFinite() || !t.row(3).isApprox(Eigen::Matrix<S, 1, 4>(0, 0, 0, 1), S(1e-6)) ||
      !t.template block<3, 3>(0, 0).fullPivLu().isInvertible())
    throw std::invalid_argument("Skin coordinate transform must be nonsingular affine");
}
template <class S> Matrix<S> transformed(const Matrix<S> &p, const Mat4<S> &t) {
  check_positions(p);
  check_transform(t);
  Matrix<S> q = (p * t.template block<3, 3>(0, 0).transpose()).rowwise() +
                t.template block<3, 1>(0, 3).transpose();
  if (!q.allFinite())
    throw std::invalid_argument("Skin transformed positions overflow");
  return q;
}
template <class S> S segment_distance(const Vec3<S> &v, const Vec3<S> &a, const Vec3<S> &b) {
  const Vec3<S> delta = b - a;
  const S n = delta.squaredNorm();
  const S u = n > 0 ? std::clamp((v - a).dot(delta) / n, S(0), S(1)) : S(0);
  return (v - a - u * delta).norm();
}
} // namespace

template <class S>
SkinnedMeshT<S> rebind_skin(const SkinnedMeshT<S> &mesh, const PoseT<S> &old_bind,
                            const PoseT<S> &new_bind) {
  validate(old_bind);
  validate(new_bind);
  validate(mesh, *old_bind.skeleton);
  if (old_bind.skeleton->size() != new_bind.skeleton->size())
    throw std::invalid_argument("Rebind rig size changed");
  for (std::size_t j = 0; j < old_bind.skeleton->size(); ++j) {
    const auto &a = old_bind.skeleton->joints()[j], &b = new_bind.skeleton->joints()[j];
    if (a.name != b.name || a.parent != b.parent)
      throw std::invalid_argument("Rebind needs corresponding joint frames");
  }
  auto out = mesh;
  if (out.joint_nodes.empty()) {
    out.joint_nodes = {out.mesh_node};
    out.inverse_bind = {Mat4<S>::Identity()};
    out.weights = Weights<S>::Ones(out.positions.rows(), 1);
  }
  const auto from = forward_kinematics(old_bind), to = forward_kinematics(new_bind);
  for (std::size_t col = 0; col < out.joint_nodes.size(); ++col) {
    const int joint = out.joint_nodes[col];
    if (from[joint] == to[joint])
      continue;
    const Mat4<S> previous = from[joint] * out.inverse_bind[col];
    Eigen::FullPivLU<Mat3<S>> linear(to[joint].template topLeftCorner<3, 3>());
    if (!linear.isInvertible())
      throw std::invalid_argument("Changed singular bind frame cannot be inverted");
    auto &bind = out.inverse_bind[col];
    bind.template topLeftCorner<3, 3>() = linear.solve(previous.template topLeftCorner<3, 3>());
    bind.template block<3, 1>(0, 3) =
        linear.solve(previous.template block<3, 1>(0, 3) - to[joint].template block<3, 1>(0, 3));
  }
  validate(out, *new_bind.skeleton);
  return out;
}
template SkinnedMeshT<float> rebind_skin(const SkinnedMeshT<float> &, const PoseT<float> &,
                                         const PoseT<float> &);
template SkinnedMeshT<double> rebind_skin(const SkinnedMeshT<double> &, const PoseT<double> &,
                                          const PoseT<double> &);
template <class S>
Weights<S> paint_skin_weights(const Matrix<S> &positions, const Weights<S> &weights, int column,
                              const Vec3<S> &center, double radius, double target_weight,
                              double opacity, const SkinWeightLocks &locks) {
  check_positions(positions);
  check_weights(weights, positions.rows());
  check_locks(locks, weights.rows(), weights.cols());
  if (column < 0 || column >= weights.cols() || !center.allFinite() || !std::isfinite(radius) ||
      radius <= 0 || !std::isfinite(target_weight) || target_weight < 0 || target_weight > 1 ||
      !std::isfinite(opacity) || opacity < 0 || opacity > 1)
    throw std::invalid_argument("Invalid weight-painting brush");
  auto out = weights;
  for (Eigen::Index i = 0; i < weights.rows(); ++i) {
    const double t = (positions.row(i).transpose() - center).norm() / radius;
    if (t >= 1 || locked(locks, i, column))
      continue;
    double available = 0, other = 0;
    int neighbors = 0;
    for (Eigen::Index j = 0; j < weights.cols(); ++j)
      if (!locked(locks, i, j)) {
        available += weights(i, j);
        if (j != column) {
          other += weights(i, j);
          ++neighbors;
        }
      }
    if (!neighbors)
      continue;
    const double alpha = opacity * (1 - t) * (1 - t) * (1 + 2 * t);
    const double painted =
        (1 - alpha) * weights(i, column) + alpha * std::min(available, target_weight);
    out(i, column) = S(painted);
    for (Eigen::Index j = 0; j < weights.cols(); ++j)
      if (j != column && !locked(locks, i, j))
        out(i, j) = S((available - painted) * (other > 0 ? weights(i, j) / other : 1. / neighbors));
  }
  return out;
}
template Weights<float> paint_skin_weights(const Matrix<float> &, const Weights<float> &, int,
                                           const Vec3<float> &, double, double, double,
                                           const SkinWeightLocks &);
template Weights<double> paint_skin_weights(const Matrix<double> &, const Weights<double> &, int,
                                            const Vec3<double> &, double, double, double,
                                            const SkinWeightLocks &);
template <class S>
Weights<S> smooth_skin_weights(const Matrix<S> &p, const Faces &f, const Weights<S> &w,
                               const SkinWeightSmoothingOptions &o) {
  const auto g = graph(p, f);
  check_weights(w, p.rows());
  check_locks(o.locks, w.rows(), w.cols());
  if (o.iterations < 0 || !std::isfinite(o.strength) || o.strength < 0 || o.strength > 1)
    throw std::invalid_argument("Invalid skin weight smoothing options");
  auto out = w;
  // Validate partial lock mass even when the iteration count is zero.
  auto checked = w;
  restore_locks(checked, w, o.locks);
  const S floor =
      g.diagonal > 0 ? std::max(g.diagonal * S(1e-6), std::numeric_limits<S>::min()) : S(1);
  for (int iteration = 0; iteration < o.iterations; ++iteration) {
    auto next = out;
    for (Eigen::Index i = 0; i < p.rows(); ++i) {
      if (g.edges[i].empty() || (!o.locks.vertices.empty() && o.locks.vertices[i]))
        continue;
      Eigen::Matrix<S, 1, Eigen::Dynamic> average =
          Eigen::Matrix<S, 1, Eigen::Dynamic>::Zero(w.cols());
      S total = 0;
      for (const auto &e : g.edges[i]) {
        const S a = floor / std::max(e.second, floor); // Bounded positive conductance.
        average += a * out.row(e.first);
        total += a;
      }
      next.row(i) = S(1 - o.strength) * out.row(i) + S(o.strength) * average / total;
    }
    restore_locks(next, w, o.locks);
    for (Eigen::Index i = 0; i < p.rows(); ++i)
      if (g.edges[i].empty())
        next.row(i) = w.row(i);
    out.swap(next);
  }
  return out;
}

template <class S>
SkinBindingT<S> automatic_skin_weights(const Matrix<S> &p, const Faces &f, const PoseT<S> &pose,
                                       const SkinBindingOptionsT<S> &o) {
  validate(pose);
  if (o.distance != SkinBindingDistance::SurfaceGraph &&
      o.distance != SkinBindingDistance::Euclidean)
    throw std::invalid_argument("Unknown skin binding distance");
  if (!std::isfinite(o.distance_power) || o.distance_power <= 0 ||
      !std::isfinite(o.relative_softening) || o.relative_softening <= 0)
    throw std::invalid_argument("Invalid automatic skin binding distance parameters");
  const Mat4<S> mesh_to_world = o.mesh_to_world.value_or(Mat4<S>::Identity());
  const Matrix<S> world = transformed(p, mesh_to_world);
  const auto g = graph(world, f);
  const auto globals = forward_kinematics(pose);
  SkinBindingT<S> result;
  result.joint_nodes = o.joints;
  if (result.joint_nodes.empty())
    for (int j = 0; j < static_cast<int>(pose.skeleton->size()); ++j)
      if (!pose.skeleton->joints()[j].end_site)
        result.joint_nodes.push_back(j);
  if (result.joint_nodes.empty())
    throw std::invalid_argument("No skin binding joints selected");
  std::set<int> unique;
  const auto nj = static_cast<Eigen::Index>(result.joint_nodes.size());
  result.weights.resize(p.rows(), nj);
  result.owner_vertices.assign(nj, 0);
  result.connected_components = g.count;
  result.isolated_vertices = g.isolated;
  std::vector<std::vector<int>> children(globals.size());
  for (int j = 0; j < static_cast<int>(globals.size()); ++j) {
    const int parent = pose.skeleton->joints()[j].parent;
    if (parent >= 0)
      children[parent].push_back(j);
  }
  Weights<S> euclidean(p.rows(), nj);
  for (Eigen::Index c = 0; c < nj; ++c) {
    const int j = result.joint_nodes[c];
    if (j < 0 || j >= static_cast<int>(globals.size()) || !unique.insert(j).second)
      throw std::invalid_argument("Invalid or repeated skin palette joint");
    check_transform(globals[j]);
    const Mat4<S> inverse = globals[j].inverse() * mesh_to_world;
    check_transform(inverse);
    result.inverse_bind.push_back(inverse);
    const Vec3<S> a = globals[j].template block<3, 1>(0, 3);
    for (Eigen::Index i = 0; i < p.rows(); ++i) {
      const Vec3<S> v = world.row(i).transpose();
      S d = (v - a).norm();
      for (int child : children[j])
        d = std::min(d,
                     segment_distance<S>(v, a, Vec3<S>(globals[child].template block<3, 1>(0, 3))));
      euclidean(i, c) = d;
    }
  }
  if (!euclidean.allFinite())
    throw std::invalid_argument("Bone distance exceeds scalar range");
  std::vector<int> owner(p.rows());
  result.nearest_bone_distance.resize(p.rows());
  for (Eigen::Index i = 0; i < p.rows(); ++i) {
    Eigen::Index index;
    result.nearest_bone_distance[i] = euclidean.row(i).minCoeff(&index);
    owner[i] = static_cast<int>(index);
    ++result.owner_vertices[index];
  }
  Weights<S> distances = euclidean;
  if (o.distance == SkinBindingDistance::SurfaceGraph) {
    for (Eigen::Index c = 0; c < nj; ++c) {
      using QueueItem = std::pair<S, int>;
      std::priority_queue<QueueItem, std::vector<QueueItem>, std::greater<QueueItem>> queue;
      std::vector<S> d(p.rows(), std::numeric_limits<S>::infinity());
      std::vector<bool> seeded(g.count, false);
      std::vector<int> closest(g.count, -1);
      for (int i = 0; i < p.rows(); ++i) {
        const int component = g.components[i];
        if (closest[component] < 0 || euclidean(i, c) < euclidean(closest[component], c))
          closest[component] = i;
        if (owner[i] == c) {
          d[i] = euclidean(i, c);
          queue.emplace(d[i], i);
          seeded[component] = true;
        }
      }
      for (std::size_t component = 0; component < g.count; ++component)
        if (!seeded[component]) {
          const int v = closest[component];
          d[v] = euclidean(v, c);
          queue.emplace(d[v], v);
          ++result.fallback_seeds;
        }
      while (!queue.empty()) {
        const auto top = queue.top();
        queue.pop();
        if (top.first != d[top.second])
          continue;
        for (const auto &e : g.edges[top.second]) {
          const S candidate = top.first + e.second;
          if (candidate < d[e.first]) {
            d[e.first] = candidate;
            queue.emplace(candidate, e.first);
          }
        }
      }
      for (int i = 0; i < p.rows(); ++i)
        distances(i, c) = d[i];
    }
  }
  // Degenerate point clouds use their bone distances as a scale; all-coincident
  // geometry/handles fall back to one unit and produce equal weights.
  const S scale = g.diagonal > 0 ? g.diagonal : std::max(S(1), euclidean.maxCoeff());
  const S softening = S(o.relative_softening) * scale;
  if (!std::isfinite(softening) || softening <= 0 || !distances.allFinite())
    throw std::invalid_argument("Skin binding distances or softening exceed scalar range");
  for (Eigen::Index i = 0; i < p.rows(); ++i) {
    const S nearest = distances.row(i).minCoeff();
    for (Eigen::Index j = 0; j < nj; ++j)
      result.weights(i, j) =
          S(std::pow((nearest + softening) / (distances(i, j) + softening), o.distance_power));
  }
  result.weights = normalize_weights(result.weights);
  SkinWeightSmoothingOptions smooth;
  smooth.iterations = o.smoothing_iterations;
  smooth.strength = o.smoothing_strength;
  result.weights = smooth_skin_weights(world, f, result.weights, smooth);
  if (o.max_influences)
    result.weights = prune_weights(result.weights, o.max_influences).weights;
  return result;
}

template <class S>
SkinnedMeshT<S> bind_skin(const SkinnedMeshT<S> &mesh, const PoseT<S> &pose,
                          const SkinBindingOptionsT<S> &options) {
  validate(pose);
  auto o = options;
  if (mesh.mesh_node < -1 || mesh.mesh_node >= static_cast<int>(pose.skeleton->size()))
    throw std::invalid_argument("Skin mesh node outside bind skeleton");
  if (!o.mesh_to_world)
    o.mesh_to_world = mesh.mesh_node < 0 ? Mat4<S>(Mat4<S>::Identity())
                                         : forward_kinematics(pose)[mesh.mesh_node];
  const auto binding = automatic_skin_weights(mesh.positions, mesh.triangles, pose, o);
  auto out = mesh;
  out.weights = binding.weights;
  out.joint_nodes = binding.joint_nodes;
  out.inverse_bind = binding.inverse_bind;
  if (out.mesh_node < 0)
    out.mesh_node = out.joint_nodes.front();
  validate(out, *pose.skeleton);
  return out;
}

template <class S>
SkinWeightTransferT<S> transfer_skin_weights(const Matrix<S> &source, const Faces &faces,
                                             const Weights<S> &weights, const Matrix<S> &target,
                                             const SkinWeightTransferOptionsT<S> &o,
                                             const Weights<S> &target_weights) {
  check_positions(target);
  check_weights(weights, source.rows());
  if (std::isnan(o.maximum_distance) || o.maximum_distance < 0)
    throw std::invalid_argument("Invalid skin transfer maximum distance");
  const Matrix<S> aligned = transformed(source, o.source_to_target);
  const CollisionSurfaceT<S> surface(aligned, faces);
  auto columns = o.columns;
  if (columns.empty()) {
    columns.resize(weights.cols());
    std::iota(columns.begin(), columns.end(), 0);
  }
  if (columns.size() != static_cast<std::size_t>(weights.cols()))
    throw std::invalid_argument("Skin transfer column map must cover source palette");
  std::size_t count = o.target_columns;
  for (int col : columns) {
    if (col < -1)
      throw std::invalid_argument("Invalid skin transfer palette map");
    if (!o.target_columns && col >= 0)
      count = std::max(count, static_cast<std::size_t>(col) + 1);
    if (o.target_columns && col >= static_cast<int>(count))
      throw std::invalid_argument("Skin transfer target column outside palette");
  }
  if (!count || count > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    throw std::invalid_argument("Skin transfer needs a nonempty target palette");
  const bool has_locks = !o.locks.vertices.empty() || o.locks.entries.size();
  if (target_weights.size())
    check_weights(target_weights, target.rows());
  if ((target_weights.size() && target_weights.cols() != static_cast<Eigen::Index>(count)) ||
      (has_locks && !target_weights.size()))
    throw std::invalid_argument("Skin transfer locks need matching target weights");
  check_locks(o.locks, target.rows(), count);
  SkinWeightTransferT<S> out;
  out.weights = Weights<S>::Zero(target.rows(), count);
  out.distances.resize(target.rows());
  out.discarded_mass.resize(target.rows());
  for (Eigen::Index i = 0; i < target.rows(); ++i) {
    const Vec3<S> point = target.row(i).transpose();
    const auto match = mesh_distance(surface, point);
    if (!match || match->distance > o.maximum_distance)
      throw std::invalid_argument(
          "Skin transfer target has no surface match within maximum_distance");
    out.source_landmarks.push_back(match->landmark);
    out.distances[i] = match->distance;
    Eigen::Matrix<S, 1, Eigen::Dynamic> row =
        Eigen::Matrix<S, 1, Eigen::Dynamic>::Zero(weights.cols());
    for (int k = 0; k < 3; ++k)
      row += S(match->landmark.barycentric[k]) * weights.row(faces(match->landmark.triangle, k));
    S dropped = 0;
    for (Eigen::Index j = 0; j < weights.cols(); ++j) {
      if (columns[j] < 0)
        dropped += row[j];
      else
        out.weights(i, columns[j]) += row[j];
    }
    out.discarded_mass[i] = dropped;
  }
  out.weights = normalize_weights(out.weights);
  if (has_locks)
    restore_locks(out.weights, target_weights, o.locks);
  return out;
}
#define INSTANTIATE(S)                                                                             \
  template Weights<S> smooth_skin_weights(const Matrix<S> &, const Faces &, const Weights<S> &,    \
                                          const SkinWeightSmoothingOptions &);                     \
  template SkinBindingT<S> automatic_skin_weights(                                                 \
      const Matrix<S> &, const Faces &, const PoseT<S> &, const SkinBindingOptionsT<S> &);         \
  template SkinnedMeshT<S> bind_skin(const SkinnedMeshT<S> &, const PoseT<S> &,                    \
                                     const SkinBindingOptionsT<S> &);                              \
  template SkinWeightTransferT<S> transfer_skin_weights(                                           \
      const Matrix<S> &, const Faces &, const Weights<S> &, const Matrix<S> &,                     \
      const SkinWeightTransferOptionsT<S> &, const Weights<S> &);
INSTANTIATE(float)
INSTANTIATE(double)
#undef INSTANTIATE
} // namespace anima
