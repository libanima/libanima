// SPDX-License-Identifier: MPL-2.0
#include "capsule_ray.h"
#include "closest_features.h"
#include "priority_ik_detail.h"
#include <algorithm>
#include <anima/kinematics.h>
#include <anima/mesh_collision.h>
#include <array>
#include <cmath>
#include <numeric>
#include <queue>
#include <set>
#include <tuple>

namespace anima {
bool MeshTopology::closed_oriented() const {
  return triangles && !degenerate_triangles && !boundary_edges && !nonmanifold_edges &&
         !inconsistent_edges;
}
namespace detail {
using CV = Eigen::Vector3d;
struct CollisionTriangle {
  std::array<CV, 3> p;
  std::array<int, 3> welded;
  CV normal, lo, hi;
  MeshLandmark material;
};
struct CollisionNode {
  CV lo, hi;
  std::size_t begin = 0, end = 0;
  int left = -1, right = -1;
};
template <class S> struct CollisionData {
  Matrix<S> vertices;
  Eigen::Matrix<int, Eigen::Dynamic, 3, Eigen::RowMajor> faces;
  std::vector<CollisionTriangle> triangles;
  std::vector<std::size_t> order;
  std::vector<CollisionNode> nodes;
  MeshTopology topology;
  int build(std::size_t begin, std::size_t end) {
    CollisionNode n;
    n.begin = begin;
    n.end = end;
    n.lo = triangles[order[begin]].lo;
    n.hi = triangles[order[begin]].hi;
    for (auto i = begin + 1; i < end; ++i) {
      n.lo = n.lo.cwiseMin(triangles[order[i]].lo);
      n.hi = n.hi.cwiseMax(triangles[order[i]].hi);
    }
    int index = int(nodes.size());
    nodes.push_back(n);
    if (end - begin > 8) {
      Eigen::Index axis;
      (n.hi - n.lo).maxCoeff(&axis);
      auto mid = begin + (end - begin) / 2;
      std::nth_element(order.begin() + begin, order.begin() + mid, order.begin() + end,
                       [&](auto a, auto b) {
                         double x = triangles[a].lo[axis] + triangles[a].hi[axis];
                         double y = triangles[b].lo[axis] + triangles[b].hi[axis];
                         return x == y ? a < b : x < y;
                       });
      int left = build(begin, mid), right = build(mid, end);
      nodes[index].left = left;
      nodes[index].right = right;
    }
    return index;
  }
  void finish(const std::vector<MeshLandmark> &materials) {
    if (vertices.cols() != 3 || faces.cols() != 3 || !vertices.allFinite() ||
        faces.rows() != Eigen::Index(materials.size()))
      throw std::invalid_argument("Invalid collision surface arrays");
    std::map<std::tuple<std::size_t, double, double, double>, int> weld;
    std::map<std::pair<int, int>, std::pair<int, int>> edges;
    for (int f = 0; f < faces.rows(); ++f) {
      CollisionTriangle t;
      t.material = materials[f];
      for (int k = 0; k < 3; ++k) {
        int v = faces(f, k);
        if (v < 0 || v >= vertices.rows())
          throw std::out_of_range("Collision vertex index");
        t.p[k] = vertices.row(v).template cast<double>();
        auto key = std::make_tuple(t.material.mesh, t.p[k].x(), t.p[k].y(), t.p[k].z());
        t.welded[k] = weld.emplace(key, int(weld.size())).first->second;
      }
      CV n = (t.p[1] - t.p[0]).cross(t.p[2] - t.p[0]);
      double scale = std::max({(t.p[1] - t.p[0]).squaredNorm(), (t.p[2] - t.p[0]).squaredNorm(),
                               (t.p[2] - t.p[1]).squaredNorm()});
      if (!std::isfinite(scale) || !n.allFinite() || !std::isfinite(n.norm()))
        throw std::invalid_argument("Collision geometry exceeds numeric range");
      if (scale == 0 || n.norm() <= 1e-12 * scale) {
        ++topology.degenerate_triangles;
        continue;
      }
      t.normal = n.normalized();
      t.lo = t.p[0].cwiseMin(t.p[1]).cwiseMin(t.p[2]);
      t.hi = t.p[0].cwiseMax(t.p[1]).cwiseMax(t.p[2]);
      for (int k = 0; k < 3; ++k) {
        int a = t.welded[k], b = t.welded[(k + 1) % 3];
        auto &e = edges[std::minmax(a, b)];
        ++e.first;
        e.second += (a < b ? 1 : -1);
      }
      triangles.push_back(t);
    }
    topology.triangles = triangles.size();
    for (const auto &e : edges) {
      if (e.second.first == 1)
        ++topology.boundary_edges;
      else if (e.second.first != 2)
        ++topology.nonmanifold_edges;
      else if (e.second.second != 0)
        ++topology.inconsistent_edges;
    }
    order.resize(triangles.size());
    std::iota(order.begin(), order.end(), 0);
    if (!order.empty())
      build(0, order.size());
  }
};
struct CollisionAccess {
  template <class S> static const CollisionData<S> &get(const CollisionSurfaceT<S> &s) {
    return *s.data_;
  }
  template <class S> static CollisionSurfaceT<S> make(std::shared_ptr<CollisionData<S>> d) {
    CollisionSurfaceT<S> s;
    s.data_ = std::move(d);
    return s;
  }
};
} // namespace detail
namespace {
using V = Eigen::Vector3d;
using Tri = detail::CollisionTriangle;
using Node = detail::CollisionNode;
using Access = detail::CollisionAccess;
V point(const Tri &t, const V &b) {
  return b[0] * t.p[0] + b[1] * t.p[1] + b[2] * t.p[2];
}
MeshLandmark landmark(const Tri &t, const V &b) {
  auto m = t.material;
  m.barycentric = b;
  return m;
}
V nearest_bary(const V &p, const Tri &t) {
  return detail::triangle_weights(p, t.p);
}
// Ray/triangle plane intersection with barycentric inclusion. Parameter is in units
// of the supplied direction; edge callers use the complete edge vector.
bool ray_triangle(const V &o, const V &d, const Tri &t, double &u, V &bary) {
  double den = t.normal.dot(d);
  if (std::abs(den) <= 1e-13 * d.norm())
    return false;
  u = t.normal.dot(t.p[0] - o) / den;
  V p = o + u * d, a = t.p[1] - t.p[0], b = t.p[2] - t.p[0], w = p - t.p[0];
  double aa = a.squaredNorm(), ab = a.dot(b), bb = b.squaredNorm(), det = a.cross(b).squaredNorm();
  double y = (bb * a.dot(w) - ab * b.dot(w)) / det, z = (aa * b.dot(w) - ab * a.dot(w)) / det;
  bary = V(1 - y - z, y, z);
  if (bary.minCoeff() < -1e-11)
    return false;
  bary = bary.cwiseMax(0.);
  bary /= bary.sum();
  return true;
}
double box_distance(const Node &a, const Node &b) {
  return (a.lo - b.hi).cwiseMax(b.lo - a.hi).cwiseMax(0.).squaredNorm();
}
double point_box(const V &p, const Node &n) {
  return (n.lo - p).cwiseMax(p - n.hi).cwiseMax(0.).squaredNorm();
}
bool ray_box(const V &p, const V &d, const Node &n) {
  double lo = 0, hi = std::numeric_limits<double>::infinity();
  for (int k = 0; k < 3; ++k) {
    if (std::abs(d[k]) < 1e-15) {
      if (p[k] < n.lo[k] || p[k] > n.hi[k])
        return false;
    } else {
      double a = (n.lo[k] - p[k]) / d[k], b = (n.hi[k] - p[k]) / d[k];
      if (a > b)
        std::swap(a, b);
      lo = std::max(lo, a);
      hi = std::min(hi, b);
      if (lo > hi)
        return false;
    }
  }
  return true;
}
template <class S> double winding(const detail::CollisionData<S> &d, const V &p) {
  if (d.nodes.empty() || point_box(p, d.nodes[0]) > 0)
    return 0;
  const std::array<V, 3> directions = {V(1, .371, .529).normalized(), V(.293, 1, .817).normalized(),
                                       V(.619, .217, 1).normalized()};
  for (const V &ray : directions) {
    bool ambiguous = false;
    int count = 0;
    std::vector<int> todo{0};
    while (!todo.empty() && !ambiguous) {
      int id = todo.back();
      todo.pop_back();
      const auto &n = d.nodes[id];
      if (!ray_box(p, ray, n))
        continue;
      if (n.left >= 0) {
        todo.push_back(n.left);
        todo.push_back(n.right);
        continue;
      }
      for (auto i = n.begin; i < n.end; ++i) {
        const auto &t = d.triangles[d.order[i]];
        double u;
        V bary;
        if (ray_triangle(p, ray, t, u, bary) && u > 0) {
          if (bary.minCoeff() < 1e-9) {
            ambiguous = true;
            break;
          }
          count += t.normal.dot(ray) > 0 ? 1 : -1;
        }
      }
    }
    if (!ambiguous)
      return double(count);
  }
  // Oriented solid-angle sum is the fallback for rays through mesh edges/vertices.
  double sum = 0;
  for (const auto &t : d.triangles) {
    V a = (t.p[0] - p).normalized(), b = (t.p[1] - p).normalized(), c = (t.p[2] - p).normalized();
    sum += 2 * std::atan2(a.dot(b.cross(c)), 1 + a.dot(b) + b.dot(c) + c.dot(a));
  }
  return sum / (4 * std::acos(-1.));
}
struct Near {
  std::size_t face = 0;
  V bary = V::Zero();
  double squared = std::numeric_limits<double>::infinity();
};
template <class S> Near nearest(const detail::CollisionData<S> &d, const V &p) {
  Near out;
  if (d.nodes.empty())
    return out;
  std::priority_queue<std::pair<double, int>, std::vector<std::pair<double, int>>,
                      std::greater<std::pair<double, int>>>
      q;
  q.push({point_box(p, d.nodes[0]), 0});
  while (!q.empty()) {
    auto entry = q.top();
    q.pop();
    if (entry.first > out.squared)
      break;
    const auto &n = d.nodes[entry.second];
    if (n.left >= 0) {
      q.push({point_box(p, d.nodes[n.left]), n.left});
      q.push({point_box(p, d.nodes[n.right]), n.right});
      continue;
    }
    for (auto i = n.begin; i < n.end; ++i) {
      auto f = d.order[i];
      const auto &t = d.triangles[f];
      V b = nearest_bary(p, t);
      double ds = (point(t, b) - p).squaredNorm();
      if (ds < out.squared || (ds == out.squared && f < out.face)) {
        out = {f, b, ds};
      }
    }
  }
  return out;
}
using detail::segment_pair;
struct PairNear {
  V first = V::Zero(), second = V::Zero();
  double squared = std::numeric_limits<double>::infinity();
};
PairNear triangle_pair(const Tri &a, const Tri &b) {
  PairNear out;
  auto consider = [&](V x, V y) {
    double ds = (point(a, x) - point(b, y)).squaredNorm();
    if (ds < out.squared)
      out = {x, y, ds};
  };
  for (int i = 0; i < 3; ++i) {
    V x = V::Unit(i);
    consider(x, nearest_bary(a.p[i], b));
    consider(nearest_bary(b.p[i], a), x);
    double u;
    V hit;
    if (ray_triangle(a.p[i], V(a.p[(i + 1) % 3] - a.p[i]), b, u, hit) && u >= 0 && u <= 1) {
      V edge = V::Zero();
      edge[i] = 1 - u;
      edge[(i + 1) % 3] = u;
      consider(edge, hit);
    }
    if (ray_triangle(b.p[i], V(b.p[(i + 1) % 3] - b.p[i]), a, u, hit) && u >= 0 && u <= 1) {
      V edge = V::Zero();
      edge[i] = 1 - u;
      edge[(i + 1) % 3] = u;
      consider(hit, edge);
    }
    for (int j = 0; j < 3; ++j) {
      double s, t;
      segment_pair(a.p[i], a.p[(i + 1) % 3], b.p[j], b.p[(j + 1) % 3], s, t);
      V x = V::Zero(), y = V::Zero();
      x[i] = 1 - s;
      x[(i + 1) % 3] = s;
      y[j] = 1 - t;
      y[(j + 1) % 3] = t;
      consider(x, y);
    }
  }
  return out;
}
void validate_options(const MeshCollisionOptions &o) {
  if (!std::isfinite(o.clearance) || o.clearance < 0 || !std::isfinite(o.tolerance) ||
      o.tolerance <= 0 || !o.max_pairs || !o.max_witnesses)
    throw std::invalid_argument("Invalid mesh collision options");
}
} // namespace

template <class S>
CollisionSurfaceT<S>::CollisionSurfaceT() : data_(std::make_shared<detail::CollisionData<S>>()) {
  auto d = std::make_shared<detail::CollisionData<S>>();
  d->vertices.resize(0, 3);
  d->faces.resize(0, 3);
  data_ = d;
}
template <class S>
CollisionSurfaceT<S>::CollisionSurfaceT(
    const Matrix<S> &v, const Eigen::Matrix<int, Eigen::Dynamic, 3, Eigen::RowMajor> &f) {
  auto d = std::make_shared<detail::CollisionData<S>>();
  d->vertices = v;
  d->faces = f;
  std::vector<MeshLandmark> lm;
  for (int i = 0; i < f.rows(); ++i)
    lm.push_back({0, i, V(1, 0, 0)});
  d->finish(lm);
  data_ = d;
}
template <class S>
CollisionSurfaceT<S>::CollisionSurfaceT(
    const Matrix<S> &v, const Eigen::Matrix<int, Eigen::Dynamic, 3, Eigen::RowMajor> &f,
    const std::vector<MeshLandmark> &materials) {
  for (const auto &m : materials)
    if (m.triangle < 0)
      throw std::invalid_argument("Invalid collision material triangle");
  auto d = std::make_shared<detail::CollisionData<S>>();
  d->vertices = v;
  d->faces = f;
  d->finish(materials);
  data_ = std::move(d);
}
template <class S> const MeshTopology &CollisionSurfaceT<S>::topology() const {
  return data_->topology;
}
template <class S> const Matrix<S> &CollisionSurfaceT<S>::positions() const {
  return data_->vertices;
}
template <class S>
const Eigen::Matrix<int, Eigen::Dynamic, 3, Eigen::RowMajor> &
CollisionSurfaceT<S>::triangles() const {
  return data_->faces;
}
template <class S>
CollisionSurfaceT<S> collision_surface(const CharacterT<S> &c, const PoseT<S> &p,
                                       const std::vector<std::size_t> &selection) {
  validate(c);
  validate(p);
  if (!compatible(*c.skeleton, *p.skeleton))
    throw std::invalid_argument("Collision pose skeleton mismatch");
  auto meshes = selection;
  if (meshes.empty()) {
    meshes.resize(c.meshes.size());
    std::iota(meshes.begin(), meshes.end(), 0);
  }
  std::set<std::size_t> seen;
  auto d = std::make_shared<detail::CollisionData<S>>();
  std::vector<MeshLandmark> lm;
  d->vertices.resize(0, 3);
  d->faces.resize(0, 3);
  for (auto m : meshes) {
    if (m >= c.meshes.size() || !seen.insert(m).second)
      throw std::invalid_argument("Invalid collision mesh selection");
    const auto &mesh = c.meshes[m];
    auto world = deform_mesh(mesh, p).positions;
    int offset = int(d->vertices.rows()), f = int(d->faces.rows());
    if (world.rows() > std::numeric_limits<int>::max() - offset ||
        mesh.triangles.rows() > std::numeric_limits<int>::max() - f)
      throw std::length_error("Collision geometry count overflow");
    d->vertices.conservativeResize(offset + world.rows(), 3);
    d->vertices.bottomRows(world.rows()) = world;
    d->faces.conservativeResize(f + mesh.triangles.rows(), 3);
    d->faces.bottomRows(mesh.triangles.rows()) = (mesh.triangles.array() + offset).matrix();
    for (int k = 0; k < mesh.triangles.rows(); ++k)
      lm.push_back({m, k, V(1, 0, 0)});
  }
  d->finish(lm);
  return Access::make(d);
}
template <class S>
std::optional<MeshRayHitT<S>> raycast(const CollisionSurfaceT<S> &surface, const Vec3<S> &origin,
                                      const Vec3<S> &direction, double max_distance) {
  if (!origin.allFinite() || !direction.allFinite() || !std::isfinite(direction.norm()) ||
      direction.norm() < S(1e-12) || !std::isfinite(max_distance) || max_distance < 0)
    throw std::invalid_argument("Invalid mesh ray");
  const auto &data = Access::get(surface);
  if (data.nodes.empty())
    return {};
  V o = origin.template cast<double>(), d = direction.template cast<double>().normalized();
  std::vector<int> stack{0};
  std::optional<MeshRayHitT<S>> result;
  double best = max_distance;
  std::size_t best_index = data.triangles.size();
  while (!stack.empty()) {
    int i = stack.back();
    stack.pop_back();
    const auto &node = data.nodes[i];
    if (!ray_box(o, d, node) || point_box(o, node) > best * best)
      continue;
    if (node.left >= 0) {
      stack.push_back(node.right);
      stack.push_back(node.left);
      continue;
    }
    for (std::size_t k = node.begin; k < node.end; ++k) {
      auto index = data.order[k];
      const auto &triangle = data.triangles[index];
      double distance;
      V bary;
      if (!ray_triangle(o, d, triangle, distance, bary) || distance < 0 || distance > best ||
          (distance == best && index >= best_index))
        continue;
      best = distance;
      best_index = index;
      MeshRayHitT<S> hit;
      hit.landmark = landmark(triangle, bary);
      hit.point = point(triangle, bary).template cast<S>();
      hit.normal = triangle.normal.template cast<S>();
      hit.distance = S(distance);
      result = hit;
    }
  }
  return result;
}
template <class S>
std::optional<MeshRayHitT<S>> sphere_cast(const CollisionSurfaceT<S> &surface,
                                          const Vec3<S> &origin, const Vec3<S> &direction,
                                          double limit, double radius) {
  if (!origin.allFinite() || !direction.allFinite() || !std::isfinite(limit) || limit < 0 ||
      !std::isfinite(radius) || radius < 0 || !(direction.stableNorm() > 0))
    throw std::invalid_argument("Invalid swept sphere");
  const auto &data = Access::get(surface);
  if (data.nodes.empty())
    return {};
  const V o = origin.template cast<double>(), d = direction.template cast<double>().normalized();
  std::optional<MeshRayHitT<S>> hit;
  double best = limit;
  std::size_t first = data.triangles.size();
  std::vector<int> stack{0};
  while (!stack.empty()) {
    const auto &node = data.nodes[stack.back()];
    stack.pop_back();
    auto bounds = node;
    bounds.lo.array() -= radius;
    bounds.hi.array() += radius;
    if (!ray_box(o, d, bounds) || point_box(o, bounds) > best * best)
      continue;
    if (node.left >= 0) {
      stack.push_back(node.left);
      stack.push_back(node.right);
      continue;
    }
    for (std::size_t k = node.begin; k < node.end; ++k) {
      const auto id = data.order[k];
      const auto &tri = data.triangles[id];
      auto accept = [&](double at, const V &n, const V &bary) {
        if (at < 0 || at > best || (at == best && id >= first))
          return;
        first = id;
        best = at;
        hit = MeshRayHitT<S>{landmark(tri, bary), point(tri, bary).template cast<S>(),
                             n.template cast<S>(), S(at)};
      };
      const V n = tri.normal.dot(d) <= 0 ? tri.normal : -tri.normal;
      double at;
      V bary;
      if (ray_triangle(o - radius * n, d, tri, at, bary))
        accept(at, n, bary);
      if (radius > 0)
        for (int i = 0; i < 3; ++i) {
          auto edge = detail::capsule_ray(tri.p[i], tri.p[(i + 1) % 3], radius, o, d, best, true);
          if (edge) {
            const V p = o + edge->distance * d - radius * edge->normal;
            accept(edge->distance, edge->normal, detail::triangle_weights(p, tri.p));
          }
        }
    }
  }
  return hit;
}
template std::optional<MeshRayHitT<float>> sphere_cast(const CollisionSurfaceT<float> &,
                                                       const Vec3<float> &, const Vec3<float> &,
                                                       double, double);
template std::optional<MeshRayHitT<double>> sphere_cast(const CollisionSurfaceT<double> &,
                                                        const Vec3<double> &, const Vec3<double> &,
                                                        double, double);
template <class S>
std::optional<MeshDistanceT<S>> mesh_distance(const CollisionSurfaceT<S> &surface,
                                              const Vec3<S> &point_, double tolerance) {
  if (!point_.allFinite() || !std::isfinite(tolerance) || tolerance <= 0)
    throw std::invalid_argument("Invalid mesh distance query");
  const auto &d = Access::get(surface);
  if (d.nodes.empty())
    return {};
  V p = point_.template cast<double>();
  auto near = nearest(d, p);
  if (!std::isfinite(near.squared))
    throw std::invalid_argument("Collision query exceeds numeric range");
  const auto &tri = d.triangles[near.face];
  V q = point(tri, near.bary);
  MeshDistanceT<S> out;
  out.landmark = landmark(tri, near.bary);
  out.point = q.template cast<S>();
  out.distance = S(std::sqrt(near.squared));
  if (out.distance <= tolerance) {
    out.location = MeshPointLocation::Boundary;
    out.normal = tri.normal.template cast<S>();
    if (d.topology.closed_oriented()) {
      out.signed_distance = 0;
      if (std::abs(winding(d, V(q + 10 * tolerance * tri.normal))) > .5)
        out.normal = -out.normal;
    }
  } else {
    bool inside = d.topology.closed_oriented() && std::abs(winding(d, p)) > .5;
    out.normal = ((inside ? q - p : p - q).normalized()).template cast<S>();
    if (d.topology.closed_oriented()) {
      out.location = inside ? MeshPointLocation::Inside : MeshPointLocation::Outside;
      out.signed_distance = inside ? -out.distance : out.distance;
    }
  }
  return out;
}
template <class S> bool MeshCollisionReportT<S>::has_intersections() const {
  return !penetrations.empty() ||
         std::any_of(pairs.begin(), pairs.end(), [](const auto &p) { return p.touching; });
}
namespace {
template <class S>
MeshCollisionReportT<S> query(const CollisionSurfaceT<S> &aa, const CollisionSurfaceT<S> &bb,
                              const MeshCollisionOptions &o, bool self) {
  validate_options(o);
  const auto &a = Access::get(aa);
  const auto &b = Access::get(bb);
  MeshCollisionReportT<S> out;
  out.first_volume_tested = !self && o.containment && a.topology.closed_oriented();
  out.second_volume_tested = !self && o.containment && b.topology.closed_oriented();
  std::set<std::pair<std::size_t, std::size_t>> excluded;
  for (auto p : o.ignored_mesh_pairs)
    excluded.insert(std::minmax(p.first, p.second));
  if (!self && !excluded.empty())
    throw std::invalid_argument("Mesh-pair exclusions apply to self queries only");
  if (a.nodes.empty() || b.nodes.empty())
    return out;
  double radius = std::max(o.clearance, o.tolerance);
  std::vector<std::pair<int, int>> todo{{0, 0}};
  using Edge = std::pair<std::size_t, int>;
  std::array<std::map<Edge, std::vector<double>>, 2> cuts;
  while (!todo.empty()) {
    auto ids = todo.back();
    todo.pop_back();
    const auto &x = a.nodes[ids.first], &y = b.nodes[ids.second];
    if (box_distance(x, y) > radius * radius)
      continue;
    if (x.left >= 0) {
      todo.push_back({x.left, ids.second});
      todo.push_back({x.right, ids.second});
      continue;
    }
    if (y.left >= 0) {
      todo.push_back({ids.first, y.left});
      todo.push_back({ids.first, y.right});
      continue;
    }
    for (auto i = x.begin; i < x.end; ++i)
      for (auto j = y.begin; j < y.end; ++j) {
        auto fi = a.order[i], fj = b.order[j];
        const auto &ta = a.triangles[fi], &tb = b.triangles[fj];
        if (self) {
          if (fi >= fj)
            continue;
          if (excluded.count(std::minmax(ta.material.mesh, tb.material.mesh)))
            continue;
          bool adjacent = false;
          for (int u : ta.welded)
            for (int v : tb.welded)
              adjacent |= u == v;
          if (o.exclude_adjacent && adjacent)
            continue;
        }
        Node at, bt;
        at.lo = ta.lo;
        at.hi = ta.hi;
        bt.lo = tb.lo;
        bt.hi = tb.hi;
        if (box_distance(at, bt) > radius * radius)
          continue;
        ++out.triangle_tests;
        auto near = triangle_pair(ta, tb);
        if (near.squared > radius * radius)
          continue;
        if (out.pairs.size() >= o.max_pairs)
          throw std::length_error("Mesh collision pair budget exceeded");
        MeshPairT<S> pair;
        pair.first = landmark(ta, near.first);
        pair.second = landmark(tb, near.second);
        pair.first_position = point(ta, near.first).template cast<S>();
        pair.second_position = point(tb, near.second).template cast<S>();
        pair.distance = S(std::sqrt(near.squared));
        pair.touching = pair.distance <= o.tolerance;
        out.pairs.push_back(pair);
        if (!self && pair.touching && o.containment) {
          for (int side = 0; side < 2; ++side) {
            const auto &t = side ? tb : ta, &other = side ? ta : tb;
            for (int k = 0; k < 3; ++k) {
              double u;
              V bary;
              if (ray_triangle(t.p[k], V(t.p[(k + 1) % 3] - t.p[k]), other, u, bary) && u > 0 &&
                  u < 1)
                cuts[side][{side ? fj : fi, k}].push_back(u);
            }
          }
        }
      }
  }
  if (self || !o.containment)
    return out;
  for (int side = 0; side < 2; ++side) {
    const auto &source = side ? b : a;
    const auto &other = side ? aa : bb;
    if (!other.topology().closed_oriented())
      continue;
    auto witness = [&](const Tri &t, const V &bary) {
      V p = point(t, bary);
      auto hit = mesh_distance(other, Vec3<S>(p.template cast<S>()), o.tolerance);
      if (!hit || hit->location != MeshPointLocation::Inside)
        return;
      if (out.penetrations.size() >= o.max_witnesses)
        throw std::length_error("Mesh penetration witness budget exceeded");
      MeshWitnessT<S> w;
      w.first_inside_second = side == 0;
      w.point = landmark(t, bary);
      w.boundary = hit->landmark;
      w.position = p.template cast<S>();
      w.boundary_position = hit->point;
      w.outward = hit->normal;
      w.depth = hit->distance;
      out.deepest_witness = std::max(out.deepest_witness, w.depth);
      out.penetrations.push_back(w);
    };
    std::set<int> seen;
    for (const auto &t : source.triangles)
      for (int k = 0; k < 3; ++k)
        if (seen.insert(t.welded[k]).second)
          witness(t, V::Unit(k));
    for (auto &entry : cuts[side]) {
      auto &v = entry.second;
      v.push_back(0);
      v.push_back(1);
      std::sort(v.begin(), v.end());
      v.erase(std::unique(v.begin(), v.end(),
                          [](double x, double y) { return std::abs(x - y) < 1e-10; }),
              v.end());
      for (std::size_t i = 1; i < v.size(); ++i) {
        double u = (v[i - 1] + v[i]) * .5;
        V bary = V::Zero();
        int k = entry.first.second;
        bary[k] = 1 - u;
        bary[(k + 1) % 3] = u;
        witness(source.triangles[entry.first.first], bary);
      }
    }
  }
  return out;
}
} // namespace
template <class S>
MeshCollisionReportT<S> mesh_collisions(const CollisionSurfaceT<S> &a,
                                        const CollisionSurfaceT<S> &b,
                                        const MeshCollisionOptions &o) {
  return query(a, b, o, false);
}
template <class S>
MeshCollisionReportT<S> self_mesh_collisions(const CollisionSurfaceT<S> &a,
                                             const MeshCollisionOptions &o) {
  return query(a, a, o, true);
}

namespace {
template <class S>
std::pair<double, double> merit(const std::vector<MeshCollisionReportT<S>> &reports,
                                double clearance, double tolerance) {
  double maximum = 0, sum = 0;
  const double goal = std::max(clearance, 4 * tolerance);
  for (const auto &r : reports) {
    for (const auto &w : r.penetrations) {
      double v = goal + double(w.depth);
      maximum = std::max(maximum, v);
      sum += v * v;
    }
    for (const auto &p : r.pairs) {
      double v = std::max(0., goal - double(p.distance));
      maximum = std::max(maximum, v);
      sum += v * v;
    }
  }
  return {maximum, sum};
}
template <class S>
bool clear(const std::vector<MeshCollisionReportT<S>> &reports, double clearance,
           double tolerance) {
  for (const auto &r : reports) {
    if (r.has_intersections())
      return false;
    for (const auto &p : r.pairs)
      if (p.distance < clearance - tolerance)
        return false;
  }
  return true;
}
} // namespace
template <class S>
MeshCorrectionT<S> correct_mesh_collisions(const CharacterT<S> &c, const PoseT<S> &input,
                                           const std::vector<CollisionSurfaceT<S>> &obstacles,
                                           const std::vector<IKPriorityT<S>> &preserve,
                                           const MeshCorrectionOptions &o) {
  validate(c);
  validate(input);
  validate_options(o.collision);
  if (!compatible(*c.skeleton, *input.skeleton) || o.max_iterations < 1 || o.max_constraints < 1 ||
      o.max_escape_attempts < 0 || !o.collision.containment ||
      !o.collision.ignored_mesh_pairs.empty())
    throw std::invalid_argument("Invalid mesh correction request");
  for (const auto &obstacle : obstacles)
    if (!obstacle.topology().closed_oriented())
      throw std::invalid_argument("Mesh correction needs closed consistently oriented obstacles");
  auto solver = o.solver;
  if (solver.active_joints.empty())
    for (int j : input.skeleton->traversal())
      if (input.skeleton->joints()[j].parent >= 0 && !input.skeleton->joints()[j].end_site)
        solver.active_joints.push_back(j);
  if (solver.active_joints.empty())
    throw std::invalid_argument("Mesh correction requires active rotational joints");
  auto active = detail::check_request(input, preserve, solver);
  auto initial = solve_ik_prioritized(input, preserve, solver);
  MeshCorrectionT<S> out;
  out.pose = initial.pose;
  auto measure = [&](const PoseT<S> &p) {
    auto s = collision_surface(c, p, o.meshes);
    std::vector<MeshCollisionReportT<S>> r;
    for (const auto &obstacle : obstacles)
      r.push_back(mesh_collisions(s, obstacle, o.collision));
    return r;
  };
  out.before = measure(input);
  out.after = measure(out.pose);
  const auto initialized_pose = out.pose;
  const auto initialized_reports = out.after;
  std::vector<std::vector<double>> bounds;
  for (const auto &level : preserve) {
    auto task = detail::linearize(out.pose, level, active, solver);
    auto b = task.residuals;
    for (std::size_t i = 0; i < b.size(); ++i)
      b[i] = std::max(b[i], task.tolerances[i]);
    bounds.push_back(b);
  }
  auto protected_pose = [&](const PoseT<S> &p) {
    for (std::size_t k = 0; k < preserve.size(); ++k) {
      auto t = detail::linearize(p, preserve[k], active, solver);
      for (std::size_t i = 0; i < t.residuals.size(); ++i)
        if (t.residuals[i] >
            bounds[k][i] + 32 * std::numeric_limits<S>::epsilon() * std::max(1., bounds[k][i]))
          return false;
    }
    return true;
  };
  // The local IK stage may stop within its position tolerance. Pad only the
  // temporary planes; final full-surface checks use the requested clearance.
  const double goal =
      std::max(o.collision.clearance, 4 * o.collision.tolerance) + solver.position_tolerance;
  for (int iteration = 0; iteration < o.max_iterations; ++iteration) {
    if (clear(out.after, o.collision.clearance, o.collision.tolerance))
      break;
    struct Request {
      MeshLandmark material;
      Vec3<S> normal, point;
      double violation;
    };
    std::vector<Request> requests;
    for (std::size_t k = 0; k < out.after.size(); ++k) {
      const auto &r = out.after[k];
      for (const auto &w : r.penetrations) {
        if (w.first_inside_second)
          requests.push_back({w.point, w.outward, w.boundary_position, goal + w.depth});
        else
          requests.push_back({w.boundary, -w.outward, w.position, goal + w.depth});
      }
      // Crossing-face normals can oppose the escape direction at the entry/exit
      // edges. Resolve interior witnesses first; add proximity planes once that
      // obstacle has no interior witnesses. Every step still checks all triangles.
      if (r.penetrations.empty())
        for (const auto &p : r.pairs) {
          auto h = mesh_distance(obstacles[k], p.first_position, o.collision.tolerance);
          if (!h)
            continue;
          requests.push_back(
              {p.first, h->normal, h->point,
               std::max(0., goal - double(h->signed_distance.value_or(h->distance)))});
        }
    }
    std::stable_sort(requests.begin(), requests.end(),
                     [](const auto &a, const auto &b) { return a.violation > b.violation; });
    IKPriorityT<S> separation;
    for (const auto &r : requests) {
      if (r.violation <= 0)
        continue;
      if (separation.separations.size() >= o.max_constraints)
        break;
      PlaneT<S> plane;
      plane.normal = r.normal;
      plane.offset = r.normal.dot(r.point);
      separation.separations.push_back({bind_landmark(c, out.pose, SurfaceLandmarkT<S>(r.material)),
                                        GeometryT<S>(plane), S(goal), S(1)});
    }
    if (separation.separations.empty())
      break;
    auto levels = preserve;
    levels.push_back(separation);
    auto solved = solve_ik_prioritized(out.pose, levels, solver);
    auto old = merit(out.after, o.collision.clearance, o.collision.tolerance);
    bool accepted = false;
    for (int trial = 0; trial < 12; ++trial) {
      S fraction = std::ldexp(S(1), -trial);
      auto p = out.pose;
      for (int j : active)
        p.local[j].rotation = normalized<S>(
            out.pose.local[j].rotation.slerp(fraction, solved.pose.local[j].rotation));
      if (!solver.limits.empty())
        p = enforce_joint_limits(p, solver.limits);
      if (!protected_pose(p))
        continue;
      auto next = measure(p);
      auto score = merit(next, o.collision.clearance, o.collision.tolerance);
      if (clear(next, o.collision.clearance, o.collision.tolerance) ||
          score.first < old.first - 1e-10 * std::max(1., old.first) ||
          (score.first <= old.first + 1e-12 && score.second < old.second * (1 - 1e-8))) {
        out.pose = std::move(p);
        out.after = std::move(next);
        ++out.iterations;
        accepted = true;
        break;
      }
    }
    if (!accepted)
      break;
  }
  bool exhausted = out.iterations == o.max_iterations;
  if (o.max_escape_attempts > 0 &&
      !clear(initialized_reports, o.collision.clearance, o.collision.tolerance)) {
    struct Escape {
      std::size_t obstacle;
      Vec3<S> normal;
      S offset;
      double displacement;
    };
    std::vector<std::vector<SkinPointT<S>>> patches(obstacles.size());
    std::vector<std::vector<Vec3<S>>> patch_positions(obstacles.size());
    std::vector<Escape> escapes;
    // A nearest-face request can push opposite sides of a contact patch in
    // opposite directions. Generate alternative, coherent half-spaces from
    // nearby obstacle faces, including both orientations for reversed shells.
    for (std::size_t k = 0; k < obstacles.size(); ++k) {
      const auto &report = initialized_reports[k];
      if (clear(std::vector<MeshCollisionReportT<S>>{report}, o.collision.clearance,
                o.collision.tolerance))
        continue;
      std::set<std::pair<std::size_t, int>> faces;
      for (const auto &w : report.penetrations) {
        const auto &material = w.first_inside_second ? w.point : w.boundary;
        patches[k].push_back(bind_landmark(c, initialized_pose, SurfaceLandmarkT<S>(material)));
        const auto &face = w.first_inside_second ? w.boundary : w.point;
        faces.insert({face.mesh, face.triangle});
      }
      for (const auto &pair : report.pairs) {
        if (report.penetrations.empty())
          patches[k].push_back(bind_landmark(c, initialized_pose, SurfaceLandmarkT<S>(pair.first)));
        faces.insert({pair.second.mesh, pair.second.triangle});
      }
      if (patches[k].empty())
        continue;
      for (const auto &point : patches[k])
        patch_positions[k].push_back(skin_point(initialized_pose, point));
      std::vector<Vec3<S>> directions;
      const auto &data = Access::get(obstacles[k]);
      for (const auto &face : data.triangles) {
        if (!faces.count({face.material.mesh, face.material.triangle}))
          continue;
        for (int sign : {-1, 1}) {
          Vec3<S> normal = S(sign) * face.normal.template cast<S>();
          bool duplicate = false;
          for (const auto &previous : directions)
            duplicate |= normal.dot(previous) > S(.98);
          if (!duplicate && directions.size() < 2 * std::size_t(o.max_escape_attempts))
            directions.push_back(normal);
        }
      }
      for (const auto &normal : directions) {
        S offset = (obstacles[k].positions() * normal).maxCoeff();
        double displacement = 0;
        for (const auto &point : patch_positions[k])
          displacement = std::max(displacement, double(offset - normal.dot(point)) + goal);
        escapes.push_back({k, normal, offset, displacement});
      }
    }
    std::stable_sort(escapes.begin(), escapes.end(),
                     [](const auto &a, const auto &b) { return a.displacement < b.displacement; });
    auto rotation_cost = [&](const PoseT<S> &pose) {
      double cost = 0;
      for (int j : active)
        cost += double(rotation_log(normalized<S>(initialized_pose.local[j].rotation.conjugate() *
                                                  pose.local[j].rotation))
                           .squaredNorm());
      return cost;
    };
    IKPriorityT<S> posture;
    for (const auto &local : initialized_pose.local)
      posture.reference_rotations.push_back(local.rotation);
    for (const auto &escape : escapes) {
      if (out.escape_attempts >= o.max_escape_attempts)
        break;
      ++out.escape_attempts;
      PlaneT<S> plane;
      plane.normal = escape.normal;
      plane.offset = escape.offset;
      std::vector<std::pair<S, std::size_t>> points;
      const auto &positions = patch_positions[escape.obstacle];
      for (std::size_t i = 0; i < positions.size(); ++i)
        points.push_back({plane.normal.dot(positions[i]), i});
      std::stable_sort(points.begin(), points.end(),
                       [](const auto &a, const auto &b) { return a.first < b.first; });
      IKPriorityT<S> separation;
      for (const auto &point : points) {
        if (separation.separations.size() >= o.max_constraints)
          break;
        separation.separations.push_back(
            {patches[escape.obstacle][point.second], GeometryT<S>(plane), S(goal), S(1)});
      }
      auto levels = preserve;
      levels.push_back(separation);
      levels.push_back(posture);
      auto candidate = solve_ik_prioritized(initialized_pose, levels, solver).pose;
      if (!protected_pose(candidate))
        continue;
      auto reports = measure(candidate);
      int steps = 1;
      bool candidate_exhausted = false;
      if (!clear(reports, o.collision.clearance, o.collision.tolerance)) {
        auto local_options = o;
        local_options.max_escape_attempts = 0;
        auto refined = correct_mesh_collisions(c, candidate, obstacles, preserve, local_options);
        candidate = std::move(refined.pose);
        reports = std::move(refined.after);
        steps += refined.iterations;
        candidate_exhausted = refined.status == SolverStatus::IterationLimit;
      }
      if (!protected_pose(candidate))
        continue;
      const bool candidate_clear = clear(reports, o.collision.clearance, o.collision.tolerance);
      const bool current_clear = clear(out.after, o.collision.clearance, o.collision.tolerance);
      const bool better =
          candidate_clear ? (!current_clear || rotation_cost(candidate) < rotation_cost(out.pose))
                          : (!current_clear &&
                             merit(reports, o.collision.clearance, o.collision.tolerance) <
                                 merit(out.after, o.collision.clearance, o.collision.tolerance));
      if (better) {
        out.pose = std::move(candidate);
        out.after = std::move(reports);
        out.iterations = steps;
        exhausted = candidate_exhausted;
      }
    }
  }
  bool preserved = true;
  for (const auto &level : preserve) {
    auto t = detail::linearize(out.pose, level, active, solver);
    preserved &= t.report.satisfied;
    out.preserved.push_back(t.report);
  }
  out.collision_free = clear(out.after, o.collision.clearance, o.collision.tolerance);
  out.status = out.collision_free && preserved ? SolverStatus::Converged
               : exhausted                     ? SolverStatus::IterationLimit
                                               : SolverStatus::Stalled;
  return out;
}
template <class S>
MeshCorrectionT<S> correct_self_mesh_collisions(const CharacterT<S> &c, const PoseT<S> &input,
                                                const std::vector<IKPriorityT<S>> &preserve,
                                                const SelfCollisionOptions &o) {
  validate(c);
  validate(input);
  validate_options(o.collision);
  if (!compatible(*c.skeleton, *input.skeleton) || o.max_iterations < 1 || !o.max_constraints ||
      !std::isfinite(o.max_step_radians) || o.max_step_radians <= 0 ||
      o.max_step_radians > std::acos(-1.) || !std::isfinite(o.max_total_radians) ||
      o.max_total_radians <= 0 || o.max_total_radians > std::acos(-1.))
    throw std::invalid_argument("Invalid self-collision correction options");
  auto solver = o.solver;
  if (solver.active_joints.empty())
    for (int j : input.skeleton->traversal())
      if (input.skeleton->joints()[j].parent >= 0 && !input.skeleton->joints()[j].end_site)
        solver.active_joints.push_back(j);
  if (solver.active_joints.empty())
    throw std::invalid_argument("Self correction needs active rotational joints");
  auto active = detail::check_request(input, preserve, solver);
  auto initialized = solve_ik_prioritized(input, preserve, solver).pose;
  std::vector<std::size_t> meshes = o.meshes;
  if (meshes.empty())
    for (std::size_t i = 0; i < c.meshes.size(); ++i)
      meshes.push_back(i);
  std::set<std::size_t> seen;
  for (auto i : meshes)
    if (i >= c.meshes.size() || !seen.insert(i).second)
      throw std::invalid_argument("Invalid self collision mesh selection");
  auto ignored = [&](std::size_t a, std::size_t b) {
    for (auto p : o.collision.ignored_mesh_pairs)
      if (std::minmax(a, b) == std::minmax(p.first, p.second))
        return true;
    return false;
  };
  auto measure = [&](const PoseT<S> &p) {
    std::vector<MeshCollisionReportT<S>> reports;
    auto surface = collision_surface(c, p, meshes);
    reports.push_back(self_mesh_collisions(surface, o.collision));
    if (o.collision.containment) {
      std::vector<CollisionSurfaceT<S>> pieces;
      for (auto i : meshes)
        pieces.push_back(collision_surface(c, p, {i}));
      for (std::size_t a = 0; a < pieces.size(); ++a)
        for (std::size_t b = a + 1; b < pieces.size(); ++b)
          if (!ignored(meshes[a], meshes[b]) &&
              (pieces[a].topology().closed_oriented() || pieces[b].topology().closed_oriented())) {
            auto options = o.collision;
            options.ignored_mesh_pairs.clear();
            auto report = mesh_collisions(pieces[a], pieces[b], options);
            report.pairs.clear(); // Surface pairs are already present in the first report.
            reports.push_back(std::move(report));
          }
    }
    return reports;
  };
  std::vector<std::vector<double>> bounds;
  for (const auto &level : preserve) {
    auto task = detail::linearize(initialized, level, active, solver);
    auto b = task.residuals;
    for (std::size_t i = 0; i < b.size(); ++i)
      b[i] = std::max(b[i], task.tolerances[i]);
    bounds.push_back(b);
  }
  auto acceptable = [&](const PoseT<S> &p) {
    for (int j : active)
      if (p.local[j].rotation.angularDistance(initialized.local[j].rotation) >
          S(o.max_total_radians + 1e-6))
        return false;
    for (std::size_t k = 0; k < preserve.size(); ++k) {
      auto task = detail::linearize(p, preserve[k], active, solver);
      for (std::size_t i = 0; i < task.residuals.size(); ++i)
        if (task.residuals[i] >
            bounds[k][i] + 32 * std::numeric_limits<S>::epsilon() * std::max(1., bounds[k][i]))
          return false;
    }
    return true;
  };
  MeshCorrectionT<S> out;
  out.pose = initialized;
  out.before = measure(input);
  out.after = measure(initialized);
  auto working = initialized;
  auto reports = out.after;
  const double goal =
      std::max(o.collision.clearance, 4 * o.collision.tolerance) + 2 * solver.position_tolerance;
  int steps = 0;
  for (; steps < o.max_iterations && !clear(reports, o.collision.clearance, o.collision.tolerance);
       ++steps) {
    auto surface = collision_surface(c, working, meshes);
    const auto &data = Access::get(surface);
    std::map<std::pair<std::size_t, std::size_t>, const Tri *> triangles;
    for (const auto &t : data.triangles)
      triangles[{t.material.mesh, t.material.triangle}] = &t;
    IKPriorityT<S> separation;
    struct Request {
      MeshLandmark first, second;
      Vec3<S> desired;
      double importance;
    };
    std::vector<Request> requests;
    for (const auto &report : reports)
      for (const auto &w : report.penetrations)
        requests.push_back(
            {w.boundary, w.point, Vec3<S>(w.outward * S(goal)), goal + double(w.depth)});
    for (const auto &pair : reports.front().pairs) {
      if (pair.distance >= S(o.collision.clearance) && !pair.touching)
        continue;
      auto a = triangles.at({pair.first.mesh, pair.first.triangle}),
           b = triangles.at({pair.second.mesh, pair.second.triangle});
      V delta = (pair.second_position - pair.first_position).template cast<double>();
      V direction = delta;
      double shift = goal - double(pair.distance);
      if (pair.touching) {
        std::vector<V> axes{a->normal, b->normal};
        V centers = (b->p[0] + b->p[1] + b->p[2] - a->p[0] - a->p[1] - a->p[2]) / 3.;
        if (centers.norm() > 1e-8)
          axes.push_back(centers.normalized());
        shift = std::numeric_limits<double>::infinity();
        for (const auto &axis : axes)
          for (double sign : {-1., 1.}) {
            V n = sign * axis;
            double hi = -std::numeric_limits<double>::infinity(), lo = -hi;
            for (const auto &p : a->p)
              hi = std::max(hi, n.dot(p));
            for (const auto &p : b->p)
              lo = std::min(lo, n.dot(p));
            double distance = std::max(0., hi - lo) + goal;
            if (distance < shift) {
              shift = distance;
              direction = n;
            }
          }
      } else if (direction.norm() > 1e-12)
        direction.normalize();
      else
        continue;
      requests.push_back({pair.first, pair.second,
                          Vec3<S>((delta + shift * direction).template cast<S>()), shift});
    }
    std::stable_sort(requests.begin(), requests.end(),
                     [](const auto &a, const auto &b) { return a.importance > b.importance; });
    for (std::size_t i = 0; i < std::min(requests.size(), o.max_constraints); ++i) {
      const auto &r = requests[i];
      separation.relationships.push_back({bind_landmark(c, working, SurfaceLandmarkT<S>(r.first)),
                                          bind_landmark(c, working, SurfaceLandmarkT<S>(r.second)),
                                          r.desired, S(1)});
    }
    if (separation.relationships.empty())
      break;
    auto levels = preserve;
    levels.push_back(separation);
    IKPriorityT<S> posture;
    for (const auto &t : initialized.local)
      posture.reference_rotations.push_back(t.rotation);
    levels.push_back(posture);
    auto solved = solve_ik_prioritized(working, levels, solver).pose;
    double angle = 0;
    for (int j : active)
      angle = std::max(angle,
                       double(solved.local[j].rotation.angularDistance(working.local[j].rotation)));
    double fraction = angle < 1e-8 ? 0 : std::min(1., o.max_step_radians / angle);
    const auto previous = working;
    bool accepted = false;
    for (int trial = 0; fraction > 0 && trial < 9; ++trial, fraction *= .5) {
      auto candidate = working;
      for (int j : active)
        candidate.local[j].rotation =
            slerp(working.local[j].rotation, solved.local[j].rotation, S(fraction));
      candidate = enforce_joint_limits(candidate, solver.limits);
      if (!acceptable(candidate))
        continue;
      auto next = measure(candidate);
      if (clear(next, o.collision.clearance, o.collision.tolerance) ||
          merit(next, o.collision.clearance, o.collision.tolerance) <=
              merit(reports, o.collision.clearance, o.collision.tolerance)) {
        working = std::move(candidate);
        reports = std::move(next);
        accepted = true;
        if (clear(reports, o.collision.clearance, o.collision.tolerance) ||
            merit(reports, o.collision.clearance, o.collision.tolerance) <
                merit(out.after, o.collision.clearance, o.collision.tolerance)) {
          out.pose = working;
          out.after = reports;
          out.iterations = steps + 1;
        }
        break;
      }
    }
    // Opposing triangle normals can cancel the linearized separation direction.
    // Also search a bounded rotational neighborhood while collisions remain.
    // Compare every proposal against the full surface query. These are kinematic proposals, not
    // collision forces.
    if (!clear(reports, o.collision.clearance, o.collision.tolerance)) {
      auto best_score = merit(reports, o.collision.clearance, o.collision.tolerance);
      for (int j : active)
        for (int axis = 0; axis < 3; ++axis)
          for (double sign : {-1., 1.}) {
            auto candidate = previous;
            candidate.local[j].rotation =
                (candidate.local[j].rotation *
                 Quat<S>(Eigen::AngleAxis<S>(S(sign * o.max_step_radians), Vec3<S>::Unit(axis))))
                    .normalized();
            candidate = enforce_joint_limits(candidate, solver.limits);
            if (!acceptable(candidate))
              continue;
            auto next = measure(candidate);
            const auto score = merit(next, o.collision.clearance, o.collision.tolerance);
            if (score < best_score) {
              best_score = score;
              working = std::move(candidate);
              reports = std::move(next);
              accepted = true;
            }
          }
      if (best_score < merit(out.after, o.collision.clearance, o.collision.tolerance)) {
        out.pose = working;
        out.after = reports;
        out.iterations = steps + 1;
      }
    }
    if (!accepted)
      break;
  }
  bool preserved = true;
  for (const auto &level : preserve) {
    auto task = detail::linearize(out.pose, level, active, solver);
    out.preserved.push_back(task.report);
    preserved &= task.report.satisfied;
  }
  out.collision_free = clear(out.after, o.collision.clearance, o.collision.tolerance);
  out.status = out.collision_free && preserved ? SolverStatus::Converged
               : steps >= o.max_iterations     ? SolverStatus::IterationLimit
                                               : SolverStatus::Stalled;
  return out;
}
template MeshCorrectionT<float>
correct_self_mesh_collisions(const CharacterT<float> &, const PoseT<float> &,
                             const std::vector<IKPriorityT<float>> &, const SelfCollisionOptions &);
template MeshCorrectionT<double>
correct_self_mesh_collisions(const CharacterT<double> &, const PoseT<double> &,
                             const std::vector<IKPriorityT<double>> &,
                             const SelfCollisionOptions &);

template std::optional<MeshRayHitT<float>>
raycast(const CollisionSurfaceT<float> &, const Vec3<float> &, const Vec3<float> &, double);
template std::optional<MeshRayHitT<double>>
raycast(const CollisionSurfaceT<double> &, const Vec3<double> &, const Vec3<double> &, double);
#define I(S)                                                                                       \
  template class CollisionSurfaceT<S>;                                                             \
  template struct MeshCollisionReportT<S>;                                                         \
  template CollisionSurfaceT<S> collision_surface(const CharacterT<S> &, const PoseT<S> &,         \
                                                  const std::vector<std::size_t> &);               \
  template std::optional<MeshDistanceT<S>> mesh_distance(const CollisionSurfaceT<S> &,             \
                                                         const Vec3<S> &, double);                 \
  template MeshCollisionReportT<S> mesh_collisions(                                                \
      const CollisionSurfaceT<S> &, const CollisionSurfaceT<S> &, const MeshCollisionOptions &);   \
  template MeshCollisionReportT<S> self_mesh_collisions(const CollisionSurfaceT<S> &,              \
                                                        const MeshCollisionOptions &);             \
  template MeshCorrectionT<S> correct_mesh_collisions(                                             \
      const CharacterT<S> &, const PoseT<S> &, const std::vector<CollisionSurfaceT<S>> &,          \
      const std::vector<IKPriorityT<S>> &, const MeshCorrectionOptions &);
I(float)
I(double)
#undef I
} // namespace anima
