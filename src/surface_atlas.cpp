// SPDX-License-Identifier: MPL-2.0
#include <algorithm>
#include <anima/kinematics.h>
#include <anima/surface_atlas.h>
#include <cmath>
#include <numeric>
#include <set>
#include <tuple>
namespace anima {
const char *atlas_status_name(AtlasStatus status) {
  switch (status) {
  case AtlasStatus::Matched:
    return "matched";
  case AtlasStatus::Supplied:
    return "supplied";
  case AtlasStatus::Skipped:
    return "skipped";
  case AtlasStatus::Unmapped:
    return "unmapped";
  case AtlasStatus::TopologyMismatch:
    return "topology mismatch";
  case AtlasStatus::ZeroLength:
    return "zero-length bone";
  case AtlasStatus::AmbiguousFrame:
    return "ambiguous radial frame";
  case AtlasStatus::MissingSurface:
    return "missing surface";
  case AtlasStatus::MultipleSurfaces:
    return "multiple surfaces";
  case AtlasStatus::OutsideSurface:
    return "outside surface or reversed winding";
  case AtlasStatus::GrazingSurface:
    return "grazing surface";
  }
  return "unknown";
}
bool AtlasKey::operator<(const AtlasKey &b) const {
  return std::tie(bone, station, angle) < std::tie(b.bone, b.station, b.angle);
}
namespace {
template <class S> struct Triangle {
  std::size_t mesh;
  int face;
  Vec3<S> a, b, c, normal, lo, hi;
};
template <class S> struct Node {
  Vec3<S> lo, hi;
  int left = -1, right = -1;
  std::size_t begin = 0, end = 0;
};
template <class S> struct Surface {
  const CharacterT<S> &character;
  std::vector<Triangle<S>> triangles;
  std::vector<Node<S>> nodes;
  Surface(const CharacterT<S> &c, const PoseT<S> &p, std::vector<std::size_t> selected)
      : character(c) {
    if (selected.empty()) {
      selected.resize(c.meshes.size());
      std::iota(selected.begin(), selected.end(), 0);
    }
    std::set<std::size_t> seen;
    for (auto m : selected) {
      if (m >= c.meshes.size() || !seen.insert(m).second)
        throw std::invalid_argument("Invalid atlas mesh selection");
      const auto &mesh = c.meshes[m];
      auto v = deform_mesh(mesh, p).positions;
      for (int f = 0; f < mesh.triangles.rows(); ++f) {
        Triangle<S> t;
        t.mesh = m;
        t.face = f;
        t.a = v.row(mesh.triangles(f, 0));
        t.b = v.row(mesh.triangles(f, 1));
        t.c = v.row(mesh.triangles(f, 2));
        t.normal = (t.b - t.a).cross(t.c - t.a);
        S size = std::max(
            {(t.b - t.a).squaredNorm(), (t.c - t.a).squaredNorm(), (t.c - t.b).squaredNorm()});
        if (size == 0 || t.normal.norm() <= S(32) * std::numeric_limits<S>::epsilon() * size)
          continue;
        t.normal.normalize();
        t.lo = t.a.cwiseMin(t.b).cwiseMin(t.c);
        t.hi = t.a.cwiseMax(t.b).cwiseMax(t.c);
        triangles.push_back(t);
      }
    }
    if (!triangles.empty())
      build(0, triangles.size());
  }
  int build(std::size_t begin, std::size_t end) {
    Node<S> n;
    n.begin = begin;
    n.end = end;
    n.lo = triangles[begin].lo;
    n.hi = triangles[begin].hi;
    for (auto i = begin + 1; i < end; ++i) {
      n.lo = n.lo.cwiseMin(triangles[i].lo);
      n.hi = n.hi.cwiseMax(triangles[i].hi);
    }
    int id = int(nodes.size());
    nodes.push_back(n);
    if (end - begin > 8) {
      Eigen::Index axis;
      (n.hi - n.lo).maxCoeff(&axis);
      auto middle = begin + (end - begin) / 2;
      std::nth_element(triangles.begin() + begin, triangles.begin() + middle,
                       triangles.begin() + end, [axis](const auto &a, const auto &b) {
                         S x = a.lo[axis] + a.hi[axis], y = b.lo[axis] + b.hi[axis];
                         return x == y ? std::tie(a.mesh, a.face) < std::tie(b.mesh, b.face)
                                       : x < y;
                       });
      int left = build(begin, middle), right = build(middle, end);
      nodes[id].left = left;
      nodes[id].right = right;
    }
    return id;
  }
  bool intersects(const Node<S> &n, const Vec3<S> &o, const Vec3<S> &d, S length) const {
    S lo = 0, hi = length;
    const S pad =
        S(32) * std::numeric_limits<S>::epsilon() * std::max({length, n.lo.norm(), n.hi.norm()});
    for (int k = 0; k < 3; ++k) {
      if (std::abs(d[k]) <= std::numeric_limits<S>::epsilon()) {
        if (o[k] < n.lo[k] - pad || o[k] > n.hi[k] + pad)
          return false;
      } else {
        S a = (n.lo[k] - pad - o[k]) / d[k], b = (n.hi[k] + pad - o[k]) / d[k];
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
  std::vector<AtlasHitT<S>> ray(const Vec3<S> &o, const Vec3<S> &d, int parent, int child,
                                S bone_length, const SurfaceAtlasOptionsT<S> &options) const {
    std::vector<AtlasHitT<S>> hits;
    if (nodes.empty())
      return hits;
    std::vector<int> todo{0};
    const S radius = bone_length * S(options.max_radius_ratio);
    if (!std::isfinite(radius))
      throw std::invalid_argument("Atlas radius overflow");
    const S tolerance = S(32) * std::numeric_limits<S>::epsilon();
    while (!todo.empty()) {
      auto node = nodes[todo.back()];
      todo.pop_back();
      if (!intersects(node, o, d, radius))
        continue;
      if (node.left >= 0) {
        todo.push_back(node.right);
        todo.push_back(node.left);
        continue;
      }
      for (auto k = node.begin; k < node.end; ++k) {
        const auto &t = triangles[k];
        Vec3<S> e = t.b - t.a, f = t.c - t.a, h = d.cross(f), s = o - t.a;
        S det = e.dot(h);
        if (std::abs(det) <= tolerance * e.norm() * f.norm())
          continue;
        S u = s.dot(h) / det;
        Vec3<S> q = s.cross(e);
        S v = d.dot(q) / det, distance = f.dot(q) / det;
        if (u < -tolerance || v < -tolerance || u + v > 1 + tolerance ||
            distance <= tolerance * bone_length || distance > radius)
          continue;
        Vec3<S> bary(1 - u - v, u, v);
        bary = bary.cwiseMax(S(0));
        bary /= bary.sum();
        const auto &m = character.meshes[t.mesh];
        S influence = 0;
        if (m.joint_nodes.empty())
          influence = (m.mesh_node == parent || m.mesh_node == child) ? 1 : 0;
        else
          for (std::size_t j = 0; j < m.joint_nodes.size(); ++j)
            if (m.joint_nodes[j] == parent || m.joint_nodes[j] == child)
              for (int c = 0; c < 3; ++c)
                influence += bary[c] * m.weights(m.triangles(t.face, c), j);
        if (influence + tolerance < S(options.min_influence))
          continue;
        AtlasHitT<S> hit;
        hit.landmark = {t.mesh, t.face, bary.template cast<double>()};
        hit.position = bary[0] * t.a + bary[1] * t.b + bary[2] * t.c;
        hit.normal = t.normal;
        hit.radius = distance;
        hit.influence = influence;
        // Adjacent faces may meet at a ray hit, including a sharp corner. Collapse
        // same-mesh hits with agreeing entering/exiting orientation; overlapping
        // meshes and coincident opposite-facing sheets remain ambiguous.
        bool duplicate = false;
        for (auto &old : hits)
          if (old.landmark.mesh == hit.landmark.mesh &&
              (old.position - hit.position).norm() <= S(options.merge_tolerance) * bone_length &&
              old.normal.dot(d) * hit.normal.dot(d) > 0) {
            if (hit.landmark.triangle < old.landmark.triangle)
              old = hit;
            duplicate = true;
            break;
          }
        if (!duplicate) {
          if (hits.size() >= options.max_candidates)
            throw std::length_error("Atlas candidate budget exceeded; select a surface region");
          hits.push_back(hit);
        }
      }
    }
    std::sort(hits.begin(), hits.end(), [](const auto &a, const auto &b) {
      if (a.radius != b.radius)
        return a.radius < b.radius;
      return std::tie(a.landmark.mesh, a.landmark.triangle) <
             std::tie(b.landmark.mesh, b.landmark.triangle);
    });
    return hits;
  }
};
template <class S>
AtlasStatus select_hit(const std::vector<AtlasHitT<S>> &hits, const Vec3<S> &direction,
                       double minimum, AtlasLayer policy, S tolerance, int &index) {
  if (hits.empty())
    return AtlasStatus::MissingSurface;
  if (policy == AtlasLayer::RequireUnique && hits.size() > 1)
    return AtlasStatus::MultipleSurfaces;
  bool grazing = false, tied = false;
  for (std::size_t i = 0; i < hits.size(); ++i) {
    const S alignment = hits[i].normal.dot(direction);
    if (alignment <= 0)
      continue;
    if (alignment < S(minimum)) {
      grazing = true;
      continue;
    }
    if (index < 0) {
      index = int(i);
      continue;
    }
    if (std::abs(hits[i].radius - hits[index].radius) <= tolerance)
      tied = true;
    else if (policy == AtlasLayer::OutermostOutward) {
      index = int(i);
      tied = false;
    } else
      break;
  }
  if (tied) {
    index = -1;
    return AtlasStatus::MultipleSurfaces;
  }
  if (index >= 0)
    return AtlasStatus::Matched;
  return grazing ? AtlasStatus::GrazingSurface : AtlasStatus::OutsideSurface;
}
template <class S> bool radial_axis(Vec3<S> direction, const Vec3<S> &axis, Vec3<S> &out) {
  if (!direction.allFinite() || direction.norm() == 0)
    return false;
  direction.normalize();
  direction -= axis * direction.dot(axis);
  if (direction.norm() <= S(1e-5))
    return false;
  out = direction.normalized();
  return true;
}
} // namespace
template <class S>
SurfaceAtlasT<S> build_surface_atlas(const CharacterT<S> &source, const PoseT<S> &sp,
                                     const CharacterT<S> &target, const PoseT<S> &tp,
                                     const SkeletonMap &map, const SurfaceAtlasOptionsT<S> &o) {
  validate(source);
  validate(target);
  validate(sp);
  validate(tp);
  if (!compatible(*source.skeleton, *sp.skeleton) || !compatible(*target.skeleton, *tp.skeleton))
    throw std::invalid_argument("Atlas calibration skeleton mismatch");
  if (map.target_to_source.size() != tp.local.size())
    throw std::invalid_argument("Atlas map size");
  for (int j : map.target_to_source)
    if (j < -1 || j >= int(sp.local.size()))
      throw std::out_of_range("Atlas source joint");
  for (const auto policy : {o.source_layer, o.target_layer})
    if (policy != AtlasLayer::RequireUnique && policy != AtlasLayer::InnermostOutward &&
        policy != AtlasLayer::OutermostOutward)
      throw std::invalid_argument("Unknown atlas layer policy");
  if (o.stations.empty() || o.radial_samples < 1 || o.radial_samples > 4096 ||
      !std::isfinite(o.min_influence) || o.min_influence < 0 || o.min_influence > 1 ||
      !std::isfinite(o.max_radius_ratio) || o.max_radius_ratio <= 0 ||
      !std::isfinite(o.merge_tolerance) || o.merge_tolerance <= 0 || o.merge_tolerance >= .01 ||
      !std::isfinite(o.min_normal_alignment) || o.min_normal_alignment < 0 ||
      o.min_normal_alignment > 1 || o.max_samples == 0 ||
      o.max_samples > std::size_t(std::numeric_limits<int>::max()) || o.max_candidates == 0 ||
      !o.world_alignment.coeffs().allFinite() || std::abs(o.world_alignment.norm() - 1) > 1e-6)
    throw std::invalid_argument("Invalid atlas options");
  double previous = 0;
  for (double a : o.stations) {
    if (!std::isfinite(a) || a <= previous || a >= 1)
      throw std::invalid_argument("Atlas stations must increase inside (0,1)");
    previous = a;
  }
  auto bones = o.target_bones;
  if (bones.empty())
    for (int j : tp.skeleton->traversal())
      if (tp.skeleton->joints()[j].parent >= 0)
        bones.push_back(j);
  std::set<int> selected;
  for (int j : bones)
    if (j < 0 || j >= int(tp.local.size()) || tp.skeleton->joints()[j].parent < 0 ||
        !selected.insert(j).second)
      throw std::invalid_argument("Invalid atlas bone selection");
  if (o.stations.size() > o.max_samples / std::size_t(o.radial_samples) ||
      bones.size() > o.max_samples / (o.stations.size() * std::size_t(o.radial_samples)))
    throw std::length_error("Atlas sample budget exceeded");
  std::map<int, AtlasFrameHint> hints;
  for (const auto &h : o.frames) {
    if (!selected.count(h.target_bone) || !hints.emplace(h.target_bone, h).second)
      throw std::invalid_argument("Invalid/duplicate atlas frame hint");
    for (const auto *v : {&h.source_radial, &h.target_radial})
      if (*v && (!(*v)->allFinite() || (*v)->norm() == 0))
        throw std::invalid_argument("Invalid atlas radial hint");
  }
  std::map<AtlasKey, std::optional<SurfaceCorrespondenceT<S>>> overrides;
  for (const auto &v : o.overrides) {
    if (!selected.count(v.key.bone) || v.key.station < 0 ||
        v.key.station >= int(o.stations.size()) || v.key.angle < 0 ||
        v.key.angle >= o.radial_samples || !overrides.emplace(v.key, v.correspondence).second)
      throw std::invalid_argument("Invalid/duplicate atlas override");
    if (v.correspondence) {
      bind_landmark(source, sp, v.correspondence->source);
      bind_landmark(target, tp, v.correspondence->target);
    }
  }
  Surface<S> a(source, sp, o.source_meshes), b(target, tp, o.target_meshes);
  auto sx = joint_positions(sp), tx = joint_positions(tp);
  auto sg = forward_kinematics(sp);
  const auto alignment = o.world_alignment.template cast<S>();
  SurfaceAtlasT<S> out;
  for (int tj : bones) {
    int tparent = tp.skeleton->joints()[tj].parent, sj = map.target_to_source[tj],
        sparent = map.target_to_source[tparent];
    AtlasStatus state = AtlasStatus::Matched;
    Vec3<S> sa = Vec3<S>::Zero(), ta = Vec3<S>::Zero(), sr = Vec3<S>::Zero(), tr = Vec3<S>::Zero();
    S sl = 0, tl = 0;
    if (sj < 0 || sparent < 0)
      state = AtlasStatus::Unmapped;
    else if (sp.skeleton->joints()[sj].parent != sparent)
      state = AtlasStatus::TopologyMismatch;
    else {
      sa = sx[sj] - sx[sparent];
      ta = tx[tj] - tx[tparent];
      sl = sa.norm();
      tl = ta.norm();
      if (sl <= S(1e-8) || tl <= S(1e-8))
        state = AtlasStatus::ZeroLength;
      else {
        sa /= sl;
        ta /= tl;
        auto hint = hints.find(tj);
        std::optional<Eigen::Vector3d> sh, th;
        if (hint != hints.end()) {
          sh = hint->second.source_radial;
          th = hint->second.target_radial;
        }
        Vec3<S> candidate;
        if (sh)
          candidate = sh->template cast<S>();
        else {
          // Use a deterministic parent-frame axis least parallel to the bone.
          Mat3<S> axes = forward_rotations(sp)[sparent].toRotationMatrix();
          int axis = 0;
          S best = std::abs(sa.dot(axes.col(0)));
          for (int k = 1; k < 3; ++k)
            if (std::abs(sa.dot(axes.col(k))) + S(32) * std::numeric_limits<S>::epsilon() < best) {
              best = std::abs(sa.dot(axes.col(k)));
              axis = k;
            }
          candidate = axes.col(axis);
        }
        if (!radial_axis(candidate, sa, sr))
          state = AtlasStatus::AmbiguousFrame;
        else if (th) {
          if (!radial_axis(Vec3<S>(th->template cast<S>()), ta, tr))
            state = AtlasStatus::AmbiguousFrame;
        } else {
          Vec3<S> mapped = alignment * sa;
          if (mapped.dot(ta) < S(-1) + S(1e-5))
            state = AtlasStatus::AmbiguousFrame;
          else {
            Eigen::Quaternion<S> swing = Eigen::Quaternion<S>::FromTwoVectors(mapped, ta);
            Vec3<S> transported = swing * (alignment * sr);
            if (!radial_axis(transported, ta, tr))
              state = AtlasStatus::AmbiguousFrame;
          }
        }
      }
    }
    for (int u = 0; u < int(o.stations.size()); ++u)
      for (int v = 0; v < o.radial_samples; ++v) {
        AtlasSampleT<S> sample;
        sample.key = {tj, u, v};
        sample.source_bone = sj;
        auto supplied = overrides.find(sample.key);
        if (supplied != overrides.end()) {
          sample.status = sample.source_status = sample.target_status =
              supplied->second ? AtlasStatus::Supplied : AtlasStatus::Skipped;
          if (supplied->second) {
            sample.correspondence = int(out.correspondences.size());
            out.correspondences.push_back(*supplied->second);
            ++out.supplied;
          } else
            ++out.skipped;
        } else if (state != AtlasStatus::Matched) {
          sample.status = sample.source_status = sample.target_status = state;
          ++out.unresolved;
        } else {
          S angle = S(2 * std::acos(-1.) * v / o.radial_samples);
          Vec3<S> sd = std::cos(angle) * sr + std::sin(angle) * sa.cross(sr),
                  td = std::cos(angle) * tr + std::sin(angle) * ta.cross(tr);
          sample.source_hits =
              a.ray(Vec3<S>(sx[sparent] + S(o.stations[u]) * sl * sa), sd, sparent, sj, sl, o);
          sample.target_hits =
              b.ray(Vec3<S>(tx[tparent] + S(o.stations[u]) * tl * ta), td, tparent, tj, tl, o);
          sample.source_status =
              select_hit(sample.source_hits, sd, o.min_normal_alignment, o.source_layer,
                         S(o.merge_tolerance) * sl, sample.selected_source);
          sample.target_status =
              select_hit(sample.target_hits, td, o.min_normal_alignment, o.target_layer,
                         S(o.merge_tolerance) * tl, sample.selected_target);
          sample.status = sample.source_status == AtlasStatus::Matched ? sample.target_status
                                                                       : sample.source_status;
          if (sample.status == AtlasStatus::Matched) {
            sample.correspondence = int(out.correspondences.size());
            out.correspondences.push_back({sample.source_hits[sample.selected_source].landmark,
                                           sample.target_hits[sample.selected_target].landmark});
            ++out.matched;
          } else
            ++out.unresolved;
        }
        out.samples.push_back(std::move(sample));
      }
  }
  return out;
}
template <class S>
SurfaceAtlasT<S> build_surface_atlas(const CharacterT<S> &a, const CharacterT<S> &b,
                                     const SkeletonMap &map, const SurfaceAtlasOptionsT<S> &o) {
  validate(a);
  validate(b);
  return build_surface_atlas(a, rest_pose(a.skeleton), b, rest_pose(b.skeleton), map, o);
}
#define I(S)                                                                                       \
  template SurfaceAtlasT<S> build_surface_atlas(                                                   \
      const CharacterT<S> &, const PoseT<S> &, const CharacterT<S> &, const PoseT<S> &,            \
      const SkeletonMap &, const SurfaceAtlasOptionsT<S> &);                                       \
  template SurfaceAtlasT<S> build_surface_atlas(const CharacterT<S> &, const CharacterT<S> &,      \
                                                const SkeletonMap &,                               \
                                                const SurfaceAtlasOptionsT<S> &);
I(float) I(double)
#undef I
} // namespace anima
