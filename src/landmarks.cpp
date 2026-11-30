// SPDX-License-Identifier: MPL-2.0
#include <algorithm>
#include <anima/landmarks.h>
#include <anima/skeleton_tools.h>
#include <cctype>
#include <cmath>
#include <set>
namespace anima {
namespace {
// Projection onto the triangle plane followed by closed-edge projection outside.
template <class S>
Vec3<S> closest_bary(const Vec3<S> &p, const Vec3<S> &a, const Vec3<S> &b, const Vec3<S> &c) {
  Vec3<S> u = b - a, v = c - a, w = p - a;
  S uu = u.squaredNorm(), uv = u.dot(v), vv = v.squaredNorm();
  S denominator = u.cross(v).squaredNorm();
  S y = (vv * u.dot(w) - uv * v.dot(w)) / denominator;
  S z = (uu * v.dot(w) - uv * u.dot(w)) / denominator;
  Vec3<S> bary(1 - y - z, y, z);
  if ((bary.array() >= 0).all())
    return bary;
  S best = std::numeric_limits<S>::infinity();
  Vec3<S> result;
  std::array<Vec3<S>, 3> q = {a, b, c};
  for (int k = 0; k < 3; ++k) {
    int j = (k + 1) % 3;
    Vec3<S> e = q[j] - q[k];
    S t = e.squaredNorm() > 0 ? std::clamp((p - q[k]).dot(e) / e.squaredNorm(), S(0), S(1)) : S(0);
    S d = (p - q[k] - t * e).squaredNorm();
    if (d < best) {
      best = d;
      result.setZero();
      result[k] = 1 - t;
      result[j] = t;
    }
  }
  return result;
}
template <class S, class Query>
std::optional<SurfaceHitT<S>> select_surface(const CharacterT<S> &c, const PoseT<S> &p,
                                             const SurfaceSelectionOptions &o, Query query) {
  validate(c);
  validate(p);
  if (!compatible(*c.skeleton, *p.skeleton) || std::isnan(o.max_distance) || o.max_distance < 0 ||
      !std::isfinite(o.min_influence) || o.min_influence < 0 || o.min_influence > 1 ||
      o.influence_root < -1 || o.influence_root >= int(p.local.size()))
    throw std::invalid_argument("Invalid surface selection");
  auto meshes = o.meshes;
  if (meshes.empty())
    for (std::size_t m = 0; m < c.meshes.size(); ++m)
      meshes.push_back(m);
  std::set<std::size_t> seen;
  for (auto m : meshes)
    if (m >= c.meshes.size() || !seen.insert(m).second)
      throw std::invalid_argument("Invalid mesh selection");
  std::set<int> joints;
  if (o.influence_root >= 0) {
    auto children = subtree(*p.skeleton, o.influence_root);
    joints.insert(children.begin(), children.end());
  }
  std::optional<SurfaceHitT<S>> best;
  for (auto m : meshes) {
    const auto &mesh = c.meshes[m];
    auto world = deform_mesh(mesh, p).positions;
    auto allowed = [&](int v) {
      if (joints.empty())
        return true;
      S weight = 0;
      if (mesh.joint_nodes.empty())
        weight = joints.count(mesh.mesh_node) ? 1 : 0;
      else
        for (std::size_t j = 0; j < mesh.joint_nodes.size(); ++j)
          if (joints.count(mesh.joint_nodes[j]))
            weight += mesh.weights(v, j);
      return weight >= S(o.min_influence);
    };
    for (Eigen::Index f = 0; f < mesh.triangles.rows(); ++f) {
      int ia = mesh.triangles(f, 0), ib = mesh.triangles(f, 1), ic = mesh.triangles(f, 2);
      if (!allowed(ia) || !allowed(ib) || !allowed(ic))
        continue;
      Vec3<S> a = world.row(ia).transpose(), b = world.row(ib).transpose(),
              d = world.row(ic).transpose();
      Vec3<S> normal = (b - a).cross(d - a);
      S scale = std::max({(b - a).squaredNorm(), (d - a).squaredNorm(), (d - b).squaredNorm()});
      if (scale == 0 || normal.norm() <= S(32) * std::numeric_limits<S>::epsilon() * scale)
        continue;
      Vec3<S> bary;
      S distance;
      if (!query(a, b, d, bary, distance) || distance > S(o.max_distance) ||
          (best && distance >= best->distance))
        continue;
      SurfaceHitT<S> hit;
      hit.landmark = {m, int(f), bary.template cast<double>()};
      hit.position = bary[0] * a + bary[1] * b + bary[2] * d;
      hit.normal = normal.normalized();
      hit.distance = distance;
      best = hit;
    }
  }
  return best;
}
bool suffix(const std::string &s, const std::string &t) {
  return s.size() >= t.size() && s.compare(s.size() - t.size(), t.size(), t) == 0;
}
std::string canonical(const std::string &s) {
  std::string out;
  for (unsigned char c : s)
    if (std::isalnum(c))
      out += char(std::tolower(c));
  return out;
}
} // namespace
template <class S>
std::optional<SurfaceHitT<S>> closest_surface_landmark(const CharacterT<S> &c, const PoseT<S> &p,
                                                       const Vec3<S> &q,
                                                       const SurfaceSelectionOptions &o) {
  if (!q.allFinite())
    throw std::invalid_argument("Nonfinite surface query");
  return select_surface(
      c, p, o,
      [&](const Vec3<S> &a, const Vec3<S> &b, const Vec3<S> &d, Vec3<S> &bary, S &distance) {
        bary = closest_bary(q, a, b, d);
        distance = (q - (bary[0] * a + bary[1] * b + bary[2] * d)).norm();
        return true;
      });
}
template <class S>
std::optional<SurfaceHitT<S>> ray_surface_landmark(const CharacterT<S> &c, const PoseT<S> &p,
                                                   const Vec3<S> &origin, const Vec3<S> &direction,
                                                   const SurfaceSelectionOptions &o) {
  if (!origin.allFinite() || !direction.allFinite() || direction.norm() < S(1e-8))
    throw std::invalid_argument("Invalid surface ray");
  Vec3<S> ray = direction.normalized();
  return select_surface(
      c, p, o,
      [&](const Vec3<S> &a, const Vec3<S> &b, const Vec3<S> &d, Vec3<S> &bary, S &distance) {
        Vec3<S> e = b - a, f = d - a, h = ray.cross(f), s = origin - a;
        S det = e.dot(h);
        if (std::abs(det) <= S(32) * std::numeric_limits<S>::epsilon() * e.norm() * f.norm())
          return false;
        S u = s.dot(h) / det;
        Vec3<S> q = s.cross(e);
        S v = ray.dot(q) / det;
        distance = f.dot(q) / det;
        if (u < 0 || v < 0 || u + v > 1 || distance < 0)
          return false;
        bary = Vec3<S>(1 - u - v, u, v);
        return true;
      });
}
template <class S>
HandLandmarksT<S> setup_hand_landmarks(const PoseT<S> &p, int wrist,
                                       const HandLandmarkHintsT<S> &hints) {
  validate(p);
  const auto &sk = *p.skeleton;
  if (wrist < 0 || wrist >= int(sk.size()) || sk.joints()[wrist].end_site)
    throw std::invalid_argument("Invalid wrist");
  auto nodes = subtree(sk, wrist);
  nodes.erase(std::remove(nodes.begin(), nodes.end(), wrist), nodes.end());
  const std::vector<std::string> digits = {"thumb", "index", "middle", "ring", "little"};
  auto is_digit = [&](const std::string &d) {
    return std::find(digits.begin(), digits.end(), d) != digits.end();
  };
  for (const auto &entry : hints.tip_joints)
    if (!is_digit(entry.first))
      throw std::invalid_argument("Unknown digit role");
  for (const auto &entry : hints.tips)
    if (!is_digit(entry.first))
      throw std::invalid_argument("Unknown digit role");
  HandLandmarksT<S> out;
  out.wrist = wrist;
  auto resolve = [&](const std::string &role, int supplied,
                     const std::optional<SkinPointT<S>> &point, bool tip) {
    HandLandmarkT<S> result;
    if (point) {
      validate(*point, sk);
      result.point = *point;
      result.source = LandmarkSource::Supplied;
      return result;
    }
    if (supplied != -1 && std::find(nodes.begin(), nodes.end(), supplied) == nodes.end())
      throw std::invalid_argument("Hand landmark outside wrist subtree");
    int joint = supplied;
    if (joint < 0) {
      std::set<int> labeled, named;
      std::string label = tip ? "hand." + role + ".tip" : "hand.palm";
      for (int j : nodes) {
        const auto &q = sk.joints()[j];
        auto n = canonical(q.name);
        if (std::find(q.labels.begin(), q.labels.end(), label) != q.labels.end())
          labeled.insert(j);
        if (!tip && (suffix(n, "hand") || suffix(n, "palm")))
          named.insert(j);
        if (tip &&
            (suffix(n, role + "base") || suffix(n, role + "tip") || suffix(n, role + "end"))) {
          auto branch = subtree(sk, j);
          std::vector<int> leaves;
          for (int k : branch) {
            bool leaf = true;
            for (const auto &other : sk.joints())
              if (other.parent == k) {
                leaf = false;
                break;
              }
            if (leaf)
              leaves.push_back(k);
          }
          if (leaves.size() == 1)
            named.insert(leaves.front());
        }
      }
      const auto &candidates = labeled.empty() ? named : labeled;
      if (candidates.size() == 1)
        joint = *candidates.begin();
      else {
        out.messages.push_back(role + (candidates.empty()
                                           ? " landmark unavailable."
                                           : " landmark ambiguous; supply a joint or point."));
        return result;
      }
    }
    result.joint = joint;
    result.point = tip && hints.stick_tips ? stick_tip_point(p, joint) : joint_point<S>(joint);
    result.source = supplied >= 0             ? LandmarkSource::Supplied
                    : tip && hints.stick_tips ? LandmarkSource::StickGeometry
                                              : LandmarkSource::Joint;
    return result;
  };
  out.palm = resolve("palm", hints.palm_joint, hints.palm, false);
  for (const auto &d : digits) {
    auto j = hints.tip_joints.find(d);
    auto q = hints.tips.find(d);
    out.tips[d] = resolve(d, j == hints.tip_joints.end() ? -1 : j->second,
                          q == hints.tips.end() ? std::optional<SkinPointT<S>>{} : q->second, true);
  }
  return out;
}
#define I(S)                                                                                       \
  template std::optional<SurfaceHitT<S>> closest_surface_landmark(                                 \
      const CharacterT<S> &, const PoseT<S> &, const Vec3<S> &, const SurfaceSelectionOptions &);  \
  template std::optional<SurfaceHitT<S>> ray_surface_landmark(                                     \
      const CharacterT<S> &, const PoseT<S> &, const Vec3<S> &, const Vec3<S> &,                   \
      const SurfaceSelectionOptions &);                                                            \
  template HandLandmarksT<S> setup_hand_landmarks(const PoseT<S> &, int,                           \
                                                  const HandLandmarkHintsT<S> &);
I(float) I(double)
#undef I
} // namespace anima
