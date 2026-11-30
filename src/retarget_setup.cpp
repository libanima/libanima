// SPDX-License-Identifier: MPL-2.0
#include <Eigen/LU>
#include <Eigen/SVD>
#include <algorithm>
#include <anima/kinematics.h>
#include <anima/retarget_setup.h>
#include <anima/rotations.h>
#include <cctype>
#include <set>
namespace anima {
namespace {
std::string normalized_name(std::string s) {
  const auto pos = s.find_last_of(":|");
  if (pos != std::string::npos)
    s = s.substr(pos + 1);
  std::string out;
  for (unsigned char c : s)
    if (std::isalnum(c))
      out += char(std::tolower(c));
  for (const auto &prefix : {std::string("mixamorig"), std::string("bip")})
    if (out.compare(0, prefix.size(), prefix) == 0) {
      auto n = prefix.size();
      while (n < out.size() && std::isdigit(static_cast<unsigned char>(out[n])))
        ++n;
      out.erase(0, n);
      // A bare Biped root is conventionally the pelvis.
      if (out.empty() && prefix == "bip")
        out = "pelvis";
      break;
    }
  return out;
}
template <class S> std::string role(const SkeletonT<S> &rig, int j) {
  for (const auto &label : rig.joints()[j].labels)
    if (label.compare(0, 5, "role.") == 0)
      return label.substr(5);
  std::string n = normalized_name(rig.joints()[j].name), side;
  if (n.compare(0, 4, "left") == 0) {
    side = "left.";
    n.erase(0, 4);
  } else if (n.compare(0, 5, "right") == 0) {
    side = "right.";
    n.erase(0, 5);
  } else if (n.size() > 1 && n != "root" && (n[0] == 'l' || n[0] == 'r')) {
    side = n[0] == 'l' ? "left." : "right.";
    n.erase(0, 1);
  }
  if (side.empty()) {
    if (n == "hips" || n == "pelvis")
      return "pelvis";
    if (n == "root") {
      for (const auto &child : rig.joints())
        if (child.parent == j) {
          auto c = normalized_name(child.name);
          if (c == "hips" || c == "pelvis")
            return {};
        }
      return "pelvis";
    }
    if (n == "head" || n == "neck" || n == "chest")
      return n;
    if (n == "spine2" || n == "upperchest")
      return "chest";
    return {};
  }
  if (n == "hip" || n == "thigh" || n == "upleg" || n == "upperleg")
    return side + "thigh";
  if (n == "knee" || n == "calf" || n == "leg" || n == "lowerleg")
    return side + "shin";
  if (n == "ankle" || n == "foot")
    return side + "foot";
  if (n == "toebase" || n == "toe" || n == "toe0" || n == "toes")
    return side + "toe";
  if (n == "clavicle" || n == "collar")
    return side + "clavicle";
  if (n == "shoulder") {
    for (const auto &child : rig.joints())
      if (child.parent == j) {
        auto c = normalized_name(child.name);
        if (c.find("upperarm") != std::string::npos || c == "leftarm" || c == "rightarm")
          return side + "clavicle";
        if (c.find("elbow") != std::string::npos || c.find("forearm") != std::string::npos)
          return side + "upper_arm";
      }
    return {};
  }
  if (n == "arm" || n == "upperarm")
    return side + "upper_arm";
  if (n == "elbow" || n == "forearm" || n == "lowerarm")
    return side + "forearm";
  if (n == "wrist" || n == "hand")
    return side + "hand";
  return {};
}
template <class S> void reference_ok(const PoseT<S> &p) {
  validate(p);
  if (!p.morph_weights.empty())
    throw std::invalid_argument("Reference poses do not contain morph weights");
  for (std::size_t j = 0; j < p.local.size(); ++j) {
    if (!p.local[j].scale.isApprox(p.skeleton->joints()[j].rest.scale, S(1e-6)))
      throw std::invalid_argument("Reference calibration retains the original rest scales");
    if (p.skeleton->joints()[j].parent >= 0 &&
        !p.local[j].translation.isApprox(p.skeleton->joints()[j].rest.translation, S(1e-6)))
      throw std::invalid_argument(
          "Reference calibration changes rotations and root position, not bone lengths");
  }
}
template <class S> std::shared_ptr<const SkeletonT<S>> reference_rig(const PoseT<S> &p) {
  auto joints = p.skeleton->joints();
  for (std::size_t j = 0; j < joints.size(); ++j)
    joints[j].rest = p.local[j];
  return std::make_shared<const SkeletonT<S>>(std::move(joints));
}
template <class S> bool below(const SkeletonT<S> &r, int child, int parent) {
  for (int p = r.joints()[child].parent; p >= 0; p = r.joints()[p].parent)
    if (p == parent)
      return true;
  return false;
}
template <class S>
std::vector<bool> apply_role_hints(const SkeletonT<S> &rig,
                                   const std::vector<NamedJointRole> &hints,
                                   std::vector<std::string> &roles) {
  std::vector<bool> supplied(rig.size(), false);
  for (const auto &hint : hints) {
    int found = -1;
    for (std::size_t j = 0; j < rig.size(); ++j)
      if (rig.joints()[j].name == hint.joint) {
        if (found >= 0)
          throw std::invalid_argument("Ambiguous named role joint: " + hint.joint);
        found = int(j);
      }
    if (found < 0)
      throw std::invalid_argument("Unknown named role joint: " + hint.joint);
    if (supplied[found])
      throw std::invalid_argument("Duplicate named role joint: " + hint.joint);
    supplied[found] = true;
    roles[found] = hint.role;
  }
  return supplied;
}
template <class S>
void check_map(const SkeletonT<S> &s, const SkeletonT<S> &t, const SkeletonMap &m) {
  if (!inspect_mapping(s, t, m).valid())
    throw std::invalid_argument("Invalid retarget mapping");
}
struct BranchShape {
  std::vector<int> children;
  std::size_t descendants = 0;
  Eigen::Vector3d point = Eigen::Vector3d::Zero();
  double length = 0, reach = 0, bend = 0;
};
template <class S> std::vector<BranchShape> rest_branches(const SkeletonT<S> &rig) {
  std::vector<BranchShape> result(rig.size() + 1);
  std::vector<Mat4<S>> world(rig.size());
  for (int j : rig.traversal()) {
    const int p = rig.joints()[j].parent;
    world[j] = rig.joints()[j].rest.matrix();
    if (p >= 0)
      world[j] = world[p] * world[j].eval();
    auto &b = result[j];
    b.point = world[j].template block<3, 1>(0, 3).template cast<double>();
    result[p < 0 ? rig.size() : std::size_t(p)].children.push_back(j);
    if (p >= 0) {
      Eigen::Vector3d edge = b.point - result[p].point;
      b.length = edge.norm();
      const int g = rig.joints()[p].parent;
      if (g >= 0 && b.length > 0 && result[p].length > 0)
        b.bend = edge.dot(result[p].point - result[g].point) / (b.length * result[p].length);
    }
  }
  for (auto it = rig.traversal().rbegin(); it != rig.traversal().rend(); ++it) {
    auto &b = result[*it];
    for (int c : b.children) {
      b.descendants += 1 + result[c].descendants;
      b.reach = std::max(b.reach, result[c].length + result[c].reach);
    }
  }
  return result;
}
// Estimate a proper rest-frame rotation only when noncollinear paired points support it.
std::optional<Eigen::Matrix3d> aligned_rest_axes(const std::vector<BranchShape> &source,
                                                 const std::vector<BranchShape> &target,
                                                 const SkeletonMap &map) {
  std::vector<std::pair<Eigen::Vector3d, Eigen::Vector3d>> pairs;
  Eigen::Vector3d xbar = Eigen::Vector3d::Zero(), ybar = xbar;
  for (size_t j = 0; j < map.target_to_source.size(); ++j)
    if (map.target_to_source[j] >= 0) {
      const auto &x = source[map.target_to_source[j]].point, &y = target[j].point;
      pairs.emplace_back(x, y);
      xbar += x;
      ybar += y;
    }
  if (pairs.size() < 3)
    return {};
  xbar /= double(pairs.size());
  ybar /= double(pairs.size());
  Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
  double x2 = 0, y2 = 0;
  for (auto &[x, y] : pairs) {
    x -= xbar;
    y -= ybar;
    cov += y * x.transpose();
    x2 += x.squaredNorm();
    y2 += y.squaredNorm();
  }
  if (!(x2 > 0 && y2 > 0) || !cov.allFinite())
    return {};
  Eigen::JacobiSVD<Eigen::Matrix3d> svd(cov, Eigen::ComputeFullU | Eigen::ComputeFullV);
  if (svd.singularValues()[1] <= 1e-5 * svd.singularValues()[0])
    return {};
  Eigen::Matrix3d sign = Eigen::Matrix3d::Identity();
  if ((svd.matrixU() * svd.matrixV().transpose()).determinant() < 0)
    sign(2, 2) = -1;
  Eigen::Matrix3d rotation = svd.matrixU() * sign * svd.matrixV().transpose();
  const double scale = svd.singularValues().dot(sign.diagonal()) / x2;
  double residual = 0;
  for (const auto &[x, y] : pairs)
    residual += (scale * rotation * x - y).squaredNorm();
  if (!(scale > 0) || residual > y2 * .05 * .05)
    return {};
  return rotation;
}
template <class S>
void geometric_pairs(const SkeletonT<S> &s, const SkeletonT<S> &t, const std::vector<bool> &sh,
                     const std::vector<bool> &th, MappingSuggestions &out) {
  const auto a = rest_branches(s), b = rest_branches(t);
  std::set<int> used;
  for (int j : out.map.target_to_source)
    if (j >= 0)
      used.insert(j);
  auto axes = aligned_rest_axes(a, b, out.map);
  std::set<int> geometric_ties;
  auto children = [&](std::size_t sp, std::size_t tp) {
    auto extent = [](const auto &branches, const auto &children) {
      double v = 0;
      for (int j : children)
        v = std::max(v, branches[j].length + branches[j].reach);
      return v;
    };
    const double sa = extent(a, a[sp].children), sb = extent(b, b[tp].children);
    if (!(sa > 0 && sb > 0))
      return;
    struct Choice {
      int joint = -1;
      double best = 1e30, next = 1e30;
      void add(int j, double x) {
        if (x < best) {
          next = best;
          best = x;
          joint = j;
        } else
          next = std::min(next, x);
      }
      bool clear() const { return joint >= 0 && best <= .28 && next - best > .075; }
    };
    std::map<int, Choice> from, to;
    std::map<int, std::vector<std::pair<double, int>>> ranked;
    for (int v : b[tp].children) {
      if ((out.joints[v].evidence != MappingEvidence::Unmapped && !geometric_ties.count(v)) ||
          th[v])
        continue;
      for (int u : a[sp].children) {
        if (used.count(u) || sh[u] || s.joints()[u].end_site != t.joints()[v].end_site ||
            (!out.source_roles[u].empty() && !out.target_roles[v].empty() &&
             out.source_roles[u] != out.target_roles[v]))
          continue;
        if (a[u].children.empty() != b[v].children.empty())
          continue;
        if (sp == s.size() && tp == t.size() &&
            std::abs(double(a[u].descendants) - double(b[v].descendants)) >
                .25 * std::max(a[u].descendants, b[v].descendants))
          continue;
        double cost = std::abs(a[u].length / sa - b[v].length / sb) +
                      std::abs(a[u].reach / sa - b[v].reach / sb) +
                      .15 * std::abs(a[u].bend - b[v].bend) +
                      .25 * std::abs(double(a[u].children.size()) - double(b[v].children.size())) +
                      .2 * std::abs(std::log1p(a[u].descendants) - std::log1p(b[v].descendants));
        if (axes && sp < s.size() && a[u].length > 0 && b[v].length > 0) {
          auto source_direction = (a[u].point - a[sp].point) / a[u].length;
          auto target_direction = (b[v].point - b[tp].point) / b[v].length;
          cost += .5 * ((*axes) * source_direction - target_direction).norm();
        }
        from[v].add(u, cost);
        to[u].add(v, cost);
        if (cost <= .28)
          ranked[v].emplace_back(cost, u);
      }
    }
    for (const auto &[v, c] : from) {
      if (c.clear() && to[c.joint].clear() && to[c.joint].joint == v) {
        out.map.target_to_source[v] = c.joint;
        used.insert(c.joint);
        geometric_ties.erase(v);
        out.joints[v] = {MappingEvidence::RestGeometry,
                         {c.joint},
                         "Parent, branch lengths, branching, and rest bend"};
      } else if (!ranked[v].empty()) {
        std::sort(ranked[v].begin(), ranked[v].end());
        auto &row = out.joints[v];
        row.evidence = MappingEvidence::Ambiguous;
        geometric_ties.insert(v);
        row.candidates.clear();
        row.explanation = "Competing rest-geometry matches";
        for (auto [cost, j] : ranked[v])
          if (cost - c.best <= .075)
            row.candidates.push_back(j);
      }
    }
  };
  bool had_axes = bool(axes);
  auto traverse = [&] {
    children(s.size(), t.size());
    for (int j : t.traversal()) {
      int source = out.map.target_to_source[j];
      if (source >= 0)
        children(std::size_t(source), std::size_t(j));
    }
  };
  traverse();
  if (!had_axes && !geometric_ties.empty() && (axes = aligned_rest_axes(a, b, out.map)))
    traverse();
}
} // namespace
template <class S>
MappingSuggestions suggest_mapping(const SkeletonT<S> &s, const SkeletonT<S> &t,
                                   const MappingSuggestionOptions &o) {
  MappingSuggestions out;
  out.map.target_to_source.assign(t.size(), -1);
  out.joints.resize(t.size());
  for (std::size_t j = 0; j < s.size(); ++j)
    out.source_roles.push_back(role(s, int(j)));
  for (std::size_t j = 0; j < t.size(); ++j)
    out.target_roles.push_back(role(t, int(j)));
  const auto source_hints = apply_role_hints(s, o.source_roles, out.source_roles),
             target_hints = apply_role_hints(t, o.target_roles, out.target_roles);
  std::vector<int> ranks(t.size(), 0);
  std::set<int> locked, used;
  for (const auto &v : o.overrides) {
    if (v.target < 0 || v.target >= int(t.size()) || v.source < -1 || v.source >= int(s.size()) ||
        !locked.insert(v.target).second || (v.source >= 0 && !used.insert(v.source).second))
      throw std::invalid_argument("Invalid/duplicate mapping override");
    out.map.target_to_source[v.target] = v.source;
    ranks[v.target] = 6;
    out.joints[v.target] = {MappingEvidence::Manual,
                            v.source < 0 ? std::vector<int>{} : std::vector<int>{v.source},
                            "Explicit override"};
  }
  for (std::size_t b = 0; b < t.size(); ++b)
    if (!locked.count(int(b))) {
      auto &row = out.joints[b];
      for (std::size_t a = 0; a < s.size(); ++a) {
        if (s.joints()[a].end_site != t.joints()[b].end_site || used.count(int(a)))
          continue;
        if ((o.common_roles || source_hints[a] || target_hints[b]) &&
            !out.source_roles[a].empty() && !out.target_roles[b].empty() &&
            out.source_roles[a] != out.target_roles[b])
          continue;
        int rank = 0;
        if (s.joints()[a].name == t.joints()[b].name)
          rank = 5;
        else if (o.normalize_names &&
                 normalized_name(s.joints()[a].name) == normalized_name(t.joints()[b].name))
          rank = 4;
        else {
          if (source_hints[a] || target_hints[b]) {
            if (!out.source_roles[a].empty() && out.source_roles[a] == out.target_roles[b])
              rank = 3;
          } else
            for (const auto &label : t.joints()[b].labels)
              if (label.compare(0, 5, "role.") == 0 &&
                  std::find(s.joints()[a].labels.begin(), s.joints()[a].labels.end(), label) !=
                      s.joints()[a].labels.end())
                rank = 3;
          if (!rank && o.common_roles && !out.source_roles[a].empty() &&
              out.source_roles[a] == out.target_roles[b])
            rank = 2;
        }
        if (rank > ranks[b]) {
          ranks[b] = rank;
          row.candidates.clear();
        }
        if (rank && rank == ranks[b])
          row.candidates.push_back(int(a));
      }
      if (row.candidates.size() == 1)
        out.map.target_to_source[b] = row.candidates[0];
    }
  for (std::size_t b = 0; b < t.size(); ++b)
    if (!locked.count(int(b))) {
      int a = out.map.target_to_source[b];
      if (a >= 0)
        for (std::size_t k = 0; k < t.size(); ++k)
          if (k != b && out.joints[k].candidates == std::vector<int>{a} && ranks[k] >= ranks[b]) {
            out.map.target_to_source[b] = -1;
            break;
          }
      auto &row = out.joints[b];
      if (row.candidates.empty()) {
        row.evidence = MappingEvidence::Unmapped;
        row.explanation = "No supported name or role correspondence";
      } else if (out.map.target_to_source[b] < 0) {
        row.evidence = MappingEvidence::Ambiguous;
        row.explanation = "Ambiguous candidates or source already assigned; choose manually";
      } else {
        const bool named =
            ranks[b] == 3 && (target_hints[b] || source_hints[out.map.target_to_source[b]]);
        row.evidence = ranks[b] == 5   ? MappingEvidence::ExactName
                       : ranks[b] == 4 ? MappingEvidence::NormalizedName
                       : named         ? MappingEvidence::NamedRole
                       : ranks[b] == 3 ? MappingEvidence::Label
                                       : MappingEvidence::CommonRole;
        row.explanation = ranks[b] == 5   ? "Exact name"
                          : ranks[b] == 4 ? "Normalized name"
                          : named         ? "Caller-supplied joint role; verify correspondence"
                          : ranks[b] == 3 ? "Matching role label"
                                          : "Common role alias; verify anatomy";
      }
    }
  if (o.rest_geometry)
    geometric_pairs(s, t, source_hints, target_hints, out);
  auto root = [](const std::vector<std::string> &roles) {
    int found = -1;
    for (std::size_t j = 0; j < roles.size(); ++j)
      if (roles[j] == "pelvis") {
        if (found >= 0)
          return -1;
        found = int(j);
      }
    return found;
  };
  out.source_root = root(out.source_roles);
  out.target_root = root(out.target_roles);
  if (out.source_root < 0 && out.target_root < 0 &&
      std::count(out.source_roles.begin(), out.source_roles.end(), "pelvis") == 0 &&
      std::count(out.target_roles.begin(), out.target_roles.end(), "pelvis") == 0) {
    int source = -1, target = -1;
    for (int j : t.traversal()) {
      int mapped = out.map.target_to_source[j];
      if (t.joints()[j].parent >= 0 || mapped < 0 || s.joints()[mapped].parent >= 0)
        continue;
      if (target >= 0) {
        target = -1;
        break;
      }
      source = mapped;
      target = j;
    }
    if (target >= 0) {
      out.target_root = target;
      out.source_root = source;
    }
  }
  check_map(s, t, out.map);
  return out;
}
template <class S>
ReferenceCalibrationT<S> calibrate_reference(const PoseT<S> &source, const PoseT<S> &target,
                                             const SkeletonMap &map,
                                             const ReferenceCalibrationOptions &o) {
  reference_ok(source);
  reference_ok(target);
  check_map(*source.skeleton, *target.skeleton, map);
  if (!o.world_alignment.coeffs().allFinite() ||
      std::abs(o.world_alignment.squaredNorm() - 1) > 1e-6)
    throw std::invalid_argument("Invalid reference alignment");
  std::set<int> selected;
  for (int j : o.target_joints)
    if (j < 0 || j >= int(target.local.size()) || !selected.insert(j).second)
      throw std::invalid_argument("Invalid calibration joint selection");
  ReferenceCalibrationT<S> out;
  out.source = source;
  const auto target_world = forward_kinematics(target);
  const auto original_rotations = forward_rotations(source);
  const Quat<S> alignment = o.world_alignment.cast<S>();
  std::vector<std::vector<int>> children(target.local.size());
  for (int j : target.skeleton->traversal())
    if (map.target_to_source[j] >= 0) {
      int p = target.skeleton->joints()[j].parent;
      bool bypassed = false;
      while (p >= 0) {
        if (map.target_to_source[p] >= 0) {
          if (below(*source.skeleton, map.target_to_source[j], map.target_to_source[p])) {
            children[p].push_back(j);
            break;
          }
          out.edge_diagnostics.push_back({p, j, map.target_to_source[p], map.target_to_source[j],
                                          ReferenceEdgeStatus::BypassedAncestor});
          bypassed = true;
        }
        p = target.skeleton->joints()[p].parent;
      }
      if (p < 0 && bypassed)
        out.edge_diagnostics.push_back(
            {-1, j, -1, map.target_to_source[j], ReferenceEdgeStatus::NoCompatibleAncestor});
    }
  // Process in SOURCE traversal order so a later parent cannot invalidate an earlier fit.
  for (int s : source.skeleton->traversal()) {
    auto it = std::find(map.target_to_source.begin(), map.target_to_source.end(), s);
    if (it == map.target_to_source.end())
      continue;
    int t = int(it - map.target_to_source.begin());
    if (!selected.empty() && !selected.count(t))
      continue;
    auto g = forward_kinematics(out.source);
    const auto rotations = forward_rotations(out.source);
    const int parent = source.skeleton->joints()[s].parent;
    Mat3<S> parent_linear = Mat3<S>::Identity();
    if (parent >= 0)
      parent_linear = g[parent].template block<3, 3>(0, 0);
    Eigen::FullPivLU<Mat3<S>> inverse(parent_linear);
    if (!parent_linear.allFinite() || !inverse.isInvertible())
      throw std::invalid_argument("Reference calibration has a singular source parent transform");
    std::vector<Vec3<S>> from, to;
    for (int c : children[t]) {
      Vec3<S> a =
          g[map.target_to_source[c]].template block<3, 1>(0, 3) - g[s].template block<3, 1>(0, 3);
      Vec3<S> b = alignment.conjugate() * Vec3<S>(target_world[c].template block<3, 1>(0, 3) -
                                                  target_world[t].template block<3, 1>(0, 3));
      // Fit in the parent frame where a local rotation is a rigid operation.
      // An anisotropic parent would invalidate a world-space rigid fit.
      a = inverse.solve(a).eval();
      b = inverse.solve(b).eval();
      if (a.norm() > S(1e-6) && b.norm() > S(1e-6)) {
        from.push_back(a.normalized());
        to.push_back(b.normalized());
        out.target_edges.push_back({t, c});
      }
    }
    const Quat<S> qp = parent < 0 ? Quat<S>::Identity() : rotations[parent];
    const Quat<S> current = out.source.local[s].rotation;
    if (from.empty()) {
      if (o.preserve_terminal_orientation && children[t].empty())
        out.source.local[s].rotation = normalized<S>(qp.conjugate() * original_rotations[s]);
      out.skipped.push_back(s);
      continue;
    }
    Mat3<S> h = Mat3<S>::Zero();
    for (std::size_t k = 0; k < from.size(); ++k)
      h += to[k] * from[k].transpose();
    Eigen::JacobiSVD<Mat3<S>> svd(h, Eigen::ComputeFullU | Eigen::ComputeFullV);
    Quat<S> delta;
    if (from.size() == 1 || svd.singularValues()[1] < S(1e-5)) {
      delta = Quat<S>::FromTwoVectors(from[0], to[0]);
      out.twist_unconstrained.push_back(s);
    } else {
      Mat3<S> correction = Mat3<S>::Identity();
      correction(2, 2) =
          (svd.matrixU() * svd.matrixV().transpose()).determinant() < 0 ? S(-1) : S(1);
      delta = Quat<S>(svd.matrixU() * correction * svd.matrixV().transpose());
    }
    out.source.local[s].rotation = normalized<S>(delta * current);
    out.adjusted.push_back(s);
  }
  const auto final = forward_kinematics(out.source);
  for (const auto &e : out.target_edges) {
    Vec3<S> a = alignment * Vec3<S>(final[map.target_to_source[e[1]]].template block<3, 1>(0, 3) -
                                    final[map.target_to_source[e[0]]].template block<3, 1>(0, 3));
    Vec3<S> b = target_world[e[1]].template block<3, 1>(0, 3) -
                target_world[e[0]].template block<3, 1>(0, 3);
    out.direction_residuals.push_back(
        std::acos(std::clamp(a.normalized().dot(b.normalized()), S(-1), S(1))));
  }
  return out;
}
template <class S>
RetargetProfileT<S> make_retarget_profile(std::shared_ptr<const SkeletonT<S>> s,
                                          std::shared_ptr<const SkeletonT<S>> t,
                                          const SkeletonMap &map, const RetargetOptions &o) {
  RetargetProfileT<S> p;
  p.source_reference = rest_pose(s);
  p.target_reference = rest_pose(t);
  p.map = map;
  p.options = o;
  p.cleanup.max_stretch = 1;
  p.cleanup.root_filter_radius = 0;
  for (int j : t->traversal())
    if (t->joints()[j].parent < 0) {
      p.cleanup.root = j;
      break;
    }
  validate(p);
  return p;
}
template <class S> void validate(const RetargetProfileT<S> &p) {
  reference_ok(p.source_reference);
  reference_ok(p.target_reference);
  check_map(*p.source_reference.skeleton, *p.target_reference.skeleton, p.map);
  SampledMotionT<S> one;
  one.skeleton = reference_rig(p.source_reference);
  one.local = p.source_reference.local;
  (void)retarget(one, reference_rig(p.target_reference), p.map, p.options);
  if (!p.feet.empty()) {
    one.skeleton = p.target_reference.skeleton;
    one.local = p.target_reference.local;
    // A reusable profile has no clip timeline yet. Frame bounds are checked
    // against the actual motion when cleanup runs.
    auto settings = p.cleanup;
    std::set<std::size_t> fixed;
    for (auto f : settings.temporal.fixed_frames)
      if (!fixed.insert(f).second)
        throw std::invalid_argument("Repeated profile fixed frame");
    settings.temporal.fixed_frames.clear();
    (void)cleanup_footskate(one, p.feet, std::vector<FootPlantT<S>>{}, settings);
  }
}
template <class S>
RetargetResultT<S> retarget(const SampledMotionT<S> &source, const RetargetProfileT<S> &p) {
  validate(p);
  validate(source);
  if (!compatible(*source.skeleton, *p.source_reference.skeleton))
    throw std::invalid_argument("Source rig differs from retarget profile");
  auto input = source;
  input.skeleton = reference_rig(p.source_reference);
  auto result = retarget(input, reference_rig(p.target_reference), p.map, p.options);
  result.motion.skeleton = p.target_reference.skeleton;
  return result;
}
template <class S>
ContactTrackT<S> detect_foot_contacts(const SampledMotionT<S> &m,
                                      const std::vector<FootLimbT<S>> &feet,
                                      const ContactDetectionOptions &o) {
  validate(m);
  if (feet.empty())
    throw std::invalid_argument("Select at least one foot");
  std::set<int> used;
  std::vector<JointT<S>> joints(feet.size());
  std::vector<int> indices;
  for (std::size_t k = 0; k < feet.size(); ++k) {
    int j = feet[k].chain[2];
    if (j < 0 || j >= int(m.skeleton->size()) || !used.insert(j).second ||
        !feet[k].heel.allFinite() || !feet[k].toe.allFinite() ||
        (feet[k].heel - feet[k].toe).norm() < S(1e-6))
      throw std::invalid_argument("Invalid detection foot");
    joints[k].name = "sole_" + std::to_string(k);
    indices.push_back(int(k));
  }
  SampledMotionT<S> proxy;
  proxy.skeleton = std::make_shared<const SkeletonT<S>>(joints);
  proxy.start = m.start;
  proxy.interval = m.interval;
  for (std::size_t f = 0; f < m.frames(); ++f) {
    auto g = forward_kinematics(sample(m, m.start + f * m.interval));
    for (const auto &foot : feet) {
      TransformT<S> tr;
      Vec3<S> point = (foot.heel + foot.toe) * S(.5);
      tr.translation =
          (g[foot.chain[2]] * Eigen::Matrix<S, 4, 1>(point.x(), point.y(), point.z(), 1))
              .template head<3>();
      proxy.local.push_back(tr);
    }
  }
  auto out = detect_contacts(proxy, indices, o);
  out.skeleton = m.skeleton;
  out.observed_joints = std::move(used);
  for (auto &c : out.contacts) {
    c.joint = feet[c.joint].chain[2];
    c.orientation.reset();
  }
  validate(out);
  return out;
}
template <class S>
RetargetPreviewT<S> preview_retarget(const SampledMotionT<S> &source, const RetargetProfileT<S> &p,
                                     const ContactTrackT<S> *contacts) {
  RetargetPreviewT<S> out;
  out.baseline = retarget(source, p).motion;
  out.motion = out.baseline;
  out.target_contacts.skeleton = out.baseline.skeleton;
  out.target_contacts.start = source.start;
  out.target_contacts.end = source.end();
  out.target_contacts.detection_valid = false;
  if (!contacts)
    return out;
  validate(*contacts);
  if (!compatible(*contacts->skeleton, *source.skeleton) || contacts->start < source.start - 1e-8 ||
      contacts->end > source.end() + 1e-8)
    throw std::invalid_argument("Contact track differs from source motion");
  if (p.feet.empty())
    throw std::invalid_argument("Set target foot landmarks before preserving contacts");
  out.target_contacts.start = contacts->start;
  out.target_contacts.end = contacts->end;
  out.target_contacts.observation_windows = contacts->observation_windows;
  out.target_contacts.observed_joints.emplace();
  for (const auto &foot : p.feet) {
    const int source_joint = p.map.target_to_source[foot.chain[2]];
    if (source_joint >= 0 && contact_joint_observed(*contacts, source_joint))
      out.target_contacts.observed_joints->insert(foot.chain[2]);
  }
  for (std::size_t k = 0; k < contacts->contacts.size(); ++k) {
    const auto &c = contacts->contacts[k];
    int target = -1;
    for (const auto &foot : p.feet)
      if (p.map.target_to_source[foot.chain[2]] == c.joint)
        target = foot.chain[2];
    if (target < 0) {
      out.unmapped_contacts.push_back(k);
      continue;
    }
    ContactT<S> row = c;
    row.joint = target;
    row.orientation.reset();
    row.position = joint_positions(sample(out.baseline, c.begin))[target];
    out.target_contacts.contacts.push_back(row);
  }
  if (out.target_contacts.contacts.empty())
    return out;
  out.plants = footplants(out.baseline, p.feet, out.target_contacts, p.cleanup.ground_height);
  auto corrected = cleanup_footskate(out.baseline, p.feet, out.plants, p.cleanup);
  out.motion = std::move(corrected.motion);
  out.reports = std::move(corrected.reports);
  out.satisfied = corrected.satisfied;
  out.contacts_applied = true;
  return out;
}
#define I(S)                                                                                       \
  template MappingSuggestions suggest_mapping(const SkeletonT<S> &, const SkeletonT<S> &,          \
                                              const MappingSuggestionOptions &);                   \
  template ReferenceCalibrationT<S> calibrate_reference(const PoseT<S> &, const PoseT<S> &,        \
                                                        const SkeletonMap &,                       \
                                                        const ReferenceCalibrationOptions &);      \
  template RetargetProfileT<S> make_retarget_profile(                                              \
      std::shared_ptr<const SkeletonT<S>>, std::shared_ptr<const SkeletonT<S>>,                    \
      const SkeletonMap &, const RetargetOptions &);                                               \
  template void validate(const RetargetProfileT<S> &);                                             \
  template RetargetResultT<S> retarget(const SampledMotionT<S> &, const RetargetProfileT<S> &);    \
  template ContactTrackT<S> detect_foot_contacts(const SampledMotionT<S> &,                        \
                                                 const std::vector<FootLimbT<S>> &,                \
                                                 const ContactDetectionOptions &);                 \
  template RetargetPreviewT<S> preview_retarget(                                                   \
      const SampledMotionT<S> &, const RetargetProfileT<S> &, const ContactTrackT<S> *);
I(float) I(double)
#undef I
} // namespace anima
