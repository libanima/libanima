// SPDX-License-Identifier: MPL-2.0
#include <Eigen/QR>
#include <algorithm>
#include <anima/kinematics.h>
#include <anima/stick_geometry.h>
#include <set>
namespace anima {
namespace {
// Rounded display for the supplied articulated humanoid and standalone hand. Recognition requires
// its complete named hierarchy; unrelated rigs retain their normal rendering.
// Find tips by parentage so exported BVH end-site names work as well.
template <class S>
std::vector<StickHandT<S>> stick_hands(const SkeletonT<S> &skeleton,
                                       const std::vector<Vec3<S>> &rest) {
  std::vector<StickHandT<S>> hands;
  const std::array<std::string, 5> names = {"Thumb", "Index", "Middle", "Ring", "Little"};
  const auto &joints = skeleton.joints();
  auto find = [&](const std::string &name) {
    for (std::size_t j = 0; j < joints.size(); ++j)
      if (joints[j].name == name)
        return int(j);
    return -1;
  };
  for (const std::string side : {"Left", "Right", ""}) {
    const bool standalone = side.empty();
    StickHandT<S> h;
    h.wrist = find(side + "Wrist");
    h.palm = find(standalone ? "Palm" : side + "Hand");
    if (h.wrist < 0 || h.palm < 0 || joints[h.palm].parent != h.wrist)
      continue;
    bool valid = true;
    for (int d = 0; d < 5; ++d) {
      auto &chain = h.digits[d];
      chain = {find(side + names[d] + "Base"), find(side + names[d] + "Middle"),
               find(side + names[d] + (standalone ? "Tip" : "Distal")), -1};
      int parent = d == 0 && !standalone ? h.wrist : h.palm;
      for (int k = 0; k < 3; ++k) {
        valid = valid && chain[k] >= 0 && joints[chain[k]].parent == parent;
        parent = chain[k];
      }
      for (std::size_t j = 0; j < joints.size(); ++j)
        if (joints[j].parent == chain[2] && joints[j].end_site)
          chain[3] = int(j);
      valid = valid && chain[3] >= 0;
    }
    if (!valid)
      continue;
    h.scale = (rest[h.palm] - rest[h.wrist]).norm() / .045;
    if (standalone)
      h.local_basis =
          Quat<S>::FromTwoVectors(Vec3<S>::UnitX(), Vec3<S>::UnitZ()).toRotationMatrix();
    if (h.scale > 1e-8)
      hands.push_back(h);
  }
  return hands;
}

// Cap nearby joint radii by their rest-pose separation. Finger thickness therefore
// follows the rig's scale rather than the full character height or joint names.
template <class S>
std::vector<double> stick_joint_radii(const std::vector<Vec3<S>> &rest,
                                      const std::vector<int> &parents, double body_radius) {
  std::vector<double> radii(rest.size(), body_radius);
  std::vector<int> long_links(rest.size(), 0);
  std::vector<int> cluster(rest.size());
  for (std::size_t j = 0; j < rest.size(); ++j)
    cluster[j] = int(j);
  auto root = [&](int j) {
    while (cluster[j] != j)
      j = cluster[j];
    return j;
  };
  for (std::size_t j = 0; j < rest.size(); ++j) {
    const int p = parents[j];
    if (p >= 0) {
      const double length = (rest[j] - rest[p]).norm();
      if (length >= 3 * body_radius) {
        ++long_links[j];
        ++long_links[p];
      }
      // BVH hands can branch through tiny or coincident metacarpal helper joints.
      // Count branches after collapsing those helpers, without modifying the rig.
      if (length < body_radius)
        cluster[root(int(j))] = root(p);
    }
  }
  std::vector<int> branches(rest.size(), 0);
  for (std::size_t j = 0; j < rest.size(); ++j) {
    const int p = parents[j];
    if (p >= 0 && root(p) != root(int(j)) && (rest[j] - rest[p]).norm() < 4 * body_radius)
      ++branches[root(p)];
  }
  if (std::none_of(branches.begin(), branches.end(), [](int n) { return n >= 3; }))
    return radii;
  std::vector<bool> detail(rest.size(), false);
  for (std::size_t j = 0; j < rest.size(); ++j) {
    int p = int(j);
    while (p >= 0) {
      if (branches[root(p)] >= 3) {
        // Retain the incoming wrist connection; shrink the helper/finger descendants.
        detail[j] = parents[j] >= 0 && (root(parents[j]) == root(int(j)) || int(j) != p);
        break;
      }
      p = parents[p];
    }
    if (detail[j])
      radii[j] = .42 * body_radius;
  }
  for (std::size_t j = 0; j < rest.size(); ++j) {
    const int p = parents[j];
    if (p < 0 || !detail[j])
      continue;
    const double length = (rest[j] - rest[p]).norm();
    if (length < .5 * body_radius)
      continue;
    // Short links need space for neighboring fingers. Ordinary body links retain
    // the existing thickness; zero-length helper nodes do not collapse it.
    const double limit = length < 3 * body_radius ? .24 * length : body_radius;
    // A small side branch must not shrink the main limb passing through a joint.
    // For example, a thumb attaches beside the wrist-to-palm connection.
    if (detail[j] && long_links[j] < 2)
      radii[j] = std::min(radii[j], limit);
    if (detail[p] && long_links[p] < 2)
      radii[p] = std::min(radii[p], limit);
  }
  return radii;
}

} // namespace
template <class S>
StickGeometryT<S> stick_geometry(const SkeletonT<S> &sk, const std::vector<int> &selection) {
  auto ptr = std::make_shared<const SkeletonT<S>>(sk);
  auto rest = joint_positions(rest_pose(ptr));
  auto selected = selection.empty() ? sk.traversal() : selection;
  std::set<int> used;
  for (int j : selected)
    if (j < 0 || j >= int(sk.size()) || !used.insert(j).second)
      throw std::invalid_argument("Invalid stick selection");
  if (selected.empty())
    throw std::invalid_argument("Empty stick skeleton");
  Vec3<S> lo = rest[selected.front()], hi = lo;
  std::vector<int> parents(sk.size(), -1);
  for (int j : selected) {
    lo = lo.cwiseMin(rest[j]);
    hi = hi.cwiseMax(rest[j]);
    int p = sk.joints()[j].parent;
    while (p >= 0 && !used.count(p))
      p = sk.joints()[p].parent;
    parents[j] = p;
  }
  StickGeometryT<S> out;
  out.height = std::max(S(.01), (hi - lo).maxCoeff());
  out.body_radius = S(.014) * out.height;
  auto radii = stick_joint_radii(rest, parents, double(out.body_radius));
  for (double r : radii) {
    out.bone_radii.push_back(S(r));
    out.joint_radii.push_back(S(r * 1.18));
  }
  out.hands = stick_hands(sk, rest);
  out.hands.erase(std::remove_if(out.hands.begin(), out.hands.end(),
                                 [&](const auto &h) {
                                   if (!used.count(h.wrist) || !used.count(h.palm))
                                     return true;
                                   for (const auto &digit : h.digits)
                                     for (int j : digit)
                                       if (!used.count(j))
                                         return true;
                                   return false;
                                 }),
                  out.hands.end());
  for (const auto &h : out.hands) {
    out.bone_radii[h.wrist] = std::max(out.body_radius, S(.015) * h.scale);
    out.joint_radii[h.wrist] = S(1.18) * out.bone_radii[h.wrist];
    for (int d = 0; d < 5; ++d)
      for (int k = 0; k < 4; ++k) {
        int j = h.digits[d][k];
        out.bone_radii[j] = h.radius(d) * S(k == 3 ? .9 : 1);
        out.joint_radii[j] = out.bone_radii[j];
      }
  }
  return out;
}
template <class S>
SkinPointT<S> stick_tip_point(const PoseT<S> &p, int tip, const std::optional<Vec3<S>> &direction,
                              const std::optional<Vec3<S>> &override) {
  validate(p);
  if (tip < 0 || tip >= int(p.local.size()))
    throw std::invalid_argument("Invalid stick tip");
  if (override)
    return joint_point<S>(tip, *override);
  for (const auto &j : p.skeleton->joints())
    if (j.parent == tip)
      throw std::invalid_argument("Stick tip must be a leaf");
  auto g = forward_kinematics(p);
  int parent = p.skeleton->joints()[tip].parent;
  if (!direction && parent < 0)
    throw std::invalid_argument("Stick tip needs a parent or direction");
  Vec3<S> d =
      direction ? *direction
                : Vec3<S>(g[tip].template block<3, 1>(0, 3) - g[parent].template block<3, 1>(0, 3));
  if (!d.allFinite() || d.norm() < S(1e-8))
    throw std::invalid_argument("Invalid stick tip direction");
  const Mat3<S> linear = g[tip].template block<3, 3>(0, 0);
  const Vec3<S> world = d.normalized() * stick_geometry(*p.skeleton).joint_radii[tip];
  const Vec3<S> local = linear.completeOrthogonalDecomposition().solve(world);
  if ((linear * local - world).norm() > S(1e-5) * std::max(S(1), world.norm()))
    throw std::domain_error("Stick tip direction is outside the scaled transform range");
  return joint_point<S>(tip, local);
}
#define I(S)                                                                                       \
  template StickGeometryT<S> stick_geometry(const SkeletonT<S> &, const std::vector<int> &);       \
  template SkinPointT<S> stick_tip_point(const PoseT<S> &, int, const std::optional<Vec3<S>> &,    \
                                         const std::optional<Vec3<S>> &);
I(float) I(double)
#undef I
} // namespace anima
