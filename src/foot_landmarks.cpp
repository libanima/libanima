// SPDX-License-Identifier: MPL-2.0
// See LICENSE in the libanima source distribution.
#include <Eigen/LU>
#include <algorithm>
#include <anima/foot_landmarks.h>
#include <anima/kinematics.h>
#include <cctype>
#include <cmath>
#include <limits>
#include <set>
namespace anima {
namespace {
bool suffix(const std::string &name, const std::string &tail) {
  return name.size() >= tail.size() &&
         name.compare(name.size() - tail.size(), tail.size(), tail) == 0;
}
template <class S>
int landmark_joint(const SkeletonT<S> &skeleton, const std::vector<int> &children, bool toe,
                   bool &ambiguous) {
  std::vector<int> labeled, named, tips;
  for (int j : children) {
    const auto &joint = skeleton.joints()[j];
    for (const auto &label : joint.labels)
      if (label == (toe ? "foot.toe" : "foot.heel"))
        labeled.push_back(j);
    std::string name;
    for (unsigned char c : joint.name)
      if (std::isalnum(c))
        name += char(std::tolower(c));
    if (toe ? (suffix(name, "toe") || suffix(name, "toes") || suffix(name, "toebase") ||
               suffix(name, "toetip") || suffix(name, "toeend") || suffix(name, "toe0"))
            : suffix(name, "heel"))
      named.push_back(j);
    if (joint.end_site)
      tips.push_back(j);
  }
  const auto &matches = !labeled.empty() ? labeled : !named.empty() ? named : tips;
  if (labeled.empty() && named.empty() && !toe)
    return -1;
  ambiguous = matches.size() > 1;
  return matches.size() == 1 ? matches.front() : -1;
}
template <class S> bool resolved(const FootLandmarksT<S> &f) {
  return f.chain[0] >= 0 && f.chain[1] >= 0 && f.chain[2] >= 0 && f.heel.offset && f.toe.offset &&
         f.heel.offset->allFinite() && f.toe.offset->allFinite() &&
         (*f.toe.offset - *f.heel.offset).norm() > S(1e-6);
}
} // namespace
template <class S> bool FootSetupT<S>::complete() const {
  return std::all_of(feet.begin(), feet.end(), [](const auto &f) { return resolved(f); });
}
template <class S> std::vector<FootLimbT<S>> FootSetupT<S>::limbs() const {
  if (!complete())
    throw std::invalid_argument("Unresolved or coincident foot landmarks; inspect setup.feet");
  std::vector<FootLimbT<S>> out;
  for (const auto &f : feet)
    out.push_back({f.chain, *f.heel.offset, *f.toe.offset});
  return out;
}
template <class S>
FootSetupT<S>
setup_foot_landmarks(const PoseT<S> &pose, const std::vector<FootLandmarkHintsT<S>> &hints,
                     const FootLandmarkOptions &o, const std::vector<SkinnedMeshT<S>> &meshes) {
  validate(pose);
  if (!o.up.allFinite() || o.up.norm() < 1e-8 || !std::isfinite(o.heel_fraction) ||
      o.heel_fraction <= 0 || !std::isfinite(o.min_foot_weight) || o.min_foot_weight <= 0 ||
      o.min_foot_weight > 1 || !std::isfinite(o.sole_band_fraction) || o.sole_band_fraction < 0 ||
      o.sole_band_fraction > 1 || !std::isfinite(o.end_band_fraction) || o.end_band_fraction < 0 ||
      o.end_band_fraction >= .5)
    throw std::invalid_argument("Invalid foot landmark options");
  const auto &sk = *pose.skeleton;
  const auto globals = forward_kinematics(pose);
  const Vec3<S> up = o.up.normalized().template cast<S>();
  std::vector<Matrix<S>> vertices;
  for (const auto &mesh : meshes)
    vertices.push_back(deform_mesh(mesh, pose).positions);
  FootSetupT<S> out;
  std::set<int> used;
  for (const auto &hint : hints) {
    if (hint.ankle < 0 || hint.ankle >= int(sk.size()) || sk.joints()[hint.ankle].end_site)
      throw std::invalid_argument("Invalid ankle joint");
    int knee = sk.joints()[hint.ankle].parent;
    int hip = knee < 0 ? -1 : sk.joints()[knee].parent;
    if (hip < 0 || sk.joints()[knee].rest.translation.norm() < S(1e-6) ||
        sk.joints()[hint.ankle].rest.translation.norm() < S(1e-6))
      throw std::invalid_argument("Ankle needs a nonzero consecutive hip/knee/ankle chain");
    FootLandmarksT<S> foot;
    foot.chain = {hip, knee, hint.ankle};
    for (int j : foot.chain)
      if (!used.insert(j).second)
        throw std::invalid_argument("Foot chains must be disjoint");
    auto descendants = subtree(sk, hint.ankle);
    descendants.erase(std::remove(descendants.begin(), descendants.end(), hint.ankle),
                      descendants.end());
    auto below = [&](int j) {
      return std::find(descendants.begin(), descendants.end(), j) != descendants.end();
    };
    const Mat4<S> &ankle = globals[hint.ankle];
    const Mat3<S> linear = ankle.template block<3, 3>(0, 0);
    if (std::abs(linear.determinant()) < S(1e-12))
      throw std::invalid_argument("Singular ankle transform");
    const Mat3<S> inverse = linear.inverse();
    const Vec3<S> origin = ankle.template block<3, 1>(0, 3);
    auto local = [&](const Vec3<S> &p) -> Vec3<S> { return inverse * (p - origin); };
    auto joint_point = [&](int j) -> Vec3<S> {
      return local(globals[j].template block<3, 1>(0, 3));
    };
    for (int j : {hint.heel_joint, hint.toe_joint})
      if (j != -1 && !below(j))
        throw std::invalid_argument("Foot landmark joint must descend from its ankle");
    for (const auto &p : {hint.heel, hint.toe, hint.forward})
      if (p && !p->allFinite())
        throw std::invalid_argument("Nonfinite foot landmark hint");
    bool heel_ambiguous = false, toe_ambiguous = false;
    int heel_joint = hint.heel_joint, toe_joint = hint.toe_joint;
    if (!hint.heel && heel_joint < 0)
      heel_joint = landmark_joint(sk, descendants, false, heel_ambiguous);
    if (!hint.toe && toe_joint < 0)
      toe_joint = landmark_joint(sk, descendants, true, toe_ambiguous);
    if (heel_ambiguous)
      foot.messages.push_back(
          "Multiple heel joints match; automatic heel joint selection skipped.");
    if (toe_ambiguous)
      foot.messages.push_back("Multiple toe joints match; automatic toe joint selection skipped.");
    auto supplied = [&](FootLandmarkT<S> &point, const std::optional<Vec3<S>> &p, int j) {
      if (p)
        point = {p, FootLandmarkSource::Supplied, -1};
      else if (j >= 0)
        point = {joint_point(j), FootLandmarkSource::Joint, j};
    };
    supplied(foot.heel, hint.heel, hint.heel_joint);
    supplied(foot.toe, hint.toe, hint.toe_joint);
    Vec3<S> forward = Vec3<S>::Zero();
    if (hint.forward)
      forward = *hint.forward;
    else if (foot.toe.offset)
      forward = linear * *foot.toe.offset;
    else if (toe_joint >= 0)
      forward = linear * joint_point(toe_joint);
    forward -= up * up.dot(forward);
    if (hint.forward && forward.norm() < S(1e-6))
      throw std::invalid_argument("Foot forward must have a nonzero component perpendicular to up");
    // Geometry is evaluated in the same calibration frame as the joint hints.
    std::vector<Vec3<S>> points;
    for (std::size_t m = 0; m < meshes.size(); ++m) {
      const auto &mesh = meshes[m];
      for (Eigen::Index v = 0; v < vertices[m].rows(); ++v) {
        S weight = 0;
        if (mesh.joint_nodes.empty())
          weight = mesh.mesh_node == hint.ankle || below(mesh.mesh_node) ? S(1) : S(0);
        else
          for (std::size_t c = 0; c < mesh.joint_nodes.size(); ++c)
            if (mesh.joint_nodes[c] == hint.ankle || below(mesh.joint_nodes[c]))
              weight += mesh.weights(v, c);
        if (weight >= S(o.min_foot_weight))
          points.push_back(vertices[m].row(v).transpose());
      }
    }
    if (!points.empty() && forward.norm() >= S(1e-6)) {
      forward.normalize();
      S bottom = std::numeric_limits<S>::max(), top = -bottom;
      for (const auto &p : points) {
        S y = up.dot(p - origin);
        bottom = std::min(bottom, y);
        top = std::max(top, y);
      }
      std::vector<Vec3<S>> sole;
      S back = std::numeric_limits<S>::max(), front = -back;
      for (const auto &p : points)
        if (up.dot(p - origin) <= bottom + S(o.sole_band_fraction) * (top - bottom) + S(1e-7)) {
          sole.push_back(p);
          S z = forward.dot(p - origin);
          back = std::min(back, z);
          front = std::max(front, z);
        }
      if (front - back > S(1e-6)) {
        Vec3<S> heel = Vec3<S>::Zero(), toe = Vec3<S>::Zero();
        int nh = 0, nt = 0;
        const S band = S(o.end_band_fraction) * (front - back) + S(1e-7);
        for (const auto &p : sole) {
          const S z = forward.dot(p - origin);
          if (z <= back + band) {
            heel += p;
            ++nh;
          }
          if (z >= front - band) {
            toe += p;
            ++nt;
          }
        }
        heel /= S(nh);
        toe /= S(nt);
        if (o.project_to_support_plane) {
          heel += up * (bottom - up.dot(heel - origin));
          toe += up * (bottom - up.dot(toe - origin));
          foot.messages.push_back("Geometry sole points projected to the lowest weighted support "
                                  "plane (rigid flat-sole assumption).");
        }
        if (!foot.heel.offset)
          foot.heel = {local(heel), FootLandmarkSource::Geometry, -1};
        if (!foot.toe.offset)
          foot.toe = {local(toe), FootLandmarkSource::Geometry, -1};
        foot.messages.push_back(
            "Sole points estimated from foot-weighted geometry in the calibration pose.");
      } else
        foot.messages.push_back(
            "Foot geometry has no usable heel-to-toe extent in its bottom band.");
    } else if (!meshes.empty())
      foot.messages.push_back(points.empty()
                                  ? "No geometry meets the foot influence threshold."
                                  : "Geometry needs a toe landmark or a forward direction.");
    if (!foot.heel.offset && heel_joint >= 0)
      foot.heel = {joint_point(heel_joint), FootLandmarkSource::Joint, heel_joint};
    if (!foot.toe.offset && toe_joint >= 0)
      foot.toe = {joint_point(toe_joint), FootLandmarkSource::Joint, toe_joint};
    if (!foot.heel.offset && !heel_ambiguous && foot.toe.offset && o.allow_heel_estimate) {
      const Vec3<S> toe = linear * *foot.toe.offset;
      const Vec3<S> horizontal = toe - up * up.dot(toe);
      if (horizontal.norm() > S(1e-6)) {
        foot.heel = {Vec3<S>(inverse * (up * up.dot(toe) - S(o.heel_fraction) * horizontal)),
                     FootLandmarkSource::Estimated, -1};
        foot.messages.push_back(
            "Heel estimated from ankle-to-toe length and toe height; no measured heel available.");
      }
    }
    if (!foot.heel.offset)
      foot.messages.push_back(
          "Heel unresolved; provide geometry, a heel joint, or a local offset.");
    if (!foot.toe.offset)
      foot.messages.push_back(
          "Toe unresolved; provide a toe joint, local offset, or geometry with forward.");
    if (foot.heel.offset && foot.toe.offset && !resolved(foot))
      foot.messages.push_back("Heel and toe coincide; provide distinct landmarks.");
    out.feet.push_back(std::move(foot));
  }
  for (const auto &foot : out.feet)
    for (int p = sk.joints()[foot.chain[0]].parent; p >= 0; p = sk.joints()[p].parent)
      if (used.count(p))
        throw std::invalid_argument("Nested foot limbs are unsupported");
  return out;
}
template <class S>
FootSetupT<S> setup_foot_landmarks(const PoseT<S> &pose, const std::vector<int> &ankles,
                                   const FootLandmarkOptions &options,
                                   const std::vector<SkinnedMeshT<S>> &meshes) {
  std::vector<FootLandmarkHintsT<S>> hints;
  for (int ankle : ankles) {
    FootLandmarkHintsT<S> hint;
    hint.ankle = ankle;
    hints.push_back(hint);
  }
  return setup_foot_landmarks(pose, hints, options, meshes);
}
#define I(S)                                                                                       \
  template struct FootSetupT<S>;                                                                   \
  template FootSetupT<S> setup_foot_landmarks(                                                     \
      const PoseT<S> &, const std::vector<FootLandmarkHintsT<S>> &, const FootLandmarkOptions &,   \
      const std::vector<SkinnedMeshT<S>> &);                                                       \
  template FootSetupT<S> setup_foot_landmarks(const PoseT<S> &, const std::vector<int> &,          \
                                              const FootLandmarkOptions &,                         \
                                              const std::vector<SkinnedMeshT<S>> &);
I(float) I(double)
#undef I
} // namespace anima
