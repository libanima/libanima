// SPDX-License-Identifier: MPL-2.0
// See LICENSE in the libanima source distribution.
#include <algorithm>
#include <anima/kinematics.h>
#include <anima/surface_retarget.h>
#include <cmath>
#include <set>

namespace anima {
template <class S>
SkinPointT<S> bind_landmark(const CharacterT<S> &c, const PoseT<S> &p,
                            const SurfaceLandmarkT<S> &landmark) {
  validate(p);
  if (!c.skeleton || !compatible(*c.skeleton, *p.skeleton))
    throw std::invalid_argument("Surface landmark skeleton mismatch");
  if (const auto *point = std::get_if<SkinPointT<S>>(&landmark)) {
    validate(*point, *p.skeleton);
    return *point;
  }
  const auto &m = std::get<MeshLandmark>(landmark);
  if (m.mesh >= c.meshes.size() || !m.barycentric.allFinite())
    throw std::invalid_argument("Invalid surface landmark mesh/coordinates");
  return bind_surface_point(c.meshes[m.mesh], p, m.triangle,
                            Vec3<S>(m.barycentric.template cast<S>()));
}
namespace {
template <class S> double strength(const SurfaceContactT<S> &c, double time) {
  if (time < c.begin || time > c.end)
    return 0;
  double w = 1;
  if (c.fade_in > 0)
    w = std::min(w, (time - c.begin) / c.fade_in);
  if (c.fade_out > 0)
    w = std::min(w, (c.end - time) / c.fade_out);
  // Smoothstep has zero slope at both ends, including contact release.
  return w * w * (3 - 2 * w);
}
template <class S>
SurfaceRetargetPoseT<S> correct(const CharacterT<S> &source, const PoseT<S> &p,
                                const CharacterT<S> &target, const PoseT<S> &baseline,
                                const SurfaceRetargetOptionsT<S> &o, double time) {
  if (!std::isfinite(time))
    throw std::invalid_argument("Nonfinite surface retarget time");
  SurfaceRetargetPoseT<S> out;
  out.baseline = baseline;
  std::vector<SkinPointT<S>> sp, tp;
  for (const auto &c : o.correspondences) {
    sp.push_back(bind_landmark(source, p, c.source));
    tp.push_back(bind_landmark(target, baseline, c.target));
  }
  auto index = [&](std::size_t i) {
    if (i >= tp.size())
      throw std::invalid_argument("Surface correspondence index out of range");
  };
  auto weight = [](double w) {
    if (!std::isfinite(w) || w <= 0)
      throw std::invalid_argument("Invalid surface retarget weight");
  };
  IKPriorityT<S> contact, relation, posture;
  std::vector<Vec3<S>> effective;
  for (std::size_t i = 0; i < o.contacts.size(); ++i) {
    const auto &c = o.contacts[i];
    index(c.correspondence);
    weight(c.weight);
    validate(c.reference);
    if (!std::isfinite(c.begin) || !std::isfinite(c.end) || c.end < c.begin ||
        !std::isfinite(c.fade_in) || !std::isfinite(c.fade_out) || c.fade_in < 0 ||
        c.fade_out < 0 || c.fade_in > c.end - c.begin || c.fade_out > c.end - c.begin ||
        !c.local_point.allFinite())
      throw std::invalid_argument("Invalid surface contact interval/anchor");
    const double w = strength(c, time);
    if (w == 0)
      continue;
    const auto frame = sample(c.reference, time);
    const Vec3<S> requested = frame.rotation * c.local_point + frame.translation;
    const Vec3<S> original = skin_point(baseline, tp[c.correspondence]);
    const Vec3<S> goal = original + S(w) * (requested - original);
    contact.point_targets.push_back({tp[c.correspondence], goal, c.weight});
    effective.push_back(goal);
    SurfaceContactReportT<S> report;
    report.contact = i;
    report.strength = w;
    out.report.contacts.push_back(report);
  }
  for (const auto &b : o.obstacles) {
    index(b.correspondence);
    contact.separations.push_back({tp[b.correspondence], b.geometry, b.clearance, b.weight});
  }
  for (const auto &r : o.relationships) {
    index(r.first);
    index(r.second);
    weight(r.weight);
    if (r.first == r.second || !std::isfinite(r.scale) || r.scale <= 0)
      throw std::invalid_argument("Invalid surface relationship pair/scale");
    const Vec3<S> displacement =
        S(r.scale) * (o.transfer.world_alignment.template cast<S>() *
                      (skin_point(p, sp[r.second]) - skin_point(p, sp[r.first])));
    relation.relationships.push_back({tp[r.first], tp[r.second], displacement, S(r.weight)});
  }
  PriorityIKOptions solver = o.solver;
  if (solver.active_joints.empty())
    for (int j : target.skeleton->traversal())
      if (target.skeleton->joints()[j].parent >= 0 && !target.skeleton->joints()[j].end_site)
        solver.active_joints.push_back(j);
  if (solver.active_joints.empty())
    throw std::invalid_argument("Surface retargeting requires an active rotational joint");
  std::set<int> limits;
  for (const auto &l : solver.limits)
    limits.insert(l.joint);
  for (const auto &l : o.transfer.limits) {
    if (!limits.insert(l.joint).second)
      throw std::invalid_argument("Duplicate transfer/surface joint limit");
    solver.limits.push_back(l);
  }
  std::vector<IKPriorityT<S>> levels;
  if (!contact.point_targets.empty() || !contact.separations.empty()) {
    out.report.contact_level = int(levels.size());
    levels.push_back(std::move(contact));
  }
  if (!relation.relationships.empty()) {
    out.report.relationship_level = int(levels.size());
    levels.push_back(std::move(relation));
  }
  if (o.preserve_posture) {
    for (const auto &t : baseline.local)
      posture.reference_rotations.push_back(t.rotation);
    out.report.posture_level = int(levels.size());
    levels.push_back(std::move(posture));
  }
  const auto solved = solve_ik_prioritized(baseline, levels, solver);
  out.pose = solved.pose;
  out.report.status = solved.status;
  out.report.levels = solved.levels;
  for (std::size_t i = 0; i < out.report.contacts.size(); ++i) {
    auto &r = out.report.contacts[i];
    const auto &c = o.contacts[r.contact];
    const auto frame = sample(c.reference, time);
    const Vec3<S> position = skin_point(out.pose, tp[c.correspondence]);
    r.local_position = frame.rotation.conjugate() * (position - frame.translation);
    r.requested_error = (r.local_position - c.local_point).norm();
    r.effective_error = (position - effective[i]).norm();
  }
  return out;
}
} // namespace
template <class S>
SurfaceRetargetPoseT<S> retarget_surface_pose(const CharacterT<S> &source, const PoseT<S> &pose,
                                              const CharacterT<S> &target, const SkeletonMap &map,
                                              const SurfaceRetargetOptionsT<S> &o, double time) {
  validate(source);
  validate(target);
  validate(pose);
  if (!compatible(*source.skeleton, *pose.skeleton))
    throw std::invalid_argument("Surface retarget source skeleton mismatch");
  const auto base = retarget_pose(pose, target.skeleton, map, o.transfer);
  auto out = correct(source, pose, target, base.pose, o, time);
  out.mapping = base.mapping;
  return out;
}
template <class S>
SurfaceRetargetResultT<S> retarget_surfaces(const CharacterT<S> &source,
                                            const SampledMotionT<S> &motion,
                                            const CharacterT<S> &target, const SkeletonMap &map,
                                            const SurfaceRetargetOptionsT<S> &o) {
  validate(source);
  validate(target);
  validate(motion);
  if (!motion.frames() || !compatible(*source.skeleton, *motion.skeleton))
    throw std::invalid_argument("Surface retarget requires a compatible nonempty motion");
  for (const auto &c : o.contacts)
    if (c.begin < motion.start || c.end > motion.end())
      throw std::invalid_argument("Surface contact interval outside motion");
  SurfaceRetargetResultT<S> out;
  auto transferred = retarget(motion, target.skeleton, map, o.transfer);
  out.baseline = std::move(transferred.motion);
  out.warnings = std::move(transferred.warnings);
  out.motion = out.baseline;
  out.mapping = inspect_mapping(*source.skeleton, *target.skeleton, map);
  std::vector<std::optional<Vec3<S>>> previous(o.contacts.size());
  for (std::size_t f = 0; f < motion.frames(); ++f) {
    const double time = motion.start + f * motion.interval;
    auto p = sample(motion, time), b = sample(out.baseline, time);
    std::copy(motion.frame(f).begin(), motion.frame(f).end(), p.local.begin());
    std::copy(out.baseline.frame(f).begin(), out.baseline.frame(f).end(), b.local.begin());
    auto result = correct(source, p, target, b, o, time);
    std::copy(result.pose.local.begin(), result.pose.local.end(), out.motion.frame(f).begin());
    std::vector<std::optional<Vec3<S>>> next(previous.size());
    for (auto &r : result.report.contacts) {
      if (previous[r.contact]) {
        r.velocity_valid = true;
        r.sliding_speed = (r.local_position - *previous[r.contact]).norm() / S(motion.interval);
      }
      next[r.contact] = r.local_position;
    }
    previous = std::move(next);
    out.reports.push_back(std::move(result.report));
  }
  validate(out.motion);
  return out;
}
#define I(S)                                                                                       \
  template SkinPointT<S> bind_landmark(const CharacterT<S> &, const PoseT<S> &,                    \
                                       const SurfaceLandmarkT<S> &);                               \
  template SurfaceRetargetPoseT<S> retarget_surface_pose(                                          \
      const CharacterT<S> &, const PoseT<S> &, const CharacterT<S> &, const SkeletonMap &,         \
      const SurfaceRetargetOptionsT<S> &, double);                                                 \
  template SurfaceRetargetResultT<S> retarget_surfaces(                                            \
      const CharacterT<S> &, const SampledMotionT<S> &, const CharacterT<S> &,                     \
      const SkeletonMap &, const SurfaceRetargetOptionsT<S> &);
I(float) I(double)
#undef I
} // namespace anima
