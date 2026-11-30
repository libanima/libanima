// SPDX-License-Identifier: MPL-2.0
// See LICENSE in the libanima source distribution.
#include "split_events.h"
#include <algorithm>
#include <anima/kinematics.h>
#include <anima/rotations.h>
#include <anima/splicing.h>
#include <cmath>
#include <set>
namespace anima {
template <class S>
SpliceResultT<S> splice_motion(const SampledMotionT<S> &base, const SampledMotionT<S> &action,
                               const SpliceOptionsT<S> &o, const ContactScheduleT<S> *contacts) {
  validate(base);
  validate(action);
  const auto &skeleton = *base.skeleton;
  const int n = int(skeleton.size());
  if (!detail::aligned_sample_grids(base, action) || !compatible(skeleton, *action.skeleton) ||
      o.root < 0 || o.root >= n || skeleton.joints()[o.root].parent >= 0 ||
      o.mask.size() != std::size_t(n) ||
      (!o.influence.empty() && o.influence.size() != base.frames()))
    throw std::invalid_argument("Splicing requires aligned motions, a root, and a joint mask");
  for (const auto *values : {&o.mask, &o.influence})
    for (S w : *values)
      if (!std::isfinite(w) || w < 0 || w > 1)
        throw std::invalid_argument("Splice weights must be in [0,1]");
  for (const auto *joints : {&o.preserve_joints, &o.action_joints}) {
    std::set<int> seen;
    for (int j : *joints)
      if (j < 0 || j >= n || !seen.insert(j).second)
        throw std::invalid_argument("Invalid/duplicate splice goal joint");
  }
  PriorityIKOptions ik = o.ik;
  if (ik.active_joints.empty())
    for (int j : skeleton.traversal())
      if (skeleton.joints()[j].parent >= 0 && !skeleton.joints()[j].end_site)
        ik.active_joints.push_back(j);
  for (int j : ik.active_joints)
    if (j < 0 || j >= n || skeleton.joints()[j].parent < 0)
      throw std::invalid_argument("Splice correction cannot change root transforms");
  // An empty active list means auto-selection in the generic solver. A rig with
  // no nonroot rotational joints cannot use this correction workflow.
  if (ik.active_joints.empty())
    throw std::invalid_argument("Splicing needs a nonroot rotational joint");
  if (contacts) {
    validate(*contacts);
    if (!compatible(skeleton, *contacts->skeleton) ||
        std::abs(contacts->start - base.start) > 1e-9 ||
        std::abs(contacts->end - base.end()) > 1e-9)
      throw std::invalid_argument("Splice contact timeline/skeleton mismatch");
    std::set<int> limits;
    for (const auto &l : ik.limits)
      limits.insert(l.joint);
    for (const auto &l : contacts->limits) {
      if (!limits.insert(l.joint).second)
        throw std::invalid_argument("Duplicate schedule/splice joint limit");
      ik.limits.push_back(l);
    }
  }
  SpliceResultT<S> out;
  out.overlay = base;
  out.overlay.name = base.name + " + " + action.name;
  detail::select_event_tracks(out.overlay, base, action, o.events, o.events == EventPolicy::Merge);
  for (std::size_t f = 0; f < base.frames(); ++f) {
    const S influence = o.influence.empty() ? S(1) : o.influence[f];
    for (int j = 0; j < n; ++j) {
      const S weight = influence * o.mask[j];
      if (skeleton.joints()[j].parent >= 0 && weight > 0)
        out.overlay.frame(f)[j].rotation =
            slerp(base.frame(f)[j].rotation, action.frame(f)[j].rotation, weight);
    }
  }
  out.motion = out.overlay;
  for (std::size_t f = 0; f < base.frames(); ++f) {
    const double time = base.start + f * base.interval;
    const S influence = o.influence.empty() ? S(1) : o.influence[f];
    auto input = sample(out.overlay, time);
    // Read the exact sample rather than reinterpolating its floating-point time.
    // This also preserves root transforms and bone offsets bit for bit.
    std::copy(out.overlay.frame(f).begin(), out.overlay.frame(f).end(), input.local.begin());
    std::vector<Mat4<S>> bg, ag;
    forward_kinematics(skeleton, base.frame(f), bg);
    forward_kinematics(*action.skeleton, action.frame(f), ag);
    std::vector<Quat<S>> br, ar;
    forward_rotations(skeleton, base.frame(f), br);
    forward_rotations(skeleton, action.frame(f), ar);
    const Quat<S> root_delta = normalized<S>(br[o.root] * ar[o.root].conjugate());
    const Vec3<S> bp = bg[o.root].template block<3, 1>(0, 3),
                  ap = ag[o.root].template block<3, 1>(0, 3);
    // Interpolate the full aligned pose before extracting effector goals. This
    // gives the influence envelope a kinematic path through the source poses.
    auto goal = input;
    for (int j = 0; j < n; ++j) {
      auto donor = action.frame(f)[j];
      if (skeleton.joints()[j].parent < 0) {
        donor.translation = bp + root_delta * (donor.translation - ap);
        donor.rotation = normalized<S>(root_delta * donor.rotation);
      }
      goal.local[j].translation =
          (S(1) - influence) * base.frame(f)[j].translation + influence * donor.translation;
      goal.local[j].rotation = slerp(base.frame(f)[j].rotation, donor.rotation, influence);
    }
    const auto goal_globals = forward_kinematics(goal);
    const auto goal_rotations = forward_rotations(goal);
    std::vector<IKPriorityT<S>> levels;
    SpliceFrameReportT<S> report;
    report.frame = f;
    if (contacts) {
      auto targets =
          contact_targets(input, *contacts, time, ik.position_tolerance, ik.orientation_tolerance);
      report.contact_conflicts = std::move(targets.conflicts);
      if (!targets.effective.empty()) {
        report.contact_level = int(levels.size());
        IKPriorityT<S> contact_level;
        contact_level.targets = std::move(targets.effective);
        levels.push_back(std::move(contact_level));
      }
    }
    IKPriorityT<S> support, action_goals;
    for (int j : o.preserve_joints) {
      IKTargetT<S> target;
      target.joint = j;
      target.position = bg[j].template block<3, 1>(0, 3);
      if (o.preserve_orientations)
        target.orientation = br[j];
      support.targets.push_back(target);
    }
    for (int j : o.action_joints) {
      IKTargetT<S> target;
      target.joint = j;
      target.position = goal_globals[j].template block<3, 1>(0, 3);
      if (o.action_orientations)
        target.orientation = goal_rotations[j];
      action_goals.targets.push_back(target);
    }
    if (!support.targets.empty()) {
      report.support_level = int(levels.size());
      levels.push_back(std::move(support));
    }
    if (!action_goals.targets.empty()) {
      report.action_level = int(levels.size());
      levels.push_back(std::move(action_goals));
    }
    if (o.preserve_posture) {
      IKPriorityT<S> preference;
      for (const auto &t : input.local)
        preference.reference_rotations.push_back(t.rotation);
      report.posture_level = int(levels.size());
      levels.push_back(std::move(preference));
    }
    const auto result = solve_ik_prioritized(input, levels, ik);
    std::copy(result.pose.local.begin(), result.pose.local.end(), out.motion.frame(f).begin());
    report.status = result.status;
    report.levels = result.levels;
    out.reports.push_back(std::move(report));
  }
  if (contacts)
    out.contacts = contact_diagnostics(out.motion, *contacts);
  return out;
}
template SpliceResultT<float> splice_motion(const SampledMotionT<float> &,
                                            const SampledMotionT<float> &,
                                            const SpliceOptionsT<float> &,
                                            const ContactScheduleT<float> *);
template SpliceResultT<double> splice_motion(const SampledMotionT<double> &,
                                             const SampledMotionT<double> &,
                                             const SpliceOptionsT<double> &,
                                             const ContactScheduleT<double> *);
} // namespace anima
