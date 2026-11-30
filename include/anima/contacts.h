// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once
#include "ik.h"
#include "motion.h"
#include <algorithm>
#include <set>
namespace anima {
struct ContactDetectionOptions {
  double ground_height = 0, max_height = .03, max_speed = .08, min_duration = .1;
  // Exit margins implement hysteresis. Zero preserves the original thresholds.
  double height_hysteresis = 0, speed_hysteresis = 0, max_gap = 0;
  int filter_radius = 0; // Centered box filter of heights/speeds, samples; offline.
};

template <class S> struct ContactT {
  int joint = -1;
  double begin = 0, end = 0;          // Closed interval, seconds.
  Vec3<S> position = Vec3<S>::Zero(); // Observed world position in metres.
  std::optional<Quat<S>> orientation;
};
struct ContactWindow {
  double begin = 0, end = 0;
  bool operator==(const ContactWindow &other) const {
    return begin == other.begin && end == other.end;
  }
};
template <class S> struct ContactTrackT {
  std::shared_ptr<const SkeletonT<S>> skeleton;
  double start = 0, end = 0;
  std::vector<ContactT<S>> contacts;
  std::optional<ContactDetectionOptions> detection; // Settings used on the source motion.
  bool detection_valid = true; // Retiming does not rerun the speed/height classifier.
  // Absent fields cover the whole timeline and rig. An explicit empty set means no observations.
  // Legacy detector files without a joint list identify only joints with recorded contacts.
  std::optional<std::vector<ContactWindow>> observation_windows;
  std::optional<std::set<int>> observed_joints;
};
template <class S> std::vector<ContactWindow> contact_windows(const ContactTrackT<S> &track) {
  if (track.observation_windows)
    return *track.observation_windows;
  return {{track.start, track.end}};
}
/// Time and joint membership describe recorded coverage. Check detection_valid before using it on an edited motion.
template <class S> bool contact_time_observed(const ContactTrackT<S> &track, double t) {
  if (!(t >= track.start && t <= track.end))
    return false;
  if (!track.observation_windows)
    return true;
  const auto &windows = *track.observation_windows;
  const auto it =
      std::lower_bound(windows.begin(), windows.end(), t,
                       [](const ContactWindow &win, double time) { return win.end < time; });
  return it != windows.end() && it->begin <= t;
}
template <class S> bool contact_joint_observed(const ContactTrackT<S> &track, int joint) {
  return track.skeleton && joint >= 0 && std::size_t(joint) < track.skeleton->size() &&
         (!track.observed_joints || track.observed_joints->count(joint) != 0);
}
namespace detail {
template <class S>
void set_contact_windows(ContactTrackT<S> &track, std::vector<ContactWindow> windows) {
  std::sort(windows.begin(), windows.end(), [](auto a, auto b) { return a.begin < b.begin; });
  std::vector<ContactWindow> merged;
  for (const auto &w : windows) {
    if (!merged.empty() && w.begin <= merged.back().end)
      merged.back().end = std::max(merged.back().end, w.end);
    else
      merged.push_back(w);
  }
  if (merged.size() == 1 && merged[0].begin == track.start && merged[0].end == track.end)
    track.observation_windows.reset();
  else
    track.observation_windows = std::move(merged);
}
} // namespace detail
template <class S> struct TimedConstraintT {
  double begin = 0, end = 0;
  IKTargetT<S> target;
};
/// Requested behavior, separate from observed contacts. Targets are world-space;
/// interval bounds are seconds and closed. Joint limits apply throughout the clip.
template <class S> struct ConstraintSetT {
  std::shared_ptr<const SkeletonT<S>> skeleton;
  double start = 0, end = 0;
  std::vector<TimedConstraintT<S>> targets;
  std::vector<JointLimit> limits;
};
template <class S> void validate(const ContactTrackT<S> &contacts);
template <class S> void validate(const ConstraintSetT<S> &constraints);
/// Explicitly requests planting at the stored observed anchors.
template <class S> ConstraintSetT<S> contact_constraints(const ContactTrackT<S> &contacts);
template <class S> ConstraintSetT<S> retime(const ConstraintSetT<S> &constraints, double speed);
/// Height/speed heuristic for explicitly selected joints. Anchors are mean world
/// positions over each detected interval. This is not a physical contact classifier.
template <class S>
ContactTrackT<S> detect_contacts(const SampledMotionT<S> &motion, const std::vector<int> &joints,
                                 const ContactDetectionOptions &options = {});
template <class S> ContactTrackT<S> retime(const ContactTrackT<S> &contacts, double speed);
/// Retime a track attached to a motion whose clock can start before the track.
template <class S>
ContactTrackT<S> retime(const ContactTrackT<S> &track, double speed, double origin) {
  validate(track);
  if (!std::isfinite(speed) || speed <= 0 || !std::isfinite(origin))
    throw std::invalid_argument("Invalid contact retiming");
  if (speed == 1)
    return track;
  auto result = track;
  auto time = [&](double t) { return origin + (t - origin) / speed; };
  result.start = time(track.start);
  result.end = time(track.end);
  if (result.observation_windows)
    for (auto &w : *result.observation_windows) {
      w.begin = time(w.begin);
      w.end = time(w.end);
    }
  for (auto &c : result.contacts) {
    c.begin = time(c.begin);
    c.end = time(c.end);
  }
  if (result.detection)
    result.detection_valid = false;
  validate(result);
  return result;
}
template <class S> struct ContactFrameReportT {
  std::size_t frame = 0;
  SolverStatus status = SolverStatus::Converged;
  std::vector<int> joints;
  std::vector<S> position_residuals, orientation_residuals;
};
template <class S> struct ContactCorrectionT {
  SampledMotionT<S> motion;
  std::vector<ContactFrameReportT<S>> reports;
};
/// Solves simultaneous active anchors independently per frame using the original
/// pose. Respects supplied joint limits. Returns residuals and failures per frame.
template <class S>
ContactCorrectionT<S> correct_contacts(const SampledMotionT<S> &motion,
                                       const ContactTrackT<S> &contacts,
                                       const IKOptions &options = {});
/// Solve a caller-editable set of planting targets and optional joint restrictions.
template <class S>
ContactCorrectionT<S> correct_contacts(const SampledMotionT<S> &motion,
                                       const ConstraintSetT<S> &constraints,
                                       const IKOptions &options = {});
using ConstraintSet = ConstraintSetT<double>;
using Contact = ContactT<double>;
using ContactTrack = ContactTrackT<double>;
using ContactCorrection = ContactCorrectionT<double>;
} // namespace anima
