// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include <algorithm>
#include <anima/contacts.h>
#include <anima/kinematics.h>
#include <cmath>
#include <set>
namespace anima {
template <class S> void validate(const ContactTrackT<S> &c) {
  if (!c.skeleton || !std::isfinite(c.start) || !std::isfinite(c.end) || c.end < c.start)
    throw std::invalid_argument("Invalid contact timeline");
  if (c.observed_joints)
    for (int joint : *c.observed_joints)
      if (joint < 0 || joint >= int(c.skeleton->size()))
        throw std::invalid_argument("Invalid observed joint");
  if (c.observation_windows) {
    double previous = -std::numeric_limits<double>::infinity();
    for (const auto &w : *c.observation_windows) {
      if (!std::isfinite(w.begin) || !std::isfinite(w.end) || w.begin > w.end ||
          w.begin < c.start || w.end > c.end || w.begin <= previous)
        throw std::invalid_argument("Invalid contact observation windows");
      previous = w.end;
    }
  }
  for (size_t k = 0; k < c.contacts.size(); ++k) {
    const auto &a = c.contacts[k];
    if (a.joint < 0 || a.joint >= int(c.skeleton->size()) || !std::isfinite(a.begin) ||
        !std::isfinite(a.end) || a.begin < c.start - 1e-9 || a.end > c.end + 1e-9 ||
        a.end < a.begin || !a.position.allFinite() ||
        (a.orientation && (!a.orientation->coeffs().allFinite() ||
                           std::abs(a.orientation->squaredNorm() - 1) > S(1e-5))))
      throw std::invalid_argument("Invalid contact");
    if (!contact_joint_observed(c, a.joint) ||
        (c.observation_windows &&
         std::none_of(c.observation_windows->begin(), c.observation_windows->end(),
                      [&](const ContactWindow &w) {
                        return w.begin <= a.begin + 1e-9 && w.end >= a.end - 1e-9;
                      })))
      throw std::invalid_argument("Contact lies outside the observed joints or times");
    for (size_t j = 0; j < k; ++j) {
      const auto &b = c.contacts[j];
      if (a.joint == b.joint && std::max(a.begin, b.begin) <= std::min(a.end, b.end))
        throw std::invalid_argument("Overlapping contacts for one joint");
    }
  }
}
template <class S>
ContactTrackT<S> detect_contacts(const SampledMotionT<S> &m, const std::vector<int> &joints,
                                 const ContactDetectionOptions &o) {
  validate(m);
  if (!std::isfinite(o.ground_height) || !std::isfinite(o.max_height) || o.max_height < 0 ||
      !std::isfinite(o.max_speed) || o.max_speed < 0 || !std::isfinite(o.min_duration) ||
      o.min_duration < 0 || !std::isfinite(o.height_hysteresis) || o.height_hysteresis < 0 ||
      !std::isfinite(o.speed_hysteresis) || o.speed_hysteresis < 0 || !std::isfinite(o.max_gap) ||
      o.max_gap < 0 || o.filter_radius < 0 || !std::isfinite(o.max_height + o.height_hysteresis) ||
      !std::isfinite(o.max_speed + o.speed_hysteresis))
    throw std::invalid_argument("Invalid contact detection settings");
  ContactTrackT<S> track;
  track.skeleton = m.skeleton;
  track.start = m.start;
  track.end = m.end();
  track.detection = o;
  std::set<int> seen;
  for (int j : joints) {
    if (j < 0 || j >= int(m.skeleton->size()) || !seen.insert(j).second)
      throw std::invalid_argument("Invalid/duplicate contact joint");
    std::vector<Vec3<S>> p(m.frames());
    std::vector<Mat4<S>> g;
    for (size_t f = 0; f < m.frames(); ++f) {
      forward_kinematics(*m.skeleton, m.frame(f), g);
      p[f] = g[j].template block<3, 1>(0, 3);
    }
    const auto velocities = joint_velocities(m, j);
    std::vector<double> heights(m.frames()), speeds(m.frames());
    for (size_t f = 0; f < m.frames(); ++f) {
      heights[f] = std::abs(double(p[f].y()) - o.ground_height);
      speeds[f] = double(velocities[f].stableNorm());
    }
    std::vector<bool> selected(m.frames(), false);
    bool holding = false;
    for (size_t f = 0; f < m.frames(); ++f) {
      size_t radius = std::min(size_t(o.filter_radius), m.frames() - 1);
      size_t lo = f > radius ? f - radius : 0, hi = f + std::min(radius, m.frames() - 1 - f);
      double height = 0, speed = 0;
      for (size_t k = lo; k <= hi; ++k) {
        height += heights[k];
        speed += speeds[k];
      }
      height /= double(hi - lo + 1);
      speed /= double(hi - lo + 1);
      holding = height <= o.max_height + (holding ? o.height_hysteresis : 0) &&
                speed <= o.max_speed + (holding ? o.speed_hysteresis : 0);
      selected[f] = holding;
    }
    // Fill only bounded interior gaps, then remove short intervals below.
    for (size_t f = 0; f < selected.size();) {
      if (selected[f]) {
        ++f;
        continue;
      }
      size_t first_gap = f;
      while (f < selected.size() && !selected[f])
        ++f;
      if (first_gap > 0 && f < selected.size() && double(f - first_gap) * m.interval <= o.max_gap)
        std::fill(selected.begin() + first_gap, selected.begin() + f, true);
    }
    size_t first = 0;
    bool active = false;
    auto finish = [&](size_t last) {
      double duration = (last - first) * m.interval;
      if (duration + 1e-9 >= o.min_duration) {
        ContactT<S> c;
        c.joint = j;
        c.begin = m.start + first * m.interval;
        c.end = m.start + last * m.interval;
        for (size_t f = first; f <= last; ++f)
          c.position += p[f];
        c.position /= S(last - first + 1);
        track.contacts.push_back(c);
      }
    };
    for (size_t f = 0; f < m.frames(); ++f) {
      const bool valid = selected[f];
      if (valid && !active) {
        active = true;
        first = f;
      } else if (!valid && active) {
        finish(f - 1);
        active = false;
      }
    }
    if (active)
      finish(m.frames() - 1);
  }
  track.observed_joints = std::move(seen);
  validate(track);
  return track;
}
template <class S> ContactTrackT<S> retime(const ContactTrackT<S> &c, double speed) {
  return retime(c, speed, c.start);
}
template <class S> void validate(const ConstraintSetT<S> &c) {
  if (!c.skeleton || !std::isfinite(c.start) || !std::isfinite(c.end) || c.end < c.start)
    throw std::invalid_argument("Invalid constraint timeline");
  enforce_joint_limits(rest_pose(c.skeleton), c.limits);
  for (const auto &a : c.targets) {
    const auto &t = a.target;
    if (!std::isfinite(a.begin) || !std::isfinite(a.end) || a.begin < c.start - 1e-9 ||
        a.end > c.end + 1e-9 || a.end < a.begin || t.joint < 0 ||
        t.joint >= int(c.skeleton->size()) || (!t.position && !t.orientation) ||
        (t.position && (!t.position->allFinite() || !std::isfinite(t.position_weight) ||
                        t.position_weight <= 0)) ||
        (t.orientation && (!t.orientation->coeffs().allFinite() ||
                           std::abs(t.orientation->squaredNorm() - 1) > S(1e-5) ||
                           !std::isfinite(t.orientation_weight) || t.orientation_weight <= 0)))
      throw std::invalid_argument("Invalid timed target");
  }
}
template <class S> ConstraintSetT<S> contact_constraints(const ContactTrackT<S> &c) {
  validate(c);
  ConstraintSetT<S> out;
  out.skeleton = c.skeleton;
  out.start = c.start;
  out.end = c.end;
  for (const auto &a : c.contacts) {
    TimedConstraintT<S> t;
    t.begin = a.begin;
    t.end = a.end;
    t.target.joint = a.joint;
    t.target.position = a.position;
    t.target.orientation = a.orientation;
    out.targets.push_back(t);
  }
  return out;
}
template <class S> ConstraintSetT<S> retime(const ConstraintSetT<S> &c, double speed) {
  validate(c);
  if (!std::isfinite(speed) || speed <= 0)
    throw std::invalid_argument("Invalid constraint retiming speed");
  auto out = c;
  out.end = c.start + (c.end - c.start) / speed;
  for (auto &t : out.targets) {
    t.begin = c.start + (t.begin - c.start) / speed;
    t.end = c.start + (t.end - c.start) / speed;
  }
  validate(out);
  return out;
}
template <class S>
ContactCorrectionT<S> correct_contacts(const SampledMotionT<S> &m, const ConstraintSetT<S> &c,
                                       const IKOptions &o) {
  validate(m);
  validate(c);
  if (!compatible(*m.skeleton, *c.skeleton) || std::abs(m.start - c.start) > 1e-9 ||
      std::abs(m.end() - c.end) > 1e-9)
    throw std::invalid_argument("Contact/motion skeleton or timeline mismatch");
  ContactCorrectionT<S> out;
  out.motion = m;
  IKOptions solver = o;
  solver.limits.insert(solver.limits.end(), c.limits.begin(), c.limits.end());
  enforce_joint_limits(rest_pose(m.skeleton), solver.limits);
  for (size_t f = 0; f < m.frames(); ++f) {
    double time = m.start + f * m.interval;
    std::vector<IKTargetT<S>> targets;
    ContactFrameReportT<S> report;
    report.frame = f;
    for (const auto &a : c.targets)
      if (time >= a.begin - 1e-9 && time <= a.end + 1e-9) {
        targets.push_back(a.target);
        report.joints.push_back(a.target.joint);
      }
    if (targets.empty()) {
      if (!solver.limits.empty()) {
        auto p = enforce_joint_limits(sample(m, time), solver.limits);
        std::copy(p.local.begin(), p.local.end(), out.motion.frame(f).begin());
      }
      continue;
    }
    auto p = sample(m, time);
    const auto result = solve_ik(p, targets, solver);
    std::copy(result.pose.local.begin(), result.pose.local.end(), out.motion.frame(f).begin());
    report.status = result.status;
    report.position_residuals = result.position_residuals;
    report.orientation_residuals = result.orientation_residuals;
    out.reports.push_back(std::move(report));
  }
  return out;
}
template <class S>
ContactCorrectionT<S> correct_contacts(const SampledMotionT<S> &m, const ContactTrackT<S> &c,
                                       const IKOptions &options) {
  return correct_contacts(m, contact_constraints(c), options);
}
#define I(S)                                                                                       \
  template void validate(const ConstraintSetT<S> &);                                               \
  template ConstraintSetT<S> contact_constraints(const ContactTrackT<S> &);                        \
  template ConstraintSetT<S> retime(const ConstraintSetT<S> &, double);                            \
  template ContactCorrectionT<S> correct_contacts(const SampledMotionT<S> &,                       \
                                                  const ConstraintSetT<S> &, const IKOptions &);   \
  template void validate(const ContactTrackT<S> &);                                                \
  template ContactTrackT<S> detect_contacts(const SampledMotionT<S> &, const std::vector<int> &,   \
                                            const ContactDetectionOptions &);                      \
  template ContactTrackT<S> retime(const ContactTrackT<S> &, double);                              \
  template ContactCorrectionT<S> correct_contacts(const SampledMotionT<S> &,                       \
                                                  const ContactTrackT<S> &, const IKOptions &);
I(float) I(double)
#undef I
} // namespace anima
