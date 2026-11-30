// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include <algorithm>
#include <anima/contact_schedule.h>
#include <anima/kinematics.h>
#include <cmath>
#include <set>
namespace anima {
namespace {
double strength(double t, double a, double b, double fade_in, double fade_out) {
  if (t < a - 1e-9 || t > b + 1e-9)
    return 0;
  auto smooth = [](double x) {
    x = std::clamp(x, 0., 1.);
    return x * x * (3 - 2 * x);
  };
  return (fade_in > 0 ? smooth((t - a) / fade_in) : 1) *
         (fade_out > 0 ? smooth((b - t) / fade_out) : 1);
}
template <class S> IKTargetT<S> world_target(const AttachmentT<S> &a, double time) {
  auto r = sample(a.reference, time);
  auto t = a.local_target;
  if (t.position)
    t.position = r.translation + r.rotation * *t.position;
  if (t.orientation)
    t.orientation = normalized<S>(r.rotation * *t.orientation);
  return t;
}
template <class S> void same_timeline(const SampledMotionT<S> &m, const ContactScheduleT<S> &c) {
  validate(m);
  validate(c);
  if (!compatible(*m.skeleton, *c.skeleton) || std::abs(m.start - c.start) > 1e-9 ||
      std::abs(m.end() - c.end) > 1e-9)
    throw std::invalid_argument("Contact schedule and motion differ");
}
} // namespace
template <class S>
ContactTargetSelectionT<S> resolve_contact_conflicts(const ContactTargetsT<S> &input,
                                                     ContactConflictPolicy policy) {
  if (policy != ContactConflictPolicy::Reject && policy != ContactConflictPolicy::KeepFirst &&
      policy != ContactConflictPolicy::KeepLast)
    throw std::invalid_argument("Invalid contact conflict policy");
  if (input.indices.size() != input.effective.size())
    throw std::invalid_argument("Contact target indices differ");
  std::set<std::size_t> indices(input.indices.begin(), input.indices.end());
  if (indices.size() != input.indices.size())
    throw std::invalid_argument("Duplicate contact target index");
  for (const auto &c : input.conflicts)
    if (!indices.count(c.first) || !indices.count(c.second) || c.first == c.second)
      throw std::invalid_argument("Conflict refers to an unavailable target");
  ContactTargetSelectionT<S> out;
  out.conflicts = input.conflicts;
  if (policy == ContactConflictPolicy::Reject && !input.conflicts.empty()) {
    out.accepted = false;
    return out;
  }
  std::vector<bool> keep(input.indices.size(), false);
  for (std::size_t k = 0; k < input.indices.size(); ++k) {
    const auto at = policy == ContactConflictPolicy::KeepLast ? input.indices.size() - 1 - k : k;
    bool conflict = false;
    for (std::size_t j = 0; j < keep.size(); ++j)
      if (keep[j])
        for (const auto &c : input.conflicts)
          conflict |= (c.first == input.indices[at] && c.second == input.indices[j]) ||
                      (c.second == input.indices[at] && c.first == input.indices[j]);
    keep[at] = !conflict;
  }
  for (std::size_t k = 0; k < keep.size(); ++k)
    if (keep[k]) {
      out.targets.push_back(input.effective[k]);
      out.retained_attachments.push_back(input.indices[k]);
    } else
      out.omitted_attachments.push_back(input.indices[k]);
  return out;
}
template ContactTargetSelectionT<float> resolve_contact_conflicts(const ContactTargetsT<float> &,
                                                                  ContactConflictPolicy);
template ContactTargetSelectionT<double> resolve_contact_conflicts(const ContactTargetsT<double> &,
                                                                   ContactConflictPolicy);

template <class S> double contact_strength(const AttachmentT<S> &a, double time) {
  if (!std::isfinite(time) || !std::isfinite(a.begin) || !std::isfinite(a.end) || a.begin > a.end ||
      !std::isfinite(a.fade_in) || !std::isfinite(a.fade_out) || a.fade_in < 0 || a.fade_out < 0)
    throw std::invalid_argument("Invalid contact time");
  if (a.transition == ContactTransition::FadeInside)
    return strength(time, a.begin, a.end, a.fade_in, a.fade_out);
  if (a.transition != ContactTransition::PreserveContact)
    throw std::invalid_argument("Invalid contact transition policy");
  auto ease = [](double x) {
    x = std::clamp(x, 0., 1.);
    return x * x * x * (10 + x * (-15 + 6 * x));
  };
  if (time >= a.begin - 1e-9 && time <= a.end + 1e-9)
    return 1;
  if (time < a.begin)
    return a.fade_in > 0 ? ease((time - (a.begin - a.fade_in)) / a.fade_in) : 0;
  if (time > a.end)
    return a.fade_out > 0 ? ease((a.end + a.fade_out - time) / a.fade_out) : 0;
  return 1;
}
template <class S> void validate(const ReferenceFrameT<S> &r) {
  if (r.times.empty() || r.times.size() != r.transforms.size())
    throw std::invalid_argument("Invalid reference frame keys");
  for (size_t k = 0; k < r.times.size(); ++k) {
    if (!std::isfinite(r.times[k]) ||
        (k && (r.times[k] <= r.times[k - 1] || !std::isfinite(r.times[k] - r.times[k - 1]))))
      throw std::invalid_argument("Reference frame times must increase");
    (void)inverse_rigid(r.transforms[k]);
  }
}
template <class S> TransformT<S> sample(const ReferenceFrameT<S> &r, double t) {
  validate(r);
  if (!std::isfinite(t))
    throw std::invalid_argument("Invalid reference sample time");
  if (t <= r.times.front())
    return r.transforms.front();
  if (t >= r.times.back())
    return r.transforms.back();
  size_t k = std::upper_bound(r.times.begin(), r.times.end(), t) - r.times.begin();
  S u = S((t - r.times[k - 1]) / (r.times[k] - r.times[k - 1]));
  TransformT<S> out;
  out.translation = (1 - u) * r.transforms[k - 1].translation + u * r.transforms[k].translation;
  out.rotation = slerp(r.transforms[k - 1].rotation, r.transforms[k].rotation, u);
  (void)inverse_rigid(out);
  return out;
}
template <class S> void validate(const ContactScheduleT<S> &c) {
  ConstraintSetT<S> fixed;
  fixed.skeleton = c.skeleton;
  fixed.start = c.start;
  fixed.end = c.end;
  fixed.limits = c.limits;
  for (const auto &a : c.attachments) {
    if (!std::isfinite(a.fade_in) || !std::isfinite(a.fade_out) || a.fade_in < 0 ||
        a.fade_out < 0 || !std::isfinite(a.begin - a.fade_in) ||
        !std::isfinite(a.end + a.fade_out) ||
        (a.transition != ContactTransition::FadeInside &&
         a.transition != ContactTransition::PreserveContact) ||
        (a.transition == ContactTransition::FadeInside &&
         a.fade_in + a.fade_out > a.end - a.begin + 1e-9))
      throw std::invalid_argument("Invalid contact fade durations");
    validate(a.reference);
    fixed.targets.push_back({a.begin, a.end, a.local_target});
  }
  validate(fixed);
}
template <class S> ContactScheduleT<S> contact_schedule(const ConstraintSetT<S> &c) {
  validate(c);
  ContactScheduleT<S> out;
  out.skeleton = c.skeleton;
  out.start = c.start;
  out.end = c.end;
  out.limits = c.limits;
  for (const auto &t : c.targets) {
    AttachmentT<S> a;
    a.begin = t.begin;
    a.end = t.end;
    a.local_target = t.target;
    out.attachments.push_back(a);
  }
  return out;
}
template <class S> ContactScheduleT<S> contact_schedule(const ContactTrackT<S> &c) {
  return contact_schedule(contact_constraints(c));
}
template <class S>
ContactTargetsT<S> contact_targets(const PoseT<S> &p, const ContactScheduleT<S> &c, double time,
                                   double ptol, double atol) {
  validate(p);
  validate(c);
  if (!compatible(*p.skeleton, *c.skeleton) || !std::isfinite(time) || time < c.start - 1e-9 ||
      time > c.end + 1e-9 || !std::isfinite(ptol) || !std::isfinite(atol) || ptol < 0 || atol < 0)
    throw std::invalid_argument("Invalid contact evaluation");
  auto g = forward_kinematics(p);
  const auto rotations = forward_rotations(p);
  ContactTargetsT<S> out;
  for (size_t k = 0; k < c.attachments.size(); ++k) {
    const auto &a = c.attachments[k];
    double w = contact_strength(a, time);
    if (w <= 0)
      continue;
    auto requested = world_target(a, time), effective = requested;
    int j = requested.joint;
    if (requested.position)
      effective.position =
          (1 - S(w)) * g[j].template block<3, 1>(0, 3) + S(w) * *requested.position;
    if (requested.orientation)
      effective.orientation = slerp(rotations[j], *requested.orientation, S(w));
    // An approach/release ramp must not pull a joint away from another held
    // attachment. Conflicting held attachments still reach the solver/report.
    if (a.transition == ContactTransition::PreserveContact &&
        (time < a.begin - 1e-9 || time > a.end + 1e-9)) {
      for (const auto &other : c.attachments)
        if (other.transition == ContactTransition::PreserveContact &&
            other.local_target.joint == j && time >= other.begin - 1e-9 &&
            time <= other.end + 1e-9) {
          if (other.local_target.position)
            effective.position.reset();
          if (other.local_target.orientation)
            effective.orientation.reset();
        }
      if (!effective.position && !effective.orientation)
        continue;
    }
    out.requested.push_back(requested);
    out.effective.push_back(effective);
    out.indices.push_back(k);
    out.strengths.push_back(w);
  }
  for (size_t i = 0; i < out.effective.size(); ++i)
    for (size_t j = i + 1; j < out.effective.size(); ++j) {
      const auto &a = out.effective[i];
      const auto &b = out.effective[j];
      if (a.joint != b.joint)
        continue;
      double p = a.position && b.position ? double((*a.position - *b.position).stableNorm()) : 0;
      double q = a.orientation && b.orientation
                     ? double(angular_distance(*a.orientation, *b.orientation))
                     : 0;
      if (p > ptol || q > atol)
        out.conflicts.push_back({out.indices[i], out.indices[j], a.joint, p, q});
    }
  return out;
}
template <class S>
std::vector<ContactDiagnosticT<S>> contact_diagnostics(const SampledMotionT<S> &m,
                                                       const ContactScheduleT<S> &c) {
  validate(m);
  validate(c);
  if (!compatible(*m.skeleton, *c.skeleton))
    throw std::invalid_argument("Contact diagnostic skeletons differ");
  std::vector<ContactDiagnosticT<S>> out;
  for (size_t k = 0; k < c.attachments.size(); ++k) {
    const auto &a = c.attachments[k];
    bool previous = false;
    Vec3<S> last = Vec3<S>::Zero();
    Quat<S> last_q = Quat<S>::Identity();
    for (size_t f = 0; f < m.frames(); ++f) {
      double time = m.start + f * m.interval, w = contact_strength(a, time);
      if (w <= 0 || time < c.start - 1e-9 || time > c.end + 1e-9) {
        previous = false;
        continue;
      }
      const auto pose = sample(m, time);
      auto g = forward_kinematics(pose);
      const auto rotations = forward_rotations(pose);
      auto ref = sample(a.reference, time);
      auto requested = world_target(a, time);
      Vec3<S> local =
          ref.rotation.conjugate() *
          (Vec3<S>(g[a.local_target.joint].template block<3, 1>(0, 3)) - ref.translation);
      const Quat<S> q = rotations[a.local_target.joint],
                    relative = normalized<S>(ref.rotation.conjugate() * q);
      ContactDiagnosticT<S> d;
      d.frame = f;
      d.attachment = k;
      d.strength = w;
      d.in_contact = time >= a.begin - 1e-9 && time <= a.end + 1e-9;
      d.position_error =
          a.local_target.position ? (local - *a.local_target.position).stableNorm() : S(0);
      d.orientation_error =
          requested.orientation ? angular_distance(q, *requested.orientation) : S(0);
      d.velocity_valid = previous;
      if (previous) {
        d.sliding_speed = (local - last).stableNorm() / S(m.interval);
        d.angular_speed = angular_distance(relative, last_q) / S(m.interval);
      }
      out.push_back(d);
      last = local;
      last_q = relative;
      previous = true;
    }
  }
  return out;
}
template <class S>
ScheduledCorrectionT<S> correct_contacts(const SampledMotionT<S> &m, const ContactScheduleT<S> &c,
                                         const IKOptions &o) {
  same_timeline(m, c);
  ScheduledCorrectionT<S> out;
  out.motion = m;
  IKOptions solver = o;
  IKStateT<S> state;
  solver.limits.insert(solver.limits.end(), c.limits.begin(), c.limits.end());
  (void)enforce_joint_limits(rest_pose(m.skeleton), solver.limits);
  for (size_t f = 0; f < m.frames(); ++f) {
    double time = m.start + f * m.interval;
    PoseT<S> p;
    p.skeleton = m.skeleton;
    p.local.assign(m.frame(f).begin(), m.frame(f).end());
    ScheduledFrameReportT<S> report;
    report.frame = f;
    report.targets =
        contact_targets(p, c, time, solver.position_tolerance, solver.orientation_tolerance);
    if (report.targets.effective.empty()) {
      p = enforce_joint_limits(p, solver.limits);
      state.reset();
    } else {
      auto result = solve_ik(p, report.targets.effective, state, solver);
      p = result.pose;
      report.status = result.status;
      report.position_residuals = result.position_residuals;
      report.orientation_residuals = result.orientation_residuals;
      report.limit_residuals = result.limit_residuals;
    }
    std::copy(p.local.begin(), p.local.end(), out.motion.frame(f).begin());
    out.reports.push_back(std::move(report));
  }
  validate(out.motion);
  out.diagnostics = contact_diagnostics(out.motion, c);
  return out;
}
template <class S> ContactScheduleT<S> retime(const ContactScheduleT<S> &c, double speed) {
  validate(c);
  if (!std::isfinite(speed) || speed <= 0)
    throw std::invalid_argument("Invalid schedule retiming speed");
  auto out = c;
  auto map = [&](double t) { return c.start + (t - c.start) / speed; };
  out.end = map(c.end);
  for (auto &a : out.attachments) {
    a.begin = map(a.begin);
    a.end = map(a.end);
    a.fade_in /= speed;
    a.fade_out /= speed;
    for (auto &t : a.reference.times)
      t = map(t);
  }
  validate(out);
  return out;
}
#define I(S)                                                                                       \
  template double contact_strength(const AttachmentT<S> &, double);                                \
  template ContactScheduleT<S> retime(const ContactScheduleT<S> &, double);                        \
  template void validate(const ReferenceFrameT<S> &);                                              \
  template TransformT<S> sample(const ReferenceFrameT<S> &, double);                               \
  template void validate(const ContactScheduleT<S> &);                                             \
  template ContactScheduleT<S> contact_schedule(const ConstraintSetT<S> &);                        \
  template ContactScheduleT<S> contact_schedule(const ContactTrackT<S> &);                         \
  template ContactTargetsT<S> contact_targets(const PoseT<S> &, const ContactScheduleT<S> &,       \
                                              double, double, double);                             \
  template std::vector<ContactDiagnosticT<S>> contact_diagnostics(const SampledMotionT<S> &,       \
                                                                  const ContactScheduleT<S> &);    \
  template ScheduledCorrectionT<S> correct_contacts(                                               \
      const SampledMotionT<S> &, const ContactScheduleT<S> &, const IKOptions &);
I(float) I(double)
#undef I
} // namespace anima
