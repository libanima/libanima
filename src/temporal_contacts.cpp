// SPDX-License-Identifier: MPL-2.0
// See LICENSE in the libanima source distribution.
#include <algorithm>
#include <anima/temporal.h>
#include <cmath>

namespace anima {
namespace {
template <class S> double contact_strength(const SurfaceContactT<S> &c, double t) {
  if (t < c.begin || t > c.end)
    return 0;
  double w = 1;
  if (c.fade_in > 0)
    w = std::min(w, (t - c.begin) / c.fade_in);
  if (c.fade_out > 0)
    w = std::min(w, (c.end - t) / c.fade_out);
  return w * w * (3 - 2 * w);
}
template <class S>
void check(const CharacterT<S> &c, const SampledMotionT<S> &m,
           const SurfaceContactScheduleT<S> &s) {
  validate(c);
  validate(m);
  if (!m.frames() || !compatible(*c.skeleton, *m.skeleton))
    throw std::invalid_argument("Surface schedule requires compatible nonempty motion");
  for (const auto &x : s.contacts) {
    validate(x.reference);
    if (x.correspondence >= s.landmarks.size() || !std::isfinite(x.begin) ||
        !std::isfinite(x.end) || x.begin < m.start || x.end > m.end() || x.end < x.begin ||
        !std::isfinite(x.fade_in) || !std::isfinite(x.fade_out) || x.fade_in < 0 ||
        x.fade_out < 0 || x.fade_in > x.end - x.begin || x.fade_out > x.end - x.begin ||
        !x.local_point.allFinite() || !std::isfinite(x.weight) || x.weight <= 0)
      throw std::invalid_argument("Invalid temporal surface contact");
  }
  for (const auto &x : s.obstacles) {
    if (x.correspondence >= s.landmarks.size() || !std::isfinite(x.clearance) || x.clearance < 0 ||
        !std::isfinite(x.weight) || x.weight <= 0)
      throw std::invalid_argument("Invalid temporal surface obstacle");
    (void)surface_query(x.geometry, Vec3<S>(Vec3<S>::Zero()));
  }
}
template <class S> PoseT<S> exact_pose(const SampledMotionT<S> &m, std::size_t f) {
  auto p = sample(m, m.start + f * m.interval);
  std::copy(m.frame(f).begin(), m.frame(f).end(), p.local.begin());
  for (const auto &e : m.morph_weights)
    p.morph_weights[e.first] =
        std::vector<S>(e.second.row(f).data(), e.second.row(f).data() + e.second.cols());
  return p;
}
} // namespace
template <class S>
FrameConstraintsT<S> surface_constraints(const CharacterT<S> &character,
                                         const SampledMotionT<S> &motion,
                                         const SurfaceContactScheduleT<S> &schedule) {
  check(character, motion, schedule);
  FrameConstraintsT<S> frames(motion.frames());
  for (std::size_t f = 0; f < motion.frames(); ++f) {
    const double time = motion.start + f * motion.interval;
    const auto p = exact_pose(motion, f);
    std::vector<SkinPointT<S>> points;
    for (const auto &l : schedule.landmarks)
      points.push_back(bind_landmark(character, p, l));
    IKPriorityT<S> task;
    for (const auto &c : schedule.contacts) {
      const double w = contact_strength(c, time);
      if (w == 0)
        continue;
      const auto frame = sample(c.reference, time);
      const Vec3<S> original = skin_point(p, points[c.correspondence]);
      const Vec3<S> requested = frame.rotation * c.local_point + frame.translation;
      task.point_targets.push_back(
          {points[c.correspondence], Vec3<S>(original + S(w) * (requested - original)), c.weight});
    }
    for (const auto &x : schedule.obstacles)
      task.separations.push_back({points[x.correspondence], x.geometry, x.clearance, x.weight});
    if (!task.point_targets.empty() || !task.separations.empty())
      frames[f].push_back(std::move(task));
  }
  return frames;
}
template <class S>
TemporalResultT<S> refine_surface_contacts(const CharacterT<S> &character,
                                           const SampledMotionT<S> &motion,
                                           const SurfaceContactScheduleT<S> &schedule,
                                           const TemporalOptions &options) {
  const auto tasks = surface_constraints(character, motion, schedule);
  auto out = refine_temporal(motion, tasks, options);
  std::vector<std::optional<Vec3<S>>> previous(schedule.contacts.size());
  out.contacts.resize(motion.frames());
  for (std::size_t f = 0; f < motion.frames(); ++f) {
    const double time = motion.start + f * motion.interval;
    const auto p = exact_pose(out.motion, f);
    std::size_t target_index = 0;
    for (std::size_t i = 0; i < schedule.contacts.size(); ++i) {
      const auto &c = schedule.contacts[i];
      const double w = contact_strength(c, time);
      if (w == 0) {
        previous[i].reset();
        continue;
      }
      const auto frame = sample(c.reference, time);
      const auto &target = tasks[f][0].point_targets[target_index++];
      const Vec3<S> position = skin_point(p, target.point);
      SurfaceContactReportT<S> r;
      r.contact = i;
      r.strength = w;
      r.local_position = frame.rotation.conjugate() * (position - frame.translation);
      r.requested_error = (r.local_position - c.local_point).norm();
      r.effective_error = (position - target.position).norm();
      if (previous[i]) {
        r.velocity_valid = true;
        r.sliding_speed = (r.local_position - *previous[i]).norm() / S(motion.interval);
      }
      previous[i] = r.local_position;
      out.contacts[f].push_back(r);
    }
  }
  return out;
}
#define I(S)                                                                                       \
  template FrameConstraintsT<S> surface_constraints(                                               \
      const CharacterT<S> &, const SampledMotionT<S> &, const SurfaceContactScheduleT<S> &);       \
  template TemporalResultT<S> refine_surface_contacts(                                             \
      const CharacterT<S> &, const SampledMotionT<S> &, const SurfaceContactScheduleT<S> &,        \
      const TemporalOptions &);
I(float) I(double)
#undef I
} // namespace anima
