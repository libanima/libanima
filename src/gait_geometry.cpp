// SPDX-License-Identifier: MPL-2.0
#include <algorithm>
#include <anima/gait_geometry.h>
#include <anima/setup.h>
#include <limits>
namespace anima {
template <class S>
GaitRecordingT<S> record_gait(ProceduralGaitControllerT<S> controller,
                              const std::function<GaitControl(double)> &commands, double duration,
                              double fps, std::size_t max_steps) {
  const double count = duration * fps;
  if (!commands || !std::isfinite(duration) || !std::isfinite(fps) || duration <= 0 || fps <= 0 ||
      !std::isfinite(count) || count < 1 || count > double(max_steps) ||
      std::abs(count - std::round(count)) > 1e-8)
    throw std::invalid_argument("Invalid gait recording duration, rate, or budget");
  GaitRecordingT<S> out;
  auto &m = out.motion;
  m.skeleton = controller.rig().calibration.skeleton;
  m.start = controller.time();
  m.interval = 1 / fps;
  out.contacts.skeleton = m.skeleton;
  out.contacts.start = m.start;
  out.contacts.end = m.start + std::round(count) / fps;
  const std::size_t feet = controller.rig().limbs.size();
  std::vector<std::optional<std::size_t>> active(feet);
  auto begin = [&](std::size_t foot, double time, const GaitControllerFrameT<S> &frame) {
    if (foot >= feet || active[foot])
      throw std::runtime_error("Invalid gait stance event sequence");
    AttachmentT<S> a;
    a.begin = time;
    a.end = out.contacts.end;
    a.transition = ContactTransition::PreserveContact;
    a.local_target = capture_target(frame.pose, controller.rig().limbs[foot].chain[2], true);
    a.local_target.position = frame.foot_targets[foot];
    active[foot] = out.contacts.attachments.size();
    out.contacts.attachments.push_back(a);
  };
  auto append = [&](const GaitControllerFrameT<S> &frame) {
    m.local.insert(m.local.end(), frame.pose.local.begin(), frame.pose.local.end());
    for (const auto &[joint, weights] : frame.pose.morph_weights) {
      auto &values = m.morph_weights[joint];
      values.conservativeResize(m.frames(), weights.size());
      for (std::size_t k = 0; k < weights.size(); ++k)
        values(m.frames() - 1, k) = weights[k];
    }
  };
  auto command = commands(m.start);
  auto frame = controller.update(command, 0);
  if (!frame.accepted)
    throw std::runtime_error("Gait recording rejected its initial pose");
  for (std::size_t foot = 0; foot < feet; ++foot)
    if (frame.stance[foot])
      begin(foot, m.start, frame);
  append(frame);
  double shortest_phase = 1;
  for (double duty : controller.pattern().duty_factor)
    shortest_phase = std::min({shortest_phase, duty, 1 - duty});
  std::size_t steps = 0;
  for (std::size_t f = 1; f <= std::size_t(std::round(count)); ++f) {
    const double end = m.start + f * m.interval;
    while (controller.time() < end - 1e-12) {
      if (++steps > max_steps)
        throw std::invalid_argument("Gait recording step budget exceeded");
      const double dt =
          std::min({end - controller.time(), 1. / 120, command.period * shortest_phase * .25});
      if (!std::isfinite(dt) || dt <= 0 || controller.time() + dt == controller.time())
        throw std::invalid_argument("Invalid gait recording step");
      frame = controller.update(command, dt);
      if (!frame.accepted)
        throw std::runtime_error("Gait recording encountered a rejected controller update");
      for (const auto &event : frame.events) {
        if (event.index >= feet)
          throw std::runtime_error("Invalid gait stance index");
        if (event.boundary == EventBoundary::Begin)
          begin(event.index, event.playback_time, frame);
        else {
          if (!active[event.index])
            throw std::runtime_error("Gait stance ended before it began");
          out.contacts.attachments[*active[event.index]].end = event.playback_time;
          active[event.index].reset();
        }
      }
    }
    append(frame);
    if (f < std::size_t(std::round(count)))
      command = commands(end);
  }
  for (const auto &a : out.contacts.attachments)
    m.events.push_back(
        {m.skeleton->joints()[a.local_target.joint].name + " stance", a.begin, a.end});
  validate(m);
  validate(out.contacts);
  return out;
}
template <class S>
GaitClearanceResultT<S> refine_gait_motion(const CharacterT<S> &actor,
                                           const GaitRecordingT<S> &recording,
                                           const std::vector<GaitObstacleT<S>> &obstacles,
                                           const GaitClearanceOptions &options) {
  validate(actor);
  validate(recording.motion);
  validate(recording.contacts);
  if (!compatible(*actor.skeleton, *recording.motion.skeleton) ||
      !compatible(*actor.skeleton, *recording.contacts.skeleton) ||
      std::abs(recording.motion.start - recording.contacts.start) > 1e-9 ||
      std::abs(recording.motion.end() - recording.contacts.end) > 1e-9)
    throw std::invalid_argument("Gait recording and character differ");
  auto settings = options.geometry;
  if (!settings.temporal.solver.variables)
    settings.temporal.solver.variables = whole_body_variables(*actor.skeleton);
  validate(*settings.temporal.solver.variables, rest_pose(actor.skeleton));
  for (const auto &limit : settings.temporal.solver.limits)
    if (limit.joint < 0 || std::size_t(limit.joint) >= actor.skeleton->size())
      throw std::invalid_argument("Gait clearance limits must address the actor");
  settings.temporal.solver.limits.insert(settings.temporal.solver.limits.end(),
                                         recording.contacts.limits.begin(),
                                         recording.contacts.limits.end());
  std::vector<CharacterT<S>> characters{actor};
  std::vector<SampledMotionT<S>> motions{recording.motion};
  for (const auto &o : obstacles) {
    characters.push_back(o.character);
    motions.push_back(o.motion);
  }
  GaitClearanceResultT<S> result;
  result.scene = assemble_motions(characters, motions);
  auto selected = options.actor_meshes;
  if (selected.empty())
    selected = result.scene.parts[0].meshes();
  for (auto i : selected)
    if (i >= actor.meshes.size())
      throw std::invalid_argument("Invalid gait body mesh index");
  std::vector<MotionGeometryPair> pairs;
  for (std::size_t i = 1; i < result.scene.parts.size(); ++i)
    pairs.push_back({selected, result.scene.parts[i].meshes(), false});
  if (options.self_collision)
    pairs.push_back({selected, {}, true});
  if (pairs.empty() || selected.empty())
    throw std::invalid_argument(
        "Gait clearance requires selected body geometry and collision pairs");
  MotionConstraintScheduleT<S> schedule = [&](double time) {
    IKPriorityT<S> held;
    held.targets =
        contact_targets(sample(recording.motion, time), recording.contacts, time).effective;
    return std::vector<IKPriorityT<S>>{std::move(held)};
  };
  result.geometry = refine_geometry_motion(result.scene.character, result.scene.motion, pairs,
                                           schedule, settings);
  result.motion = extract_motion(result.scene, 0, result.geometry.motion);
  return result;
}
#define INSTANTIATE(S)                                                                             \
  template GaitRecordingT<S> record_gait(ProceduralGaitControllerT<S>,                             \
                                         const std::function<GaitControl(double)> &, double,       \
                                         double, std::size_t);                                     \
  template GaitClearanceResultT<S> refine_gait_motion(                                             \
      const CharacterT<S> &, const GaitRecordingT<S> &, const std::vector<GaitObstacleT<S>> &,     \
      const GaitClearanceOptions &);
INSTANTIATE(float)
INSTANTIATE(double)
#undef INSTANTIATE
} // namespace anima
