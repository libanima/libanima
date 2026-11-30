// SPDX-License-Identifier: MPL-2.0
#include <anima/animation_parameters.h>
#include <anima/controller_methods.h>

namespace anima {
void check_controller_request(const ControllerRequest &r) {
  if (!std::isfinite(r.dt) || r.dt < 0)
    throw std::invalid_argument("Controller step must be finite and nonnegative");
  for (const auto &p : r.input.parameters)
    if (p.first.empty() || !std::isfinite(p.second))
      throw std::invalid_argument("Invalid controller input parameter");
}
template <class S>
void check_controller_step(const ControllerStepT<S> &s, const SkeletonT<S> &rig,
                           RootOwnership owner) {
  const auto &f = s.frame;
  validate(f.pose);
  if (!compatible(*f.pose.skeleton, rig) || f.root_owner != owner)
    throw std::invalid_argument("Controller changed skeleton or root ownership");
  const auto &d = f.root_delta;
  if (!d.translation.allFinite() || !d.rotation.coeffs().allFinite() ||
      std::abs(d.rotation.squaredNorm() - S(1)) > S(1e-4) || !d.scale.allFinite() ||
      !d.scale.isApprox(Vec3<S>::Ones(), S(1e-5)))
    throw std::invalid_argument("Controller root delta must be finite and rigid");
  if (owner == RootOwnership::Pose &&
      (d.translation.norm() > S(1e-5) || d.rotation.vec().norm() > S(1e-5)))
    throw std::invalid_argument("Pose-owned controller cannot also return root motion");
  if (!s.accepted && !f.events.empty())
    throw std::invalid_argument("Rejected controller step cannot dispatch events");
  for (const auto &e : f.events)
    if (e.name.empty() || !std::isfinite(e.playback_time) ||
        (e.boundary != EventBoundary::Begin && e.boundary != EventBoundary::End))
      throw std::invalid_argument("Invalid controller event");
}
namespace {
MethodDescriptor descriptor(const char *name, const char *id) {
  return {name,
          "Native controller with independent value-state checkpoints",
          "",
          "Native adapter",
          {"controller", "events", "reset", "checkpoint"},
          id};
}
RootOwnership ownership(const PlaybackOptions &options) {
  return options.extract_root ? RootOwnership::Separate : RootOwnership::Pose;
}
template <class S, class Clip>
ControllerMethodT<S> player(const Clip &motion, std::shared_ptr<const SkeletonT<S>> rig,
                            const PlaybackOptions &options, const PlaybackStateT<S> &initial,
                            const char *id) {
  validate_settings(options);
  auto asset = std::make_shared<const Clip>(motion);
  return {descriptor("Clip player", id), std::move(rig), ownership(options), initial,
          [asset, options](PlaybackStateT<S> &state, const ControllerRequest &r) {
            if (!r.input.parameters.empty())
              throw std::invalid_argument("Clip player does not accept runtime parameters");
            return ControllerStepT<S>{update_player(*asset, state, r.dt, options), true};
          }};
}
} // namespace
template <class S>
ControllerMethodT<S> make_player_controller(const SampledMotionT<S> &motion,
                                            const PlaybackOptions &options,
                                            const PlaybackStateT<S> &initial) {
  validate(motion);
  return player<S>(motion, motion.skeleton, options, initial, "anima.controller.player");
}
template <class S>
ControllerMethodT<S> make_player_controller(const CompressedMotionT<S> &motion,
                                            const PlaybackOptions &options,
                                            const PlaybackStateT<S> &initial) {
  return player<S>(motion, motion.skeleton(), options, initial, "anima.controller.packed_player");
}
template <class S>
ControllerMethodT<S> make_state_machine_controller(const StateMachineT<S> &machine,
                                                   const StateMachineStateT<S> &initial) {
  if (machine.states.empty() || machine.initial >= machine.states.size())
    throw std::invalid_argument("Invalid controller state machine");
  const auto &first = machine.states[machine.initial];
  auto rig = first.compressed_motion ? first.compressed_motion->skeleton() : first.motion.skeleton;
  return {descriptor("State machine", "anima.controller.state_machine"), rig,
          ownership(first.playback), initial,
          [machine](StateMachineStateT<S> &state, const ControllerRequest &r) {
            return ControllerStepT<S>{update_state_machine(machine, state, r.input, r.dt), true};
          }};
}
template <class S>
ControllerMethodT<S> make_blend_tree_controller(const BlendTreeT<S> &tree,
                                                const BlendTreeStateT<S> &initial) {
  if (tree.nodes.empty() || tree.root >= tree.nodes.size())
    throw std::invalid_argument("Invalid controller blend tree");
  std::set<size_t> visited;
  size_t i = tree.root;
  while (tree.nodes[i].kind != BlendNodeKind::Clip &&
         tree.nodes[i].kind != BlendNodeKind::CompressedClip) {
    const auto &node = tree.nodes[i];
    if (!visited.insert(i).second || node.children.empty() ||
        node.children.front() >= tree.nodes.size())
      throw std::invalid_argument("Invalid controller blend tree branch");
    i = node.children.front();
  }
  const auto &leaf = tree.nodes[i];
  std::shared_ptr<const SkeletonT<S>> rig;
  if (leaf.kind == BlendNodeKind::Clip) {
    if (leaf.clip >= tree.clips.size())
      throw std::invalid_argument("Invalid controller clip index");
    rig = tree.clips[leaf.clip].skeleton;
  } else {
    if (leaf.clip >= tree.compressed_clips.size())
      throw std::invalid_argument("Invalid packed controller clip index");
    rig = tree.compressed_clips[leaf.clip].skeleton();
  }
  auto asset = std::make_shared<const BlendTreeT<S>>(tree);
  std::set<std::string> allowed;
  std::vector<size_t> pending{tree.root};
  visited.clear();
  while (!pending.empty()) {
    auto index = pending.back();
    pending.pop_back();
    if (index >= tree.nodes.size())
      throw std::invalid_argument("Invalid controller blend node index");
    if (!visited.insert(index).second)
      continue;
    const auto &node = tree.nodes[index];
    for (const auto &name : node.weight_parameters)
      if (!name.empty())
        allowed.insert(name);
    pending.insert(pending.end(), node.children.begin(), node.children.end());
  }
  return {descriptor("Blend tree", "anima.controller.blend_tree"), rig, ownership(leaf.playback),
          initial, [asset, allowed](BlendTreeStateT<S> &state, const ControllerRequest &r) {
            for (const auto &parameter : r.input.parameters)
              if (!allowed.count(parameter.first))
                throw std::invalid_argument("Unknown blend controller input: " + parameter.first);
            return ControllerStepT<S>{update_blend_tree(*asset, state, r.input, r.dt), true};
          }};
}
template <class S>
ControllerMethodT<S> make_gait_controller(const GaitRigT<S> &rig, const GaitPattern &pattern,
                                          const GaitControl &defaults,
                                          const GaitControllerOptions &options) {
  validate_settings(defaults);
  return {descriptor("Procedural gait", "anima.controller.gait"), rig.calibration.skeleton,
          RootOwnership::Pose, ProceduralGaitControllerT<S>(rig, pattern, options),
          [defaults](ProceduralGaitControllerT<S> &state, const ControllerRequest &r) {
            auto control = defaults;
            ParameterValues values;
            for (const auto &p : r.input.parameters)
              values.emplace(p.first, p.second);
            gait_parameters().apply(control, values);
            auto frame = state.update(control, r.dt);
            bool accepted = frame.accepted;
            return ControllerStepT<S>{std::move(frame), accepted};
          }};
}
template <class S>
ControllerMethodT<S> make_gait_controller(const GaitRigT<S> &rig, const GaitPattern &pattern,
                                          const GaitControl &defaults) {
  return make_gait_controller(rig, pattern, defaults,
                              GaitControllerOptions{GaitIdleMode::StepInPlace});
}
#define I(S)                                                                                       \
  template void check_controller_step(const ControllerStepT<S> &, const SkeletonT<S> &,            \
                                      RootOwnership);                                              \
  template ControllerMethodT<S> make_player_controller(                                            \
      const SampledMotionT<S> &, const PlaybackOptions &, const PlaybackStateT<S> &);              \
  template ControllerMethodT<S> make_player_controller(                                            \
      const CompressedMotionT<S> &, const PlaybackOptions &, const PlaybackStateT<S> &);           \
  template ControllerMethodT<S> make_state_machine_controller(const StateMachineT<S> &,            \
                                                              const StateMachineStateT<S> &);      \
  template ControllerMethodT<S> make_blend_tree_controller(const BlendTreeT<S> &,                  \
                                                           const BlendTreeStateT<S> &);            \
  template ControllerMethodT<S> make_gait_controller(const GaitRigT<S> &, const GaitPattern &,     \
                                                     const GaitControl &);                         \
  template ControllerMethodT<S> make_gait_controller(const GaitRigT<S> &, const GaitPattern &,     \
                                                     const GaitControl &,                          \
                                                     const GaitControllerOptions &);
I(float) I(double)
#undef I
} // namespace anima
