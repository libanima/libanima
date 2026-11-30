// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once
#include "blending.h"
#include "compression.h"
#include "contact_schedule.h"
#include "inertialization.h"
#include "root_motion.h"
#include <functional>
namespace anima {
enum class RootOwnership { Pose, Separate };
enum class EventBoundary { Begin, End };
struct DispatchedEvent {
  std::size_t index = 0;
  std::string name;
  EventBoundary boundary = EventBoundary::Begin;
  double playback_time = 0;
  std::int64_t cycle = 0;
  bool reverse = false;
  double step_time = 0;                      // Seconds from the beginning of this update.
  std::optional<std::size_t> source_state{}; // Set by state machines.
};
struct PlaybackOptions {
  double speed = 1;
  bool loop = true, extract_root = false;
  int root = 0;
  std::size_t max_event_crossings = 10000;
  RootExtractionOptions root_extraction;
};
template <class S> struct PlaybackStateT {
  double clock = 0;
  bool initialized = false;
  TransformT<S> accumulated_root;
  void reset() { *this = {}; }
};
template <class S> struct ControllerFrameT {
  PoseT<S> pose;
  TransformT<S> root_delta;
  RootOwnership root_owner = RootOwnership::Pose;
  std::vector<DispatchedEvent> events;
};
/// dt >= 0; negative speed reverses playback. Events cross (old,new] forward or
/// [new,old) backward, with a four-epsilon scaled boundary tolerance; reset itself dispatches none.
/// With extract_root, the selected placement is removed from every top-level joint
/// and returned as a rigid local delta. Apply accumulated placement once. Loop
/// deltas retain cycle motion. Defaults use XZ/yaw; root_extraction controls axes,
/// rotation, and reference. Extraction requires a top-level root. Scale stays in the pose;
/// extracted motion is rigid.
template <class S>
ControllerFrameT<S> update_player(const SampledMotionT<S> &motion, PlaybackStateT<S> &state,
                                  double dt, const PlaybackOptions &options = {});
/// Packed clips use the same playback, event, and root-ownership semantics,
/// sampling directly from compressed tracks without expanding the clip.
template <class S>
ControllerFrameT<S> update_player(const CompressedMotionT<S> &motion, PlaybackStateT<S> &state,
                                  double dt, const PlaybackOptions &options = {});
/// Apply a rigid placement to every top-level local transform.
template <class S> PoseT<S> place_pose(const PoseT<S> &pose, const TransformT<S> &placement);
struct RuntimeInput {
  std::map<std::string, double> parameters;
};
enum class TransitionRoot { Destination, Source, Blend };
struct StateTransition {
  std::size_t from = 0, to = 0;
  double minimum_time = 0, blend_duration = .2;
  std::function<bool(const RuntimeInput &)> condition;
  bool advance_source = false;
  EventPolicy events = EventPolicy::Second;
  TransitionRoot root = TransitionRoot::Destination;
};
template <class S> struct AnimationStateT {
  std::string name;
  SampledMotionT<S> motion;
  PlaybackOptions playback;
  /// When set, sample this immutable clip instead of motion. Keep motion empty.
  std::optional<CompressedMotionT<S>> compressed_motion;
};
template <class S> struct StateMachineT {
  std::vector<AnimationStateT<S>> states;
  std::vector<StateTransition> transitions; // First satisfied transition wins.
  std::size_t initial = 0;
  std::size_t max_events_per_update =
      std::numeric_limits<std::size_t>::max(); // Total after source/destination event selection.
};
template <class S> struct StateMachineStateT {
  bool initialized = false;
  std::size_t active = 0;
  double age = 0, blend_elapsed = 0, blend_duration = 0;
  PlaybackStateT<S> player;
  std::optional<PoseT<S>> output, blend_source;
  std::optional<std::size_t> source_state;
  PlaybackStateT<S> source_player;
  bool live_source_pose = false;
  EventPolicy transition_events = EventPolicy::Second;
  TransitionRoot transition_root = TransitionRoot::Destination;
  void reset() { *this = {}; }
};
/// Destination playback resets on transition. Smoothstep blends from the previous
/// output pose by default. A transition can keep the outgoing player live and select
/// events and root displacement throughout the blend window. All states must use
/// compatible skeletons, morph layouts, and the same root ownership.
template <class S>
ControllerFrameT<S> update_state_machine(const StateMachineT<S> &machine,
                                         StateMachineStateT<S> &state, const RuntimeInput &input,
                                         double dt);
enum class BlendNodeKind { Clip, Weighted, Additive, Layers, CompressedClip };
template <class S> struct BlendNodeT {
  BlendNodeKind kind = BlendNodeKind::Clip;
  std::size_t clip = 0;
  PlaybackOptions playback;
  std::vector<std::size_t> children;
  std::vector<S> weights;
  std::vector<std::string> weight_parameters; // Nonempty names override constants.
  std::vector<std::vector<S>> masks;
  std::optional<PoseT<S>> reference; // Required for additive node's second child.
  TrackPolicy events{TrackSelection::Source, 0};
};
template <class S> struct BlendTreeT {
  std::vector<SampledMotionT<S>> clips;
  std::vector<BlendNodeT<S>> nodes;
  std::size_t root = 0;
  /// CompressedClip nodes index this collection; Clip nodes index clips.
  std::vector<CompressedMotionT<S>> compressed_clips;
};
template <class S> struct BlendTreeStateT {
  std::vector<PlaybackStateT<S>> players;
  void reset() { players.clear(); }
};
/// A validated DAG; each referenced leaf updates once per call, even at zero
/// weight. Weighted nodes blend root deltas; additive/layer nodes keep the base
/// child's root delta. All children must declare the same root ownership.
template <class S>
ControllerFrameT<S> update_blend_tree(const BlendTreeT<S> &tree, BlendTreeStateT<S> &state,
                                      const RuntimeInput &input, double dt);
/// Custom controllers use this same frame type; state/reset/checkpoint ownership
/// remains with the caller, so no scene or application framework is required.
template <class S>
using ControllerFunctionT = std::function<ControllerFrameT<S>(const RuntimeInput &, double)>;
struct RecordedInput {
  double dt = 0;
  RuntimeInput input;
};
template <class S>
std::vector<ControllerFrameT<S>> replay(const StateMachineT<S> &machine,
                                        const std::vector<RecordedInput> &inputs,
                                        StateMachineStateT<S> &state);
template <class S> struct SpringT {
  Vec3<S> position = Vec3<S>::Zero(), velocity = Vec3<S>::Zero();
};
/// Exact critically damped translation for a target held constant during dt.
/// angular_frequency is positive, in inverse seconds.
template <class S>
void update_spring(SpringT<S> &state, const Vec3<S> &target, S angular_frequency, double dt);
template <class S> struct RotationSpringT {
  Quat<S> rotation = Quat<S>::Identity();
  Vec3<S> velocity = Vec3<S>::Zero();
};
/// Tangent-space critically damped rotation; shortest branch, fixed target during dt.
template <class S>
void update_spring(RotationSpringT<S> &state, const Quat<S> &target, S angular_frequency,
                   double dt);
/// Aim a joint-local axis at a world point with a bounded angular correction.
/// Correction bounds use the parent coordinate frame. Affine scales stay fixed;
/// directions outside a singular parent's range or collapsed axes throw.
/// Look-at uses +Z; pass a different axis for authored rigs.
template <class S>
PoseT<S> aim(const PoseT<S> &pose, int joint, const Vec3<S> &target,
             const Vec3<S> &local_axis = Vec3<S>::UnitZ(), S weight = S(1),
             S max_angle = S(3.141592653589793));
template <class S>
PoseT<S> look_at(const PoseT<S> &pose, int joint, const Vec3<S> &target, S weight = S(1));
template <class S>
IKResultT<S> reach(const PoseT<S> &pose, const std::vector<IKTargetT<S>> &targets,
                   IKStateT<S> &state, const IKOptions &options = {});
struct PathFollowerState {
  double distance = 0;
  void reset() { distance = 0; }
};
template <class S> struct PathSampleT {
  Vec3<S> position, direction;
  double distance = 0, length = 0;
};
/// Polyline arc-length parameterization. Duplicate points are skipped; an entirely
/// collapsed path is an error. Loop closes the last-to-first segment explicitly.
template <class S>
PathSampleT<S> follow_path(const std::vector<Vec3<S>> &path, PathFollowerState &state, double speed,
                           double dt, bool loop = false);
using PlaybackState = PlaybackStateT<double>;
using ControllerFrame = ControllerFrameT<double>;
using AnimationState = AnimationStateT<double>;
using StateMachine = StateMachineT<double>;
using StateMachineState = StateMachineStateT<double>;
using BlendNode = BlendNodeT<double>;
using BlendTree = BlendTreeT<double>;
using BlendTreeState = BlendTreeStateT<double>;
using Spring = SpringT<double>;
using RotationSpring = RotationSpringT<double>;
} // namespace anima
