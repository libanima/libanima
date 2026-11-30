// SPDX-License-Identifier: MPL-2.0
#include <anima/animation_parameters.h>
#include <limits>

namespace anima {
namespace {
template <class T, class V>
ParameterBinding<T> field(const char *name, const char *label, const char *description,
                          const char *unit, const char *frame, V T::*member,
                          std::vector<std::string> affects, std::optional<double> minimum = {},
                          std::optional<double> maximum = {}, bool min_inclusive = true,
                          bool max_inclusive = true) {
  return parameter_member<T>({name, label, description, unit, frame, T{}.*member, minimum, maximum,
                              min_inclusive, max_inclusive, std::move(affects)},
                             member);
}
void nonnegative_indices(const std::vector<int> &indices, bool unique) {
  std::set<int> seen;
  for (int j : indices)
    if (j < 0 || (unique && !seen.insert(j).second))
      throw std::invalid_argument("Invalid settings joint indices");
}
void finite_values(const std::vector<double> &values) {
  for (double x : values)
    if (!std::isfinite(x))
      throw std::invalid_argument("Nonfinite settings value");
}
} // namespace
void validate_settings(const DeformationOptions &o) {
  if (o.normals != NormalOutput::PreserveInput && o.normals != NormalOutput::Geometric)
    throw std::invalid_argument("Invalid deformation normal output");
}
void validate_settings(const FeatureOptions &o) {
  if (o.root < 0 || o.windows.empty() || !o.forward.allFinite() || o.forward.norm() < 1e-8)
    throw std::invalid_argument("Invalid feature settings");
  nonnegative_indices(o.joints, false);
  finite_values(o.windows);
  finite_values(o.trajectory_times);
  if (!o.root_features && o.trajectory_times.empty() &&
      (o.joints.empty() || !(o.positions || o.velocities || o.orientations || o.contacts)))
    throw std::invalid_argument("Empty feature layout");
}
void validate_settings(const EvaluationOptions &o) {
  if (o.root < 0 || !std::isfinite(o.length_scale) || o.length_scale <= 0 ||
      o.length_unit.empty() ||
      (o.alignment != EvaluationAlignment::None &&
       o.alignment != EvaluationAlignment::FirstRootPlanar))
    throw std::invalid_argument("Invalid evaluation settings");
  nonnegative_indices(o.joints, true);
  std::set<std::size_t> frames;
  for (auto f : o.transition_frames)
    if (f == 0 || !frames.insert(f).second)
      throw std::invalid_argument("Invalid/duplicate transition frame");
  std::set<int> joints;
  const double pi = std::acos(-1.);
  for (const auto &l : o.limits)
    if (l.joint < 0 || !joints.insert(l.joint).second || !l.axis.allFinite() ||
        std::abs(l.axis.norm() - 1) > 1e-6 || !std::isfinite(l.max_swing) || l.max_swing < 0 ||
        l.max_swing > pi || !std::isfinite(l.min_twist) || !std::isfinite(l.max_twist) ||
        l.min_twist < -pi || l.max_twist > pi || l.min_twist > l.max_twist)
      throw std::invalid_argument("Invalid swing/twist settings");
}
void validate_settings(const RootExtractionOptions &o) {
  if ((o.rotation != RootRotation::None && o.rotation != RootRotation::Heading &&
       o.rotation != RootRotation::Full) ||
      (o.reference != RootReference::Absolute && o.reference != RootReference::Initial &&
       o.reference != RootReference::Rest) ||
      !o.up.allFinite() || !o.forward.allFinite() || std::abs(o.up.norm() - 1) > 1e-6 ||
      std::abs(o.forward.norm() - 1) > 1e-6 || std::abs(o.up.dot(o.forward)) > 1e-6)
    throw std::invalid_argument("Invalid root extraction settings");
}
void validate_settings(const PlaybackOptions &o) {
  if (!std::isfinite(o.speed) || o.root < 0 || o.max_event_crossings == 0)
    throw std::invalid_argument("Invalid playback settings");
  validate_settings(o.root_extraction);
}
void validate_settings(const GaitControl &o) {
  if (!std::isfinite(o.speed) || !std::isfinite(o.turn_rate) || !std::isfinite(o.period) ||
      o.period < .02 || !std::isfinite(o.foot_lift) || o.foot_lift < 0 ||
      !std::isfinite(o.speed * o.period) || !std::isfinite(o.turn_rate * o.period))
    throw std::invalid_argument("Invalid gait settings");
}
void validate_settings(const DeltaMushOptions &o) {
  if (o.iterations < 0 || !std::isfinite(o.rotation_smoothing) || o.rotation_smoothing < 0 ||
      !std::isfinite(o.translation_smoothing) || o.translation_smoothing < 0 ||
      !std::isfinite(o.translation_blend) || o.translation_blend < 0 || o.translation_blend >= 1)
    throw std::invalid_argument("Invalid Delta Mush settings");
  Eigen::Index count = 0;
  for (const auto *weights : {&o.rotation_weights, &o.translation_weights, &o.blend_weights}) {
    if (!weights->allFinite() || (weights->array() < 0).any() || (weights->array() > 1).any() ||
        (weights->size() && count && weights->size() != count))
      throw std::invalid_argument("Invalid Delta Mush vertex controls");
    if (weights->size())
      count = weights->size();
  }
  for (Eigen::Index e = 0; e < o.additional_edges.rows(); ++e) {
    int a = o.additional_edges(e, 0), b = o.additional_edges(e, 1);
    if (a < 0 || b < 0 || a == b || (count && (a >= count || b >= count)))
      throw std::invalid_argument("Invalid Delta Mush additional edge");
  }
}
const ParameterSchema<DeformationOptions> &deformation_parameters() {
  static const ParameterSchema<DeformationOptions> schema(
      {field("tangents", "Tangents",
             "Preserve available input tangents; false omits them. Prepared Delta Mush cannot emit "
             "requested input tangents.",
             "bool", "deformed mesh", &DeformationOptions::tangents, {"deformed_mesh"})},
      [](const DeformationOptions &o) { validate_settings(o); });
  return schema;
}
const ParameterSchema<FeatureOptions> &feature_parameters() {
  const std::vector<std::string> dependencies{"feature_layout", "features", "feature_normalization",
                                              "feature_index"};
  static const ParameterSchema<FeatureOptions> schema(
      {field("root", "Root joint", "Skeleton index defining root features and the heading frame.",
             "index", "skeleton", &FeatureOptions::root, dependencies, 0),
       field("positions", "Positions", "Include XYZ positions for each selected joint and window.",
             "bool", "world or root heading", &FeatureOptions::positions, dependencies),
       field("velocities", "Velocities", "Include clamped finite-difference joint velocities.",
             "bool", "world or root heading", &FeatureOptions::velocities, dependencies),
       field("orientations", "Orientations",
             "Include the first two columns of each joint rotation.", "bool",
             "world or root heading", &FeatureOptions::orientations, dependencies),
       field("root_features", "Root features",
             "Include root velocity, heading angular velocity, and world height.", "bool",
             "world or root heading", &FeatureOptions::root_features, dependencies),
       field("contacts", "Contacts",
             "Include contact occupancy; requires compatible contact annotations.", "bool",
             "selected joints", &FeatureOptions::contacts, dependencies),
       field("root_relative", "Root-relative frame",
             "Express position, velocity, and orientation relative to query root heading; height "
             "stays in world Y.",
             "bool", "Y up, projected forward", &FeatureOptions::root_relative, dependencies)},
      [](const FeatureOptions &o) { validate_settings(o); });
  return schema;
}
const ParameterSchema<EvaluationOptions> &evaluation_parameters() {
  static const ParameterSchema<EvaluationOptions> schema(
      {field("root", "Root joint",
             "Joint defining first-frame planar alignment and root trajectory.", "index",
             "skeleton", &EvaluationOptions::root, {"measurements"}, 0),
       field("rotation_errors", "Rotation errors",
             "Measure joint angular differences when a reference is supplied.", "bool", "world",
             &EvaluationOptions::rotation_errors, {"measurements"}),
       field("derivatives", "Derivatives",
             "Measure velocities, accelerations, and jerk with a local polynomial stencil.", "bool",
             "world", &EvaluationOptions::derivatives, {"measurements"}),
       field("length_scale", "Length scale",
             "Divide length-valued measurements by this positive scale; length_unit identifies the "
             "resulting unit.",
             "input length / output length", "world", &EvaluationOptions::length_scale,
             {"measurements"}, 0, {}, false)},
      [](const EvaluationOptions &o) { validate_settings(o); });
  return schema;
}
const ParameterSchema<PlaybackOptions> &playback_parameters() {
  static const ParameterSchema<PlaybackOptions> schema(
      {field("speed", "Playback speed",
             "Signed motion-time advance per elapsed second; negative reverses playback.", "s/s",
             "clip time", &PlaybackOptions::speed, {"controller_frame", "events", "root_delta"}),
       field("loop", "Loop",
             "Wrap clip time and retain cycle root motion; false clamps to the clip.", "bool",
             "clip time", &PlaybackOptions::loop, {"controller_frame", "events", "root_delta"}),
       field("extract_root", "Extract root",
             "Remove selected placement from all top-level joints and return a separate delta; "
             "requires unit scales.",
             "bool", "world to separate root", &PlaybackOptions::extract_root,
             {"controller_frame", "root_delta"}),
       field("root", "Root joint", "Top-level joint used when extraction is enabled.", "index",
             "skeleton", &PlaybackOptions::root, {"controller_frame", "root_delta"}, 0)},
      [](const PlaybackOptions &o) { validate_settings(o); });
  return schema;
}
const ParameterSchema<GaitControl> &gait_parameters() {
  static const ParameterSchema<GaitControl> schema(
      {field("speed", "Forward speed", "Signed travel along current heading; zero behavior follows the controller idle policy.",
             "scene length/s", "rig heading", &GaitControl::speed,
             {"controller_frame", "swing_plan"}),
       field("turn_rate", "Turn rate", "Angular travel about the calibrated rig up direction.",
             "rad/s", "rig up", &GaitControl::turn_rate, {"controller_frame", "swing_plan"}),
       field("period", "Stride period", "Seconds per stride; phase is integrated without reset.",
             "s", "gait phase", &GaitControl::period,
             {"controller_frame", "swing_plan", "support_events"}, .02),
       field(
           "foot_lift", "Foot lift",
           "Swing height captured at liftoff; changes do not reposition an already airborne foot.",
           "scene length", "rig ground normal", &GaitControl::foot_lift, {"swing_plan"}, 0)},
      [](const GaitControl &o) { validate_settings(o); });
  return schema;
}
const ParameterSchema<DeltaMushOptions> &delta_mush_parameters() {
  static const ParameterSchema<DeltaMushOptions> schema(
      {field("iterations", "Smoothing iterations",
             "Implicit smoothing passes during preparation; zero preserves the initial moments.",
             "count", "rest mesh", &DeltaMushOptions::iterations,
             {"delta_mush_preparation", "deformed_mesh"}, 0),
       field("rotation_smoothing", "Rotation smoothing",
             "Strength of degree-normalized implicit rotation-moment smoothing.", "dimensionless",
             "rest mesh", &DeltaMushOptions::rotation_smoothing,
             {"delta_mush_preparation", "deformed_mesh"}, 0),
       field("translation_smoothing", "Translation smoothing",
             "Independent smoothing of translation weights.", "dimensionless", "rest mesh",
             &DeltaMushOptions::translation_smoothing, {"delta_mush_preparation", "deformed_mesh"},
             0),
       field("translation_blend", "Translation blend",
             "Blend factor multiplied by per-vertex blend weights; zero retains original DDM.",
             "dimensionless", "rest mesh", &DeltaMushOptions::translation_blend,
             {"delta_mush_preparation", "deformed_mesh"}, 0, 1, true, false)},
      [](const DeltaMushOptions &o) { validate_settings(o); });
  return schema;
}
} // namespace anima
