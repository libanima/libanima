// SPDX-License-Identifier: MPL-2.0
#include <anima/parameters.h>
namespace anima {
void validate_parameter(const ParameterDescriptor &d, const ParameterValue &value) {
  if (value.index() != d.default_value.index())
    throw std::invalid_argument("Wrong parameter type: " + d.name);
  const double v = std::visit([](auto x) { return double(x); }, value);
  if (!std::isfinite(v) ||
      (d.minimum &&
       (!std::isfinite(*d.minimum) || (d.minimum_inclusive ? v < *d.minimum : v <= *d.minimum))) ||
      (d.maximum &&
       (!std::isfinite(*d.maximum) || (d.maximum_inclusive ? v > *d.maximum : v >= *d.maximum))))
    throw std::invalid_argument("Parameter outside valid range: " + d.name);
}
namespace {
template <class T, class V>
ParameterBinding<T> field(const char *name, const char *label, const char *description,
                          const char *unit, const char *frame, V T::*member,
                          std::optional<double> min = {}, std::optional<double> max = {},
                          bool inclusive = true) {
  ParameterDescriptor d{name,
                        label,
                        description,
                        unit,
                        frame,
                        T{}.*member,
                        min,
                        max,
                        inclusive,
                        true,
                        {"solved_motion", "derived_contacts", "features", "measurements"}};
  if (d.name == "record_trace")
    d.affects = {"solver_trace"};
  return parameter_member<T>(d, member);
}
} // namespace
const ParameterSchema<IKOptions> &ik_parameters() {
  static const ParameterSchema<IKOptions> schema(
      {field("max_iterations", "Iterations",
             "Maximum solver updates; zero evaluates the initial pose.", "count", "",
             &IKOptions::max_iterations, 0),
       field("damping", "Damping", "DLS diagonal regularization uses this value squared.", "", "",
             &IKOptions::damping, 0, {}, false),
       field("position_tolerance", "Position tolerance",
             "Convergence threshold for each positional target.", "m", "world",
             &IKOptions::position_tolerance, 0, {}, false),
       field("orientation_tolerance", "Orientation tolerance",
             "Convergence threshold for each orientation target.", "rad", "world",
             &IKOptions::orientation_tolerance, 0, {}, false),
       field("max_step_radians", "Maximum step", "Cap on each rotational update.", "rad",
             "joint local", &IKOptions::max_step_radians, 0, {}, false),
       field("reference_weight", "Pose preference",
             "DLS squared rotation-deviation coefficient; requires reference rotations.", "",
             "joint local", &IKOptions::reference_weight, 0),
       field("warm_start", "Warm start",
             "Reuse compatible caller-owned solver state when supplied.", "", "",
             &IKOptions::warm_start),
       field("record_trace", "Record solve steps",
             "Store pose and residual snapshots for inspection; increases memory use.", "", "",
             &IKOptions::record_trace)});
  return schema;
}
const ParameterSchema<TemporalOptions> &temporal_parameters() {
  static const ParameterSchema<TemporalOptions> schema(
      {field("max_iterations", "Iterations", "Maximum coupled refinement updates.", "count", "",
             &TemporalOptions::max_iterations, 0),
       field("pose_weight", "Pose weight", "Weight for squared local rotation deviation.",
             "relative", "joint local", &TemporalOptions::pose_weight, 0, {}, false),
       field("velocity_weight", "Velocity weight", "Weight for squared angular velocity.",
             "relative", "parent", &TemporalOptions::velocity_weight, 0),
       field("acceleration_weight", "Acceleration weight",
             "Weight for squared angular acceleration.", "relative", "parent",
             &TemporalOptions::acceleration_weight, 0),
       field("damping", "Damping", "Regularization of the coupled linear system.", "", "",
             &TemporalOptions::damping, 0, {}, false),
       field("max_step_radians", "Maximum step", "Maximum rotational update magnitude.", "rad",
             "joint local", &TemporalOptions::max_step_radians, 0, {}, false),
       field("relative_tolerance", "Relative tolerance",
             "Stopping threshold for gradient and objective improvement.", "", "",
             &TemporalOptions::relative_tolerance, 0, {}, false),
       field("pin_endpoints", "Pin endpoints", "Keep first and last input poses fixed.", "", "",
             &TemporalOptions::pin_endpoints)});
  return schema;
}
const ParameterSchema<ConstrainedRetargetOptions> &retarget_parameters() {
  static const ParameterSchema<ConstrainedRetargetOptions> schema(
      {field("translation_joint", "Translation joint",
             "Root/pelvis joint index; -1 disables translation adjustment.", "index",
             "target skeleton", &ConstrainedRetargetOptions::translation_joint, -1),
       field("max_translation", "Maximum translation",
             "Cumulative bound on the root/pelvis adjustment.", "m", "world",
             &ConstrainedRetargetOptions::max_translation, 0),
       field("translation_iterations", "Translation iterations",
             "Maximum root/pelvis adjustment iterations.", "count", "",
             &ConstrainedRetargetOptions::translation_iterations, 0)});
  return schema;
}
} // namespace anima
