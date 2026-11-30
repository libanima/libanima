// SPDX-License-Identifier: MPL-2.0
#include "json_size.h"
#include <anima/method_io.h>
#include <limits>

namespace anima {
namespace {
void object_keys(const Json &j, std::initializer_list<const char *> names) {
  if (!j.is_object())
    throw std::invalid_argument("Settings must be a JSON object");
  std::set<std::string> expected;
  for (const char *name : names)
    expected.insert(name);
  if (j.size() != expected.size())
    throw std::invalid_argument("Missing or unknown settings field");
  for (auto it = j.begin(); it != j.end(); ++it)
    if (!expected.count(it.key()))
      throw std::invalid_argument("Unknown settings field: " + it.key());
}
std::string string_value(const Json &j) {
  if (!j.is_string())
    throw std::invalid_argument("Settings value must be a string");
  return j.get<std::string>();
}
bool boolean(const Json &j) {
  if (!j.is_boolean())
    throw std::invalid_argument("Settings value must be a boolean");
  return j.get<bool>();
}
double number(const Json &j) {
  if (!j.is_number())
    throw std::invalid_argument("Settings value must be numeric");
  const double value = j.get<double>();
  if (!std::isfinite(value))
    throw std::invalid_argument("Nonfinite settings value");
  return value;
}
int integer(const Json &j) {
  if (!j.is_number_integer())
    throw std::invalid_argument("Settings value must be an integer");
  if (j.is_number_unsigned()) {
    const auto value = j.get<std::uint64_t>();
    if (value > std::uint64_t(std::numeric_limits<int>::max()))
      throw std::invalid_argument("Integer settings overflow");
    return int(value);
  }
  const auto value = j.get<std::int64_t>();
  if (value < std::numeric_limits<int>::min() || value > std::numeric_limits<int>::max())
    throw std::invalid_argument("Integer settings overflow");
  return int(value);
}
void array(const Json &j) {
  if (!j.is_array())
    throw std::invalid_argument("Settings value must be an array");
}
void tag(const Json &j, const char *format) {
  if (string_value(j.at("format")) != format || integer(j.at("version")) != 1)
    throw std::invalid_argument("Unsupported settings format/version");
}
Json document(const char *format) {
  return {{"format", format}, {"version", 1}};
}
template <class T>
Json scalar_document(const char *format, const T &o, const ParameterSchema<T> &schema) {
  validate_settings(o);
  auto out = document(format);
  out["parameters"] = encode(schema.values(o));
  return out;
}
template <class T> void scalars(const Json &j, T &o, const ParameterSchema<T> &schema) {
  const auto descriptors = schema.descriptors();
  const auto values = decode_parameters(j.at("parameters"), descriptors);
  if (values.size() != descriptors.size())
    throw std::invalid_argument("Incomplete scalar settings");
  schema.apply(o, values);
}
Json vector3(const Eigen::Vector3d &v) {
  return Json::array({v.x(), v.y(), v.z()});
}
Eigen::Vector3d vector3(const Json &j) {
  array(j);
  if (j.size() != 3)
    throw std::invalid_argument("Expected three vector components");
  return {number(j[0]), number(j[1]), number(j[2])};
}
std::vector<double> doubles(const Json &j) {
  array(j);
  std::vector<double> out;
  for (const auto &v : j)
    out.push_back(number(v));
  return out;
}
std::vector<int> integers(const Json &j) {
  array(j);
  std::vector<int> out;
  for (const auto &v : j)
    out.push_back(integer(v));
  return out;
}
Json weights(const Eigen::VectorXd &v) {
  auto j = Json::array();
  for (Eigen::Index k = 0; k < v.size(); ++k)
    j.push_back(v[k]);
  return j;
}
Eigen::VectorXd weights(const Json &j) {
  array(j);
  if (j.size() > std::size_t(std::numeric_limits<Eigen::Index>::max()))
    throw std::invalid_argument("Vertex control count overflow");
  Eigen::VectorXd out(static_cast<Eigen::Index>(j.size()));
  for (Eigen::Index k = 0; k < out.size(); ++k)
    out[k] = number(j[std::size_t(k)]);
  return out;
}
void finite_json(const Json &j) {
  if (j.is_number_float() && !std::isfinite(j.get<double>()))
    throw std::invalid_argument("Nonfinite configuration value");
  if (j.is_array() || j.is_object())
    for (const auto &value : j)
      finite_json(value);
  if (j.is_discarded() || j.is_binary())
    throw std::invalid_argument("Configuration must contain JSON values");
}
void validate_configuration(const MethodConfiguration &c) {
  if (c.method_id.empty() || c.method_version <= 0 || !c.settings.is_object())
    throw std::invalid_argument("Invalid method configuration");
  finite_json(c.settings);
}
} // namespace
Json encode(const MethodConfiguration &c) {
  validate_configuration(c);
  auto out = document("libanima.method_configuration");
  out["method_id"] = c.method_id;
  out["method_version"] = c.method_version;
  out["settings"] = c.settings;
  return out;
}
MethodConfiguration decode_method_configuration(const Json &j) {
  object_keys(j, {"format", "version", "method_id", "method_version", "settings"});
  tag(j, "libanima.method_configuration");
  MethodConfiguration out{string_value(j.at("method_id")), integer(j.at("method_version")),
                          j.at("settings")};
  validate_configuration(out);
  return out;
}
MethodConfiguration decode_method_configuration(const Json &j, const MethodDescriptor &expected) {
  auto out = decode_method_configuration(j);
  if (expected.id.empty() || out.method_id != expected.id || out.method_version != expected.version)
    throw std::invalid_argument("Method configuration identity/version mismatch");
  return out;
}
Json encode(const MethodDescriptor &m) {
  if (m.name.empty() || m.version <= 0)
    throw std::invalid_argument("Invalid method descriptor");
  return {{"name", m.name},
          {"description", m.description},
          {"reference", m.reference},
          {"adaptation", m.adaptation},
          {"capabilities", m.capabilities},
          {"id", m.id},
          {"version", m.version}};
}
Json encode(const MethodDiagnostics &d) {
  validate_method_diagnostics(d);
  auto values = Json::array();
  for (const auto &m : d.measurements) {
    values.push_back({{"name", m.name},
                      {"unit", m.unit},
                      {"frame", m.frame},
                      {"value", m.value ? Json(*m.value) : Json(nullptr)}});
  }
  return {{"outcome", d.outcome}, {"measurements", values}, {"warnings", d.warnings}};
}
Json encode(const DeformationOptions &o) {
  auto j = scalar_document("libanima.deformation_options", o, deformation_parameters());
  j["normals"] = o.normals == NormalOutput::PreserveInput ? "preserve_input" : "geometric";
  return j;
}
DeformationOptions decode_deformation_options(const Json &j) {
  object_keys(j, {"format", "version", "parameters", "normals"});
  tag(j, "libanima.deformation_options");
  DeformationOptions o;
  const auto normals = string_value(j.at("normals"));
  if (normals == "preserve_input")
    o.normals = NormalOutput::PreserveInput;
  else if (normals == "geometric")
    o.normals = NormalOutput::Geometric;
  else
    throw std::invalid_argument("Unknown deformation normal output");
  scalars(j, o, deformation_parameters());
  return o;
}
Json encode(const FeatureOptions &o) {
  auto j = scalar_document("libanima.feature_options", o, feature_parameters());
  j["joints"] = o.joints;
  j["windows"] = o.windows;
  j["trajectory_times"] = o.trajectory_times;
  j["forward"] = vector3(o.forward);
  return j;
}
FeatureOptions decode_feature_options(const Json &j) {
  object_keys(
      j, {"format", "version", "parameters", "joints", "windows", "trajectory_times", "forward"});
  tag(j, "libanima.feature_options");
  FeatureOptions o;
  o.joints = integers(j.at("joints"));
  o.windows = doubles(j.at("windows"));
  o.trajectory_times = doubles(j.at("trajectory_times"));
  o.forward = vector3(j.at("forward"));
  scalars(j, o, feature_parameters());
  return o;
}
Json encode(const EvaluationOptions &o) {
  auto j = scalar_document("libanima.evaluation_options", o, evaluation_parameters());
  j["joints"] = o.joints;
  j["length_unit"] = o.length_unit;
  j["transition_frames"] = o.transition_frames;
  j["alignment"] = o.alignment == EvaluationAlignment::None ? "none" : "first_root_planar";
  j["limits"] = Json::array();
  for (const auto &l : o.limits)
    j["limits"].push_back({{"joint", l.joint},
                           {"axis", vector3(l.axis)},
                           {"max_swing", l.max_swing},
                           {"min_twist", l.min_twist},
                           {"max_twist", l.max_twist}});
  return j;
}
EvaluationOptions decode_evaluation_options(const Json &j) {
  object_keys(j, {"format", "version", "parameters", "joints", "length_unit", "transition_frames",
                  "alignment", "limits"});
  tag(j, "libanima.evaluation_options");
  EvaluationOptions o;
  o.joints = integers(j.at("joints"));
  o.length_unit = string_value(j.at("length_unit"));
  const auto alignment = string_value(j.at("alignment"));
  if (alignment == "none")
    o.alignment = EvaluationAlignment::None;
  else if (alignment == "first_root_planar")
    o.alignment = EvaluationAlignment::FirstRootPlanar;
  else
    throw std::invalid_argument("Unknown evaluation alignment");
  array(j.at("transition_frames"));
  for (const auto &f : j.at("transition_frames"))
    o.transition_frames.push_back(detail::size_value(f));
  array(j.at("limits"));
  for (const auto &l : j.at("limits")) {
    object_keys(l, {"joint", "axis", "max_swing", "min_twist", "max_twist"});
    JointLimit limit;
    limit.joint = integer(l.at("joint"));
    limit.axis = vector3(l.at("axis"));
    limit.max_swing = number(l.at("max_swing"));
    limit.min_twist = number(l.at("min_twist"));
    limit.max_twist = number(l.at("max_twist"));
    o.limits.push_back(limit);
  }
  scalars(j, o, evaluation_parameters());
  return o;
}
Json encode(const RootExtractionOptions &o) {
  validate_settings(o);
  auto j = document("libanima.root_extraction_options");
  j["translation_axes"] = o.translation_axes;
  j["rotation"] = o.rotation == RootRotation::None      ? "none"
                  : o.rotation == RootRotation::Heading ? "heading"
                                                        : "full";
  j["reference"] = o.reference == RootReference::Absolute  ? "absolute"
                   : o.reference == RootReference::Initial ? "initial"
                                                           : "rest";
  j["up"] = vector3(o.up);
  j["forward"] = vector3(o.forward);
  return j;
}
RootExtractionOptions decode_root_extraction_options(const Json &j) {
  object_keys(j,
              {"format", "version", "translation_axes", "rotation", "reference", "up", "forward"});
  tag(j, "libanima.root_extraction_options");
  RootExtractionOptions o;
  const auto &axes = j.at("translation_axes");
  array(axes);
  if (axes.size() != 3)
    throw std::invalid_argument("Expected three translation axes");
  for (std::size_t k = 0; k < 3; ++k)
    o.translation_axes[k] = boolean(axes[k]);
  const auto rotation = string_value(j.at("rotation"));
  if (rotation == "none")
    o.rotation = RootRotation::None;
  else if (rotation == "heading")
    o.rotation = RootRotation::Heading;
  else if (rotation == "full")
    o.rotation = RootRotation::Full;
  else
    throw std::invalid_argument("Unknown root rotation");
  const auto reference = string_value(j.at("reference"));
  if (reference == "absolute")
    o.reference = RootReference::Absolute;
  else if (reference == "initial")
    o.reference = RootReference::Initial;
  else if (reference == "rest")
    o.reference = RootReference::Rest;
  else
    throw std::invalid_argument("Unknown root reference");
  o.up = vector3(j.at("up"));
  o.forward = vector3(j.at("forward"));
  validate_settings(o);
  return o;
}
Json encode(const PlaybackOptions &o) {
  auto j = scalar_document("libanima.playback_options", o, playback_parameters());
  j["max_event_crossings"] = o.max_event_crossings;
  j["root_extraction"] = encode(o.root_extraction);
  return j;
}
PlaybackOptions decode_playback_options(const Json &j) {
  object_keys(j, {"format", "version", "parameters", "max_event_crossings", "root_extraction"});
  tag(j, "libanima.playback_options");
  PlaybackOptions o;
  o.max_event_crossings = detail::size_value(j.at("max_event_crossings"));
  o.root_extraction = decode_root_extraction_options(j.at("root_extraction"));
  scalars(j, o, playback_parameters());
  return o;
}
Json encode(const GaitControl &o) {
  return scalar_document("libanima.gait_control", o, gait_parameters());
}
GaitControl decode_gait_control(const Json &j) {
  object_keys(j, {"format", "version", "parameters"});
  tag(j, "libanima.gait_control");
  GaitControl o;
  scalars(j, o, gait_parameters());
  return o;
}
Json encode(const DeltaMushOptions &o) {
  auto j = scalar_document("libanima.delta_mush_options", o, delta_mush_parameters());
  j["rotation_weights"] = weights(o.rotation_weights);
  j["translation_weights"] = weights(o.translation_weights);
  j["blend_weights"] = weights(o.blend_weights);
  j["additional_edges"] = Json::array();
  for (Eigen::Index e = 0; e < o.additional_edges.rows(); ++e)
    j["additional_edges"].push_back(
        Json::array({o.additional_edges(e, 0), o.additional_edges(e, 1)}));
  return j;
}
DeltaMushOptions decode_delta_mush_options(const Json &j) {
  object_keys(j, {"format", "version", "parameters", "rotation_weights", "translation_weights",
                  "blend_weights", "additional_edges"});
  tag(j, "libanima.delta_mush_options");
  DeltaMushOptions o;
  o.rotation_weights = weights(j.at("rotation_weights"));
  o.translation_weights = weights(j.at("translation_weights"));
  o.blend_weights = weights(j.at("blend_weights"));
  const auto &edges = j.at("additional_edges");
  array(edges);
  if (edges.size() > std::size_t(std::numeric_limits<Eigen::Index>::max()))
    throw std::invalid_argument("Additional edge count overflow");
  o.additional_edges.resize(Eigen::Index(edges.size()), 2);
  for (Eigen::Index e = 0; e < o.additional_edges.rows(); ++e) {
    const auto &edge = edges[std::size_t(e)];
    array(edge);
    if (edge.size() != 2)
      throw std::invalid_argument("Expected two edge indices");
    o.additional_edges(e, 0) = integer(edge[0]);
    o.additional_edges(e, 1) = integer(edge[1]);
  }
  scalars(j, o, delta_mush_parameters());
  return o;
}
} // namespace anima
