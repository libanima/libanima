// SPDX-License-Identifier: MPL-2.0
#pragma once
#include <anima/chain_retarget.h>
#include <anima/io.h>
#include <anima/kinematics.h>
#include <cmath>
#include <initializer_list>
#include <set>
#include <string>

// Example configuration, separate from the core's serialized RetargetProfile.
// Asset paths, import units, and coordinate conversion belong to the caller.
namespace examples {
struct RetargetSetupFile {
  anima::RetargetProfile profile;
  anima::MappingSuggestions suggestions;
  anima::ReferenceCalibration calibration;
};
namespace retarget_setup_detail {
inline void keys(const anima::Json &object, std::initializer_list<const char *> allowed,
                 const std::string &context) {
  if (!object.is_object())
    throw std::invalid_argument(context + " must be an object");
  std::set<std::string> names(allowed.begin(), allowed.end());
  for (auto it = object.begin(); it != object.end(); ++it)
    if (!names.count(it.key()))
      throw std::invalid_argument(context + ": unknown field " + it.key());
}
inline std::string text(const anima::Json &object, const char *key) {
  if (!object.contains(key) || !object.at(key).is_string() ||
      object.at(key).get<std::string>().empty())
    throw std::invalid_argument(std::string("Expected a nonempty string: ") + key);
  return object.at(key).get<std::string>();
}
inline void array(const anima::Json &value, const char *name) {
  if (!value.is_array())
    throw std::invalid_argument(std::string(name) + " must be an array");
}
inline int joint(const anima::Skeleton &skeleton, const std::string &name) {
  int found = -1;
  for (std::size_t j = 0; j < skeleton.size(); ++j)
    if (skeleton.joints()[j].name == name) {
      if (found >= 0)
        throw std::invalid_argument("Ambiguous joint name: " + name);
      found = int(j);
    }
  if (found < 0)
    throw std::invalid_argument("Joint name not found: " + name);
  return found;
}
inline std::vector<anima::NamedJointRole> roles(const anima::Json &document, const char *key,
                                              const anima::Skeleton &skeleton) {
  std::vector<anima::NamedJointRole> out;
  if (!document.contains(key))
    return out;
  array(document.at(key), key);
  std::set<std::string> seen;
  for (const auto &entry : document.at(key)) {
    keys(entry, {"joint", "role"}, key);
    const auto name = text(entry, "joint");
    if (!entry.contains("role") || !entry.at("role").is_string())
      throw std::invalid_argument(std::string(key) + ": role must be a string");
    const auto role = entry.at("role").get<std::string>();
    (void)joint(skeleton, name);
    if (!seen.insert(name).second)
      throw std::invalid_argument(std::string(key) + ": repeated joint " + name);
    out.push_back({name, role});
  }
  return out;
}
inline anima::RotationChain chain(const anima::Json &entry,
                                  const anima::Pose &source_reference,
                                  const anima::Pose &target_reference,
                                  anima::ChainRotationMode mode) {
  return anima::make_rotation_chain(
      source_reference, joint(*source_reference.skeleton, text(entry, "source_root")),
      joint(*source_reference.skeleton, text(entry, "source_tip")), target_reference,
      joint(*target_reference.skeleton, text(entry, "target_root")),
      joint(*target_reference.skeleton, text(entry, "target_tip")), mode);
}
inline void anchor(anima::Pose &reference, int motion_root,
                   const anima::Vec3<double> &world_position) {
  const auto positions = anima::joint_positions(reference);
  int ancestor = motion_root;
  while (reference.skeleton->joints()[ancestor].parent >= 0)
    ancestor = reference.skeleton->joints()[ancestor].parent;
  // A top-level local translation is a world translation. This also handles a
  // selected pelvis below scaled helper nodes without changing bone offsets.
  reference.local[ancestor].translation += world_position - positions[motion_root];
}
} // namespace retarget_setup_detail

inline RetargetSetupFile decode_retarget_setup(
    const anima::Json &document, const anima::SampledMotion &source,
    std::shared_ptr<const anima::Skeleton> target) {
  using namespace anima;
  namespace detail = retarget_setup_detail;
  validate(source);
  if (!target || source.frames() == 0)
    throw std::invalid_argument("Retarget setup needs source samples and a target skeleton");
  detail::keys(document,
               {"format", "version", "source_roles", "target_roles", "pairs", "source_root",
                "target_root", "root_scale", "root_scale_chains", "world_alignment",
                "source_reference_root", "calibration_joints", "rotation_chains", "scale_mode"},
               "Retarget setup");
  if (detail::text(document, "format") != "libanima.retarget-setup" ||
      !document.contains("version") || !document.at("version").is_number_integer() ||
      document.at("version") != 1)
    throw std::invalid_argument("Unsupported retarget setup format/version");
  MappingSuggestionOptions hints;
  hints.source_roles = detail::roles(document, "source_roles", *source.skeleton);
  hints.target_roles = detail::roles(document, "target_roles", *target);
  if (document.contains("pairs")) {
    detail::array(document.at("pairs"), "pairs");
    std::set<int> used_source, used_target;
    for (const auto &pair : document.at("pairs")) {
      detail::keys(pair, {"source", "target"}, "Mapping pair");
      if (!pair.contains("source"))
        throw std::invalid_argument("Mapping pair needs source, or null for an exclusion");
      const int s = pair.at("source").is_null()
                        ? -1
                        : detail::joint(*source.skeleton, detail::text(pair, "source"));
      const int t = detail::joint(*target, detail::text(pair, "target"));
      if ((s >= 0 && !used_source.insert(s).second) || !used_target.insert(t).second)
        throw std::invalid_argument("Repeated source or target in mapping pairs");
      hints.overrides.push_back({t, s});
    }
  }
  RetargetSetupFile out;
  out.suggestions = suggest_mapping(*source.skeleton, *target, hints);
  RetargetOptions options;
  options.source_root = detail::joint(*source.skeleton, detail::text(document, "source_root"));
  options.target_root = detail::joint(*target, detail::text(document, "target_root"));
  if (document.contains("scale_mode")) {
    const auto value = detail::text(document, "scale_mode");
    if (value == "relative_local")
      options.scale_mode = RetargetScaleMode::RelativeLocal;
    else if (value == "target_rest")
      options.scale_mode = RetargetScaleMode::TargetRest;
    else
      throw std::invalid_argument("scale_mode must be relative_local or target_rest");
  }
  if (document.contains("world_alignment")) {
    const auto &value = document.at("world_alignment");
    detail::array(value, "world_alignment");
    if (value.size() != 4)
      throw std::invalid_argument("world_alignment needs [w,x,y,z]");
    for (const auto &component : value)
      if (!component.is_number() || !std::isfinite(component.get<double>()))
        throw std::invalid_argument("world_alignment needs four finite numbers");
    options.world_alignment = Eigen::Quaterniond(value[0].get<double>(), value[1].get<double>(),
                                                  value[2].get<double>(), value[3].get<double>());
    if (std::abs(options.world_alignment.squaredNorm() - 1.) > 1e-6)
      throw std::invalid_argument("world_alignment must be a unit quaternion");
  }
  if (document.contains("root_scale") && document.contains("root_scale_chains"))
    throw std::invalid_argument("Choose root_scale or root_scale_chains, not both");
  if (document.contains("root_scale")) {
    const auto &value = document.at("root_scale");
    if (!value.is_number() || !std::isfinite(value.get<double>()) || value.get<double>() <= 0)
      throw std::invalid_argument("root_scale must be finite and positive");
    options.root_scale = value.get<double>();
  }
  if (document.contains("root_scale_chains")) {
    const auto &entries = document.at("root_scale_chains");
    detail::array(entries, "root_scale_chains");
    if (entries.empty())
      throw std::invalid_argument("root_scale_chains must not be empty");
    const auto sr = rest_pose(source.skeleton), tr = rest_pose(target);
    std::vector<RetargetChain> chains;
    std::set<std::pair<std::vector<int>, std::vector<int>>> seen;
    for (const auto &entry : entries) {
      detail::keys(entry, {"source_root", "source_tip", "target_root", "target_tip"},
                   "Root scale chain");
      const auto path = detail::chain(entry, sr, tr, ChainRotationMode::Full);
      if (!seen.insert({path.source, path.target}).second)
        throw std::invalid_argument("Repeated root scale chain");
      RetargetChain scale;
      scale.name = "scale_" + std::to_string(chains.size());
      scale.source = path.source;
      scale.target = path.target;
      chains.push_back(std::move(scale));
    }
    options.root_scale = chain_scale(*source.skeleton, *target, chains);
  }
  const auto anchor_mode = document.contains("source_reference_root")
                               ? detail::text(document, "source_reference_root")
                               : "rest";
  if (anchor_mode != "rest" && anchor_mode != "first_frame")
    throw std::invalid_argument("source_reference_root must be rest or first_frame");
  out.profile = make_retarget_profile(source.skeleton, target, out.suggestions.map, options);
  const auto initial_root = joint_positions(sample(source, source.start))[options.source_root];
  if (anchor_mode == "first_frame")
    detail::anchor(out.profile.source_reference, options.source_root, initial_root);
  ReferenceCalibrationOptions calibration;
  calibration.world_alignment = options.world_alignment;
  if (document.contains("calibration_joints")) {
    detail::array(document.at("calibration_joints"), "calibration_joints");
    std::set<int> seen;
    for (const auto &entry : document.at("calibration_joints")) {
      if (!entry.is_string() || entry.get<std::string>().empty())
        throw std::invalid_argument("calibration_joints needs nonempty joint names");
      const int j = detail::joint(*target, entry.get<std::string>());
      if (!seen.insert(j).second || out.profile.map.target_to_source[j] < 0)
        throw std::invalid_argument("Calibration joint is repeated or unmapped");
      calibration.target_joints.push_back(j);
    }
  }
  out.calibration = calibrate_reference(out.profile.source_reference, out.profile.target_reference,
                                        out.profile.map, calibration);
  out.profile.source_reference = out.calibration.source;
  if (anchor_mode == "first_frame") {
    detail::anchor(out.profile.source_reference, options.source_root, initial_root);
    out.calibration.source = out.profile.source_reference;
  }
  if (document.contains("rotation_chains")) {
    detail::array(document.at("rotation_chains"), "rotation_chains");
    for (const auto &entry : document.at("rotation_chains")) {
      detail::keys(entry, {"source_root", "source_tip", "target_root", "target_tip", "mode"},
                   "Rotation chain");
      const auto mode = detail::text(entry, "mode");
      if (mode != "full" && mode != "twist")
        throw std::invalid_argument("Rotation chain mode must be full or twist");
      out.profile.options.rotation_chains.push_back(detail::chain(
          entry, out.profile.source_reference, out.profile.target_reference,
          mode == "full" ? ChainRotationMode::Full : ChainRotationMode::Twist));
    }
  }
  validate(out.profile);
  return out;
}
inline RetargetSetupFile load_retarget_setup(const std::filesystem::path &path,
                                            const anima::SampledMotion &source,
                                            std::shared_ptr<const anima::Skeleton> target) {
  return decode_retarget_setup(anima::read_json(path), source, std::move(target));
}
} // namespace examples
