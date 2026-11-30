// SPDX-License-Identifier: MPL-2.0
#include <anima/io.h>
namespace anima {
namespace {
template <class S> Json pose_json(const PoseT<S> &p) {
  Json local = Json::array();
  for (const auto &t : p.local)
    local.push_back(encode(t));
  return {{"skeleton", encode(*p.skeleton)}, {"local", local}};
}
template <class S> PoseT<S> pose_from_json(const Json &j) {
  PoseT<S> p;
  p.skeleton = decode_skeleton<S>(j.at("skeleton"));
  if (!j.at("local").is_array() || j.at("local").size() != p.skeleton->size())
    throw std::invalid_argument("Profile reference size mismatch");
  for (const auto &t : j.at("local"))
    p.local.push_back(decode_transform<S>(t));
  return p;
}
template <class S> Json point(const Vec3<S> &p) {
  return Json::array({p.x(), p.y(), p.z()});
}
template <class S> Vec3<S> point(const Json &j) {
  if (!j.is_array() || j.size() != 3)
    throw std::invalid_argument("Profile landmark needs three coordinates");
  return {j[0].get<S>(), j[1].get<S>(), j[2].get<S>()};
}
template <class S>
Json temporal_json(const WholeBodyTemporalOptions &o,
                   const std::shared_ptr<const SkeletonT<S>> &rig) {
  Json j = Json::object();
#define FIELD(name) j[#name] = o.name
  FIELD(max_iterations);
  FIELD(pose_weight);
  FIELD(velocity_weight);
  FIELD(acceleration_weight);
  FIELD(translation_weight);
  FIELD(linear_velocity_weight);
  FIELD(linear_acceleration_weight);
  FIELD(damping);
  FIELD(relative_tolerance);
  FIELD(pin_endpoints);
  FIELD(fixed_frames);
  FIELD(world_acceleration_weight);
  FIELD(world_joints);
#undef FIELD
  j["derivative_limits"] = Json::array();
  for (const auto &limit : o.derivative_limits)
    j["derivative_limits"].push_back(
        {{"joint", limit.joint},
         {"space", limit.space == TemporalDerivativeSpace::WorldPosition ? "world_position"
                                                                         : "local_rotation"},
         {"order", limit.order},
         {"maximum", limit.maximum},
         {"tolerance", limit.tolerance}});
  const auto &s = o.solver;
  Json solver = Json::object();
#define FIELD(name) solver[#name] = s.name
  FIELD(max_iterations);
  FIELD(damping);
  FIELD(position_tolerance);
  FIELD(orientation_tolerance);
  FIELD(max_rotation_step);
  FIELD(max_translation_step);
  FIELD(rank_tolerance);
#undef FIELD
  solver["variables"] = s.variables ? Json{{"rotations", s.variables->rotations},
                                           {"translations", s.variables->translations}}
                                    : Json(nullptr);
  ContactScheduleT<S> limits;
  limits.skeleton = rig;
  limits.limits = s.limits;
  solver["limits"] = encode(limits);
  solver["translation_bounds"] = Json::array();
  for (const auto &b : s.translation_bounds)
    solver["translation_bounds"].push_back({{"joint", b.joint},
                                            {"minimum", point<double>(b.minimum)},
                                            {"maximum", point<double>(b.maximum)}});
  j["solver"] = std::move(solver);
  return j;
}
template <class S>
WholeBodyTemporalOptions temporal_from_json(const Json &j,
                                            const std::shared_ptr<const SkeletonT<S>> &rig) {
  WholeBodyTemporalOptions o;
#define FIELD(name) o.name = j.at(#name).get<decltype(o.name)>()
  FIELD(max_iterations);
  FIELD(pose_weight);
  FIELD(velocity_weight);
  FIELD(acceleration_weight);
  FIELD(translation_weight);
  FIELD(linear_velocity_weight);
  FIELD(linear_acceleration_weight);
  FIELD(damping);
  FIELD(relative_tolerance);
  FIELD(pin_endpoints);
  FIELD(fixed_frames);
  FIELD(world_acceleration_weight);
  FIELD(world_joints);
#undef FIELD
  if (j.contains("derivative_limits")) {
    if (!j.at("derivative_limits").is_array())
      throw std::invalid_argument("Invalid profile temporal limits");
    for (const auto &value : j.at("derivative_limits")) {
      TemporalDerivativeLimit limit;
      limit.joint = value.at("joint").get<int>();
      const auto space = value.at("space").get<std::string>();
      if (space != "world_position" && space != "local_rotation")
        throw std::invalid_argument("Invalid temporal limit space");
      limit.space = space == "world_position" ? TemporalDerivativeSpace::WorldPosition
                                              : TemporalDerivativeSpace::LocalRotation;
      limit.order = value.at("order").get<int>();
      limit.maximum = value.at("maximum").get<double>();
      limit.tolerance = value.at("tolerance").get<double>();
      if (limit.joint < 0 || limit.joint >= int(rig->size()) ||
          (limit.order != 1 && limit.order != 2) || !std::isfinite(limit.maximum) ||
          limit.maximum < 0 || !std::isfinite(limit.tolerance) || limit.tolerance < 0)
        throw std::invalid_argument("Invalid profile temporal limit");
      o.derivative_limits.push_back(limit);
    }
  }
  auto &s = o.solver;
  const auto &solver = j.at("solver");
#define FIELD(name) s.name = solver.at(#name).get<decltype(s.name)>()
  FIELD(max_iterations);
  FIELD(damping);
  FIELD(position_tolerance);
  FIELD(orientation_tolerance);
  FIELD(max_rotation_step);
  FIELD(max_translation_step);
  FIELD(rank_tolerance);
#undef FIELD
  if (!solver.at("variables").is_null())
    s.variables = PoseVariables{solver.at("variables").at("rotations").get<std::vector<int>>(),
                                solver.at("variables").at("translations").get<std::vector<int>>()};
  auto limits = decode_schedule<S>(solver.at("limits"));
  if (!compatible(*limits.skeleton, *rig))
    throw std::invalid_argument("Profile temporal limit rig mismatch");
  s.limits = std::move(limits.limits);
  for (const auto &b : solver.at("translation_bounds"))
    s.translation_bounds.push_back(
        {b.at("joint").get<int>(), point<double>(b.at("minimum")), point<double>(b.at("maximum"))});
  return o;
}
} // namespace
Json migrate_retarget_profile(const Json &document) {
  if (!document.is_object() || document.at("format") != "libanima.retarget-profile" ||
      !document.at("version").is_number_integer() ||
      (document.at("version") != 1 && document.at("version") != 2 && document.at("version") != 3 &&
       document.at("version") != 4))
    throw std::invalid_argument("Unsupported retarget profile migration version");
  // Validate before touching a copy; encoding a decoded value would normalize
  // quaternions and discard application metadata rather than preserve the file.
  (void)decode_retarget_profile<double>(document);
  Json result = document;
  if (document.at("version") == 1) {
    if (document.contains("rotation_chains") && document.at("rotation_chains") != Json::array())
      throw std::invalid_argument("Legacy profile uses reserved rotation_chains field");
    result["rotation_chains"] = Json::array();
  }
  if (document.at("version") < 3) {
    if (document.contains("scale_mode"))
      throw std::invalid_argument("Legacy profile uses reserved scale_mode field");
    result["scale_mode"] = "relative_local";
    result["version"] = 3;
  }
  if (document.at("version") < 4) {
    if (document.at("cleanup").contains("method") || document.at("cleanup").contains("temporal"))
      throw std::invalid_argument("Legacy profile uses reserved numerical cleanup fields");
    result["cleanup"]["method"] = "automatic";
    result["cleanup"]["temporal"] =
        temporal_json(FootskateOptions{}.temporal,
                      decode_skeleton<double>(document.at("target_reference").at("skeleton")));
    result["version"] = 4;
  }
  (void)decode_retarget_profile<double>(result);
  return result;
}
template <class S> Json encode(const RetargetProfileT<S> &p) {
  validate(p);
  Transform alignment;
  alignment.rotation = p.options.world_alignment;
  ContactScheduleT<S> limits;
  limits.skeleton = p.target_reference.skeleton;
  limits.limits = p.options.limits;
  ContactScheduleT<S> foot_limits = limits;
  foot_limits.limits = p.cleanup.limits;
  Json feet = Json::array();
  for (const auto &f : p.feet)
    feet.push_back({{"chain", f.chain}, {"heel", point(f.heel)}, {"toe", point(f.toe)}});
  Json chains = Json::array();
  for (const auto &chain : p.options.rotation_chains)
    chains.push_back(
        {{"source", chain.source},
         {"target", chain.target},
         {"source_parameters", chain.source_parameters},
         {"target_parameters", chain.target_parameters},
         {"mode", chain.mode == ChainRotationMode::Twist ? "twist" : "full"},
         {"source_axis", chain.source_axis ? point<double>(*chain.source_axis) : Json(nullptr)}});
  const auto &c = p.cleanup;
  return {{"format", "libanima.retarget-profile"},
          {"version", 4},
          {"scale_mode", p.options.scale_mode == RetargetScaleMode::RelativeLocal ? "relative_local"
                                                                                  : "target_rest"},
          {"rotation_chains", chains},
          {"source_reference", pose_json(p.source_reference)},
          {"target_reference", pose_json(p.target_reference)},
          {"map", encode(p.map)},
          {"root_scale", p.options.root_scale},
          {"source_root", p.options.source_root},
          {"target_root", p.options.target_root},
          {"alignment", encode(alignment)},
          {"limits", encode(limits)},
          {"feet", feet},
          {"cleanup",
           {{"root", c.root},
            {"method", c.method == FootskateMethod::Automatic  ? "automatic"
                       : c.method == FootskateMethod::Analytic ? "analytic"
                                                               : "whole_body"},
            {"temporal", temporal_json(c.temporal, p.target_reference.skeleton)},
            {"root_projection_iterations", c.root_projection_iterations},
            {"root_filter_radius", c.root_filter_radius},
            {"blend_duration", c.blend_duration},
            {"max_root_shift", c.max_root_shift},
            {"max_stretch", c.max_stretch},
            {"position_tolerance", c.position_tolerance},
            {"ground_height", c.ground_height ? Json(*c.ground_height) : Json(nullptr)},
            {"limits", encode(foot_limits)}}}};
}
template <class S> RetargetProfileT<S> decode_retarget_profile(const Json &j) {
  if (j.at("format") != "libanima.retarget-profile" || !j.at("version").is_number_integer() ||
      (j.at("version") != 1 && j.at("version") != 2 && j.at("version") != 3 &&
       j.at("version") != 4))
    throw std::invalid_argument("Unsupported retarget profile format/version");
  RetargetProfileT<S> p;
  p.source_reference = pose_from_json<S>(j.at("source_reference"));
  p.target_reference = pose_from_json<S>(j.at("target_reference"));
  p.map = decode_skeleton_map(j.at("map"));
  if (j.at("version") >= 3) {
    const std::string mode = j.at("scale_mode").get<std::string>();
    if (mode != "relative_local" && mode != "target_rest")
      throw std::invalid_argument("Unknown retarget scale mode");
    p.options.scale_mode =
        mode == "relative_local" ? RetargetScaleMode::RelativeLocal : RetargetScaleMode::TargetRest;
  }
  p.options.root_scale = j.at("root_scale");
  p.options.source_root = j.at("source_root");
  p.options.target_root = j.at("target_root");
  p.options.world_alignment = decode_transform(j.at("alignment")).rotation;
  auto limits = decode_schedule<S>(j.at("limits"));
  if (!compatible(*limits.skeleton, *p.target_reference.skeleton))
    throw std::invalid_argument("Profile limit rig mismatch");
  p.options.limits = limits.limits;
  if (j.at("version") >= 2) {
    const auto &chains = j.at("rotation_chains");
    if (!chains.is_array() || chains.size() > p.target_reference.skeleton->size())
      throw std::invalid_argument("Invalid rotation chain array");
    for (const auto &row : chains) {
      RotationChain chain;
      chain.source = row.at("source").get<std::vector<int>>();
      chain.target = row.at("target").get<std::vector<int>>();
      chain.source_parameters = row.at("source_parameters").get<std::vector<double>>();
      chain.target_parameters = row.at("target_parameters").get<std::vector<double>>();
      std::string mode = row.at("mode");
      if (mode != "twist" && mode != "full")
        throw std::invalid_argument("Unknown profile chain mode");
      chain.mode = mode == "twist" ? ChainRotationMode::Twist : ChainRotationMode::Full;
      if (!row.at("source_axis").is_null())
        chain.source_axis = point<double>(row.at("source_axis"));
      p.options.rotation_chains.push_back(chain);
    }
  }
  if (!j.at("feet").is_array() || j.at("feet").size() > p.target_reference.skeleton->size())
    throw std::invalid_argument("Invalid profile feet");
  for (const auto &f : j.at("feet")) {
    FootLimbT<S> foot;
    foot.chain = f.at("chain").get<std::array<int, 3>>();
    foot.heel = point<S>(f.at("heel"));
    foot.toe = point<S>(f.at("toe"));
    p.feet.push_back(foot);
  }
  const auto &c = j.at("cleanup");
  if (j.at("version") >= 4) {
    const auto method = c.at("method").get<std::string>();
    if (method != "automatic" && method != "analytic" && method != "whole_body")
      throw std::invalid_argument("Unknown profile cleanup method");
    p.cleanup.method = method == "automatic"  ? FootskateMethod::Automatic
                       : method == "analytic" ? FootskateMethod::Analytic
                                              : FootskateMethod::WholeBody;
    p.cleanup.temporal = temporal_from_json(c.at("temporal"), p.target_reference.skeleton);
  }
  p.cleanup.root = c.at("root");
  p.cleanup.root_projection_iterations = c.at("root_projection_iterations");
  p.cleanup.root_filter_radius = c.at("root_filter_radius");
  p.cleanup.blend_duration = c.at("blend_duration");
  p.cleanup.max_root_shift = c.at("max_root_shift");
  p.cleanup.max_stretch = c.at("max_stretch");
  p.cleanup.position_tolerance = c.at("position_tolerance");
  if (!c.at("ground_height").is_null())
    p.cleanup.ground_height = c.at("ground_height").get<double>();
  auto foot_limits = decode_schedule<S>(c.at("limits"));
  if (!compatible(*foot_limits.skeleton, *p.target_reference.skeleton))
    throw std::invalid_argument("Profile foot limit rig mismatch");
  p.cleanup.limits = foot_limits.limits;
  validate(p);
  return p;
}
#define I(S)                                                                                       \
  template Json encode(const RetargetProfileT<S> &);                                               \
  template RetargetProfileT<S> decode_retarget_profile(const Json &);
I(float) I(double)
#undef I
} // namespace anima
