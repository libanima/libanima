// SPDX-License-Identifier: MPL-2.0
#include <anima/clip_edit.h>
#include <anima/motion_geometry.h>
#include <anima/motion_input_io.h>
#include <anima/workflow.h>
#include <climits>
namespace anima {
namespace {
void fields(const Json &p, std::initializer_list<const char *> keys) {
  if (!p.is_object())
    throw std::invalid_argument("Expected workflow settings object");
  for (auto it = p.begin(); it != p.end(); ++it) {
    bool found = false;
    for (auto k : keys)
      found |= it.key() == k;
    if (!found)
      throw std::invalid_argument("Unknown adaptation parameter: " + it.key());
  }
}
double number(const Json &p, const char *k, double fallback, double minimum = 0,
              bool positive = false) {
  if (!p.contains(k))
    return fallback;
  if (!p.at(k).is_number())
    throw std::invalid_argument(std::string("Expected number: ") + k);
  double v = p.at(k).get<double>();
  if (!std::isfinite(v) || (positive ? v <= minimum : v < minimum))
    throw std::invalid_argument(std::string("Invalid value: ") + k);
  return v;
}
int integer(const Json &p, const char *k, int fallback, int minimum = 0) {
  if (!p.contains(k))
    return fallback;
  if (!p.at(k).is_number_integer() || p.at(k) < minimum || p.at(k) > INT_MAX)
    throw std::invalid_argument(std::string("Invalid integer: ") + k);
  return p.at(k).get<int>();
}
int joint(const Json &v, const Skeleton *rig) {
  if (!v.is_string())
    throw std::invalid_argument("Joint selections use names");
  if (!rig)
    return 0;
  const int j = rig->find_joint(v.get<std::string>());
  if (j < 0)
    throw std::invalid_argument("Unknown joint: " + v.get<std::string>());
  return j;
}
void variables(WholeBodyOptions &o, const Json &p, const Skeleton *rig) {
  if (p.contains("rotations") || p.contains("translations")) {
    PoseVariables v;
    for (auto key : {"rotations", "translations"}) {
      const auto &a = p.at(key); // Both selections explicit; [] locks that variable family.
      if (!a.is_array())
        throw std::invalid_argument("Variable selections must be arrays");
      std::set<std::string> used;
      auto &out = std::string(key) == "rotations" ? v.rotations : v.translations;
      for (const auto &name : a) {
        int j = joint(name, rig);
        if (!used.insert(name.get<std::string>()).second)
          throw std::invalid_argument("Duplicate variable joint");
        out.push_back(j);
      }
    }
    o.variables = v;
  }
  if (p.contains("limits")) {
    if (!p.at("limits").is_array())
      throw std::invalid_argument("Limits must be an array");
    for (const auto &l : p.at("limits")) {
      fields(l, {"joint", "axis", "swing", "twist_min", "twist_max"});
      JointLimit limit;
      limit.joint = joint(l.at("joint"), rig);
      const auto a = l.at("axis").get<std::vector<double>>();
      if (a.size() != 3)
        throw std::invalid_argument("Limit axis needs three values");
      limit.axis = {a[0], a[1], a[2]};
      if (!limit.axis.allFinite() || std::abs(limit.axis.norm() - 1) > 1e-6)
        throw std::invalid_argument("Limit axis must be unit length");
      limit.max_swing = number(l, "swing", limit.max_swing);
      limit.min_twist = number(l, "twist_min", limit.min_twist, -std::acos(-1.));
      limit.max_twist = number(l, "twist_max", limit.max_twist, -std::acos(-1.));
      if (limit.max_swing > std::acos(-1.) || limit.max_twist > std::acos(-1.) ||
          limit.min_twist > limit.max_twist)
        throw std::invalid_argument("Invalid joint angular limits");
      o.limits.push_back(limit);
    }
  }
}
MotionFitOptions fitting(const Json &p, const Skeleton *rig = nullptr) {
  fields(p, {"path", "rotations", "translations", "limits", "max_iterations", "position_scale",
             "pose_weight", "translation_weight", "velocity_weight", "acceleration_weight",
             "linear_velocity_weight", "linear_acceleration_weight", "loss"});
  if (p.at("path").get<std::string>().empty())
    throw std::invalid_argument("Empty motion input path");
  MotionFitOptions o;
  variables(o.solver, p, rig);
  o.max_iterations = integer(p, "max_iterations", o.max_iterations);
  o.position_scale = number(p, "position_scale", o.position_scale, 0, true);
  o.pose_weight = number(p, "pose_weight", o.pose_weight);
  o.translation_weight = number(p, "translation_weight", o.translation_weight);
  o.velocity_weight = number(p, "velocity_weight", o.velocity_weight);
  o.acceleration_weight = number(p, "acceleration_weight", o.acceleration_weight);
  o.linear_velocity_weight = number(p, "linear_velocity_weight", o.linear_velocity_weight);
  o.linear_acceleration_weight =
      number(p, "linear_acceleration_weight", o.linear_acceleration_weight);
  auto loss = p.value("loss", std::string("huber"));
  if (loss == "squared")
    o.loss = FittingLoss::Squared;
  else if (loss == "cauchy")
    o.loss = FittingLoss::Cauchy;
  else if (loss != "huber")
    throw std::invalid_argument("Unknown fitting loss");
  return o;
}
ImportedAsset asset(SampledMotion m) {
  ImportedAsset a;
  a.motion.motion = std::move(m);
  a.motion.id = "external-motion";
  a.character.skeleton = a.motion.motion.skeleton;
  update_selected_clip(a.character, a.selected_clip, a.motion.motion);
  return a;
}
void replace(ImportedAsset &a, SampledMotion m) {
  a.motion.motion = std::move(m);
  if (a.motion.contacts)
    a.motion.contacts->detection_valid = false;
  update_selected_clip(a.character, a.selected_clip, a.motion.motion);
}
std::vector<MotionGeometryPair> pairs(const Json &p, const Character *c = nullptr) {
  const auto &list = p.at("pairs");
  if (!list.is_array() || list.empty())
    throw std::invalid_argument("Select at least one geometry pair");
  std::vector<MotionGeometryPair> out;
  for (const auto &v : list) {
    fields(v, {"first", "second", "self"});
    MotionGeometryPair pair;
    if (v.contains("self") && !v.at("self").is_boolean())
      throw std::invalid_argument("self must be boolean");
    pair.self = v.value("self", false);
    for (auto key : {"first", "second"}) {
      const auto a = v.value(key, Json::array());
      if (!a.is_array())
        throw std::invalid_argument("Mesh selections must be arrays");
      auto &selected = std::string(key) == "first" ? pair.first : pair.second;
      std::set<std::string> seen;
      for (const auto &n : a) {
        const auto name = n.get<std::string>();
        if (!seen.insert(name).second)
          throw std::invalid_argument("Repeated mesh name");
        std::size_t count = 0, index = 0;
        if (c)
          for (std::size_t k = 0; k < c->meshes.size(); ++k)
            if (c->meshes[k].name == name) {
              ++count;
              index = k;
            }
        if (c && count != 1)
          throw std::invalid_argument("Unknown or ambiguous mesh: " + name);
        selected.push_back(index);
      }
    }
    if (pair.first.empty() || (pair.self ? !pair.second.empty() : pair.second.empty()))
      throw std::invalid_argument("Invalid geometry pair selections");
    out.push_back(std::move(pair));
  }
  return out;
}
GeometryMotionOptions geometry(const Json &p, const Skeleton *rig = nullptr) {
  fields(p, {"pairs", "rotations", "translations", "limits", "max_iterations", "max_refinements",
             "max_frames", "max_constraints_per_frame", "max_queries", "max_depth", "clearance",
             "safety_margin", "temporal_iterations", "pose_weight", "translation_weight",
             "acceleration_weight", "linear_acceleration_weight", "pin_endpoints",
             "derivative_limits"});
  pairs(p);
  GeometryMotionOptions o;
  variables(o.temporal.solver, p, rig);
  o.max_iterations = integer(p, "max_iterations", o.max_iterations);
  o.max_refinements = integer(p, "max_refinements", o.max_refinements);
  o.max_frames = integer(p, "max_frames", int(o.max_frames), 3);
  o.max_constraints_per_frame =
      integer(p, "max_constraints_per_frame", int(o.max_constraints_per_frame), 1);
  o.collision.max_queries = integer(p, "max_queries", int(o.collision.max_queries), 1);
  o.collision.max_depth = integer(p, "max_depth", o.collision.max_depth);
  o.collision.collision.clearance = number(p, "clearance", o.collision.collision.clearance);
  o.safety_margin = number(p, "safety_margin", o.safety_margin);
  o.temporal.max_iterations = integer(p, "temporal_iterations", o.temporal.max_iterations);
  o.temporal.pose_weight = number(p, "pose_weight", o.temporal.pose_weight);
  o.temporal.translation_weight = number(p, "translation_weight", o.temporal.translation_weight);
  o.temporal.acceleration_weight = number(p, "acceleration_weight", o.temporal.acceleration_weight);
  o.temporal.linear_acceleration_weight =
      number(p, "linear_acceleration_weight", o.temporal.linear_acceleration_weight);
  if (p.contains("pin_endpoints") && !p.at("pin_endpoints").is_boolean())
    throw std::invalid_argument("pin_endpoints must be boolean");
  o.temporal.pin_endpoints = p.value("pin_endpoints", o.temporal.pin_endpoints);
  if (p.contains("derivative_limits")) {
    if (!p.at("derivative_limits").is_array())
      throw std::invalid_argument("Derivative limits must be an array");
    for (const auto &value : p.at("derivative_limits")) {
      fields(value, {"joint", "space", "order", "maximum", "tolerance"});
      TemporalDerivativeLimit limit;
      limit.joint = joint(value.at("joint"), rig);
      const auto space = value.value("space", std::string("world_position"));
      if (space != "world_position" && space != "local_rotation")
        throw std::invalid_argument("Unknown derivative limit space");
      limit.space = space == "world_position" ? TemporalDerivativeSpace::WorldPosition
                                              : TemporalDerivativeSpace::LocalRotation;
      limit.order = integer(value, "order", limit.order, 1);
      if (limit.order > 2 || !value.contains("maximum"))
        throw std::invalid_argument("Derivative limits need order 1 or 2 and an explicit maximum");
      limit.maximum = number(value, "maximum", limit.maximum);
      limit.tolerance = number(value, "tolerance", limit.tolerance);
      o.temporal.derivative_limits.push_back(limit);
    }
  }
  return o;
}
Json derivative_reports(const std::vector<TemporalDerivativeReport> &reports,
                        const SampledMotion &motion) {
  Json out = Json::array();
  for (const auto &r : reports)
    out.push_back({{"joint", motion.skeleton->joints()[r.limit.joint].name},
                   {"space", r.limit.space == TemporalDerivativeSpace::WorldPosition
                                 ? "world_position" : "local_rotation"},
                   {"order", r.limit.order}, {"maximum", r.limit.maximum},
                   {"tolerance", r.limit.tolerance}, {"peak", r.peak}, {"excess", r.excess},
                   {"frame", r.frame}, {"time", motion.start + r.frame * motion.interval},
                   {"satisfied", r.satisfied}});
  return out;
}
Json report(const MotionCollisionReport &r) {
  Json intervals = Json::array();
  for (const auto &i : r.intervals) {
    Json j = {{"pair", i.pair},
              {"begin", i.begin},
              {"end", i.end},
              {"state", i.state == IntervalState::Clear       ? "clear"
                        : i.state == IntervalState::Collision ? "collision"
                                                              : "unresolved"}};
    if (i.witness_time)
      j["witness_time"] = *i.witness_time;
    intervals.push_back(j);
  }
  return {{"clear", r.clear()},
          {"has_collision", r.has_collision()},
          {"queries", r.queries},
          {"intervals", intervals}};
}
} // namespace
void register_adaptation_operations(WorkflowRegistry &r) {
  using K = WorkflowKind;
  r.add("load_rotation_tracks",
        {"Import supplied rotation channels without fitting",
         {},
         K::Motion,
         [](const Json &p) {
           fields(p, {"path"});
           if (p.at("path").get<std::string>().empty())
             throw std::invalid_argument("Empty path");
         },
         [](const WorkflowContext &c, const Json &p, const WorkflowInputs &) -> WorkflowResult {
           auto path = c.resolve(p.at("path"));
           auto a = asset(read_rotation_tracks(path));
           a.source = path;
           return {std::move(a), {{"path", "supplied-rotations"}, {"fitting_applied", false}}};
         }});
  for (bool initial : {false, true})
    r.add(initial ? "fit_position_tracks_from_motion" : "fit_position_tracks",
          {"Reconstruct weighted position observations using explicit fitting settings",
           initial ? std::vector<K>{K::Motion} : std::vector<K>{}, K::Motion,
           [](const Json &p) { fitting(p); },
           [initial](const WorkflowContext &c, const Json &p,
                     const WorkflowInputs &i) -> WorkflowResult {
             auto path = c.resolve(p.at("path"));
             auto data = read_position_tracks(path);
             auto o = fitting(p, data.skeleton.get());
             auto fit = initial ? fit_motion(std::get<ImportedAsset>(*i[0]).motion.motion, data, o)
                                : fit_motion(data, o);
             auto a = initial ? std::get<ImportedAsset>(*i[0]) : asset(fit.motion);
             if (initial)
               replace(a, std::move(fit.motion));
             else
               a.source = path;
             return {std::move(a),
                     {{"path", "position-fitting"},
                      {"status", int(fit.status)},
                      {"iterations", fit.iterations},
                      {"before_position_rms", fit.before.position_rms},
                      {"after_position_rms", fit.after.position_rms},
                      {"used_observations", fit.after.position_count},
                      {"skipped_observations", fit.after.skipped_count},
                      {"objective_history", fit.objective_history}}};
           }});
  for (bool contacts : {false, true})
    r.add(contacts ? "refine_geometry_contacts" : "refine_geometry",
          {"Refine selected mesh pairs with separate clearance and constraint reports",
           contacts ? std::vector<K>{K::Motion, K::Schedule} : std::vector<K>{K::Motion}, K::Motion,
           [](const Json &p) { geometry(p); },
           [contacts](const WorkflowContext &, const Json &p,
                      const WorkflowInputs &i) -> WorkflowResult {
             auto a = std::get<ImportedAsset>(*i[0]);
             auto o = geometry(p, a.motion.motion.skeleton.get());
             MotionConstraintScheduleT<double> schedule;
             if (contacts) {
               const auto s = std::get<ContactSchedule>(*i[1]);
               validate(s);
               const auto &m = a.motion.motion;
               if (!compatible(*s.skeleton, *m.skeleton) || s.start > m.start || s.end < m.end())
                 throw std::invalid_argument("Contact schedule must match and cover motion");
               // Duplicate limits are rejected by the numerical solver, never silently replaced.
               o.temporal.solver.limits.insert(o.temporal.solver.limits.end(), s.limits.begin(),
                                               s.limits.end());
               schedule = [m, s](double t) {
                 IKPriority level;
                 level.targets = contact_targets(sample(m, t), s, t).effective;
                 return level.targets.empty() ? std::vector<IKPriority>{}
                                              : std::vector<IKPriority>{level};
               };
             }
             auto result = refine_geometry_motion(a.character, a.motion.motion,
                                                  pairs(p, &a.character), schedule, o);
             const auto derivatives = derivative_reports(result.derivative_reports, result.motion);
             replace(a, std::move(result.motion));
             return {std::move(a),
                     {{"status", int(result.status)},
                      {"constraints_satisfied", result.constraints_satisfied},
                      {"derivative_limits_satisfied", result.derivative_limits_satisfied},
                      {"derivative_reports", derivatives},
                      {"collision_free", result.collision_free},
                      {"iterations", result.iterations},
                      {"refinements", result.refinements},
                      {"before", report(result.before)},
                      {"after", report(result.after)}}};
           }});
}
} // namespace anima
