// SPDX-License-Identifier: MPL-2.0
#include "import_settings.h"
#include <anima/asset_edit.h>
#include <anima/clip_edit.h>
#include <anima/editing.h>
#include <anima/mapping_io.h>
#include <anima/processing.h>
#include <anima/retarget.h>
#include <anima/retarget_setup.h>
#include <anima/temporal.h>
#include <anima/workflow.h>
#include <climits>
namespace anima {
namespace {
void fields(const Json &p, std::initializer_list<const char *> keys) {
  if (!p.is_object())
    throw std::invalid_argument("Expected parameter object");
  for (auto it = p.begin(); it != p.end(); ++it) {
    bool ok = false;
    for (auto k : keys)
      ok |= it.key() == k;
    if (!ok)
      throw std::invalid_argument("Unknown parameter: " + it.key());
  }
}
int integer(const Json &p, const char *key, int fallback, int minimum = 0) {
  if (!p.contains(key))
    return fallback;
  const auto &v = p.at(key);
  if (!v.is_number_integer() || v < minimum || v > INT_MAX)
    throw std::invalid_argument(std::string("Invalid integer: ") + key);
  return v.get<int>();
}
double number(const Json &p, const char *key, double fallback, double minimum = 0,
              bool inclusive = true) {
  double v = p.value(key, fallback);
  if (!std::isfinite(v) || (inclusive ? v < minimum : v <= minimum))
    throw std::invalid_argument(std::string("Invalid number: ") + key);
  return v;
}
void joint_list(const Json &p, const char *key) {
  if (!p.contains(key))
    return;
  if (!p.at(key).is_array())
    throw std::invalid_argument("Joint selection must be an array");
  for (const auto &v : p.at(key))
    if (!v.is_string() && (!v.is_number_integer() || v < 0 || v > INT_MAX))
      throw std::invalid_argument("Joints must be names or nonnegative integer indices");
}
std::vector<int> joints(const Json &p, const char *key, const Skeleton &s) {
  joint_list(p, key);
  std::vector<int> out;
  for (const auto &v : p.value(key, Json::array())) {
    int j = v.is_string() ? s.find_joint(v.get<std::string>()) : v.get<int>();
    if (j < 0 || j >= int(s.size()) || std::find(out.begin(), out.end(), j) != out.end())
      throw std::invalid_argument("Unknown or duplicate joint");
    out.push_back(j);
  }
  return out;
}
const ImportedAsset &motion(const WorkflowInputs &i, std::size_t n = 0) {
  return std::get<ImportedAsset>(*i.at(n));
}
void replace_motion(ImportedAsset &a, SampledMotion m, bool preserve_contacts = false) {
  a.motion.motion = std::move(m);
  if (!preserve_contacts && a.motion.contacts)
    a.motion.contacts->detection_valid = false;
  a.character.skeleton = a.motion.motion.skeleton;
  update_selected_clip(a.character, a.selected_clip, a.motion.motion);
}
void empty(const Json &p) {
  fields(p, {});
}
AssetLoadOptions load_options(const Json &p, const WorkflowContext &c) {
  fields(p, {"path", "clip", "fps", "unit_scale", "up", "asf", "texture_directory",
             "max_decoded_transforms", "usd_skeleton", "usd_animations", "fill_missing_frames",
             "bvh_companion", "geometry_time", "subdivision_level", "c3d_rig", "c3d_bindings"});
  const auto path = p.at("path").get<std::string>();
  if (path.empty())
    throw std::invalid_argument("Empty input path");
  return detail::resolved_import_settings(path, p,
                                          [&](const std::string &file) { return c.resolve(file); });
}
ContactDetectionOptions detection(const Json &p) {
  fields(p, {"joints", "ground_height", "max_height", "max_speed", "min_duration",
             "height_hysteresis", "speed_hysteresis", "max_gap", "filter_radius"});
  joint_list(p, "joints");
  if (!p.contains("joints") || p.at("joints").empty())
    throw std::invalid_argument("Contact detection needs explicit joints");
  ContactDetectionOptions o;
  o.ground_height = p.value("ground_height", 0.);
  if (!std::isfinite(o.ground_height))
    throw std::invalid_argument("Nonfinite ground height");
  o.max_height = number(p, "max_height", o.max_height);
  o.max_speed = number(p, "max_speed", o.max_speed);
  o.min_duration = number(p, "min_duration", o.min_duration);
  o.height_hysteresis = number(p, "height_hysteresis", 0);
  o.speed_hysteresis = number(p, "speed_hysteresis", 0);
  o.max_gap = number(p, "max_gap", 0);
  o.filter_radius = integer(p, "filter_radius", 0);
  return o;
}
IKOptions solver(const Json &p, const Skeleton *s = nullptr) {
  fields(p, {"settings", "active_joints"});
  joint_list(p, "active_joints");
  IKOptions o;
  ik_parameters().apply(
      o, decode_parameters(p.value("settings", Json::object()), ik_parameters().descriptors()));
  if (s)
    o.active_joints = joints(p, "active_joints", *s);
  return o;
}
TemporalOptions temporal(const Json &p, const Skeleton *s = nullptr) {
  fields(p, {"settings", "active_joints", "fixed_frames"});
  joint_list(p, "active_joints");
  TemporalOptions o;
  temporal_parameters().apply(o, decode_parameters(p.value("settings", Json::object()),
                                                   temporal_parameters().descriptors()));
  if (s)
    o.solver.active_joints = joints(p, "active_joints", *s);
  if (p.contains("fixed_frames")) {
    if (!p.at("fixed_frames").is_array())
      throw std::invalid_argument("fixed_frames must be an array");
    for (const auto &v : p.at("fixed_frames")) {
      Json q = {{"v", v}};
      o.fixed_frames.push_back(integer(q, "v", 0));
    }
  }
  return o;
}
EvaluationOptions evaluation(const Json &p, const Skeleton *s = nullptr) {
  fields(p, {"joints", "root", "alignment", "derivatives", "rotation_errors", "length_scale",
             "length_unit"});
  joint_list(p, "joints");
  EvaluationOptions o;
  if (s)
    o.joints = joints(p, "joints", *s);
  o.root = integer(p, "root", 0);
  o.derivatives = p.value("derivatives", true);
  o.rotation_errors = p.value("rotation_errors", true);
  o.length_scale = number(p, "length_scale", 1, 0, false);
  o.length_unit = p.value("length_unit", std::string("m"));
  auto a = p.value("alignment", std::string("none"));
  if (a == "first-root-planar")
    o.alignment = EvaluationAlignment::FirstRootPlanar;
  else if (a != "none")
    throw std::invalid_argument("Unknown measurement alignment");
  return o;
}
FeatureOptions features(const Json &p, const Skeleton *s = nullptr) {
  fields(p, {"joints", "root", "windows", "trajectory_times", "positions", "velocities",
             "orientations", "root_features", "root_relative", "contacts", "stride", "fit_rows"});
  joint_list(p, "joints");
  FeatureOptions o;
  if (s)
    o.joints = joints(p, "joints", *s);
  o.root = integer(p, "root", 0);
  integer(p, "stride", 1, 1);
  o.windows = p.value("windows", std::vector<double>{0});
  o.trajectory_times = p.value("trajectory_times", std::vector<double>{});
  for (double v : o.windows)
    if (!std::isfinite(v))
      throw std::invalid_argument("Nonfinite feature time");
  for (double v : o.trajectory_times)
    if (!std::isfinite(v))
      throw std::invalid_argument("Nonfinite trajectory time");
  o.positions = p.value("positions", true);
  o.velocities = p.value("velocities", true);
  o.orientations = p.value("orientations", false);
  o.root_features = p.value("root_features", true);
  o.root_relative = p.value("root_relative", true);
  o.contacts = p.value("contacts", false);
  return o;
}
} // namespace
void register_adaptation_operations(WorkflowRegistry &);
void register_motion_plugin(WorkflowRegistry &registry, MotionPlugin plugin) {
  const auto name = plugin.name();
  registry.add(name, {"Native motion plug-in " + name,
                      {WorkflowKind::Motion},
                      WorkflowKind::Motion,
                      [](const Json &p) {
                        if (!p.is_object())
                          throw std::invalid_argument("Plug-in parameters must be an object");
                      },
                      [plugin = std::move(plugin)](const WorkflowContext &, const Json &parameters,
                                                   const WorkflowInputs &inputs) {
                        auto asset = motion(inputs);
                        replace_motion(asset, plugin.apply(asset.motion.motion, parameters.dump()));
                        return WorkflowResult{std::move(asset), Json::object()};
                      }});
}
WorkflowRegistry builtin_workflow_operations() {
  using K = WorkflowKind;
  WorkflowRegistry r;
  r.add("input_motion", {"Application-bound in-memory motion",
                         {},
                         K::Motion,
                         empty,
                         [](const auto &, const auto &, const auto &) -> WorkflowResult {
                           throw std::logic_error("Unbound input motion");
                         }});
  r.add("load_motion",
        {"Shared character/motion import",
         {},
         K::Motion,
         [](const Json &p) { load_options(p, {}); },
         [](const WorkflowContext &c, const Json &p, const WorkflowInputs &) -> WorkflowResult {
           auto a = load_asset(c.resolve(p.at("path")), load_options(p, c));
           Json warnings = a.warnings;
           return {std::move(a), {{"warnings", warnings}}};
         }});
  r.add("load_schedule",
        {"Authored contact schedule",
         {},
         K::Schedule,
         [](const Json &p) {
           fields(p, {"path"});
           if (p.at("path").get<std::string>().empty())
             throw std::invalid_argument("Empty schedule path");
         },
         [](const WorkflowContext &c, const Json &p, const WorkflowInputs &) -> WorkflowResult {
           return {decode_schedule(read_json(c.resolve(p.at("path")))), {}};
         }});
  auto edit = [&](const std::string &name, std::function<void(const Json &)> check,
                  std::function<void(ImportedAsset &, const Json &)> fn) {
    r.add(name, {"Motion processing: " + name,
                 {K::Motion},
                 K::Motion,
                 check,
                 [fn](const auto &, const Json &p, const WorkflowInputs &i) -> WorkflowResult {
                   auto a = motion(i);
                   fn(a, p);
                   return {std::move(a), {}};
                 }});
  };
  edit(
      "retime",
      [](const Json &p) {
        fields(p, {"speed"});
        number(p, "speed", 1, 0, false);
      },
      [](auto &a, const Json &p) {
        double speed = p.value("speed", 1.);
        a = retime(std::move(a), speed);
      });
  edit(
      "resample",
      [](const Json &p) {
        fields(p, {"fps"});
        number(p, "fps", 60, 0, false);
      },
      [](auto &a, const Json &p) { a = resample(std::move(a), p.value("fps", 60.)); });
  edit(
      "smooth",
      [](const Json &p) {
        fields(p, {"radius"});
        integer(p, "radius", 2, 0);
      },
      [](auto &a, const Json &p) { a = smooth(std::move(a), p.value("radius", 2)); });
  edit("reverse", empty, [](auto &a, const Json &) { a = reverse(std::move(a)); });
  edit(
      "crop",
      [](const Json &p) {
        fields(p, {"first", "last"});
        integer(p, "first", 0);
        if (!p.contains("last"))
          throw std::invalid_argument("crop needs last");
        integer(p, "last", 0);
      },
      [](auto &a, const Json &p) {
        a = crop(std::move(a), p.value("first", 0), p.at("last").get<int>());
      });
  edit(
      "repeat",
      [](const Json &p) {
        fields(p, {"count"});
        integer(p, "count", 1, 1);
      },
      [](auto &a, const Json &p) { a = repeat(std::move(a), p.value("count", 1)); });
  edit(
      "loop",
      [](const Json &p) {
        fields(p, {"frames"});
        integer(p, "frames", 5, 1);
      },
      [](auto &a, const Json &p) { a = make_loop(std::move(a), p.value("frames", 5)); });
  r.add("time_warp",
        {"Piecewise linear time mapping",
         {K::Motion},
         K::Motion,
         [](const Json &p) {
           fields(p, {"map", "fps"});
           if (p.at("map").get<std::string>().empty())
             throw std::invalid_argument("Empty time map path");
           number(p, "fps", 60, 0, false);
         },
         [](const WorkflowContext &c, const Json &p, const WorkflowInputs &i) -> WorkflowResult {
           auto a = motion(i);
           auto map = load_time_map(c.resolve(p.at("map")));
           const double fps = p.value("fps", 1 / a.motion.motion.interval);
           a = time_warp(std::move(a), map, fps);
           return {std::move(a), {}};
         }});
  r.add("retarget",
        {"Rest-orientation transfer to the second input rig",
         {K::Motion, K::Motion},
         K::Motion,
         [](const Json &p) {
           fields(p, {"map", "root_scale", "source_root", "target_root"});
           number(p, "root_scale", 1, 0, false);
           integer(p, "source_root", -1, -1);
           integer(p, "target_root", -1, -1);
           if (p.contains("map"))
             p.at("map").get<std::string>();
         },
         [](const WorkflowContext &c, const Json &p, const WorkflowInputs &i) -> WorkflowResult {
           const auto &source = motion(i);
           auto a = motion(i, 1);
           auto target = a.motion.motion.skeleton;
           auto map = p.contains("map")
                          ? decode_skeleton_map(read_json(c.resolve(p.at("map"))))
                          : suggest_mapping(*source.motion.motion.skeleton, *target).map;
           RetargetOptions o;
           o.root_scale = p.value("root_scale", 1.);
           o.source_root = p.value("source_root", -1);
           o.target_root = p.value("target_root", -1);
           auto result = retarget(source.motion.motion, target, map, o);
           a.motion.contacts.reset();
           a.motion.id = source.motion.id + "-retargeted";
           replace_motion(a, std::move(result.motion));
           return {std::move(a),
                   {{"unmapped_target_joints", result.unmapped_target_joints},
                    {"warnings", result.warnings}}};
         }});
  r.add("detect_contacts",
        {"Explicit height/speed contact detection",
         {K::Motion},
         K::Contacts,
         [](const Json &p) { detection(p); },
         [](const auto &, const Json &p, const WorkflowInputs &i) -> WorkflowResult {
           const auto &m = motion(i).motion.motion;
           return {detect_contacts(m, joints(p, "joints", *m.skeleton), detection(p)), {}};
         }});
  r.add("contact_schedule",
        {"Request preservation of supplied observed anchors",
         {K::Contacts},
         K::Schedule,
         empty,
         [](const auto &, const auto &, const WorkflowInputs &i) -> WorkflowResult {
           return {contact_schedule(std::get<ContactTrack>(*i[0])), {}};
         }});
  r.add("attach_contacts",
        {"Attach observations for feature extraction",
         {K::Motion, K::Contacts},
         K::Motion,
         empty,
         [](const auto &, const auto &, const WorkflowInputs &i) -> WorkflowResult {
           auto a = motion(i);
           a.motion.contacts = std::get<ContactTrack>(*i[1]);
           return {std::move(a), {}};
         }});
  r.add("correct_contacts",
        {"Independent per-frame DLS contact correction",
         {K::Motion, K::Schedule},
         K::Motion,
         [](const Json &p) { solver(p); },
         [](const auto &, const Json &p, const WorkflowInputs &i) -> WorkflowResult {
           auto a = motion(i);
           auto result = correct_contacts(a.motion.motion, std::get<ContactSchedule>(*i[1]),
                                          solver(p, a.motion.motion.skeleton.get()));
           Json report = Json::array();
           for (const auto &f : result.reports)
             report.push_back({{"frame", f.frame},
                               {"status", int(f.status)},
                               {"position_residuals", f.position_residuals},
                               {"orientation_residuals", f.orientation_residuals},
                               {"limit_residuals", f.limit_residuals}});
           replace_motion(a, std::move(result.motion));
           return {std::move(a), {{"frames", report}}};
         }});
  r.add("refine_contacts",
        {"Coupled temporal contact refinement",
         {K::Motion, K::Schedule},
         K::Motion,
         [](const Json &p) { temporal(p); },
         [](const auto &, const Json &p, const WorkflowInputs &i) -> WorkflowResult {
           auto a = motion(i);
           const auto &m = a.motion.motion;
           const auto &s = std::get<ContactSchedule>(*i[1]);
           validate(s);
           if (!compatible(*s.skeleton, *m.skeleton) || s.start > m.start || s.end < m.end())
             throw std::invalid_argument("Schedule must match the rig and cover the motion");
           FrameConstraints constraints(m.frames());
           for (std::size_t f = 0; f < m.frames(); ++f) {
             IKPriority level;
             level.targets =
                 contact_targets(sample(m, m.start + f * m.interval), s, m.start + f * m.interval)
                     .effective;
             if (!level.targets.empty())
               constraints[f] = {level};
           }
           auto options = temporal(p, m.skeleton.get());
           options.solver.limits = s.limits;
           auto result = refine_temporal(m, constraints, options);
           Json frames = Json::array();
           for (const auto &levels : result.constraints) {
             Json frame = Json::array();
             for (const auto &l : levels)
               frame.push_back({{"satisfied", l.satisfied},
                                {"position_residuals", l.position_residuals},
                                {"orientation_residuals", l.orientation_residuals}});
             frames.push_back(frame);
           }
           replace_motion(a, std::move(result.motion));
           return {std::move(a),
                   {{"status", int(result.status)},
                    {"constraints_satisfied", result.constraints_satisfied},
                    {"objective_history", result.objective_history},
                    {"frames", frames}}};
         }});
  r.add("features", {"Motion feature database",
                     {K::Motion},
                     K::Features,
                     [](const Json &p) { features(p); },
                     [](const auto &, const Json &p, const WorkflowInputs &i) -> WorkflowResult {
                       const auto &a = motion(i).motion;
                       return {build_database<double>(
                                   {a}, features(p, a.motion.skeleton.get()), p.value("stride", 1),
                                   p.value("fit_rows", std::vector<std::size_t>{})),
                               {}};
                     }});
  auto measure = [&](const std::string &name, std::vector<K> inputs, bool reference,
                     bool schedule) {
    r.add(name,
          {"Motion measurements", inputs, K::Measurements, [](const Json &p) { evaluation(p); },
           [reference, schedule](const auto &, const Json &p,
                                 const WorkflowInputs &i) -> WorkflowResult {
             EvaluationContext c;
             c.motion = &motion(i).motion.motion;
             c.input_id = motion(i).motion.id;
             c.options = evaluation(p, c.motion->skeleton.get());
             if (reference) {
               c.reference = &motion(i, 1).motion.motion;
               c.reference_id = motion(i, 1).motion.id;
             }
             if (schedule)
               c.contacts = &std::get<ContactSchedule>(*i.back());
             return {evaluate_motion(c), {}};
           }});
  };
  measure("evaluate", {K::Motion}, false, false);
  measure("compare", {K::Motion, K::Motion}, true, false);
  measure("evaluate_contacts", {K::Motion, K::Schedule}, false, true);
  measure("compare_contacts", {K::Motion, K::Motion, K::Schedule}, true, true);
  register_adaptation_operations(r);
  return r;
}
} // namespace anima
