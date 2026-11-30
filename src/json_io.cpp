// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include "array_io_internal.h"
#include "mapped_payload.h"
#include "split_events.h"
#include <anima/export_group.h>
#include <anima/io.h>
#include <anima/rotations.h>
#include <fstream>
#include <iomanip>
#include <sstream>
namespace anima {
namespace {
void finite_json(const Json &j) {
  if (j.is_number_float() && !std::isfinite(j.get<double>()))
    throw std::invalid_argument("Nonfinite JSON number");
  if (j.is_array() || j.is_object())
    for (const auto &v : j)
      finite_json(v);
}
Json document(const std::string &type) {
  return {{"format", "libanima." + type}, {"version", 1}};
}
void schema(const Json &j, const std::string &type) {
  if (j.at("format") != "libanima." + type || j.at("version") != 1)
    throw std::invalid_argument("Unsupported libanima JSON schema/version");
  finite_json(j);
}
template <class S> Json vector(const Vec3<S> &v) {
  if (!v.allFinite())
    throw std::invalid_argument("Nonfinite vector");
  return {v.x(), v.y(), v.z()};
}
template <class S> Vec3<S> vector(const Json &j) {
  if (!j.is_array() || j.size() != 3)
    throw std::invalid_argument("Expected three-vector");
  Vec3<S> v(j[0].get<S>(), j[1].get<S>(), j[2].get<S>());
  if (!v.allFinite())
    throw std::invalid_argument("Nonfinite vector");
  return v;
}
template <class S> Json quaternion(const Quat<S> &q) {
  if (!q.coeffs().allFinite() ||
      std::abs(q.squaredNorm() - S(1)) > (std::is_same<S, float>::value ? S(1e-4) : S(1e-8)))
    throw std::invalid_argument("Expected unit quaternion");
  return {q.x(), q.y(), q.z(), q.w()};
}
template <class S> Quat<S> quaternion(const Json &j) {
  if (!j.is_array() || j.size() != 4)
    throw std::invalid_argument("Expected xyzw quaternion");
  Quat<S> q(j[3].get<S>(), j[0].get<S>(), j[1].get<S>(), j[2].get<S>());
  quaternion<S>(q);
  return q;
}
Json limit(const JointLimit &l) {
  return {{"joint", l.joint},
          {"axis", vector<double>(l.axis)},
          {"max_swing", l.max_swing},
          {"min_twist", l.min_twist},
          {"max_twist", l.max_twist}};
}
JointLimit limit(const Json &j) {
  JointLimit l;
  l.joint = j.at("joint").get<int>();
  l.axis = vector<double>(j.at("axis"));
  l.max_swing = j.at("max_swing");
  l.min_twist = j.at("min_twist");
  l.max_twist = j.at("max_twist");
  return l;
}
template <class S> Json target(const IKTargetT<S> &t) {
  Json j = {{"joint", t.joint},
            {"position_weight", t.position_weight},
            {"orientation_weight", t.orientation_weight}};
  j["position"] = t.position ? vector<S>(*t.position) : Json(nullptr);
  j["orientation"] = t.orientation ? quaternion<S>(*t.orientation) : Json(nullptr);
  return j;
}
template <class S> IKTargetT<S> target(const Json &j) {
  IKTargetT<S> t;
  t.joint = j.at("joint");
  t.position_weight = j.at("position_weight").get<S>();
  t.orientation_weight = j.at("orientation_weight").get<S>();
  if (!j.at("position").is_null())
    t.position = vector<S>(j.at("position"));
  if (!j.at("orientation").is_null())
    t.orientation = quaternion<S>(j.at("orientation"));
  return t;
}
Json number(const std::optional<double> &n) {
  return n ? Json(*n) : Json(nullptr);
}
std::string quoted(const std::string &s) {
  std::string out = "\"";
  for (char c : s) {
    out += c;
    if (c == '"')
      out += c;
  }
  return out + '"';
}
void write_text(const std::filesystem::path &p, const std::string &s) {
  detail::write_bytes(p, detail::Bytes(s.begin(), s.end()));
}
} // namespace
Json read_json(const std::filesystem::path &p, const ArrayReadOptions &o) {
  const auto b = detail::read_bytes(p, o.max_bytes);
  auto j = Json::parse(b.begin(), b.end(), [](int depth, Json::parse_event_t, Json &) {
    if (depth > 128)
      throw std::length_error("JSON nesting exceeds limit");
    return true;
  });
  finite_json(j);
  return j;
}
void write_json(const std::filesystem::path &p, const Json &j) {
  finite_json(j);
  write_text(p, j.dump(2) + "\n");
}
Json encode(const DatasetManifest &m) {
  validate(m);
  auto j = document("dataset");
  j["name"] = m.name;
  j["entries"] = Json::array();
  for (const auto &e : m.entries)
    j["entries"].push_back({{"id", e.id},
                            {"partition", e.partition},
                            {"motion", e.motion.generic_string()},
                            {"skeleton", e.skeleton.generic_string()},
                            {"annotations", e.annotations.generic_string()},
                            {"asset", e.asset.generic_string()},
                            {"metadata", e.metadata}});
  return j;
}
DatasetManifest decode_manifest(const Json &j) {
  schema(j, "dataset");
  DatasetManifest m;
  m.name = j.at("name");
  for (const auto &e : j.at("entries")) {
    DatasetEntry v;
    v.id = e.at("id");
    v.partition = e.at("partition");
    v.motion = e.at("motion").get<std::string>();
    v.skeleton = e.at("skeleton").get<std::string>();
    v.annotations = e.at("annotations").get<std::string>();
    v.asset = e.at("asset").get<std::string>();
    v.metadata = e.at("metadata").get<std::map<std::string, std::string>>();
    m.entries.push_back(v);
  }
  validate(m);
  return m;
}
DatasetManifest resolve_paths(const DatasetManifest &m, const std::filesystem::path &base) {
  validate(m);
  auto out = m;
  for (auto &e : out.entries)
    for (auto *p : {&e.motion, &e.skeleton, &e.annotations, &e.asset})
      if (!p->empty() && p->is_relative())
        *p = (base / (*p)).lexically_normal();
  return out;
}
Json encode(const SkeletonMap &m) {
  for (int j : m.target_to_source)
    if (j < -1)
      throw std::invalid_argument("Invalid skeleton map index");
  auto j = document("skeleton-map");
  j["target_to_source"] = m.target_to_source;
  return j;
}
SkeletonMap decode_skeleton_map(const Json &j) {
  schema(j, "skeleton-map");
  SkeletonMap m;
  m.target_to_source = j.at("target_to_source").get<std::vector<int>>();
  encode(m);
  return m;
}
Json encode(const std::vector<RecordedInput> &inputs) {
  auto j = document("runtime-inputs");
  j["inputs"] = Json::array();
  for (const auto &i : inputs) {
    if (!std::isfinite(i.dt) || i.dt < 0)
      throw std::invalid_argument("Invalid recorded time step");
    j["inputs"].push_back({{"dt", i.dt}, {"parameters", i.input.parameters}});
  }
  finite_json(j);
  return j;
}
std::vector<RecordedInput> decode_recorded_inputs(const Json &j) {
  schema(j, "runtime-inputs");
  std::vector<RecordedInput> out;
  for (const auto &i : j.at("inputs"))
    out.push_back(
        {i.at("dt").get<double>(), {i.at("parameters").get<std::map<std::string, double>>()}});
  encode(out);
  return out;
}
Json encode(const EvaluationResult &r) {
  auto j = document("evaluation");
  j["warnings"] = r.warnings;
  j["metrics"] = Json::array();
  for (const auto &m : r.metrics) {
    const auto stats = summarize(m);
    Json s = {{"name", m.name},
              {"unit", m.unit},
              {"element_kind", m.element_kind},
              {"input_id", m.input_id},
              {"reference_id", m.reference_id},
              {"settings", m.settings},
              {"samples", Json::array()},
              {"summary",
               {{"count", stats.count},
                {"mean", number(stats.mean)},
                {"rms", number(stats.rms)},
                {"minimum", number(stats.minimum)},
                {"maximum", number(stats.maximum)}}}};
    for (const auto &v : m.samples)
      s["samples"].push_back(
          {{"frame", v.frame}, {"time", v.time}, {"element", v.element}, {"value", v.value}});
    j["metrics"].push_back(s);
  }
  return j;
}
Json encode(const StageProfile &p) {
  if (p.name.empty())
    throw std::invalid_argument("Unnamed stage profile");
  for (double t : p.seconds)
    if (!std::isfinite(t) || t < 0)
      throw std::invalid_argument("Invalid timing observation");
  auto j = document("profile");
  j["name"] = p.name;
  j["seconds"] = p.seconds;
  j["numeric_payload_bytes"] = p.numeric_payload_bytes;
  j["memory_scope"] = "caller-specified numerical payload, not process RSS";
  return j;
}
Json encode(const DetectionReport &r) {
  auto j = document("contact-detection-report");
  j["true_positive"] = r.true_positive;
  j["false_positive"] = r.false_positive;
  j["false_negative"] = r.false_negative;
  j["true_negative"] = r.true_negative;
  j["precision"] = number(r.precision);
  j["recall"] = number(r.recall);
  return j;
}
Json encode(const RetrievalReport &r) {
  auto j = document("retrieval-report");
  j["returned"] = r.returned;
  j["relevant"] = r.relevant;
  j["precision"] = number(r.precision);
  j["recall"] = number(r.recall);
  j["reciprocal_rank"] = number(r.reciprocal_rank);
  return j;
}
void write_metrics_csv(const std::filesystem::path &p, const EvaluationResult &r) {
  std::ostringstream s;
  s.imbue(std::locale::classic());
  s << std::setprecision(17)
    << "metric,unit,element_kind,input_id,reference_id,settings,frame,time,element,value\n";
  for (const auto &m : r.metrics) {
    summarize(m);
    for (const auto &v : m.samples)
      s << quoted(m.name) << ',' << quoted(m.unit) << ',' << quoted(m.element_kind) << ','
        << quoted(m.input_id) << ',' << quoted(m.reference_id) << ','
        << quoted(Json(m.settings).dump()) << ',' << v.frame << ',' << v.time << ',' << v.element
        << ',' << v.value << '\n';
  }
  write_text(p, s.str());
}
void write_features_csv(const std::filesystem::path &p, const FeatureDatabase &db) {
  if (db.raw.rows() != Eigen::Index(db.frames.size()) || !db.raw.allFinite())
    throw std::invalid_argument("Invalid raw feature rows");
  std::ostringstream s;
  s.imbue(std::locale::classic());
  s << std::setprecision(17) << "source_id,clip,frame,time";
  for (Eigen::Index k = 0; k < db.raw.cols(); ++k)
    s << ",feature_" << k;
  s << '\n';
  for (Eigen::Index row = 0; row < db.raw.rows(); ++row) {
    const auto &r = db.frames[row];
    s << quoted(r.source_id) << ',' << r.clip << ',' << r.frame << ',' << r.time;
    for (Eigen::Index k = 0; k < db.raw.cols(); ++k)
      s << ',' << db.raw(row, k);
    s << '\n';
  }
  write_text(p, s.str());
}
template <class S> Json encode(const TransformT<S> &t) {
  if (!t.scale.allFinite())
    throw std::invalid_argument("Invalid transform scale");
  return {{"translation", vector<S>(t.translation)},
          {"rotation_xyzw", quaternion<S>(t.rotation)},
          {"scale", vector<S>(t.scale)}};
}
template <class S> TransformT<S> decode_transform(const Json &j) {
  TransformT<S> t;
  t.translation = vector<S>(j.at("translation"));
  t.rotation = quaternion<S>(j.at("rotation_xyzw"));
  t.scale = vector<S>(j.at("scale"));
  encode(t);
  return t;
}
template <class S> Json encode(const SkeletonT<S> &s) {
  auto j = document("skeleton");
  j["joints"] = Json::array();
  for (const auto &v : s.joints())
    j["joints"].push_back({{"name", v.name},
                           {"parent", v.parent},
                           {"rest", encode(v.rest)},
                           {"end_site", v.end_site},
                           {"labels", v.labels}});
  return j;
}
template <class S> std::shared_ptr<const SkeletonT<S>> decode_skeleton(const Json &j) {
  schema(j, "skeleton");
  std::vector<JointT<S>> joints;
  for (const auto &v : j.at("joints")) {
    JointT<S> t;
    t.name = v.at("name");
    t.parent = v.at("parent");
    t.rest = decode_transform<S>(v.at("rest"));
    t.end_site = v.at("end_site");
    t.labels = v.at("labels").get<std::vector<std::string>>();
    joints.push_back(t);
  }
  return std::make_shared<const SkeletonT<S>>(joints);
}
template <class S> Json encode(const ContactTrackT<S> &c) {
  validate(c);
  auto j = document("contacts");
  j["skeleton"] = encode(*c.skeleton);
  j["start"] = c.start;
  j["end"] = c.end;
  j["detection_valid"] = c.detection_valid;
  if (c.observation_windows) {
    j["observation_windows"] = Json::array();
    for (const auto &w : *c.observation_windows)
      j["observation_windows"].push_back({w.begin, w.end});
  }
  if (c.observed_joints)
    j["observed_joints"] = *c.observed_joints;
  else if (c.detection) {
    // An explicitly whole-rig classifier is distinguishable from historical unknown coverage.
    j["observed_joints"] = Json::array();
    for (std::size_t i = 0; i < c.skeleton->size(); ++i)
      j["observed_joints"].push_back(i);
  }
  j["detection"] = nullptr;
  if (c.detection) {
    const auto &d = *c.detection;
    j["detection"] = {{"ground_height", d.ground_height},
                      {"max_height", d.max_height},
                      {"max_speed", d.max_speed},
                      {"min_duration", d.min_duration},
                      {"height_hysteresis", d.height_hysteresis},
                      {"speed_hysteresis", d.speed_hysteresis},
                      {"max_gap", d.max_gap},
                      {"filter_radius", d.filter_radius}};
  }
  j["contacts"] = Json::array();
  for (const auto &v : c.contacts)
    j["contacts"].push_back(
        {{"joint", v.joint},
         {"begin", v.begin},
         {"end", v.end},
         {"position", vector<S>(v.position)},
         {"orientation_xyzw", v.orientation ? quaternion<S>(*v.orientation) : Json(nullptr)}});
  return j;
}
template <class S> ContactTrackT<S> decode_contacts(const Json &j) {
  schema(j, "contacts");
  ContactTrackT<S> c;
  c.skeleton = decode_skeleton<S>(j.at("skeleton"));
  c.start = j.at("start");
  c.end = j.at("end");
  c.detection_valid = j.at("detection_valid");
  if (j.contains("observation_windows")) {
    const auto ranges = j.at("observation_windows").get<std::vector<std::pair<double, double>>>();
    c.observation_windows.emplace();
    for (const auto &w : ranges)
      c.observation_windows->push_back({w.first, w.second});
  }
  if (j.contains("observed_joints"))
    c.observed_joints = j.at("observed_joints").get<std::set<int>>();
  const auto &d = j.at("detection");
  if (!d.is_null()) {
    ContactDetectionOptions v;
    v.ground_height = d.at("ground_height");
    v.max_height = d.at("max_height");
    v.max_speed = d.at("max_speed");
    v.min_duration = d.at("min_duration");
    v.height_hysteresis = d.at("height_hysteresis");
    v.speed_hysteresis = d.at("speed_hysteresis");
    v.max_gap = d.at("max_gap");
    v.filter_radius = d.at("filter_radius");
    c.detection = v;
  }
  for (const auto &v : j.at("contacts")) {
    ContactT<S> t;
    t.joint = v.at("joint");
    t.begin = v.at("begin");
    t.end = v.at("end");
    t.position = vector<S>(v.at("position"));
    if (!v.at("orientation_xyzw").is_null())
      t.orientation = quaternion<S>(v.at("orientation_xyzw"));
    c.contacts.push_back(t);
  }
  if (c.detection && !c.observed_joints) {
    // Older detector records identify only joints with a positive interval.
    c.observed_joints.emplace();
    for (const auto &v : c.contacts)
      c.observed_joints->insert(v.joint);
  }
  validate(c);
  return c;
}
template <class S> Json encode(const ConstraintSetT<S> &c) {
  validate(c);
  auto j = document("constraints");
  j["skeleton"] = encode(*c.skeleton);
  j["start"] = c.start;
  j["end"] = c.end;
  j["targets"] = Json::array();
  for (const auto &t : c.targets)
    j["targets"].push_back({{"begin", t.begin}, {"end", t.end}, {"target", target<S>(t.target)}});
  j["limits"] = Json::array();
  for (const auto &l : c.limits)
    j["limits"].push_back(limit(l));
  return j;
}
template <class S> ConstraintSetT<S> decode_constraints(const Json &j) {
  schema(j, "constraints");
  ConstraintSetT<S> c;
  c.skeleton = decode_skeleton<S>(j.at("skeleton"));
  c.start = j.at("start");
  c.end = j.at("end");
  for (const auto &t : j.at("targets"))
    c.targets.push_back(
        {t.at("begin").get<double>(), t.at("end").get<double>(), target<S>(t.at("target"))});
  for (const auto &l : j.at("limits"))
    c.limits.push_back(limit(l));
  validate(c);
  return c;
}
template <class S> Json encode(const ContactScheduleT<S> &c) {
  validate(c);
  auto j = document("schedule");
  j["skeleton"] = encode(*c.skeleton);
  j["start"] = c.start;
  j["end"] = c.end;
  j["attachments"] = Json::array();
  for (const auto &a : c.attachments) {
    Json frames = Json::array();
    for (const auto &t : a.reference.transforms)
      frames.push_back(encode(t));
    j["attachments"].push_back({{"begin", a.begin},
                                {"end", a.end},
                                {"fade_in", a.fade_in},
                                {"fade_out", a.fade_out},
                                {"transition", a.transition == ContactTransition::PreserveContact
                                                   ? "preserve_contact" : "fade_inside"},
                                {"local_target", target<S>(a.local_target)},
                                {"reference_times", a.reference.times},
                                {"reference_transforms", frames}});
  }
  j["limits"] = Json::array();
  for (const auto &l : c.limits)
    j["limits"].push_back(limit(l));
  return j;
}
template <class S> ContactScheduleT<S> decode_schedule(const Json &j) {
  schema(j, "schedule");
  ContactScheduleT<S> c;
  c.skeleton = decode_skeleton<S>(j.at("skeleton"));
  c.start = j.at("start");
  c.end = j.at("end");
  for (const auto &a : j.at("attachments")) {
    AttachmentT<S> v;
    v.begin = a.at("begin");
    v.end = a.at("end");
    v.fade_in = a.at("fade_in");
    v.fade_out = a.at("fade_out");
    const auto policy = a.value("transition", std::string("fade_inside"));
    if (policy != "fade_inside" && policy != "preserve_contact")
      throw std::invalid_argument("Unknown contact transition policy");
    v.transition = policy == "preserve_contact" ? ContactTransition::PreserveContact
                                                : ContactTransition::FadeInside;
    v.local_target = target<S>(a.at("local_target"));
    v.reference.times = a.at("reference_times").get<std::vector<double>>();
    v.reference.transforms.clear();
    for (const auto &t : a.at("reference_transforms"))
      v.reference.transforms.push_back(decode_transform<S>(t));
    c.attachments.push_back(v);
  }
  for (const auto &l : j.at("limits"))
    c.limits.push_back(limit(l));
  validate(c);
  return c;
}
template <class S> Json encode(const FeatureNormalizationT<S> &n) {
  normalize_features(FeatureVectorT<S>(n.mean), n);
  auto j = document("normalization");
  j["mean"] = std::vector<S>(n.mean.data(), n.mean.data() + n.mean.size());
  j["scale"] = std::vector<S>(n.scale.data(), n.scale.data() + n.scale.size());
  j["weights"] = std::vector<S>(n.weights.data(), n.weights.data() + n.weights.size());
  return j;
}
template <class S> FeatureNormalizationT<S> decode_normalization(const Json &j) {
  schema(j, "normalization");
  FeatureNormalizationT<S> n;
  auto load = [](const Json &v) {
    const auto values = v.get<std::vector<S>>();
    FeatureVectorT<S> a(values.size());
    for (std::size_t k = 0; k < values.size(); ++k)
      a[k] = values[k];
    return a;
  };
  n.mean = load(j.at("mean"));
  n.scale = load(j.at("scale"));
  n.weights = load(j.at("weights"));
  normalize_features(FeatureVectorT<S>(n.mean), n);
  return n;
}
Json feature_metadata(const FeatureDatabase &db, const Json &configuration) {
  Json meta = {{"format", "libanima.features"},  {"version", 1},
               {"configuration", configuration}, {"normalization", encode(db.normalization)},
               {"sources", Json::array()},       {"frames", Json::array()}};
  for (const auto &source : db.sources) {
    const auto index = meta["sources"].size();
    meta["sources"].push_back(source.id);
    if (source.contacts && source.contacts->observed_joints)
      meta["observed_joints_by_clip"][std::to_string(index)] = *source.contacts->observed_joints;
  }
  for (const auto &r : db.frames)
    meta["frames"].push_back({{"source_id", r.source_id},
                              {"clip", r.clip},
                              {"frame", r.frame},
                              {"time", r.time},
                              {"remaining", r.remaining},
                              {"events", r.events},
                              {"contacts", r.contacts},
                              {"contacts_observed", r.contacts_observed},
                              {"metadata", r.metadata}});
  return meta;
}
NativeBundle feature_bundle(const FeatureDatabase &db, const Json &configuration) {
  return {feature_metadata(db, configuration),
          {{"raw", numeric_array(db.raw)}, {"normalized", numeric_array(db.features)}}};
}
namespace {
bool companion_name(const std::filesystem::path &path) {
  auto name = path.filename().string();
  for (auto &c : name)
    c = char(std::tolower(static_cast<unsigned char>(c)));
  const std::string suffix = ".bvh.anima";
  return name.size() >= suffix.size() &&
         name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0;
}
} // namespace
void protect_bvh_companion(const std::filesystem::path &destination) {
  const auto p = std::filesystem::weakly_canonical(std::filesystem::absolute(destination));
  if (companion_name(p) && std::filesystem::is_regular_file(p) &&
      read_bundle(p).arrays.count("exchange_bvh"))
    throw std::invalid_argument("Edit the primary BVH to save both members of its lossless pair");
}
void write_bundle(const std::filesystem::path &p, const NativeBundle &bundle, bool compress) {
  finite_json(bundle.metadata);
  auto manifest = document("bundle");
  manifest["metadata"] = bundle.metadata;
  manifest["arrays"] = Json::array();
  std::map<std::string, detail::Bytes> entries;
  for (const auto &a : bundle.arrays) {
    if (a.first.empty() || a.first.find('/') != std::string::npos ||
        a.first.find('\\') != std::string::npos)
      throw std::invalid_argument("Bundle array names must be flat");
    const auto filename = a.first + ".npy";
    manifest["arrays"].push_back({{"name", a.first}, {"file", filename}});
    entries[filename] = detail::encode_npy(a.second);
  }
  const auto text = manifest.dump(2);
  entries["manifest.json"] = detail::Bytes(text.begin(), text.end());
  auto target = std::filesystem::weakly_canonical(std::filesystem::absolute(p));
  if (companion_name(target)) {
    auto primary = target;
    primary.replace_extension();
    inspect_export_group(primary, ExportGroup::BvhExchange, [&] {
      protect_bvh_companion(target);
      detail::write_zip(p, entries, compress);
    });
  } else
    detail::write_zip(p, entries, compress);
}
NativeBundle read_bundle(const std::filesystem::path &p, const ArrayReadOptions &o) {
  auto entries = detail::read_zip(p, o);
  auto manifest = entries.find("manifest.json");
  if (manifest == entries.end())
    throw std::runtime_error("Bundle manifest missing");
  const auto j = Json::parse(manifest->second.begin(), manifest->second.end());
  schema(j, "bundle");
  NativeBundle out;
  out.metadata = j.at("metadata");
  std::set<std::string> used{"manifest.json"};
  for (const auto &a : j.at("arrays")) {
    const auto name = a.at("name").get<std::string>(), file = a.at("file").get<std::string>();
    if (name.empty() || name.find('/') != std::string::npos ||
        name.find('\\') != std::string::npos || file != name + ".npy" || out.arrays.count(name) ||
        !entries.count(file) || !used.insert(file).second)
      throw std::runtime_error("Invalid bundle array reference");
    out.arrays[name] = detail::decode_npy(entries.at(file), o);
  }
  if (used.size() != entries.size())
    throw std::runtime_error("Unreferenced bundle entry");
  return out;
}
namespace {
Json encode_events(const std::vector<Event> &events) {
  auto array = Json::array();
  for (const auto &e : events)
    array.push_back({{"name", e.name}, {"begin", e.begin}, {"end", e.end}});
  return array;
}
std::vector<Event> decode_events(const Json &array) {
  if (!array.is_array())
    throw std::invalid_argument("Expected a motion event array");
  std::vector<Event> events;
  for (const auto &e : array)
    events.push_back(
        {e.at("name").get<std::string>(), e.at("begin").get<double>(), e.at("end").get<double>()});
  return events;
}
Json encode_cut(detail::EventRange range) {
  auto history = Json::array();
  for (; range; range = range->source->parent) {
    const auto &s = *range->source;
    history.push_back({{"id", s.id},
                       {"source_start", s.start},
                       {"interval", s.interval},
                       {"source_frames", s.frames},
                       {"events", encode_events(s.events)},
                       {"first", range->first},
                       {"frames", range->frames},
                       {"start", range->start}});
    if (!s.parts.empty()) {
      auto parts = Json::array();
      std::map<detail::EventKey, std::size_t> authored;
      for (std::size_t i = 0; i < s.events.size(); ++i)
        authored.emplace(detail::event_key(s.events[i]), i);
      std::size_t next = 0;
      bool positioned = false;
      for (const auto &part : s.parts) {
        positioned |= part.offset != next;
        next = part.offset + part.frames;
        Json j{{"start", part.start},
               {"interval", part.interval},
               {"frames", part.frames},
               {"events", encode_events(part.events)}};
        if (part.reversed)
          j["reversed"] = true;
        if (part.chronological)
          j["chronological"] = true;
        if (!part.published.empty()) {
          auto indices = Json::array();
          for (std::size_t i = 0; i < part.events.size(); ++i) {
            const auto &time = part.published[i];
            indices.push_back(authored.at({part.events[i].name, time[0], time[1]}));
          }
          j["published_events"] = std::move(indices);
        }
        if (part.range)
          j["cut"] = encode_cut(part.range);
        parts.push_back(std::move(j));
      }
      if (positioned || next != s.frames)
        for (std::size_t i = 0; i < s.parts.size(); ++i)
          parts[i]["offset"] = s.parts[i].offset;
      history.back()["parts"] = std::move(parts);
    }
  }
  return history;
}
template <class T> T cut_integer(const Json &value) {
  if (!value.is_number_integer() ||
      (!value.is_number_unsigned() && value.get<std::int64_t>() < 0) ||
      value.get<std::uint64_t>() > std::numeric_limits<T>::max())
    throw std::invalid_argument("Invalid integer in motion cut");
  return value.get<T>();
}
std::vector<Event> cut_events(const Json &data, double start, double end) {
  auto events = decode_events(data);
  for (const auto &e : events)
    if (e.name.empty() || !std::isfinite(e.begin) || !std::isfinite(e.end) || e.begin > e.end ||
        e.begin < start - 1e-9 || e.end > end + 1e-9)
      throw std::invalid_argument("Invalid event in motion cut");
  return events;
}
detail::EventRange decode_cut(const Json &history) {
  if (!history.is_array() || history.empty())
    throw std::invalid_argument("Expected motion cut information");
  detail::EventRange parent;
  for (auto it = history.rbegin(); it != history.rend(); ++it) {
    const auto &j = *it;
    const auto &id = j.at("id");
    if (!id.is_array() || id.size() != 4)
      throw std::invalid_argument("Invalid motion cut identity");
    const auto total = cut_integer<std::size_t>(j.at("source_frames"));
    const auto first = cut_integer<std::size_t>(j.at("first"));
    const auto frames = cut_integer<std::size_t>(j.at("frames"));
    const double origin = j.at("source_start"), dt = j.at("interval"), start = j.at("start");
    const double end = origin + (total ? total - 1 : 0) * dt;
    const double expected = origin + first * dt;
    if (!frames || frames > total || (frames == total && !j.contains("parts")) ||
        first > total - frames || !(dt > 0) || !std::isfinite(dt) || !std::isfinite(origin) ||
        !std::isfinite(start) || !std::isfinite(end) ||
        std::abs(start - expected) > detail::roundoff_tolerance(std::abs(origin) + first * dt) ||
        (parent &&
         (parent->frames != total || parent->start != origin || parent->source->interval != dt)))
      throw std::invalid_argument("Invalid sample range in motion cut");
    auto events = cut_events(j.at("events"), origin, end);
    auto source = std::make_shared<detail::SplitEventSource>(detail::SplitEventSource{
        std::move(events),
        total,
        origin,
        dt,
        parent,
        {cut_integer<std::uint32_t>(id[0]), cut_integer<std::uint32_t>(id[1]),
         cut_integer<std::uint32_t>(id[2]), cut_integer<std::uint32_t>(id[3])}});
    if (j.contains("parts")) {
      const auto &parts = j.at("parts");
      if (!parts.is_array() || parts.empty())
        throw std::invalid_argument("Missing motion cut pieces");
      std::size_t count = 0;
      const bool positioned = parts.front().contains("offset");
      for (const auto &piece : parts) {
        const auto n = cut_integer<std::size_t>(piece.at("frames"));
        if (positioned != piece.contains("offset"))
          throw std::invalid_argument("Inconsistent motion cut offsets");
        const auto offset = positioned ? cut_integer<std::size_t>(piece.at("offset")) : count;
        const double t = piece.at("start"), step = piece.at("interval");
        const double last = t + (n ? n - 1 : 0) * step;
        if (!n || offset > total || n > total - offset || !std::isfinite(t) ||
            !std::isfinite(step) || !(step > 0) || !std::isfinite(last))
          throw std::invalid_argument("Invalid motion cut piece");
        auto cut = piece.contains("cut") ? decode_cut(piece.at("cut")) : detail::EventRange{};
        if (cut && (cut->frames != n || cut->start != t || cut->source->interval != step))
          throw std::invalid_argument("Motion cut piece does not match its samples");
        source->parts.push_back({cut_events(piece.at("events"), t, last), cut, t, step, n, offset,
                                 piece.value("reversed", false),
                                 piece.value("chronological", false)});
        if (piece.contains("published_events")) {
          const auto &indices = piece.at("published_events");
          auto &part = source->parts.back();
          if (!indices.is_array() || indices.size() != part.events.size())
            throw std::invalid_argument("Invalid published event count in motion cut");
          for (std::size_t i = 0; i < indices.size(); ++i) {
            const auto index = cut_integer<std::size_t>(indices[i]);
            if (index >= source->events.size() || source->events[index].name != part.events[i].name)
              throw std::invalid_argument("Invalid published event reference in motion cut");
            const auto &event = source->events[index];
            part.published.push_back({event.begin, event.end});
          }
        }
        count = offset + n;
      }
      if (!positioned && count != total)
        throw std::invalid_argument("Motion cut pieces do not span their source");
    }
    parent = std::make_shared<detail::SplitEventRange>(
        detail::SplitEventRange{source, first, frames, start});
  }
  return parent;
}
template <class S> void check_bundle_contact_rig(const MotionAssetT<S> &asset) {
  if (asset.contacts &&
      (!asset.contacts->skeleton || !compatible(*asset.motion.skeleton, *asset.contacts->skeleton)))
    throw std::invalid_argument("Bundle contact skeleton mismatch");
}
} // namespace
template <class S> NativeBundle motion_bundle(const MotionAssetT<S> &a) {
  validate(a.motion);
  check_bundle_contact_rig(a);
  NativeBundle b;
  b.metadata = document("motion");
  auto &j = b.metadata;
  j["id"] = a.id;
  j["metadata"] = a.metadata;
  j["name"] = a.motion.name;
  j["skeleton"] = encode(*a.motion.skeleton);
  j["start"] = a.motion.start;
  j["interval"] = a.motion.interval;
  j["convention"] = {
      {"length_unit", "m"}, {"up", "+Y"}, {"rotation_order", "xyzw"}, {"transform_order", "T*R*S"}};
  j["events"] = encode_events(a.motion.events);
  if (auto range = detail::current_range(a.motion))
    j["split_events"] = encode_cut(range);
  j["contacts"] = a.contacts ? encode(*a.contacts) : Json(nullptr);
  std::vector<S> local;
  local.reserve(a.motion.local.size() * 10);
  for (const auto &t : a.motion.local) {
    for (int k = 0; k < 3; ++k)
      local.push_back(t.translation[k]);
    for (int k = 0; k < 4; ++k)
      local.push_back(t.rotation.coeffs()[k]);
    for (int k = 0; k < 3; ++k)
      local.push_back(t.scale[k]);
  }
  b.arrays["local"] = numeric_array(local, {a.motion.frames(), a.motion.skeleton->size(), 10});
  j["morph_nodes"] = Json::array();
  for (const auto &m : a.motion.morph_weights) {
    j["morph_nodes"].push_back(m.first);
    b.arrays["morph_" + std::to_string(m.first)] = numeric_array(m.second);
  }
  return b;
}
template <class S> MotionAssetT<S> bundle_motion(const NativeBundle &b) {
  const auto &j = b.metadata;
  schema(j, "motion");
  if (j.at("convention") != Json({{"length_unit", "m"},
                                  {"up", "+Y"},
                                  {"rotation_order", "xyzw"},
                                  {"transform_order", "T*R*S"}}))
    throw std::invalid_argument("Unsupported motion conventions");
  MotionAssetT<S> a;
  a.id = j.at("id");
  a.metadata = j.at("metadata").get<std::map<std::string, std::string>>();
  a.motion.name = j.at("name");
  a.motion.skeleton = decode_skeleton<S>(j.at("skeleton"));
  a.motion.start = j.at("start");
  a.motion.interval = j.at("interval");
  const auto &local = b.arrays.at("local");
  if (local.shape.size() != 3 || local.shape[1] != a.motion.skeleton->size() ||
      local.shape[2] != 10 || !local.shape[0])
    throw std::invalid_argument("Invalid motion local array shape");
  const auto values = array_values<S>(local);
  a.motion.local.resize(local.shape[0] * local.shape[1]);
  for (std::size_t i = 0; i < a.motion.local.size(); ++i) {
    auto &t = a.motion.local[i];
    for (int k = 0; k < 3; ++k)
      t.translation[k] = values[i * 10 + k];
    for (int k = 0; k < 4; ++k)
      t.rotation.coeffs()[k] = values[i * 10 + 3 + k];
    for (int k = 0; k < 3; ++k)
      t.scale[k] = values[i * 10 + 7 + k];
  }
  a.motion.events = decode_events(j.at("events"));
  if (j.contains("split_events")) {
    a.motion.split_events = decode_cut(j.at("split_events"));
    if (!detail::current_range(a.motion))
      throw std::invalid_argument("Motion cut does not match the saved samples");
  }
  for (const auto &node : j.at("morph_nodes")) {
    int n = node.get<int>();
    if (a.motion.morph_weights.count(n))
      throw std::invalid_argument("Duplicate morph node");
    a.motion.morph_weights[n] = array_matrix<S>(b.arrays.at("morph_" + std::to_string(n)));
  }
  if (!j.at("contacts").is_null()) {
    a.contacts = decode_contacts<S>(j.at("contacts"));
    check_bundle_contact_rig(a);
    a.contacts->skeleton = a.motion.skeleton;
  }
  validate(a.motion);
  return a;
}
template <class S>
NativeBundle compressed_asset_bundle(const MotionAssetT<S> &asset,
                                     const CompressionOptions &options) {
  validate(asset.motion);
  check_bundle_contact_rig(asset);
  auto bundle = compressed_motion_bundle(compress_motion(asset.motion, options));
  auto &metadata = bundle.metadata;
  metadata["id"] = asset.id;
  metadata["metadata"] = asset.metadata;
  if (asset.contacts)
    metadata["contacts"] = encode(*asset.contacts);
  if (auto cut = detail::current_range(asset.motion))
    metadata["split_events"] = encode_cut(cut);
  return bundle;
}
template <class S>
MotionAssetT<S> unpack_motion_asset(const NativeBundle &bundle, std::size_t budget,
                                    const std::string &fallback_id) {
  const auto &j = bundle.metadata;
  const auto check_size = [budget](std::size_t frames, std::size_t joints) {
    if (!joints || frames > budget / joints)
      throw std::length_error("Decoded motion transform budget exceeded");
  };
  if (j.value("kind", std::string{}) != "compressed_motion") {
    const auto &shape = bundle.arrays.at("local").shape;
    if (shape.size() != 3)
      throw std::invalid_argument("Invalid motion local array shape");
    check_size(shape[0], shape[1]);
    return bundle_motion<S>(bundle);
  }
  auto packed = bundle_compressed_motion<S>(bundle);
  return detail::expand_packed_asset(packed, j, budget, fallback_id);
}
template <class S>
MotionAssetT<S> detail::expand_packed_asset(const CompressedMotionT<S> &packed, const Json &j,
                                            std::size_t budget, const std::string &fallback_id) {
  if (packed.frames() > budget / packed.skeleton()->size())
    throw std::length_error("Decoded motion transform budget exceeded");
  MotionAssetT<S> result;
  result.id = j.value("id", fallback_id);
  result.metadata = j.value("metadata", decltype(result.metadata){});
  auto &m = result.motion;
  m.skeleton = packed.skeleton();
  m.start = packed.start();
  m.interval = packed.interval();
  m.events = packed.events();
  m.name = packed.name();
  m.local.reserve(packed.frames() * m.skeleton->size());
  for (std::size_t f = 0; f < packed.frames(); ++f) {
    const auto pose = sample(packed, m.start + f * m.interval);
    m.local.insert(m.local.end(), pose.local.begin(), pose.local.end());
    for (const auto &entry : pose.morph_weights) {
      auto &a = m.morph_weights[entry.first];
      if (!f)
        a.resize(packed.frames(), entry.second.size());
      for (std::size_t k = 0; k < entry.second.size(); ++k)
        a(f, k) = entry.second[k];
    }
  }
  if (j.contains("contacts") && !j.at("contacts").is_null()) {
    result.contacts = decode_contacts<S>(j.at("contacts"));
    check_bundle_contact_rig(result);
    result.contacts->skeleton = m.skeleton;
  }
  if (j.contains("split_events")) {
    m.split_events = decode_cut(j.at("split_events"));
    if (!detail::current_range(m))
      throw std::invalid_argument("Motion cut does not match the packed samples");
  }
  validate(m);
  return result;
}
template MotionAssetT<float> detail::expand_packed_asset(const CompressedMotionT<float> &,
                                                         const Json &, std::size_t,
                                                         const std::string &);
template MotionAssetT<double> detail::expand_packed_asset(const CompressedMotionT<double> &,
                                                          const Json &, std::size_t,
                                                          const std::string &);
template NativeBundle compressed_asset_bundle(const MotionAssetT<float> &,
                                              const CompressionOptions &);
template NativeBundle compressed_asset_bundle(const MotionAssetT<double> &,
                                              const CompressionOptions &);
template MotionAssetT<float> unpack_motion_asset(const NativeBundle &, std::size_t,
                                                 const std::string &);
template MotionAssetT<double> unpack_motion_asset(const NativeBundle &, std::size_t,
                                                  const std::string &);
#define I(S)                                                                                       \
  template Json encode(const TransformT<S> &);                                                     \
  template TransformT<S> decode_transform(const Json &);                                           \
  template Json encode(const SkeletonT<S> &);                                                      \
  template std::shared_ptr<const SkeletonT<S>> decode_skeleton(const Json &);                      \
  template Json encode(const ContactTrackT<S> &);                                                  \
  template ContactTrackT<S> decode_contacts(const Json &);                                         \
  template Json encode(const ConstraintSetT<S> &);                                                 \
  template ConstraintSetT<S> decode_constraints(const Json &);                                     \
  template Json encode(const ContactScheduleT<S> &);                                               \
  template ContactScheduleT<S> decode_schedule(const Json &);                                      \
  template Json encode(const FeatureNormalizationT<S> &);                                          \
  template FeatureNormalizationT<S> decode_normalization(const Json &);                            \
  template NativeBundle motion_bundle(const MotionAssetT<S> &);                                    \
  template MotionAssetT<S> bundle_motion(const NativeBundle &);
I(float) I(double)
#undef I
} // namespace anima
