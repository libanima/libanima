// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include "array_io_internal.h"
#include "file_extension.h"
#include "file_signature.h"
#include "viewer_internal.h"
#include <anima/export_group.h>
#include <anima/io.h>
#ifdef ANIMA_VIEWER_GLTF
#include <anima/gltf.h>
#endif
namespace anima {
Character viewer_load_character(const std::filesystem::path &path);
namespace {
Json vector(const Eigen::Vector3f &v) {
  return {v.x(), v.y(), v.z()};
}
Eigen::Vector3f vector3(const Json &j) {
  auto v = j.get<std::vector<float>>();
  if (v.size() != 3)
    throw std::invalid_argument("Expected three components");
  Eigen::Vector3f out(v[0], v[1], v[2]);
  if (!out.allFinite())
    throw std::invalid_argument("Nonfinite vector");
  return out;
}
Json keyed(const MotionClip &clip) {
  Json j = {{"name", clip.name},         {"start", clip.start},     {"end", clip.end},
            {"channels", Json::array()}, {"events", Json::array()}, {"morph", Json::array()}};
  auto matrix = [](const Matrix<double> &m) {
    Json rows = Json::array();
    for (Eigen::Index r = 0; r < m.rows(); ++r) {
      std::vector<double> row(m.row(r).data(), m.row(r).data() + m.cols());
      rows.push_back(row);
    }
    return rows;
  };
  for (const auto &c : clip.channels)
    j["channels"].push_back({{"joint", c.joint},
                             {"property", int(c.property)},
                             {"interpolation", int(c.interpolation)},
                             {"times", c.times},
                             {"values", matrix(c.values)},
                             {"in", matrix(c.in_tangents)},
                             {"out", matrix(c.out_tangents)}});
  for (const auto &e : clip.events)
    j["events"].push_back({{"name", e.name}, {"begin", e.begin}, {"end", e.end}});
  for (const auto &m : clip.morph_defaults)
    j["morph"].push_back({{"joint", m.first}, {"values", m.second}});
  return j;
}
MotionClip keyed(const Json &j, std::shared_ptr<const Skeleton> skeleton) {
  MotionClip c;
  c.skeleton = std::move(skeleton);
  c.name = j.at("name");
  c.start = j.at("start");
  c.end = j.at("end");
  auto matrix = [](const Json &rows) {
    Matrix<double> m;
    if (rows.empty())
      return m;
    m.resize(rows.size(), rows.at(0).size());
    for (Eigen::Index r = 0; r < m.rows(); ++r) {
      auto row = rows.at(r).get<std::vector<double>>();
      if (row.size() != std::size_t(m.cols()))
        throw std::invalid_argument("Ragged curve matrix");
      for (Eigen::Index k = 0; k < m.cols(); ++k)
        m(r, k) = row[k];
    }
    return m;
  };
  for (const auto &jch : j.at("channels")) {
    AnimationChannel ch;
    ch.joint = jch.at("joint");
    ch.property = ChannelProperty(jch.at("property").get<int>());
    ch.interpolation = Interpolation(jch.at("interpolation").get<int>());
    ch.times = jch.at("times").get<std::vector<double>>();
    ch.values = matrix(jch.at("values"));
    ch.in_tangents = matrix(jch.at("in"));
    ch.out_tangents = matrix(jch.at("out"));
    c.channels.push_back(ch);
  }
  for (const auto &e : j.at("events"))
    c.events.push_back({e.at("name"), e.at("begin"), e.at("end")});
  for (const auto &m : j.at("morph"))
    c.morph_defaults[m.at("joint").get<int>()] = m.at("values").get<std::vector<double>>();
  validate(c);
  return c;
}
std::filesystem::path resolve(const std::filesystem::path &base, const std::string &p) {
  std::filesystem::path path = p;
  return path.is_relative() ? base / path : path;
}
} // namespace
namespace {
Json session_files(const std::filesystem::path &dir, const std::string &owner) {
  Json files = Json::object();
  for (const auto &entry : std::filesystem::directory_iterator(dir)) {
    if (entry.path().filename() == ".libanima-session.json")
      continue;
    if (entry.is_symlink() || !entry.is_regular_file())
      return nullptr;
    files[entry.path().filename().string()] = detail::file_signature(entry.path());
  }
  return {{"format", "libanima.session_assets"}, {"owner", owner}, {"files", files}};
}
bool owns_generation(const std::filesystem::path &dir, const std::string &owner,
                     const Json &expected) {
  const auto marker = dir / ".libanima-session.json";
  if (dir.filename().string().rfind(std::filesystem::path(owner).stem().string() + "-data-", 0) !=
          0 ||
      std::filesystem::is_symlink(marker) || !std::filesystem::is_regular_file(marker))
    return false;
  try {
    const auto m = read_json(marker);
    return m.is_object() && m.value("format", std::string{}) == "libanima.session_assets" &&
           m.value("owner", std::string{}) == owner && (expected.is_null() || m == expected) &&
           m == session_files(dir, owner);
  } catch (const std::exception &) {
    return false;
  }
}
bool equal_session_files(const std::filesystem::path &a, const std::filesystem::path &b,
                         const Json &manifest) {
  for (auto it = manifest.at("files").begin(); it != manifest.at("files").end(); ++it)
    if (!detail::same_file_bytes(a / it.key(), b / it.key()))
      return false;
  return true;
}
bool json_document(const std::filesystem::path &path) {
  std::ifstream stream(path, std::ios::binary);
  if (!stream)
    throw std::runtime_error("Cannot read session candidate: " + path.string());
  if (stream.peek() == 0xef) {
    char bom[3]{};
    stream.read(bom, 3);
    if (std::string(bom, 3) != "\xef\xbb\xbf")
      return false;
  }
  stream >> std::ws;
  return stream.peek() == '{';
}
bool session_manifest(const Json &j) {
  return j.is_object() && j.value("format", std::string{}) == "libanima.viewer" &&
         j.value("version", 0) == 1 && j.contains("layers") && j.at("layers").is_array() &&
         j.contains("objects") && j.at("objects").is_array();
}
bool archive_resource(const std::filesystem::path &p) {
  if (p.empty() || p.has_root_path() || p.generic_string().find('\\') != std::string::npos ||
      p.generic_string().find(':') != std::string::npos)
    return false;
  return std::none_of(p.begin(), p.end(),
                      [](const auto &part) { return part == ".." || part == "." || part.empty(); });
}
} // namespace
void Viewer::save_session(const std::filesystem::path &path) const {
  if (detail::file_extension(path) != ".animasession") {
    const auto base = std::filesystem::absolute(path).parent_path();
    std::filesystem::create_directories(base);
    inspect_export_group(path, ExportGroup::ViewerSession, [&] {
      const auto status = std::filesystem::symlink_status(path);
      if (std::filesystem::exists(status)) {
        if (!std::filesystem::is_regular_file(status))
          throw std::invalid_argument("Session path is occupied");
        const auto old = read_json(path);
        if (!session_manifest(old))
          throw std::invalid_argument("An unrelated document occupies the session path");
      }
      save_session_files(path, false);
    });
    return;
  }
  detail::ScratchDirectory directory(std::filesystem::temp_directory_path());
  save_session_files(directory.path() / "session.json", true);
  std::map<std::string, detail::Bytes> entries;
  std::size_t remaining = ArrayReadOptions{}.max_bytes;
  for (const auto &entry : std::filesystem::recursive_directory_iterator(directory.path())) {
    if (!entry.is_regular_file())
      continue;
    auto bytes = detail::read_bytes(entry.path(), remaining);
    remaining -= bytes.size();
    entries.emplace(entry.path().lexically_relative(directory.path()).generic_string(),
                    std::move(bytes));
  }
  detail::StagedOutput file(path);
  detail::write_zip(file.path(), entries, false);
  if (std::filesystem::file_size(file.path()) > ArrayReadOptions{}.max_bytes)
    throw std::length_error("Session exceeds archive byte budget");
  inspect_export_group(path, ExportGroup::ViewerSession, [&] {
    const auto status = std::filesystem::symlink_status(path);
    if (std::filesystem::exists(status)) {
      if (!std::filesystem::is_regular_file(status))
        throw std::invalid_argument("Session path is occupied");
      bool owned;
      if (json_document(path))
        owned = session_manifest(read_json(path));
      else {
        const auto prior = detail::read_zip(path, {});
        const auto manifest = prior.find("session.json");
        owned = manifest != prior.end() && session_manifest(Json::parse(manifest->second));
      }
      if (!owned)
        throw std::invalid_argument("An unrelated file occupies the session path");
    }
    file.commit();
  });
}
void Viewer::save_session_files(const std::filesystem::path &path, bool embed_assets) const {
  const auto &s = *impl_;
  if (s.layers.size() > 1000 || s.objects.size() > 10000)
    throw std::invalid_argument("Session exceeds layer or object limits");
  auto base = std::filesystem::absolute(path).parent_path();
  std::filesystem::create_directories(base);
  detail::ScratchDirectory resources(base, path.stem().string() + "-data-");
  const auto &data = resources.path();
  auto asset = [&](const Character &c, const std::filesystem::path &reference,
                   const std::string &name) {
    if (!reference.empty()) {
      const auto p = std::filesystem::weakly_canonical(std::filesystem::absolute(reference));
      const auto marker = p.parent_path() / ".libanima-session.json";
      const bool extracted =
          s.session_resources && archive_resource(p.lexically_relative(
                                     std::filesystem::canonical(s.session_resources->path())));
      bool generated = false;
      if (detail::file_extension(p) == ".glb" && std::filesystem::is_regular_file(marker)) {
        const auto manifest = read_json(marker);
        generated = manifest.is_object() &&
                    manifest.value("format", std::string{}) == "libanima.session_assets" &&
                    manifest.contains("files") &&
                    manifest.at("files").contains(p.filename().string());
      }
      if (extracted || generated) {
        const auto dest = data / (name + ".glb");
        std::filesystem::copy_file(p, dest);
        return std::filesystem::relative(dest, base).generic_string();
      }
    }
    if (!reference.empty() && !embed_assets) {
      const auto p = std::filesystem::absolute(reference);
      if (!std::filesystem::exists(p))
        throw std::runtime_error("Missing session asset: " + p.string());
      return p.generic_string();
    }
#ifdef ANIMA_VIEWER_GLTF
    auto p = data / (name + ".glb");
    save_gltf(p, c);
    return std::filesystem::relative(p, base).generic_string();
#else
    (void)c;
    (void)name;
    throw std::runtime_error("Set an asset reference or enable glTF to save mesh geometry");
    return std::string{};
#endif
  };
  Json j = {{"format", "libanima.viewer"},
            {"version", 1},
            {"time", s.time},
            {"overlay", s.overlay},
            {"view_layout", int(s.layout)},
            {"orientation_cube", s.orientation_cube},
            {"orthographic_cameras", Json::array()},
            {"playback", {{"speed", s.speed}, {"loop", s.loop}, {"follow", s.follow}}},
            {"camera",
             {{"center", vector(s.center)},
              {"distance", s.distance},
              {"yaw", s.yaw},
              {"pitch", s.pitch}}},
            {"display",
             {{"mesh", s.show_mesh},
              {"skeleton", s.show_skeleton},
              {"sticks", s.stick_figure},
              {"head", s.head},
              {"trails", s.trails},
              {"joint_trail", s.joint_trail},
              {"ghosts", s.ghosts},
              {"axes", s.axes},
              {"rest", s.rest},
              {"error_colors", s.error_colors},
              {"error_scale", s.error_scale},
              {"targets", s.show_targets}}},
            {"objects", Json::array()},
            {"layers", Json::array()}};
  j["scene_transform"] = encode(s.scene_transform);
  j["follow_target"] = {{"layer", s.follow_target.layer},
                        {"joint", s.follow_target.joint},
                        {"offset", vector(s.follow_target.offset)}};
  const auto &e = s.environment;
  j["environment"] = {{"sky_top", vector(e.sky_top)},
                      {"sky_bottom", vector(e.sky_bottom)},
                      {"grid_color", vector(e.grid_color)},
                      {"gradient", e.gradient},
                      {"grid", e.grid},
                      {"lighting", e.lighting},
                      {"shadows", e.shadows},
                      {"grid_spacing", e.grid_spacing},
                      {"grid_lines", e.grid_lines},
                      {"shadow_samples", e.shadow_samples},
                      {"shadow_mode", int(e.shadow_mode)},
                      {"shadow_resolution", e.shadow_resolution},
                      {"shadow_bias", e.shadow_bias},
                      {"shadow_opacity", e.shadow_opacity},
                      {"shadow_softness", e.shadow_softness},
                      {"ambient", e.ambient},
                      {"key", e.key},
                      {"fill", e.fill},
                      {"light_direction", vector(e.light_direction)}};
  for (const auto &c : s.ortho_cameras)
    j["orthographic_cameras"].push_back({{"center",vector(c.center)},{"distance",c.distance}});
  for (std::size_t i = 0; i < s.objects.size(); ++i) {
    const auto &o = s.objects[i];
    j["objects"].push_back(
        {{"asset",
          o.plane ? std::string{} : asset(o.character, o.asset, "object-" + std::to_string(i))},
         {"label", o.label},
         {"placement", encode(o.placement)},
         {"visible", o.visible},
         {"plane", o.plane}});
  }
  for (std::size_t i = 0; i < s.layers.size(); ++i) {
    const auto &l = s.layers[i];
    auto name = "layer-" + std::to_string(i);
    auto save = [&](const SampledMotion &m, const std::string &suffix) {
      MotionAsset a;
      a.id = l.imported_id.value_or(l.label);
      a.metadata = l.asset_metadata;
      a.motion = m;
      auto p = data / (name + suffix + ".anima");
      save_motion(p, a);
      return std::filesystem::relative(p, base).generic_string();
    };
    ContactSchedule targets;
    targets.skeleton = l.motion.skeleton;
    targets.start = l.motion.start;
    targets.end = l.motion.end();
    std::vector<int> bindings;
    for (const auto &t : l.targets) {
      Attachment a;
      a.begin = t.begin;
      a.end = t.end;
      a.local_target = t.target;
      targets.start = std::min(targets.start, a.begin);
      targets.end = std::max(targets.end, a.end);
      targets.attachments.push_back(a);
      bindings.push_back(t.object);
    }
    Json row = {{"label", l.label},
                {"motion", save(l.motion, "")},
                {"original", save(l.original, "-original")},
                {"color", vector(l.color)},
                {"skinning", l.skinning},
                {"backend", l.backend},
                {"head_joint", l.head_joint},
                {"skeleton_visible", l.show_skeleton},
                {"targets", encode(targets)},
                {"bindings", bindings},
                {"asset", l.character ? asset(*l.character, l.asset, name) : ""}};
    if (l.projected_bvh && !l.asset.empty())
      row["bvh_projection_source"] = l.asset.generic_string();
    if (l.keys)
      row["keys"] = keyed(*l.keys);
    if (l.contacts)
      row["contacts"] = encode(*l.contacts);
    if (l.schedule)
      row["schedule"] = encode(*l.schedule);
    row["intermediates"] = Json::array();
    for (std::size_t n = 0; n < l.intermediates.size(); ++n) {
      const auto &step = l.intermediates[n];
      ContactSchedule ts;
      ts.skeleton = step.motion.skeleton;
      ts.start = step.motion.start;
      ts.end = step.motion.end();
      Json bindings = Json::array();
      for (const auto &t : step.targets) {
        Attachment a;
        a.local_target = t.target;
        a.begin = t.begin;
        a.end = t.end;
        ts.start = std::min(ts.start, a.begin);
        ts.end = std::max(ts.end, a.end);
        ts.attachments.push_back(a);
        bindings.push_back(t.object);
      }
      Json entry = {{"motion", save(step.motion, "-step-" + std::to_string(n))},
                    {"targets", encode(ts)},
                    {"bindings", bindings}};
      if (step.keys)
        entry["keys"] = keyed(*step.keys);
      if (step.contacts)
        entry["contacts"] = encode(*step.contacts);
      if (step.schedule)
        entry["schedule"] = encode(*step.schedule);
      row["intermediates"].push_back(entry);
    }
    j["layers"].push_back(row);
  }
  if (s.mapping) {
    const auto &m = *s.mapping;
    Transform alignment;
    alignment.rotation = m.options.world_alignment;
    ContactSchedule limits;
    limits.skeleton = s.layers.at(m.target).motion.skeleton;
    limits.limits = m.options.limits;
    j["mapping"] = {{"source", m.source},
                    {"target", m.target},
                    {"map", encode(m.map)},
                    {"root_scale", m.options.root_scale},
                    {"source_root", m.options.source_root},
                    {"target_root", m.options.target_root},
                    {"alignment", encode(alignment)},
                    {"limits", encode(limits)},
                    {"profile", encode(mapping_profile())}};
  }
  if (!embed_assets) {
    // Immutable generations can be shared by saved/copy-pasted manifests. Reuse matching
    // data even when only the camera, labels, or playback settings have changed.
    const auto owner = path.filename().string();
    const Json manifest = session_files(data, owner);
    for (const auto &entry : std::filesystem::directory_iterator(base)) {
      const auto candidate = entry.path();
      if (candidate == data || entry.is_symlink() || !entry.is_directory())
        continue;
      if (!owns_generation(candidate, owner, manifest))
        continue;
      if (!equal_session_files(data, candidate, manifest))
        continue;
      auto rebind = [&](Json &value) {
        if (!value.is_string())
          return;
        const auto name = std::filesystem::u8path(value.get<std::string>());
        if (name.parent_path() == data.filename() &&
            manifest.at("files").contains(name.filename().string()))
          value = (candidate.filename() / name.filename()).generic_string();
      };
      // Rebind resource paths only. Labels, events, and application metadata are literal strings.
      for (auto &layer : j["layers"]) {
        for (auto field : {"motion", "original", "asset"})
          rebind(layer[field]);
        for (auto &step : layer["intermediates"])
          rebind(step["motion"]);
      }
      for (auto &object : j["objects"])
        rebind(object["asset"]);
      write_json(path, j);
      return;
    }
    write_json(data / ".libanima-session.json", manifest);
  }
  write_json(path, j);
  resources.release();
}
std::size_t Viewer::prune_session_assets(const std::filesystem::path &path,
                                         const std::vector<std::filesystem::path> &external) {
  const auto main = std::filesystem::canonical(path), base = main.parent_path();
  std::size_t removed = 0;
  inspect_export_group(main, ExportGroup::ViewerSession, [&] {
    std::set<std::filesystem::path> retained;
    auto inspect = [&](const std::filesystem::path &file, bool required) {
      Json doc;
      try {
        doc = read_json(file);
      } catch (const Json::parse_error &) {
        if (required)
          throw;
        const auto bytes = detail::read_bytes(file, ArrayReadOptions{}.max_bytes);
        const std::string format = "libanima.viewer";
        if (std::search(bytes.begin(), bytes.end(), format.begin(), format.end()) != bytes.end())
          throw;
        return;
      }
      if (!doc.is_object() || !doc.contains("format") || doc.at("format") != "libanima.viewer") {
        if (required)
          throw std::invalid_argument("Expected a viewer session");
        return;
      }
      auto keep = [&](const Json &name) {
        if (!name.is_string() || name.get_ref<const std::string &>().empty())
          return;
        retained.insert(
            std::filesystem::weakly_canonical(file.parent_path() / name.get<std::string>())
                .parent_path());
      };
      for (const auto &layer : doc.at("layers")) {
        for (auto field : {"motion", "original", "asset"})
          if (layer.contains(field))
            keep(layer.at(field));
        for (const auto &step : layer.value("intermediates", Json::array()))
          keep(step.at("motion"));
      }
      for (const auto &object : doc.at("objects"))
        keep(object.at("asset"));
    };
    inspect(main, true);
    for (const auto &file : external)
      inspect(std::filesystem::absolute(file), true);
    for (const auto &entry : std::filesystem::directory_iterator(base)) {
      if (!entry.is_regular_file() || entry.path() == main)
        continue;
      if (json_document(entry.path()))
        inspect(entry.path(), false);
    }
    for (const auto &entry : std::filesystem::directory_iterator(base)) {
      if (entry.is_symlink() || !entry.is_directory() || retained.count(entry.path()) ||
          !owns_generation(entry.path(), main.filename().string(), nullptr))
        continue;
      const auto manifest = read_json(entry.path() / ".libanima-session.json");
      for (auto it = manifest.at("files").begin(); it != manifest.at("files").end(); ++it)
        std::filesystem::remove(entry.path() / it.key());
      std::filesystem::remove(entry.path() / ".libanima-session.json");
      if (std::filesystem::remove(entry.path()))
        ++removed;
    }
  });
  return removed;
}
void Viewer::load_session(const std::filesystem::path &path) {
  inspect_export_group(path, ExportGroup::ViewerSession, [&] {
    if (detail::file_extension(path) != ".animasession" || json_document(path)) {
      load_session_files(path,
                         false); // Also accept loose sessions written with old mixed-case names.
      return;
    }
    auto directory =
        std::make_shared<detail::ScratchDirectory>(std::filesystem::temp_directory_path());
    const auto files = detail::read_zip(path, {});
    for (const auto &entry : files) {
      const std::filesystem::path name = std::filesystem::u8path(entry.first);
      if (!archive_resource(name))
        throw std::invalid_argument("Invalid session archive member");
      const auto target = directory->path() / name;
      std::filesystem::create_directories(target.parent_path());
      detail::write_bytes(target, entry.second);
    }
    load_session_files(directory->path() / "session.json", true);
    impl_->session_resources = std::move(directory);
  });
}
void Viewer::load_session_files(const std::filesystem::path &path, bool local_resources) {
  auto j = read_json(path);
  auto base = std::filesystem::absolute(path).parent_path();
  if (!session_manifest(j))
    throw std::invalid_argument("Unsupported viewer session");
  if (j.at("layers").size() > 1000 || j.at("objects").size() > 10000)
    throw std::invalid_argument("Invalid session size");
  Viewer next;
  next.load_character = load_character;
  auto resource = [&](const std::string &name) {
    if (local_resources && !archive_resource(std::filesystem::u8path(name)))
      throw std::invalid_argument("Session refers outside its archive");
    return resolve(base, name);
  };
  auto load = [&](const std::filesystem::path &file) {
    return load_character ? load_character(file) : viewer_load_character(file);
  };
  for (const auto &o : j.at("objects")) {
    std::size_t n;
    if (o.value("plane", false)) {
      n = next.add_plane(1, 1, o.at("label"));
      next.set_object_placement(n, decode_transform(o.at("placement")));
    } else {
      auto p = resource(o.at("asset").get<std::string>());
      n = next.add_object(load(p.string()), o.at("label"), decode_transform(o.at("placement")), p);
    }
    next.impl_->objects[n].visible = o.at("visible");
  }
  for (const auto &r : j.at("layers")) {
    auto stored = load_motion(resource(r.at("motion")));
    auto m = std::move(stored.motion);
    std::size_t n;
    if (r.at("asset").get<std::string>().empty())
      n = next.add_motion(m, r.at("label"));
    else {
      auto p = resource(r.at("asset"));
      n = next.add_character(load(p.string()), m, r.at("label"));
      next.set_asset_reference(n, p);
    }
    auto &l = next.impl_->layers[n];
    if (r.contains("bvh_projection_source")) {
      l.asset = std::filesystem::u8path(r.at("bvh_projection_source").get<std::string>());
      l.projected_bvh = true;
    }
    l.imported_id = std::move(stored.id);
    l.asset_metadata = std::move(stored.metadata);
    if (r.contains("keys"))
      l.keys = keyed(r.at("keys"), m.skeleton);
    l.original = load_motion(resource(r.at("original"))).motion;
    if (!compatible(*m.skeleton, *l.original.skeleton))
      throw std::invalid_argument("Original skeleton mismatch");
    next.set_color(n, vector3(r.at("color")));
    int skinning = r.at("skinning"), backend = r.at("backend");
    if (skinning < 0 || skinning > 1 || backend < 0 || backend > int(SkinningBackend::Automatic))
      throw std::invalid_argument("Invalid deformation mode");
    next.set_deformation(n, SkinningMethod(skinning), SkinningBackend(backend));
    next.set_head_joint(n, r.at("head_joint"));
    next.set_skeleton_visible(n, r.value("skeleton_visible", true));
    auto schedule = decode_schedule(r.at("targets"));
    if (!compatible(*m.skeleton, *schedule.skeleton))
      throw std::invalid_argument("Target skeleton mismatch");
    auto bindings = r.at("bindings").get<std::vector<int>>();
    if (bindings.size() != schedule.attachments.size())
      throw std::invalid_argument("Target binding count mismatch");
    std::vector<ViewerTarget> targets;
    for (std::size_t i = 0; i < bindings.size(); ++i) {
      const auto &a = schedule.attachments[i];
      targets.push_back({a.local_target, bindings[i], a.begin, a.end});
    }
    next.set_targets(n, targets);
    if (r.contains("contacts"))
      next.set_contacts(n, decode_contacts(r.at("contacts")));
    if (r.contains("schedule"))
      next.set_schedule(n, decode_schedule(r.at("schedule")));
    if (r.at("intermediates").size() > 8)
      throw std::invalid_argument("Too many intermediate snapshots");
    for (const auto &p : r.at("intermediates")) {
      auto intermediate = load_motion(resource(p.at("motion"))).motion;
      if (!compatible(*m.skeleton, *intermediate.skeleton))
        throw std::invalid_argument("Intermediate skeleton mismatch");
      Impl::Snapshot step;
      step.motion = std::move(intermediate);
      if (p.contains("keys"))
        step.keys = keyed(p.at("keys"), step.motion.skeleton);
      if (p.contains("contacts"))
        step.contacts = decode_contacts(p.at("contacts"));
      if (p.contains("schedule"))
        step.schedule = decode_schedule(p.at("schedule"));
      if ((step.contacts && !compatible(*m.skeleton, *step.contacts->skeleton)) ||
          (step.schedule && !compatible(*m.skeleton, *step.schedule->skeleton)))
        throw std::invalid_argument("Intermediate annotation skeleton mismatch");
      const auto ts = decode_schedule(p.at("targets"));
      if (!compatible(*m.skeleton, *ts.skeleton))
        throw std::invalid_argument("Intermediate target skeleton mismatch");
      const auto bindings = p.at("bindings").get<std::vector<int>>();
      if (bindings.size() != ts.attachments.size())
        throw std::invalid_argument("Invalid snapshot bindings");
      for (std::size_t k = 0; k < bindings.size(); ++k) {
        if (bindings[k] < -1 || bindings[k] >= int(next.object_count()))
          throw std::invalid_argument("Invalid snapshot object");
        const auto &a = ts.attachments[k];
        step.targets.push_back({a.local_target, bindings[k], a.begin, a.end});
      }
      l.intermediates.push_back(std::move(step));
    }
  }
  auto &s = *next.impl_;
  next.set_layout(ViewerLayout(j.value("view_layout",0)));
  next.set_orientation_cube_visible(j.value("orientation_cube",true));
  if (j.contains("orthographic_cameras")) {
    const auto &cameras = j.at("orthographic_cameras");
    if (cameras.size() != 3) throw std::invalid_argument("Expected three orthographic cameras");
    for (int i=0;i<3;++i) {
      ViewerCamera c;
      c.center=vector3(cameras.at(i).at("center")); c.distance=cameras.at(i).at("distance");
      next.set_view_camera(ViewerView(i+1),c);
    }
  }
  const auto &camera = j.at("camera");
  s.center = vector3(camera.at("center"));
  s.distance = camera.at("distance");
  s.yaw = camera.at("yaw");
  s.pitch = camera.at("pitch");
  if (!std::isfinite(s.distance) || s.distance <= 0 || !std::isfinite(s.yaw) ||
      !std::isfinite(s.pitch) || std::abs(s.pitch) > float(std::acos(-1.) / 2))
    throw std::invalid_argument("Invalid camera");
  next.set_time(j.at("time"));
  s.overlay = j.at("overlay");
  s.playing = false;
  if (j.contains("playback")) {
    const auto &p = j.at("playback");
    s.speed = p.at("speed");
    s.loop = p.at("loop");
    s.follow = p.at("follow");
    if (!std::isfinite(s.speed) || s.speed <= 0)
      throw std::invalid_argument("Invalid playback speed");
  }
  const auto &d = j.at("display");
  s.show_mesh = d.at("mesh");
  s.show_skeleton = d.at("skeleton");
  s.stick_figure = d.at("sticks");
  s.head = d.at("head");
  s.trails = d.at("trails");
  s.joint_trail = d.at("joint_trail");
  s.ghosts = d.at("ghosts");
  s.axes = d.at("axes");
  s.rest = d.at("rest");
  s.error_colors = d.at("error_colors");
  s.error_scale = d.at("error_scale");
  s.show_targets = d.at("targets");
  if (!std::isfinite(s.error_scale) || s.error_scale <= 0)
    throw std::invalid_argument("Invalid error color scale");
  if (j.contains("mapping")) {
    const auto &r = j.at("mapping");
    ViewerMapping m;
    m.source = r.at("source");
    m.target = r.at("target");
    if (r.contains("profile"))
      next.set_mapping_profile(m.source, m.target, decode_retarget_profile(r.at("profile")));
    else {
      m.map = decode_skeleton_map(r.at("map"));
      m.options.root_scale = r.at("root_scale");
      m.options.source_root = r.at("source_root");
      m.options.target_root = r.at("target_root");
      m.options.world_alignment = decode_transform(r.at("alignment")).rotation;
      m.options.limits = decode_schedule(r.at("limits")).limits;
      next.set_mapping(m);
    }
    s.mapping_source = int(m.source);
    s.mapping_target = int(m.target);
    s.mapping_ankles.clear();
    for (const auto &foot : s.mapping->feet)
      s.mapping_ankles.push_back(foot.chain[2]);
  }
  if (j.contains("scene_transform"))
    next.set_scene_transform(decode_transform(j.at("scene_transform")));
  if (j.contains("follow_target") && !s.layers.empty()) {
    const auto &f = j.at("follow_target");
    next.set_follow_target(
        {f.at("layer").get<std::size_t>(), f.at("joint").get<int>(), vector3(f.at("offset"))});
  }
  if (j.contains("environment")) {
    const auto &d = j.at("environment");
    ViewerEnvironment e;
    e.sky_top = vector3(d.at("sky_top"));
    e.sky_bottom = vector3(d.at("sky_bottom"));
    e.grid_color = vector3(d.at("grid_color"));
    e.gradient = d.at("gradient");
    e.grid = d.at("grid");
    e.lighting = d.at("lighting");
    e.shadows = d.at("shadows");
    e.grid_spacing = d.at("grid_spacing");
    e.grid_lines = d.at("grid_lines");
    e.shadow_samples = d.at("shadow_samples");
    e.shadow_mode = ViewerShadowMode(d.value("shadow_mode", 0));
    e.shadow_resolution = d.value("shadow_resolution", 2048);
    e.shadow_bias = d.value("shadow_bias", .0002f);
    e.shadow_opacity = d.at("shadow_opacity");
    e.shadow_softness = d.at("shadow_softness");
    e.ambient = d.at("ambient");
    e.key = d.at("key");
    e.fill = d.at("fill");
    e.light_direction = vector3(d.at("light_direction"));
    next.set_environment(e);
  }
  // Keep the existing Impl address valid if loading from an active controls callback.
  *impl_ = std::move(*next.impl_);
}
} // namespace anima
