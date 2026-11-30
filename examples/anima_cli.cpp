// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include "../src/file_edit.h"
#include "../src/feature_output.h"
#include "../src/file_set.h"
#include "../src/file_signature.h"
#include "../src/import_settings.h"
#include <anima/anima.h>
#include <anima/asset_io.h>
#include <anima/export_group.h>
#include <anima/io.h>
#include <anima/motion_input_io.h>
#include <anima/workflow.h>
#ifdef ANIMA_CLI_GLTF
#include <anima/gltf.h>
#endif
#ifdef ANIMA_CLI_FBX
#include <anima/fbx.h>
#endif
#include <iostream>
#include <string_view>
using namespace anima;
namespace {
std::string extension(const std::filesystem::path &p) {
  auto s=p.extension().string();
  for(auto &c:s)c=char(std::tolower(static_cast<unsigned char>(c)));
  return s;
}
struct Loaded {
  MotionAsset asset;
  std::optional<Character> character;
  std::size_t selected_clip = 0;
  std::vector<std::filesystem::path> resources;
  std::filesystem::path source;
  std::string source_animation_path, source_skeleton_path;
};
std::filesystem::path relative(const std::filesystem::path &base, const std::string &name) {
  std::filesystem::path p = name;
  return p.is_relative() ? base / p : p;
}
Loaded load(const std::filesystem::path &path, const Json &config) {
  const auto options = detail::import_settings(path, config);
  auto imported = load_asset(path, options);
  for (const auto &warning : imported.warnings) std::cerr << warning << '\n';
  return {std::move(imported.motion),
          std::move(imported.character),
          imported.selected_clip,
          std::move(imported.resources),
          imported.source,
          imported.source_animation_path,
          imported.source_skeleton_path};
}
void save(const std::filesystem::path &path, const Loaded &value, const Json &config,
          bool preserve_character = false) {
  const auto ext = extension(path);
  auto character = [&] {
    auto c = character_for_export(value.character.value_or(Character{}), value.asset,
                                  value.selected_clip, preserve_character,
                                  config.value("single_clip", false));
    c.name = value.asset.id;
    return c;
  };
  if (ext == ".bvh" || ext == ".anima") {
    bool paired =
        ext == ".bvh" && (bvh_has_companion(path) ||
                          config.value("write_bvh_companion", bool(value.asset.contacts)));
    if (ext == ".bvh" && !paired) {
      if (value.asset.contacts)
        std::cerr
            << "Plain BVH omits contact annotations. Enable write_bvh_companion to retain them.\n";
      save_bvh(path, value.asset.motion);
    } else if (preserve_character && value.character && !value.character->clips.empty()) {
      auto c = character_for_export(*value.character, value.asset, value.selected_clip, true, true);
      if (paired)
        save_bvh_exchange(path, value.asset, c.clips.front());
      else
        save_motion(path, value.asset, c.clips.front());
    } else if (paired)
      save_bvh_exchange(path, value.asset);
    else
      save_motion(path, value.asset);
  }
#ifdef ANIMA_CLI_GLTF
  else if (ext == ".gltf" || ext == ".glb") {
    const auto c = character();
    const bool in_place =
        std::filesystem::exists(path) && std::filesystem::equivalent(path, value.source);
    auto report =
        in_place ? replace_gltf_animation(path, c, value.selected_clip) : save_gltf(path, c);
    for (const auto &w : report.warnings)
      std::cerr << w << '\n';
  }
#endif
#ifdef ANIMA_CLI_FBX
  else if (ext == ".fbx") {
    const auto c = character();
    if (std::filesystem::exists(path) && std::filesystem::equivalent(path, value.source) &&
        !fbx_character_export_matches(path, FbxOptions{}.max_file_bytes)) {
      double speed = 1;
      if (!preserve_character || value.asset.contacts || config.contains("annotations"))
        throw std::invalid_argument(
            "This scene edit needs a separate destination or a source-curve edit");
      for (const auto &op : config.value("operations", Json::array())) {
        if (op.at("operation") != "retime")
          throw std::invalid_argument(
              "Use fbx-edit for source-space curve values or a new file for this operation");
        speed *= op.at("speed").get<double>();
      }
      retime_fbx_animation(path, value.selected_clip, speed);
      return;
    }
    const auto report = save_fbx(path, c);
    for (const auto &warning : report.warnings)
      std::cerr << warning << '\n';
  }
#endif
#ifdef ANIMA_CLI_USD
  else if (ext == ".usd" || ext == ".usda" || ext == ".usdc" || ext == ".usdz") {
    const auto c = character();
    if (std::filesystem::exists(path) && std::filesystem::equivalent(path, value.source)) {
      double speed = 1;
      bool clock_only = preserve_character;
      for (const auto &op : config.value("operations", Json::array())) {
        if (op.at("operation") == "retime")
          speed *= op.at("speed").get<double>();
        else if (op.at("operation") != "contacts")
          clock_only = false;
      }
      const auto at = c.clip_contact_annotations.find(value.selected_clip);
      UsdOptions selection;
      selection.skeleton_path = value.source_skeleton_path;
      selection.fps = 1 / value.asset.motion.interval;
      if (clock_only)
        retime_usd_animation(path, value.source_animation_path, speed,
                             c.clips.at(value.selected_clip),
                             at == c.clip_contact_annotations.end() ? "" : at->second, selection);
      else
        replace_usd_animation(path, value.source_animation_path, c, value.selected_clip,
                              selection.fps, selection.skeleton_path);
      return;
    }
    const auto report = save_usd(path, c);
    for (const auto &warning : report.warnings)
      std::cerr << warning << '\n';
  }
#endif
  else
    throw std::invalid_argument("Unsupported output extension or adapter disabled: " + ext);
}
struct TakeOperation {
  std::string name;
  std::function<void(ImportedAsset &)> apply;
  DerivedContactPolicy contacts = DerivedContactPolicy::Preserve;
};
std::vector<TakeOperation> take_operations(const Json &config, const std::filesystem::path &base) {
  std::vector<TakeOperation> operations;
  for (const auto &op : config.value("operations", Json::array())) {
    TakeOperation stage;
    stage.name = op.at("operation").get<std::string>();
    if (stage.name == "retime") {
      const auto speed = op.at("speed").get<double>();
      stage.apply = [speed](auto &a) { a = retime(std::move(a), speed); };
    } else if (stage.name == "reverse")
      stage.apply = [](auto &a) { a = reverse(std::move(a)); };
    else if (stage.name == "crop") {
      auto first = detail::size_value(op.at("first")), last = detail::size_value(op.at("last"));
      stage.apply = [first, last](auto &a) { a = crop(std::move(a), first, last); };
    } else if (stage.name == "repeat") {
      auto count = detail::size_value(op.at("count"));
      stage.apply = [count](auto &a) { a = repeat(std::move(a), count); };
    } else if (stage.name == "smooth") {
      auto radius = op.at("radius").get<int>();
      stage.apply = [radius](auto &a) { a = smooth(std::move(a), radius); };
      if (radius)
        stage.contacts = DerivedContactPolicy::Invalidate;
    } else if (stage.name == "loop") {
      auto frames = detail::size_value(op.at("frames"));
      stage.apply = [frames](auto &a) { a = make_loop(std::move(a), frames); };
      stage.contacts = DerivedContactPolicy::Invalidate;
    } else if (stage.name == "resample") {
      double fps = op.at("fps");
      stage.apply = [fps](auto &a) { a = resample(std::move(a), fps); };
    } else if (stage.name == "warp") {
      auto map = load_time_map(relative(base, op.at("mapping").get<std::string>()));
      stage.apply = [map = std::move(map), op](auto &a) {
        auto fps = op.value("fps", 1 / a.motion.motion.interval);
        a = time_warp(std::move(a), map, fps);
      };
    } else if (stage.name == "contacts") {
      auto joints = op.at("joints").get<std::vector<int>>();
      ContactDetectionOptions options;
      options.ground_height = op.value("ground_height", 0.);
      options.max_height = op.value("max_height", .03);
      options.max_speed = op.value("max_speed", .08);
      options.min_duration = op.value("min_duration", .1);
      stage.apply = [joints = std::move(joints), options](auto &a) {
        a.motion.contacts = detect_contacts(a.motion.motion, joints, options);
      };
    } else
      throw std::invalid_argument("Unknown processing operation: " + stage.name);
    operations.push_back(std::move(stage));
  }
  return operations;
}
FeatureOptions feature_options(const Json &j) {
  FeatureOptions o;
  o.root = j.value("root", 0);
  o.joints = j.value("joints", std::vector<int>{});
  o.windows = j.value("windows", std::vector<double>{0});
  o.trajectory_times = j.value("trajectory_times", std::vector<double>{});
  o.positions = j.value("positions", true);
  o.velocities = j.value("velocities", true);
  o.orientations = j.value("orientations", false);
  o.contacts = j.value("contacts", false);
  o.root_features = j.value("root_features", true);
  o.root_relative = j.value("root_relative", true);
  return o;
}
} // namespace
int main(int argc, char **argv) {
  auto run = [&]() -> int {
#ifdef ANIMA_CLI_FBX
    if (argc >= 2 && std::string(argv[1]) == "fbx-curves") {
      if (argc < 3 || argc > 4)
        throw std::invalid_argument("Usage: anima fbx-curves INPUT [TAKE]");
      const auto curves = fbx_source_curves(argv[2], argc == 4 ? std::stoull(argv[3]) : 0);
      Json rows = Json::array();
      for (const auto &c : curves)
        rows.push_back({{"id", c.id},
                        {"node", c.node},
                        {"property", c.property},
                        {"component", c.component},
                        {"times", c.times},
                        {"values", c.values}});
      std::cout << rows.dump(2) << '\n';
      return 0;
    }
    if (argc >= 2 && std::string(argv[1]) == "fbx-edit") {
      if (argc != 4)
        throw std::invalid_argument("Usage: anima fbx-edit INPUT EDITS.json");
      detail::protect_inputs({std::filesystem::weakly_canonical(argv[3])}, argv[2]);
      const auto doc = read_json(argv[3]);
      std::vector<FbxCurveValues> edits;
      for (const auto &c : doc.at("curves"))
        edits.push_back({c.at("id"), c.at("values").get<std::vector<double>>()});
      if (doc.value("all_takes", false)) {
        if (doc.contains("take"))
          throw std::invalid_argument("Choose either one FBX take or all_takes");
        edit_fbx_curve_values(argv[2], edits);
      } else {
        edit_fbx_curve_values(argv[2], doc.value("take", std::size_t(0)), edits);
      }
      return 0;
    }
#endif
    if (argc >= 2 && std::string(argv[1]) == "workflow") {
      if (argc != 4) throw std::invalid_argument("Usage: anima workflow RECIPE.json OUTPUT_DIRECTORY");
      const std::filesystem::path path=argv[2], output=argv[3];
      Workflow workflow(decode_workflow(read_json(path)),builtin_workflow_operations(),path.parent_path());
      for(const auto &e:workflow.recipe().exports) {
        const auto export_path = std::filesystem::weakly_canonical(output/e.path);
        const auto recipe_path = std::filesystem::weakly_canonical(std::filesystem::absolute(path));
        detail::protect_inputs({recipe_path}, output / e.path);
        if (extension(e.path) == ".csv")
          detail::protect_inputs({recipe_path}, (output / e.path).string() + ".json");
        if (e.write_bvh_companion ||
            (extension(e.path) == ".bvh" && bvh_has_companion(output / e.path)))
          detail::protect_inputs({recipe_path}, (output / e.path).string() + ".anima");
        if(export_path == std::filesystem::weakly_canonical(path))
          throw std::invalid_argument("Export would overwrite its recipe");
        if(export_path == std::filesystem::weakly_canonical(output/"workflow-run.json"))
          throw std::invalid_argument("workflow-run.json is reserved for the execution report");
      }
      const auto report_path=std::filesystem::weakly_canonical(output/"workflow-run.json");
      detail::protect_inputs({std::filesystem::weakly_canonical(std::filesystem::absolute(path))},
                             output / "workflow-run.json");
      if(report_path==std::filesystem::weakly_canonical(path))throw std::invalid_argument("Report would overwrite its recipe");
      auto run = export_workflow(workflow, output, true);
      std::cout << run.outputs.size() << " workflow outputs written\n";return 0;
    }
    if (argc < 3) {
      std::cout
          << "Usage: anima inspect|validate INPUT [CONFIG.json]\n       anima "
             "convert|compress|snapshot|render|simulate|face|plugin|analog INPUT OUTPUT "
             "[CONFIG.json]\n       anima process|retarget|features|evaluate INPUT OUTPUT "
             "CONFIG.json\n       anima batch MANIFEST.json OUTPUT_DIRECTORY CONFIG.json\nPaths "
             "inside CONFIG.json and manifests resolve relative to their files.\n"
             "       anima workflow RECIPE.json OUTPUT_DIRECTORY\n";
#ifdef ANIMA_CLI_FBX
      std::cout << "       anima fbx-curves INPUT [TAKE]\n"
                   "       anima fbx-edit INPUT EDITS.json\n";
#endif
      const std::string_view option = argc == 2 ? argv[1] : "";
      return option == "--help" || option == "-h" || option == "help" ? 0 : 2;
    }
    const std::string command = argv[1];
    const bool inspect = command == "inspect" || command == "validate";
    if (inspect ? (argc < 3 || argc > 4) : (argc < 4 || argc > 5))
      throw std::invalid_argument("Wrong argument count; run anima for usage");
    const std::filesystem::path input = argv[2],
                                output = inspect ? std::filesystem::path{} : argv[3],
                                config_path = argc == (inspect ? 4 : 5) ? argv[argc - 1] : "";
    auto config = config_path.empty() ? Json::object() : read_json(config_path);
    const auto base = config_path.parent_path();
    if (!config.is_object())
      throw std::invalid_argument("Configuration must be an object");
    for (const char *key : {"asf", "texture_directory", "c3d_rig"})
      if (config.contains(key)) config[key] = relative(base, config.at(key).get<std::string>()).string();
    auto canonical = [](const std::filesystem::path &p) {
      return std::filesystem::weakly_canonical(std::filesystem::absolute(p));
    };
    std::set<std::filesystem::path> protected_files;
    if (!config_path.empty())
      protected_files.insert(canonical(config_path));
    if (!inspect && command != "batch")
      detail::protect_inputs(protected_files, output);
    if (command == "analog") {
      detail::protect_inputs({canonical(input)}, output);
      if (extension(input) != ".c3d" || extension(output) != ".csv")
        throw std::invalid_argument("Analog export requires C3D input and CSV output");
      detail::StagedOutput staged(output);
      std::ofstream csv(staged.path());
      csv.exceptions(std::ios::failbit | std::ios::badbit);
      csv << std::setprecision(std::numeric_limits<double>::max_digits10);
      visit_c3d(input, [&](const C3dInfo &info, std::size_t i, const C3dFrame &frame) {
        if (info.analog_labels.empty())
          throw std::invalid_argument("Capture has no analog channels");
        if (!i) {
          csv << "time_seconds";
          for (std::size_t c = 0; c < info.analog_labels.size(); ++c) {
            auto label = info.analog_labels[c];
            if (!info.analog_units[c].empty())
              label += " [" + info.analog_units[c] + "]";
            csv << ',' << '"';
            for (char ch : label) {
              if (ch == '"')
                csv << '"';
              csv << ch;
            }
            csv << '"';
          }
          csv << '\n';
        }
        for (Eigen::Index k = 0; k < frame.analog.rows(); ++k) {
          csv << (double(info.first_frame ? info.first_frame - 1 : 0) + i) * info.interval +
                     k / info.analog_rate;
          for (Eigen::Index c = 0; c < frame.analog.cols(); ++c)
            csv << ',' << frame.analog(k, c);
          csv << '\n';
        }
      });
      csv.close();
      staged.commit();
      return 0;
    }
    if (command == "batch") {
      auto manifest = resolve_paths(decode_manifest(read_json(input)), input.parent_path());
      std::set<std::filesystem::path> sources;
      auto protect = [&](const std::filesystem::path &path) {
        if (!path.empty())
          sources.insert(std::filesystem::weakly_canonical(std::filesystem::absolute(path)));
      };
      protect(input);
      protect(config_path);
      for (const auto &e : manifest.entries) {
        protect(e.motion);
        protect(e.skeleton);
        protect(e.annotations);
        protect(e.asset);
        if (config.value("bvh_companion", false) && extension(e.motion) == ".bvh")
          protect(e.motion.string() + ".anima");
      }
      for (const char *key : {"asf", "c3d_rig"})
        if (config.contains(key))
          protect(config.at(key).get<std::string>());
      for (const auto &op : config.value("operations", Json::array()))
        if (op.contains("mapping"))
          protect(relative(base, op.at("mapping").get<std::string>()));
      std::map<std::string, MotionClip> authored;
      AssetLoaderT<double> loader = [&](const DatasetEntry &e) {
        auto entry_config = config;
        if (extension(e.motion) == ".amc" && !e.skeleton.empty())
          entry_config["asf"] = e.skeleton.string();
        for (const auto &p :
             asset_dependencies(e.motion, detail::import_settings(e.motion, entry_config)))
          protect(p);
        auto loaded = load(e.motion, entry_config);
        for (const auto &p : loaded.resources)
          protect(p);
        auto a = std::move(loaded.asset);
        auto &key = authored[e.id];
        if (loaded.character && !loaded.character->clips.empty())
          key = std::move(loaded.character->clips.at(loaded.selected_clip));
        else
          key = to_clip(a.motion);
        if (!e.annotations.empty())
          a.contacts = decode_contacts(read_json(e.annotations));
        return a;
      };
      std::vector<ProcessingStage> stages;
      for (const auto &op : take_operations(config, base)) {
        ProcessingStage stage;
        stage.name = op.name;
        stage.contacts = op.contacts;
        stage.operation = [&authored, operation = op.apply](MotionAsset &asset) {
          auto &key = authored.at(asset.id);
          ImportedAsset take;
          take.motion = std::move(asset);
          take.character.skeleton = key.skeleton;
          take.character.clips.push_back(std::move(key));
          operation(take);
          key = std::move(take.character.clips.at(0));
          asset = std::move(take.motion);
        };
        stages.push_back(std::move(stage));
      }
      auto result =
          process_dataset<double>(manifest, loader, stages, {},
                                  {{"configuration", config.dump()}, {"manifest", input.string()}});
      std::filesystem::create_directories(output);
      inspect_export_group(output, ExportGroup::Batch, [&] {
        const auto report = output / "results.json";
        detail::protect_inputs(sources, report);
        std::map<std::string, std::string> prior;
        std::set<std::string> reserved, current, legacy;
        if (std::filesystem::is_symlink(report))
          throw std::invalid_argument("Batch report must be a regular file");
        if (std::filesystem::exists(report)) {
          const auto old = read_json(report);
          if (!old.contains("inputs") || !old.contains("failures") || !old.at("outputs").is_array())
            throw std::runtime_error("Existing results.json is not a batch report");
          for (const auto &entry : old.at("outputs")) {
            const std::string name = entry.at("file"), id = entry.at("id");
            if (name.size() < 14 || name.compare(0, 7, "motion-") != 0 ||
                name.substr(name.size() - 6) != ".anima" ||
                name.substr(7, name.size() - 13).find_first_not_of("0123456789") !=
                    std::string::npos ||
                !reserved.insert(name).second || !prior.emplace(id, name).second)
              throw std::runtime_error(
                  "Invalid filenames or duplicate entries in prior batch report");
            const auto path = output / name;
            detail::protect_inputs(sources, path);
            if (std::filesystem::is_symlink(path))
              throw std::invalid_argument("Batch output was replaced with a symlink: " +
                                          path.string());
            if (std::filesystem::exists(path)) {
              if (entry.contains("signature")) {
                if (entry.at("signature") != Json(detail::file_signature(path)))
                  throw std::runtime_error("Batch output was modified independently: " +
                                           path.string());
              } else {
                if (read_bundle(path).metadata.at("id") != id)
                  throw std::runtime_error("Existing motion differs from prior batch report");
                legacy.insert(name);
              }
            }
          }
        }
        detail::OutputSet files;
        Json summary = {{"inputs", result.input_ids}, {"filtered", result.filtered_ids},
                        {"configuration", config},    {"outputs", Json::array()},
                        {"failures", Json::array()},  {"warnings", Json::array()}};
        // Early reports identified owners but contained no byte fingerprint. Keep
        // their actual bytes when migrating so independent edits also survive.
        for (const auto &name : legacy) {
          const auto dir = output / "previous-batch";
          if (std::filesystem::is_symlink(dir))
            throw std::runtime_error("Unexpected batch archive symlink");
          std::filesystem::create_directories(dir);
          auto dest = dir / name;
          for (std::size_t i = 1; std::filesystem::exists(std::filesystem::symlink_status(dest));
               ++i)
            dest = dir / (std::to_string(i) + "-" + name);
          detail::protect_inputs(sources, dest);
          std::filesystem::copy_file(output / name, files.add(dest));
          summary["preserved_legacy_files"].push_back(
              dest.lexically_relative(output).generic_string());
        }
        std::size_t index = 0;
        for (const auto &motion : result.outputs) {
          std::string name;
          auto before = prior.find(motion.id);
          if (before != prior.end())
            name = before->second;
          else {
            do {
              name = "motion-" + std::to_string(index++) + ".anima";
            } while (reserved.count(name));
            detail::protect_inputs(sources, output / name);
            if (std::filesystem::exists(std::filesystem::symlink_status(output / name)))
              throw std::runtime_error("Batch destination already contains an unrelated file: " +
                                       name);
          }
          const auto staged = files.add(output / name);
          save_motion(staged, motion, authored.at(motion.id));
          current.insert(name);
          summary["outputs"].push_back(
              {{"id", motion.id}, {"file", name}, {"signature", detail::file_signature(staged)}});
        }
        for (const auto &name : reserved)
          if (!current.count(name) && std::filesystem::exists(output / name))
            files.retire(output / name);
        for (const auto &e : result.failures)
          summary["failures"].push_back({{"id", e.id}, {"stage", e.stage}, {"message", e.message}});
        for (const auto &e : result.warnings)
          summary["warnings"].push_back({{"id", e.id}, {"stage", e.stage}, {"message", e.message}});
        write_json(files.add(output / "results.json"), summary);
        files.commit(output / ".libanima-batch-lock");
      });
      std::cout << result.outputs.size() << " processed; " << result.failures.size() << " failed\n";
      return result.failures.empty() ? 0 : 1;
    }
    const bool in_place = !inspect && canonical(input) == canonical(output);
    if (in_place) {
      const auto ext=extension(input);
      const bool usd=ext==".usd" || ext==".usda" || ext==".usdc" || ext==".usdz";
      if (config.value("single_clip", false) || config.contains("geometry_time") ||
          (usd && (!config.value("usd_animations", std::vector<std::string>{}).empty() ||
                   !config.value("usd_skeleton", std::string{}).empty())))
        throw std::invalid_argument("A geometry snapshot or filtered USD scene needs a separate output path to preserve the source");
    }
    if (in_place && extension(input) == ".bvh" && bvh_has_companion(input))
      config["bvh_companion"] = true;
    auto loaded = load(input, config);
    if (!inspect) {
      // A primary motion edit may replace itself. Other input files and sidecars remain protected.
      for (const auto &p : loaded.resources) {
        if (in_place &&
            (canonical(p) == canonical(input) ||
             (extension(input) == ".bvh" && canonical(p) == canonical(input.string() + ".anima"))))
          continue;
        protected_files.insert(canonical(p));
      }
      if (!in_place || command == "features" || command == "evaluate" || command == "snapshot" ||
          command == "render")
        protected_files.insert(canonical(input));
      if (command == "simulate")
        for (const auto &entry : config.value("mesh_colliders", Json::array())) {
          const auto collider = relative(base, entry.at("path").get<std::string>());
          for (const auto &dependency : asset_dependencies(collider))
            protected_files.insert(canonical(dependency));
        }
      for (const char *key : {"annotations", "skeleton", "map", "reference", "schedule", "module"})
        if (config.contains(key) && config.at(key).is_string())
          protected_files.insert(canonical(relative(base, config.at(key).get<std::string>())));
      for (const auto &op : config.value("operations", Json::array()))
        if (op.contains("mapping"))
          protected_files.insert(canonical(relative(base, op.at("mapping").get<std::string>())));
      if (command == "evaluate" && config.contains("reference")) {
        const auto ref = relative(base, config.at("reference").get<std::string>());
        for (const auto &dependency : asset_dependencies(ref, detail::import_settings(ref, config)))
          protected_files.insert(canonical(dependency));
      }
      detail::protect_inputs(protected_files, output);
      if (extension(output) == ".bvh" &&
          (config.value("write_bvh_companion", false) || bvh_has_companion(output)))
        detail::protect_inputs(protected_files, output.string() + ".anima");
      if (command == "features" && extension(output) == ".csv")
        detail::protect_inputs(protected_files, output.string() + ".json");
    }
    if (config.contains("annotations"))
      loaded.asset.contacts =
          decode_contacts(read_json(relative(base, config.at("annotations").get<std::string>())));
    auto &m = loaded.asset.motion;
    const auto source_ext = extension(input);
    const bool scene = source_ext == ".gltf" || source_ext == ".glb" || source_ext == ".fbx" ||
                       source_ext == ".usd" || source_ext == ".usda" || source_ext == ".usdc" ||
                       source_ext == ".usdz";
    if (in_place && scene && (command == "convert" || command == "process") &&
        !config.contains("annotations") && config.value("operations", Json::array()).empty())
      return 0;
    if (inspect) {
      validate(m);
      if (loaded.asset.contacts) {
        validate(*loaded.asset.contacts);
        if (!compatible(*m.skeleton, *loaded.asset.contacts->skeleton))
          throw std::invalid_argument("Contact skeleton mismatch");
      }
      std::cout << "joints=" << m.skeleton->size() << " frames=" << m.frames()
                << " fps=" << 1 / m.interval << " start=" << m.start << " end=" << m.end()
                << " meshes=" << (loaded.character ? loaded.character->meshes.size() : 0) << '\n';
      return 0;
    }
#ifdef ANIMA_CLI_OBJ
    if (command == "snapshot" || (command == "convert" && extension(output) == ".obj")) {
      if (!loaded.character || extension(output) != ".obj")
        throw std::invalid_argument("OBJ snapshot needs a character and an .obj output");
      const double t = config.value("time", m.start);
      if (!std::isfinite(t) || t < m.start || t > m.end())
        throw std::out_of_range("Snapshot time outside clip");
      const auto report = save_obj(output, *loaded.character, sample(m, t), protected_files);
      for (const auto &warning : report.warnings)
        std::cerr << warning << '\n';
      return 0;
    }
#endif
    if (command == "render") {
      const double begin = config.value("time", m.start);
      if (!std::isfinite(begin) || begin < m.start || begin > m.end())
        throw std::invalid_argument("Render time outside motion");
      RenderOptions render;
      render.width = config.value("width", render.width);
      render.height = config.value("height", render.height);
      render.samples_per_axis = config.value("samples_per_axis", render.samples_per_axis);
      render.indirect_bounces = config.value("indirect_bounces", render.indirect_bounces);
      render.indirect_specular = config.value("indirect_specular", render.indirect_specular);
      render.indirect_samples = config.value("indirect_samples", render.indirect_samples);
      render.seed = config.value("seed", render.seed);
      auto vec = [&](const char *key) -> Eigen::Vector3d {
        auto a = config.at(key).get<std::array<double, 3>>();
        return {a[0], a[1], a[2]};
      };
      if (config.contains("background"))
        render.background = vec("background");
      if (config.contains("floor_color"))
        render.floor_color = vec("floor_color");
      if (config.contains("light_direction"))
        render.light_direction = vec("light_direction");
      if (config.contains("stick_color"))
        render.stick_color = vec("stick_color");
      if (config.contains("eye"))
        render.eye = vec("eye");
      if (config.contains("target"))
        render.target = vec("target");
      if (config.contains("floor_y"))
        render.floor_y = config.at("floor_y").get<double>();
      render.shadows = config.value("shadows", true);
      Character character = loaded.character.value_or(Character{});
      character.skeleton = m.skeleton;
      if (extension(output) == ".png")
        save_png(output, render_character(character, sample(m, begin), render));
      else if (extension(output) == ".apng") {
        const auto num = detail::size_value(config.value("delay_numerator", Json(1))),
                   den = detail::size_value(config.value("delay_denominator", Json(30)));
        const double end = config.value("end", m.end());
        if (!num || num > 65535 || !den || den > 65535 || !std::isfinite(end) || end < begin ||
            end > m.end())
          throw std::invalid_argument("Invalid APNG timing or range");
        const double steps = (end - begin) * double(den) / double(num);
        if (steps >= 2147483647.)
          throw std::length_error("APNG frame count exceeds format limit");
        if (!render.eye && !render.target) {
          Eigen::AlignedBox3d bounds;
          for (std::size_t f = 0; f < m.frames(); ++f) {
            const auto pose = sample(m, m.start + f * m.interval);
            if (character.meshes.empty())
              for (const auto &v : joint_positions(pose))
                bounds.extend(v);
            else
              for (const auto &mesh : character.meshes) {
                const auto v = deform_mesh(mesh, pose).positions;
                if (v.rows()) {
                  bounds.extend(v.colwise().minCoeff().transpose());
                  bounds.extend(v.colwise().maxCoeff().transpose());
                }
              }
          }
          if (!bounds.isEmpty()) {
            render.target = bounds.center();
            const double slope = std::tan(render.vertical_fov_degrees * std::acos(-1.) / 360.) *
                                 std::min(1., double(render.width) / render.height);
            render.eye = *render.target + render.view_direction.normalized() *
                                              std::max(.05, bounds.diagonal().norm() * .58) /
                                              std::sin(std::atan(slope));
          }
        }
        save_apng(output, std::size_t(std::floor(steps + 1e-10)) + 1, std::uint16_t(num),
                  std::uint16_t(den), [&](std::size_t f) {
                    return render_character(character, sample(m, begin + f * double(num) / den),
                                            render);
                  });
      } else
        throw std::invalid_argument("Use a PNG or APNG output for rendering");
      return 0;
    }
    if (command == "face") {
      auto weights = [&](const Json &j) {
        if (!j.is_object())
          throw std::invalid_argument("Expected facial weights by joint name");
        FacialWeights result;
        for (auto it = j.begin(); it != j.end(); ++it) {
          const int joint = m.skeleton->find_joint(it.key());
          if (joint < 0)
            throw std::invalid_argument("Unknown facial morph node: " + it.key());
          result[joint] = it.value().get<std::vector<double>>();
        }
        return result;
      };
      FacialWeights neutral =
          loaded.character ? facial_neutral(*loaded.character) : FacialWeights{};
      for (const auto &track : m.morph_weights)
        if (!neutral.count(track.first))
          neutral[track.first].resize(track.second.cols());
      if (config.contains("neutral"))
        for (auto &[j, v] : weights(config.at("neutral")))
          neutral[j] = std::move(v);
      const auto &expressions = config.at("poses");
      if (!expressions.is_object() || !config.at("cues").is_array())
        throw std::invalid_argument("Facial settings need a poses object and a cues array");
      FacialPoses poses;
      for (auto it = expressions.begin(); it != expressions.end(); ++it)
        poses[it.key()] = weights(it.value());
      std::vector<FacialCue> cues;
      for (const auto &cue : config.at("cues"))
        cues.push_back({cue.at("pose"), cue.at("begin"), cue.at("end"), cue.value("attack", .06),
                        cue.value("release", .08), cue.value("strength", 1.),
                        cue.value("group", std::string("speech"))});
      FacialPerformance performance(std::move(neutral), std::move(poses), std::move(cues));
      if (auto range = performance.cue_range();
          range && m.frames() > 1 && (range->first < m.start || range->second > m.end()))
        std::cerr << "Facial cues outside the body clip range are clipped at its endpoints.\n";
      loaded.asset.motion =
          performance.bake(m, detail::import_settings(input, config).max_decoded_transforms);
      save(output, loaded, config);
      return 0;
    }
    if (command == "plugin") {
      MotionPlugin plugin(relative(base, config.at("module").get<std::string>()));
      loaded.asset.motion = plugin.apply(m, config.value("parameters", Json::object()).dump());
      if (loaded.asset.contacts)
        loaded.asset.contacts->detection_valid = false;
      save(output, loaded, config);
      return 0;
    }
    if (command == "simulate") {
      DynamicsBakeOptions settings;
      if (config.contains("driven_joints")) {
        for (const auto &joint : config.at("driven_joints")) {
          if (joint.is_string())
            settings.driven_joints.push_back(m.skeleton->find_joint(joint.get<std::string>()));
          else
            settings.driven_joints.push_back(joint.get<int>());
        }
      }
      settings.bodies.total_mass = config.value("total_mass", settings.bodies.total_mass);
      settings.solver.substeps = config.value("substeps", settings.solver.substeps);
      settings.solver.iterations = config.value("iterations", settings.solver.iterations);
      settings.solver.friction = config.value("friction", settings.solver.friction);
      if (config.contains("floor_y"))
        settings.solver.planes.push_back(
            {Eigen::Vector3d::UnitY(), config.at("floor_y").get<double>()});
      for (const auto &entry : config.value("mesh_colliders", Json::array())) {
        auto collider = load(relative(base, entry.at("path").get<std::string>()), Json::object());
        if (!collider.character || collider.character->meshes.empty())
          throw std::invalid_argument("Collider file requires triangle geometry");
        DynamicsMesh mesh;
        mesh.surface = collision_surface(
            *collider.character, sample(collider.asset.motion, collider.asset.motion.start));
        for (auto [key, field] :
             {std::make_pair("offset", &mesh.offset), std::make_pair("velocity", &mesh.velocity)}) {
          if (entry.contains(key)) {
            auto v = entry.at(key).get<std::array<double, 3>>();
            *field = Eigen::Vector3d(v[0], v[1], v[2]);
          }
        }
        settings.solver.meshes.push_back(std::move(mesh));
      }
      settings.inherit_initial_velocity = config.value("inherit_initial_velocity", true);
      auto baked = bake_dynamics(m, settings);
      loaded.asset.motion = std::move(baked.motion);
      loaded.asset.contacts
          .reset(); // Observations of the source do not describe the simulated take.
      save(output, loaded, config);
      return 0;
    }
    if (command == "compress") {
      if (extension(output) != ".anima" && extension(output) != ".animmap")
        throw std::invalid_argument(
            "Use .anima for a packed archive or .animmap for mapped playback");
      CompressionOptions options;
      options.position_tolerance = config.value("position_tolerance", options.position_tolerance);
      options.angular_tolerance = config.value("angular_tolerance", options.angular_tolerance);
      options.scale_tolerance = config.value("scale_tolerance", options.scale_tolerance);
      options.morph_tolerance = config.value("morph_tolerance", options.morph_tolerance);
      if (extension(output) == ".animmap")
        save_mapped_motion(output, loaded.asset, options);
      else
        save_compressed_asset(output, loaded.asset, options);
      return 0;
    }
    if (command == "convert") {
      if (extension(output) == ".amc") {
        auto opts = detail::import_settings(input, config);
        const auto asf =
            config.contains("output_asf")
                ? relative(base, config.at("output_asf").get<std::string>())
                : acclaim_companion(input, opts.asf_path.empty() ? std::filesystem::path{}
                                                                 : opts.asf_path);
        auto paired_asf = output;
        paired_asf.replace_extension(".asf");
        if (canonical(asf) != canonical(paired_asf))
          detail::protect_inputs(protected_files, paired_asf);
        if (loaded.asset.contacts)
          throw std::invalid_argument("AMC cannot carry authored contacts");
        save_asf_amc(output, asf, m, opts.asf, config.value("output_fps", 0.));
      } else
        save(output, loaded, config, true);
      return 0;
    }
    if (command == "process") {
      ImportedAsset edited;
      edited.motion = std::move(loaded.asset);
      if (loaded.character)
        edited.character = std::move(*loaded.character);
      edited.selected_clip = loaded.selected_clip;
      for (const auto &stage : take_operations(config, base)) {
        stage.apply(edited);
        validate(edited.motion.motion);
        if (stage.contacts == DerivedContactPolicy::Invalidate && edited.motion.contacts)
          std::cerr << stage.name
                    << ": Contact estimates invalidated; recompute before using as observations\n";
      }
      loaded.asset = std::move(edited.motion);
      loaded.character = std::move(edited.character);
      save(output, loaded, config, true);
      return 0;
    }
    if (command == "retarget") {
      auto target =
          decode_skeleton(read_json(relative(base, config.at("skeleton").get<std::string>())));
      const auto mapping =
          config.contains("map")
              ? decode_skeleton_map(read_json(relative(base, config.at("map").get<std::string>())))
              : suggest_mapping(*m.skeleton, *target).map;
      RetargetOptions options;
      options.root_scale = config.value("root_scale", 1.);
      options.source_root = config.value("source_root", -1);
      options.target_root = config.value("target_root", -1);
      auto result = retarget(m, target, mapping, options);
      for (const auto &w : result.warnings)
        std::cerr << w << '\n';
      loaded.asset.motion = std::move(result.motion);
      loaded.asset.contacts.reset();
      if (!loaded.character || !compatible(*loaded.character->skeleton, *target)) {
        if (in_place && loaded.character &&
            (!loaded.character->meshes.empty() || loaded.character->clips.size() > 1))
          throw std::invalid_argument(
              "Retargeting to a different rig requires a new destination for this character");
        loaded.character.reset();
        loaded.selected_clip = 0;
      }
      save(output, loaded, config);
      return 0;
    }
    if (command == "features") {
      if (extension(output) != ".csv" && extension(output) != ".anima")
        throw std::invalid_argument("Feature output must be .csv or .anima");
      const auto options = feature_options(config);
      auto db =
          build_database<double>({loaded.asset}, options, config.value("stride", std::size_t(1)),
                                 config.value("fit_rows", std::vector<std::size_t>{}));
      if (extension(output) == ".csv") {
        detail::OutputSet files;
        write_features_csv(files.add(output), db);
        write_json(files.add(output.string() + ".json"), feature_metadata(db, config));
        inspect_export_group(output, ExportGroup::FeatureCsv, [&] {
          detail::protect_feature_sidecar(output.string() + ".json");
          files.commit(output.string() + ".libanima-lock");
        });
      } else
        write_bundle(output, feature_bundle(db, config));
      std::cout << db.raw.rows() << " feature rows, " << db.raw.cols() << " dimensions\n";
      return 0;
    }
    if (command == "evaluate") {
      if (extension(output) != ".csv" && extension(output) != ".json")
        throw std::invalid_argument("Evaluation output must be .csv or .json");
      EvaluationContext context;
      context.motion = &m;
      context.input_id = loaded.asset.id;
      std::optional<Loaded> reference;
      if (config.contains("reference")) {
        reference = load(relative(base, config.at("reference").get<std::string>()), config);
        context.reference = &reference->asset.motion;
        context.reference_id = reference->asset.id;
      }
      context.options.joints = config.value("joints", std::vector<int>{});
      context.options.root = config.value("root", 0);
      context.options.length_scale = config.value("length_scale", 1.);
      context.options.length_unit = config.value("length_unit", std::string("m"));
      context.options.derivatives = config.value("derivatives", true);
      context.options.transition_frames =
          config.value("transition_frames", std::vector<std::size_t>{});
      const auto alignment = config.value("alignment", std::string("none"));
      if (alignment == "first-root-planar")
        context.options.alignment = EvaluationAlignment::FirstRootPlanar;
      else if (alignment != "none")
        throw std::invalid_argument("Unknown evaluation alignment");
      std::optional<ContactSchedule> schedule;
      if (config.contains("schedule")) {
        schedule =
            decode_schedule(read_json(relative(base, config.at("schedule").get<std::string>())));
        context.contacts = &*schedule;
      }
      auto result = evaluate_motion(context);
      if (extension(output) == ".csv")
        write_metrics_csv(output, result);
      else
        write_json(output, encode(result));
      std::cout << result.metrics.size() << " separate motion measures\n";
      return 0;
    }
    throw std::invalid_argument("Unknown command: " + command);
  };
  try {
    if (argc >= 4) {
      const std::string_view command(argv[1]);
      const bool modifies = command == "process" || command == "convert" ||
                            command == "simulate" || command == "retarget" || command == "compress" ||
                            command == "face" || command == "plugin";
      std::error_code error;
      if (modifies && std::filesystem::equivalent(argv[2], argv[3], error)) {
        int result = 1;
        detail::edit_existing_file(argv[3], [&] { result = run(); });
        return result;
      }
    }
    return run();
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
