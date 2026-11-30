// SPDX-License-Identifier: MPL-2.0
#include "feature_output.h"
#include "file_set.h"
#include "file_signature.h"
#include <anima/clip_edit.h>
#include <anima/export_group.h>
#ifdef ANIMA_WORKFLOW_USD
#include <anima/usd.h>
#endif
#include <anima/motion_input_io.h>
#include <anima/workflow.h>
#ifdef ANIMA_WORKFLOW_FBX
#include <anima/fbx.h>
#endif
namespace anima {
namespace {
std::string extension(const std::filesystem::path &p) {
  auto s = p.extension().string();
  std::transform(s.begin(), s.end(), s.begin(),
                 [](unsigned char c) { return char(std::tolower(c)); });
  return s;
}
} // namespace
WorkflowRun export_workflow(Workflow &workflow, const std::filesystem::path &directory) {
  return export_workflow(workflow, directory, false);
}
WorkflowRun export_workflow(Workflow &workflow, const std::filesystem::path &directory,
                            bool write_run_report) {
  const auto &recipe = workflow.recipe();
  std::vector<std::string> outputs;
  std::set<std::filesystem::path> paths;
  const auto report_path = directory / "workflow-run.json";
  if (write_run_report)
    paths.insert(std::filesystem::weakly_canonical(std::filesystem::absolute(report_path)));
  std::set<std::filesystem::path> pairs;
  for (const auto &e : recipe.exports) {
    auto p = std::filesystem::weakly_canonical(std::filesystem::absolute(directory / e.path));
    if (extension(p) == ".anima")
      protect_bvh_companion(p);
    if (!paths.insert(p).second)
      throw std::invalid_argument("Workflow exports resolve to the same file");
    const bool existing_pair = extension(p) == ".bvh" && bvh_has_companion(p);
    if (e.write_bvh_companion && !existing_pair &&
        std::filesystem::exists(std::filesystem::symlink_status(p.string() + ".anima")))
      throw std::invalid_argument("BVH companion would replace an unrelated native file");
    if (e.write_bvh_companion || existing_pair) {
      pairs.insert(e.path);
      if (extension(p) != ".bvh" ||
          !paths
               .insert(std::filesystem::weakly_canonical(
                   std::filesystem::absolute(directory / e.path).string() + ".anima"))
               .second)
        throw std::invalid_argument("Invalid or overlapping BVH companion export");
    }
    outputs.push_back(e.node);
  }
  auto run = workflow.evaluate(outputs);
  // Validate every extension and protect loaded source assets before any file write.
  for (const auto &e : recipe.exports) {
    const auto &v = *run.outputs.at(e.node);
    auto ext = extension(e.path);
    bool ok = false;
    switch (workflow_kind(v)) {
    case WorkflowKind::Motion:
      if (ext == ".bvh" && !pairs.count(e.path) && std::get<ImportedAsset>(v).motion.contacts) {
        const auto side = std::filesystem::path((directory / e.path).string() + ".anima");
        if (std::filesystem::exists(std::filesystem::symlink_status(side)) ||
            !paths.insert(std::filesystem::weakly_canonical(std::filesystem::absolute(side)))
                 .second)
          throw std::invalid_argument("BVH annotation companion would overwrite an existing file");
        pairs.insert(e.path);
      }
      ok = ext == ".bvh" || ext == ".anima";
#ifdef ANIMA_WORKFLOW_USD
      ok = ok || ext == ".usd" || ext == ".usda" || ext == ".usdc" || ext == ".usdz";
#endif
#ifdef ANIMA_WORKFLOW_GLTF
      ok = ok || ext == ".gltf" || ext == ".glb";
#endif
#ifdef ANIMA_WORKFLOW_FBX
      ok = ok || ext == ".fbx";
#endif
      break;
    case WorkflowKind::Features:
      if (ext == ".csv" &&
          !paths
               .insert(std::filesystem::weakly_canonical(
                   std::filesystem::absolute(directory / e.path).string() + ".json"))
               .second)
        throw std::invalid_argument("Feature CSV metadata would overwrite another workflow output");
      ok = ext == ".csv" || ext == ".anima";
      break;
    case WorkflowKind::Measurements:
      ok = ext == ".csv" || ext == ".json";
      break;
    default:
      ok = ext == ".json";
    }
    if (!ok)
      throw std::invalid_argument("Unsupported export extension for " + e.node + ": " + ext);
  }
  std::set<std::filesystem::path> sources;
  auto protect = [&](const std::filesystem::path &p) {
    if (!p.empty())
      sources.insert(std::filesystem::weakly_canonical(std::filesystem::absolute(p)));
  };
  for (const auto &n : recipe.nodes)
    for (const auto &p : workflow.input_files(n, true))
      protect(p);
  for (const auto &b : workflow.bindings_) {
    const auto &a = std::get<ImportedAsset>(*b.second);
    protect(a.source);
    for (const auto &p : a.resources)
      protect(p);
  }
  for (const auto &p : paths)
    detail::protect_inputs(sources, p);
  struct TextureDirectories {
    std::vector<std::filesystem::path> created;
    ~TextureDirectories() {
      for (const auto &dir : created) {
        std::error_code error;
        if (std::filesystem::is_directory(std::filesystem::symlink_status(dir, error)))
          std::filesystem::remove(dir, error); // Succeeds only while the directory is empty.
      }
    }
  } texture_directories;
  detail::OutputSet files;
  std::map<std::filesystem::path, std::filesystem::path> textures;
  std::set<std::filesystem::path> new_textures, feature_sidecars;

  for (const auto &e : recipe.exports) {
    const auto target = directory / e.path;
    if (!target.parent_path().empty())
      std::filesystem::create_directories(target.parent_path());
    const auto p = files.add(target);
    const auto &v = *run.outputs.at(e.node);
    auto ext = extension(p);
    std::visit(
        [&](const auto &x) {
          using T = std::decay_t<decltype(x)>;
          if constexpr (std::is_same_v<T, ImportedAsset>) {
            if (pairs.count(e.path)) {
              auto character =
                  character_for_export(x.character, x.motion, x.selected_clip, true, true);
              save_bvh_exchange(p, x.motion, character.clips.front());
              std::filesystem::rename(p.string() + ".anima", files.add(target.string() + ".anima"));
            } else if (ext == ".bvh")
              save_bvh(p, x.motion.motion);
            else if (ext == ".anima") {
              auto character =
                  character_for_export(x.character, x.motion, x.selected_clip, true, true);
              save_motion(p, x.motion, character.clips.front());
            }
#ifdef ANIMA_WORKFLOW_USD
            else if (ext == ".usd" || ext == ".usda" || ext == ".usdc" || ext == ".usdz") {
              auto character =
                  character_for_export(x.character, x.motion, x.selected_clip, true, e.single_clip);
              auto report = save_usd(p, character);
              if (ext != ".usdz") {
                for (const auto &entry : std::filesystem::directory_iterator(p.parent_path())) {
                  if (!entry.is_directory())
                    continue;
                  auto folder = target.parent_path() / entry.path().filename();
                  if (std::filesystem::is_symlink(folder))
                    throw std::invalid_argument("USD texture directory aliases another path");
                  if (std::filesystem::create_directory(folder))
                    texture_directories.created.push_back(folder);
                  for (const auto &image : std::filesystem::directory_iterator(entry.path())) {
                    auto dest = folder / image.path().filename();
                    const auto abs =
                        std::filesystem::weakly_canonical(std::filesystem::absolute(dest));
                    const auto found = textures.find(abs);
                    if (found != textures.end()) {
                      if (!detail::same_file_bytes(found->second, image.path()))
                        throw std::invalid_argument("Conflicting USD texture contents");
                      continue;
                    }
                    textures.emplace(abs, image.path());
                    if (!paths.insert(abs).second || std::filesystem::is_symlink(dest))
                      throw std::invalid_argument("USD texture path overlaps another output");
                    if (std::filesystem::exists(dest)) {
                      if (!detail::same_file_bytes(dest, image.path()))
                        throw std::invalid_argument("USD texture path contains different data");
                    } else {
                      detail::protect_inputs(sources, dest);
                      std::filesystem::copy_file(image.path(), files.add(dest));
                      new_textures.insert(abs);
                    }
                  }
                }
              }
              run.exports[target.generic_string()] = {{"warnings", report.warnings},
                                                      {"bytes", report.bytes}};
            }
#endif
#ifdef ANIMA_WORKFLOW_GLTF
            else if (ext == ".gltf" || ext == ".glb") {
              auto c =
                  character_for_export(x.character, x.motion, x.selected_clip, true, e.single_clip);
              auto report = save_gltf(p, c);
              run.exports[target.generic_string()] = {
                  {"warnings", report.warnings},
                  {"max_float_absolute_error", report.max_float_absolute_error},
                  {"bytes", report.bytes}};
            }
#endif
#ifdef ANIMA_WORKFLOW_FBX
            else if (ext == ".fbx") {
              auto c =
                  character_for_export(x.character, x.motion, x.selected_clip, true, e.single_clip);
              auto report = save_fbx(p, c);
              run.exports[target.generic_string()] = {
                  {"warnings", report.warnings}, {"keys", report.keys}, {"bytes", report.bytes}};
            }
#endif
          } else if constexpr (std::is_same_v<T, FeatureDatabase>) {
            const auto node = std::find_if(recipe.nodes.begin(), recipe.nodes.end(),
                                           [&](const auto &n) { return n.id == e.node; });
            if (ext == ".csv") {
              write_features_csv(p, x);
              auto side = std::filesystem::path(target.string() + ".json");
              feature_sidecars.insert(side);
              write_json(files.add(side), feature_metadata(x, node->parameters));
            } else
              write_bundle(p, feature_bundle(x, node->parameters));
          } else if constexpr (std::is_same_v<T, EvaluationResult>) {
            if (ext == ".csv")
              write_metrics_csv(p, x);
            else
              write_json(p, encode(x));
          } else
            write_json(p, encode(x));
        },
        v);
  }
  if (write_run_report) {
    if (!directory.empty())
      std::filesystem::create_directories(directory);
    auto report = encode(run);
    report["recipe"] = encode(recipe);
    write_json(files.add(report_path), report);
  }
  files.commit(directory / ".libanima-workflow-lock", [&] {
    for (const auto &output : recipe.exports) {
      const auto target = directory / output.path;
      if (extension(target) == ".anima")
        protect_bvh_companion(target);
      if (extension(target) == ".bvh") {
        const bool writing_pair = pairs.count(output.path) != 0;
        const auto side = std::filesystem::path(target.string() + ".anima");
        const bool present = std::filesystem::exists(std::filesystem::symlink_status(side));
        if (present && bvh_has_companion(target) != writing_pair)
          throw std::invalid_argument("BVH companion ownership changed during export");
      }
    }
    for (const auto &p : paths)
      detail::protect_inputs(sources, p);
    for (const auto &[target, staged] : textures)
      if (!new_textures.count(target) &&
          (!std::filesystem::is_regular_file(std::filesystem::symlink_status(target)) ||
           !detail::same_file_bytes(target, staged)))
        throw std::invalid_argument("USD texture changed during export");
    if (write_run_report && std::filesystem::exists(std::filesystem::symlink_status(report_path))) {
      if (std::filesystem::is_symlink(report_path) ||
          !std::filesystem::is_regular_file(report_path))
        throw std::invalid_argument("Workflow report path is already in use");
      const auto existing = read_json(report_path);
      if (!existing.is_object() ||
          existing.value("format", std::string{}) != "libanima.workflow_run" ||
          existing.value("version", 0) != 1 || !existing.contains("recipe") ||
          !existing.contains("stages"))
        throw std::invalid_argument("An unrelated file occupies workflow-run.json");
    }
    for (const auto &p : feature_sidecars)
      detail::protect_feature_sidecar(p);
    for (const auto &p : new_textures)
      if (std::filesystem::exists(std::filesystem::symlink_status(p)))
        throw std::invalid_argument("USD texture appeared during export");
  });
  return run;
}
} // namespace anima
