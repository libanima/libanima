// SPDX-License-Identifier: MPL-2.0
#include "viewer_internal.h"
#include <algorithm>
#include <anima/io.h>
#include <cctype>
#include <cstring>
#include <imgui.h>
namespace anima {
Character viewer_load_character(const std::filesystem::path &path);
namespace {
std::string extension(const std::filesystem::path &p) {
  auto s = p.extension().string();
  for (auto &c : s)
    c = char(std::tolower(static_cast<unsigned char>(c)));
  return s;
}
} // namespace
std::size_t Viewer::import_motion(const std::filesystem::path &path, std::size_t clip, double fps,
                                  const BvhOptions &bvh) {
  AssetLoadOptions options;
  options.clip = clip;
  options.bvh = bvh;
  set_import_rate(options, fps);
  return import_motion(path, options);
}
std::size_t Viewer::import_motion(const std::filesystem::path &path, const AssetLoadOptions &options) {
  std::size_t index;
  const auto ext = extension(path);
  if (load_character && ext != ".bvh" && ext != ".anima" && ext != ".animmap" && ext != ".asf" &&
      ext != ".amc" && ext != ".c3d") {
    const auto character = load_character(path);
    index = add_character(character, options.clip, options.fps);
    impl_->asset_warnings = character.warnings;
  } else {
    const auto asset = load_asset(path, options);
    const auto label = asset.motion.id.empty() ? path.stem().string() : asset.motion.id;
    index = asset.character.meshes.empty() ? add_motion(asset.motion.motion, label)
        : add_character(asset.character, asset.motion.motion, label);
    impl_->layers[index].projected_bvh =
        ext == ".bvh" && !options.bvh_companion &&
        !(options.prefer_bvh_companion && options.bvh.unit_scale == 1 &&
          options.bvh.basis.isIdentity() && bvh_has_companion(path));
    impl_->layers[index].contacts = asset.motion.contacts;
    impl_->layers[index].imported_id = asset.motion.id;
    impl_->layers[index].asset_metadata = asset.motion.metadata;
    if (!asset.character.clips.empty()) impl_->layers[index].keys = asset.character.clips.at(options.clip);
    impl_->asset_warnings = asset.warnings;
  }
  impl_->layers[index].asset = std::filesystem::absolute(path);
  return index;
}

void Viewer::save_motion_layer(std::size_t index, const std::filesystem::path &path,
                               bool companion) const {
  const auto &layer = impl_->layers.at(index);
  const auto ext = extension(path);
  if (ext == ".bvh" && layer.projected_bvh && std::filesystem::exists(path) &&
      !layer.asset.empty() && std::filesystem::exists(layer.asset) &&
      std::filesystem::equivalent(layer.asset, path) && bvh_has_companion(path))
    throw std::invalid_argument(
        "Open the lossless BVH companion before editing this pair in place");
  if (ext == ".bvh" && !companion && !layer.contacts && !bvh_has_companion(path)) {
    save_bvh(path, layer.motion);
    return;
  }
  MotionAsset data{layer.imported_id.value_or(layer.label), layer.motion, layer.contacts,
                   layer.asset_metadata};
  if (ext == ".bvh")
    save_bvh_exchange(path, data);
  else if (ext == ".anima" && !companion)
    anima::save_motion(path, data);
  else
    throw std::invalid_argument(
        "Use .anima or .bvh for motion export; a BVH companion requires .bvh");
}
void Viewer::set_asset_directory(const std::filesystem::path &directory,
                                 const AssetScanOptions &o) {
  auto scan = scan_animation_assets(directory, o);
  auto path = directory.string();
  if (path.size() >= sizeof(impl_->asset_directory))
    throw std::length_error("Asset directory path too long for viewer field");
  impl_->asset_scan = std::move(scan);
  std::strcpy(impl_->asset_directory, path.c_str());
  impl_->asset_recursive = o.recursive;
  impl_->asset_selected.clear();
  impl_->asset_preview.reset();
}
const AssetScan &Viewer::asset_library() const {
  return impl_->asset_scan;
}
void Viewer::Impl::browser_controls(Viewer &viewer) {
  auto attempt = [&](auto action) {
    try {
      action();
    } catch (const std::exception &e) {
      status = e.what();
    }
  };
  if (ImGui::CollapsingHeader("Motion library")) {
    ImGui::InputText("Directory", asset_directory, sizeof(asset_directory));
    ImGui::Checkbox("Include subdirectories", &asset_recursive);
    if (ImGui::Button("Scan assets"))
      attempt([&] {
        AssetScanOptions options;
        options.recursive = asset_recursive;
        viewer.set_asset_directory(asset_directory, options);
        status = "Asset inventory updated";
      });
    ImGui::InputText("Search path", asset_query, sizeof(asset_query));
    auto found = filter_assets(asset_scan, asset_query);
    ImGui::Text("%zu matching files", found.size());
    if (ImGui::BeginListBox("##assetfiles", ImVec2(-1, 140))) {
      for (const auto &entry : found) {
        auto label = entry.path.lexically_relative(std::filesystem::absolute(asset_directory))
                         .generic_string();
        if (ImGui::Selectable(label.c_str(), asset_selected == entry.path)) {
          asset_selected = entry.path;
          asset_preview.reset();
          asset_clip = 0;
          asset_geometry_snapshot = false;
          asset_geometry_time = 0;
          asset_up = 0;
          asset_bvh_companion = false;
          attempt([&] {
            asset_bvh_companion = extension(entry.path) == ".bvh" && bvh_has_companion(entry.path);
          });
          asset_fps = extension(entry.path) == ".amc" ? 120. : 60.;
        }
      }
      ImGui::EndListBox();
    }
    for (const auto &warning : asset_scan.warnings)
      ImGui::TextWrapped("%s", warning.c_str());
    if (!asset_selected.empty()) {
      auto ext = extension(asset_selected);
      if (ext == ".bvh") {
        ImGui::Checkbox("Use lossless BVH companion", &asset_bvh_companion);
        ImGui::BeginDisabled(asset_bvh_companion);
        ImGui::InputDouble("BVH unit scale", &asset_bvh_scale, .001, .01, "%.6g");
        ImGui::Combo("Source up axis", &asset_up, "Auto (humanoid)\0+Y\0+Z\0+X\0-Y\0-Z\0-X\0");
        ImGui::TextWrapped("Auto checks the named humanoid and sampled poses. Choose an axis if "
                           "the estimate is unavailable or incorrect. Units are metres per source unit.");
        ImGui::EndDisabled();
      }
      else if (ext == ".amc" || ext == ".asf") {
        if (ext == ".amc") {
          ImGui::InputDouble("AMC rate (Hz)", &asset_fps, 1);
          ImGui::InputText("ASF companion (optional)", asset_asf_path, sizeof(asset_asf_path));
        }
        ImGui::InputDouble("ASF scale override (0 = file convention)", &asset_asf_scale, .001, .01, "%.6g");
      } else if (ext == ".obj") {
        ImGui::InputDouble("OBJ unit scale", &asset_obj_scale, .001, .01, "%.6g");
      } else if (ext == ".c3d") {
        ImGui::InputDouble("C3D metres per unit (0 = file units)", &asset_c3d_scale, .001, .01,
                           "%.6g");
        ImGui::InputText("Calibration skeleton JSON", asset_c3d_rig, sizeof(asset_c3d_rig));
      } else if (ext != ".anima" && ext != ".animmap") {
        ImGui::InputDouble("Sample rate (Hz)", &asset_fps, 1);
        const bool usd = ext == ".usd" || ext == ".usda" || ext == ".usdc" || ext == ".usdz";
        if (usd || ext == ".fbx") {
          if (ImGui::Checkbox("Evaluate source geometry at a time", &asset_geometry_snapshot))
            asset_preview.reset();
          if (asset_geometry_snapshot) {
            ImGui::InputDouble("Geometry time (seconds)", &asset_geometry_time, .01, .1, "%.4f");
            if (ext == ".fbx")
              ImGui::InputInt("FBX source take", &asset_clip);
          }
        }
        if (usd) {
          ImGui::InputText("USD skeleton path (optional)", asset_usd_skeleton, sizeof(asset_usd_skeleton));
          ImGui::InputText("USD animation path (optional)", asset_usd_animation, sizeof(asset_usd_animation));
        }
        if (ImGui::Button("Inspect character and clips"))
          attempt([&] {
            if ((usd || (ext == ".fbx" && asset_geometry_snapshot)) && !viewer.load_character) {
              if (ext == ".fbx" && asset_clip < 0)
                throw std::invalid_argument("FBX source take must be nonnegative");
              AssetLoadOptions options;
              set_import_rate(options, asset_fps);
              options.usd.skeleton_path = asset_usd_skeleton;
              if (asset_usd_animation[0])
                options.usd.animation_paths = {asset_usd_animation};
              if (asset_geometry_snapshot && (usd || ext == ".fbx")) {
                if (usd)
                  options.usd.geometry_sample_time = asset_geometry_time;
                else {
                  options.fbx.geometry_sample_time = asset_geometry_time;
                  options.fbx.geometry_animation = std::size_t(asset_clip);
                }
              }
              asset_preview = load_asset(asset_selected, options).character;
            } else
              asset_preview = viewer.load_character ? viewer.load_character(asset_selected)
                                                    : viewer_load_character(asset_selected);
            mesh_report = inspect_meshes(*asset_preview, rest_pose(asset_preview->skeleton));
            mesh_report_label = asset_selected.filename().string();
            if (!asset_geometry_snapshot)
              asset_clip = 0;
          });
        if (asset_preview) {
          auto &clips = asset_preview->clips;
          if (clips.empty())
            ImGui::TextUnformatted(asset_geometry_snapshot ? "Source geometry snapshot"
                                                           : "No clips; load rest pose");
          else {
            asset_clip = std::clamp(asset_clip, 0, int(clips.size()) - 1);
            if (ImGui::BeginCombo("Animation", clips[asset_clip].name.c_str())) {
              for (std::size_t i = 0; i < clips.size(); ++i)
                if (ImGui::Selectable((std::to_string(i) + ": " + clips[i].name).c_str(),
                                      asset_clip == int(i)))
                  asset_clip = int(i);
              ImGui::EndCombo();
            }
            ImGui::Text("Duration %.3f s | %zu channels",
                        clips[asset_clip].end - clips[asset_clip].start,
                        clips[asset_clip].channels.size());
          }
        } else if (!((usd || ext == ".fbx") && asset_geometry_snapshot))
          ImGui::InputInt("Clip index", &asset_clip);
      }
      const bool explicit_axis = ext == ".c3d" || ext == ".amc" || ext == ".asf" || ext == ".obj";
      if (explicit_axis)
        ImGui::Combo("Source up", &asset_up, "File convention\0+Y\0+Z\0+X\0-Y\0-Z\0-X\0");
      if (ImGui::Button("Add to comparison"))
        attempt([&] {
          if (asset_clip < 0)
            throw std::invalid_argument("Clip index must be nonnegative");
          AssetLoadOptions options;
          options.clip = std::size_t(asset_clip); options.fps = asset_fps;
          options.bvh.unit_scale = asset_bvh_scale; options.obj.unit_scale = asset_obj_scale;
          options.prefer_bvh_companion = asset_bvh_companion;
          if (asset_bvh_companion && ext == ".bvh") {
            options.bvh_companion = true;
            options.bvh.unit_scale = 1;
          } else if (ext == ".bvh" || explicit_axis) {
            const char *axes[] = {ext == ".bvh" ? "auto" : "file", "y", "z", "x", "-y", "-z", "-x"};
            set_source_up(options, asset_selected, axes[asset_up]);
          }
          options.c3d_rig = asset_c3d_rig;
          if (asset_c3d_scale != 0)
            options.c3d.metres_per_unit = asset_c3d_scale;
          set_import_rate(options, asset_fps);
          options.asf_path = asset_asf_path;
          options.usd.skeleton_path = asset_usd_skeleton;
          if (asset_usd_animation[0]) options.usd.animation_paths = {asset_usd_animation};
          if (asset_asf_scale != 0) options.asf.unit_scale = asset_asf_scale;
          if (asset_geometry_snapshot) {
            if (ext == ".fbx") {
              options.fbx.geometry_sample_time = asset_geometry_time;
              options.fbx.geometry_animation = std::size_t(asset_clip);
              options.clip = 0;
            }
            if (ext == ".usd" || ext == ".usda" || ext == ".usdc" || ext == ".usdz") {
              options.usd.geometry_sample_time = asset_geometry_time;
              options.clip = 0;
            }
          }
          selected = int(viewer.import_motion(asset_selected, options));
          playing = false;
          status = "Asset added as a comparison layer";
        });
    }
  }
  if (!asset_warnings.empty() && ImGui::CollapsingHeader("Import messages"))
    for (const auto &warning : asset_warnings) ImGui::TextWrapped("%s", warning.c_str());
  if (ImGui::CollapsingHeader("Mesh diagnostics")) {
    if (ImGui::Button("Inspect selected character"))
      attempt([&] {
        const auto &layer = layers.at(selected);
        if (!layer.character)
          throw std::invalid_argument("Selected layer has no mesh");
        mesh_report = inspect_meshes(*layer.character, display_pose(layer, time));
        mesh_report_label = layer.label;
      });
    ImGui::TextWrapped("%s", mesh_report_label.c_str());
    for (std::size_t i = 0; i < mesh_report.size(); ++i) {
      const auto &r = mesh_report[i];
      ImGui::PushID(int(i));
      if (ImGui::TreeNode("Mesh", "%zu: %s", i, r.name.c_str())) {
        ImGui::Text("Vertices %zu | triangles %zu", r.vertices, r.triangles);
        ImGui::Text("Skin joints %zu | unused %zu", r.skin_joints, r.unused_skin_joints);
        ImGui::Text("Max influences %zu | morphs %zu", r.max_influences, r.morph_targets);
        ImGui::Text("Max weight-sum error %.5g", r.max_weight_sum_error);
        ImGui::Text("Normals %s | UV %s | texture %s", r.normals ? "yes" : "no",
                    r.texcoords ? "yes" : "no", r.texture ? "yes" : "no");
        ImGui::Text("Boundary edges %zu", r.topology.boundary_edges);
        ImGui::Text("Nonmanifold %zu | inconsistent %zu", r.topology.nonmanifold_edges,
                    r.topology.inconsistent_edges);
        ImGui::Text("Degenerate triangles %zu", r.topology.degenerate_triangles);
        ImGui::TreePop();
      }
      ImGui::PopID();
    }
    ImGui::TextWrapped("Topology counts describe the inspected pose. Open boundaries can be "
                       "intentional; use collision queries to check intersections.");
  }
}
} // namespace anima
