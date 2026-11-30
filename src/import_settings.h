// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "json_size.h"
#include <anima/asset_io.h>
#include <cctype>

namespace anima::detail {
inline AssetLoadOptions import_settings(const std::filesystem::path &path, const Json &settings) {
  AssetLoadOptions o;
  o.bvh_companion = settings.value("bvh_companion", false);
  o.prefer_bvh_companion = settings.value("bvh_companion", true);
  if (settings.contains("clip"))
    o.clip = size_value(settings.at("clip"), "clip");
  if (settings.contains("max_decoded_transforms"))
    o.max_decoded_transforms =
        size_value(settings.at("max_decoded_transforms"), "max_decoded_transforms");
  if (settings.contains("fps"))
    set_import_rate(o, settings.at("fps").get<double>());
  o.fbx.bake_rate = o.usd.fps = o.fps;
  if (settings.contains("up"))
    set_source_up(o, path, settings.at("up").get<std::string>());
  o.usd.skeleton_path = settings.value("usd_skeleton", std::string{});
  o.usd.animation_paths = settings.value("usd_animations", std::vector<std::string>{});
  if (settings.contains("subdivision_level")) {
    const auto n = size_value(settings.at("subdivision_level"), "subdivision_level");
    if (n > 10)
      throw std::invalid_argument("USD subdivision_level must be between 0 and 10");
    o.usd.subdivision_level = static_cast<unsigned>(n);
  }
  o.amc.fill_missing_frames = settings.value("fill_missing_frames", false);
  if (settings.contains("geometry_time")) {
    auto ext = path.extension().string();
    for (auto &ch : ext)
      ch = char(std::tolower(static_cast<unsigned char>(ch)));
    const double time = settings.at("geometry_time").get<double>();
    if (ext == ".fbx") {
      o.fbx.geometry_sample_time = time;
      o.fbx.geometry_animation = o.clip;
    } else if (ext == ".usd" || ext == ".usda" || ext == ".usdc" || ext == ".usdz") {
      if (o.clip != 0 && o.usd.animation_paths.size() <= o.clip)
        throw std::invalid_argument(
            "Select the USD animation path for the requested geometry time");
      if (!o.usd.animation_paths.empty())
        o.usd.animation_paths = {o.usd.animation_paths.at(o.clip)};
      o.usd.geometry_sample_time = time;
    } else
      throw std::invalid_argument("geometry_time requires an FBX or USD input");
    o.clip = 0;
  }
  o.c3d_rig = settings.value("c3d_rig", std::string{});
  if (settings.contains("c3d_bindings")) {
    const auto &map = settings.at("c3d_bindings");
    if (!map.is_object())
      throw std::invalid_argument("Expected marker-to-joint bindings");
    for (auto it = map.begin(); it != map.end(); ++it) {
      C3dBinding b;
      if (it->is_string())
        b.joint = it->get<std::string>();
      else {
        b.joint = it->at("joint").get<std::string>();
        auto offset = it->value("offset", std::array<double, 3>{0, 0, 0});
        b.offset = Eigen::Vector3d(offset[0], offset[1], offset[2]);
      }
      o.c3d_bindings.emplace(it.key(), b);
    }
  }
  o.asf_path = settings.value("asf", std::string{});
  o.fbx.texture_directory = settings.value("texture_directory", std::string{});
  o.obj.resources.texture_directory = o.fbx.texture_directory;
  if (settings.contains("unit_scale")) {
    std::string ext = path.extension().string();
    for (auto &c : ext)
      c = char(std::tolower(static_cast<unsigned char>(c)));
    const double scale = settings.at("unit_scale").get<double>();
    if (!std::isfinite(scale) || scale <= 0)
      throw std::invalid_argument("unit_scale must be positive and finite");
    if (ext == ".bvh")
      o.bvh.unit_scale = scale;
    else if (ext == ".obj")
      o.obj.unit_scale = scale;
    else if (ext == ".c3d")
      o.c3d.metres_per_unit = scale;
    else if (ext == ".asf" || ext == ".amc")
      o.asf.unit_scale = scale;
    else if (scale != 1)
      throw std::invalid_argument("This format declares its own physical units");
  }
  return o;
}
template <class Resolve>
AssetLoadOptions resolved_import_settings(const std::filesystem::path &path, const Json &p,
                                          Resolve resolve) {
  auto o = import_settings(path, p);
  if (!o.c3d_rig.empty())
    o.c3d_rig = resolve(o.c3d_rig.string());
  if (!o.asf_path.empty())
    o.asf_path = resolve(o.asf_path.string());
  if (!o.fbx.texture_directory.empty()) {
    o.fbx.texture_directory = resolve(o.fbx.texture_directory.string());
    o.obj.resources.texture_directory = o.fbx.texture_directory;
  }
  return o;
}
} // namespace anima::detail
