// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include <anima/gltf.h>
#include <anima/rotations.h>
#include <iostream>
using namespace anima;
int checks = 0;
void check(bool b, const char *m) {
  ++checks;
  if (!b)
    throw std::runtime_error(m);
}
template <class F> void rejects(F f, const char *m) {
  bool b = false;
  try {
    f();
  } catch (const std::exception &) {
    b = true;
  }
  check(b, m);
}
template <class S>
void run(const std::filesystem::path &fixtures, const std::filesystem::path &out) {
  auto original = load_gltf<S>(fixtures / "analytic.glb");
  auto joints = original.skeleton->joints();
  joints[0].labels = {"root"};
  joints[1].end_site = true;
  original.skeleton = std::make_shared<const SkeletonT<S>>(joints);
  original.name = "Export round trip";
  for (auto &clip : original.clips) {
    clip.skeleton = original.skeleton;
    clip.start -= 2;
    clip.end -= 2;
    for (auto &channel : clip.channels)
      for (auto &t : channel.times)
        t -= 2;
    clip.events = {{"event", -1.7, -1.5}};
  }
  auto &material = original.meshes[0].material;
  material.normal_image = std::make_shared<Image>(Image{1, 1, {180, 90, 240, 255}});
  material.normal_scale = .65;
  material.normal_sampler = {33071, 33648, 9728};
  material.metallic_roughness_image = std::make_shared<Image>(Image{1, 1, {255, 88, 139, 255}});
  original.meshes[0].normal_texcoords = original.meshes[0].texcoords * S(.8);
  for (const auto *ext : {".gltf", ".glb"}) {
    const auto path = out / (std::string(std::is_same<S, float>::value ? "float" : "double") + ext);
    auto report = save_gltf(path, original);
    check(report.bytes > 0 && std::isfinite(report.max_float_absolute_error),
          "export size and precision report");
    auto copy = load_gltf<S>(path);
    check(copy.name == original.name && copy.skeleton->joints()[0].labels == joints[0].labels &&
              copy.skeleton->joints()[1].end_site,
          "libanima joint/asset extras preserved");
    check(copy.clips.size() == 1 && copy.clips[0].start == -2 && copy.clips[0].end == -1 &&
              copy.clips[0].events[0].name == "event",
          "source timeline and events preserved");
    check(copy.meshes[0].material.base_color_image->rgba ==
              original.meshes[0].material.base_color_image->rgba,
          "PNG exact texel round trip");
    const auto &saved = copy.meshes[0].material;
    check(
        saved.normal_image && saved.normal_image->rgba == material.normal_image->rgba &&
            saved.metallic_roughness_image &&
            saved.metallic_roughness_image->rgba == material.metallic_roughness_image->rgba &&
            std::abs(saved.normal_scale - .65) < 1e-6 && saved.normal_sampler.wrap_s == 33071 &&
            copy.meshes[0].normal_texcoords.isApprox(original.meshes[0].normal_texcoords, S(1e-5)),
        "Secondary UVs, samplers, normal scale, and metallic/roughness textures round trip");
    check(copy.meshes[0].joint_nodes == original.meshes[0].joint_nodes,
          "skin palette ordering preserved");
    for (int f = 0; f <= 60; ++f) {
      const double t = -2 + double(f) / 60;
      auto a = sample(original.clips[0], t), b = sample(copy.clips[0], t);
      for (std::size_t j = 0; j < a.local.size(); ++j)
        check(a.local[j].matrix().isApprox(b.local[j].matrix(), S(1e-5)),
              "independent cubic/linear animation round trip");
      check(deform_mesh(original.meshes[0], a)
                .positions.isApprox(deform_mesh(copy.meshes[0], b).positions, S(1e-5)),
            "deformed morph/skin round trip");
    }
  }
  auto static_character = original;
  static_character.clips.clear();
  static_character.meshes[0].joint_nodes.clear();
  static_character.meshes[0].inverse_bind.clear();
  static_character.meshes[0].weights.resize(0, 0);
  save_gltf(out / "static.glb", static_character);
  auto copied = load_gltf<S>(out / "static.glb");
  check(copied.meshes[0].joint_nodes.empty() && copied.clips.empty(), "static mesh export");
  auto skeleton_only = original;
  skeleton_only.meshes.clear();
  skeleton_only.clips.clear();
  save_gltf(out / "skeleton.glb", skeleton_only);
  check(load_gltf<S>(out / "skeleton.glb").skeleton->size() == 3, "skeleton-only GLB");
  auto nearby = original;
  auto &clip = nearby.clips.front();
  AnimationChannelT<S> keys;
  keys.joint = 0;
  keys.property = ChannelProperty::Translation;
  const double t = clip.start + .5;
  keys.times = {clip.start, t, t + 1e-9, clip.end};
  keys.values = Matrix<S>::Zero(4, 3);
  for (int i = 0; i < 4; ++i)
    keys.values(i, 0) = S(i);
  clip.channels = {keys};
  const auto close_file = out / "nearby.glb";
  save_gltf(close_file, nearby);
  auto checked = load_gltf<S>(close_file);
  const auto &restored = checked.clips.front().channels.front();
  check(restored.times.size() == 4 && restored.times[1] < restored.times[2] &&
            restored.times.front() == clip.start && restored.times.back() == clip.end &&
            restored.values == keys.values,
        "Nearby FBX ticks and bake samples remain distinct");
  auto &dense = clip.channels.front();
  dense.times = {clip.start, t, t + 1e-9, t + 2e-9, t + 3e-9, t + 4e-9, clip.end};
  dense.values = Matrix<S>::Zero(7, 3);
  rejects([&] { save_gltf(close_file, nearby); }, "Unrepresentable cluster of distinct keys");
  check(load_gltf<S>(close_file).clips.front().channels.front().values == keys.values,
        "Failed precision conversion changed the saved motion");
  auto invalid = original;
  invalid.meshes[0].material.roughness = 2;
  rejects([&] { save_gltf(out / "invalid.glb", invalid); },
          "invalid material rejected before writing");
}
int main(int argc, char **argv) {
  try {
    if (argc < 3)
      return 1;
    std::filesystem::create_directories(argv[2]);
    run<float>(argv[1], argv[2]);
    run<double>(argv[1], argv[2]);
    std::cout << checks << " glTF export checks passed\n";
  } catch (const std::exception &e) {
    std::cerr << "After " << checks << " checks: " << e.what() << '\n';
    return 1;
  }
}
