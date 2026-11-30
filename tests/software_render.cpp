// SPDX-License-Identifier: MPL-2.0
#include <anima/kinematics.h>
#include <anima/render.h>
#include <iostream>
using namespace anima;
void expect(bool value, const char *reason) {
  if (!value)
    throw std::runtime_error(reason);
}
template <class S> void check_render() {
  JointT<S> root;
  root.name = "root";
  CharacterT<S> c;
  c.skeleton = std::make_shared<SkeletonT<S>>(std::vector<JointT<S>>{root});
  const auto pose = rest_pose(c.skeleton);
  auto part = [](S depth, const Eigen::Vector4d &color) {
    SkinnedMeshT<S> m;
    m.mesh_node = 0;
    m.positions.resize(3, 3);
    m.positions << -2, -2, depth, 2, -2, depth, 0, 2, depth;
    m.triangles.resize(1, 3);
    m.triangles << 0, 1, 2;
    m.texcoords.resize(3, 2);
    m.texcoords << 0, 0, 1, 0, .5, 1;
    m.material.base_color = color;
    m.material.unlit = true;
    return m;
  };
  c.meshes = {part(0, {0, 0, 1, 1}), part(S(.3), {1, 0, 0, .5})};
  c.meshes[1].material.alpha_mode = AlphaMode::Blend;
  RenderOptions o;
  o.width = o.height = 9;
  o.eye = Eigen::Vector3d(0, 0, 3);
  o.target = Eigen::Vector3d::Zero();
  auto first = render_character(c, pose, o);
  auto at = 4 * (4 * 9 + 4);
  expect(first.rgba[at] == 188 && first.rgba[at + 1] == 0 && first.rgba[at + 2] == 188,
         "Linear-light alpha composition");
  auto back = c, front = c;
  back.meshes = {c.meshes[0]};
  front.meshes = {c.meshes[1]};
  RenderInstanceT<S> b, f;
  b.character = &back;
  b.pose = pose;
  f.character = &front;
  f.pose = pose;
  expect(render_scene<S>({f, b}, o).rgba == first.rgba,
         "Transparency is depth-ordered across separate models");
  f.placement(0, 0) = -1;
  expect(render_scene<S>({b, f}, o).rgba[at] == 188,
         "Reflected instance retains surface orientation");
  f.placement(0, 3) = 20;
  expect(render_scene<S>({b, f}, o).rgba[at] == 0,
         "Per-instance affine placement affects visibility");
  std::swap(c.meshes.front(), c.meshes.back());
  expect(render_character(c, pose, o).rgba == first.rgba, "Depth order independent of submission");
  c.meshes[0].material.alpha_mode = AlphaMode::Mask;
  c.meshes[0].material.alpha_cutoff = .51;
  expect(render_character(c, pose, o).rgba[at + 2] == 255,
         "Masked surface exposes underlying triangle");
  c.meshes.erase(c.meshes.begin());
  auto &m = c.meshes.front();
  m.material.normal_image = std::make_shared<Image>(Image{1, 1, {255, 128, 128, 255}});
  m.material.metallic_roughness_image = std::make_shared<Image>(Image{1, 1, {0, 64, 192, 255}});
  o.shade = [](const SurfaceShading &s) {
    return Eigen::Vector3d(std::abs(s.normal.x()), s.roughness, s.metallic);
  };
  auto mapped = render_character(c, pose, o);
  expect(mapped.rgba[at] > 250 && mapped.rgba[at + 1] > 130 && mapped.rgba[at + 1] < 142 &&
             mapped.rgba[at + 2] > 220 && mapped.rgba[at + 2] < 230,
         "Tangent normals and metallic/roughness channel interpretation");
  // A red card behind the camera is invisible to primary rays and visible in a metal mirror.
  auto mirror = part(0, {1, 1, 1, 1}), card = part(S(4), {1, 0, 0, 1});
  mirror.material.unlit = false;
  mirror.material.metallic = 1;
  mirror.material.roughness = .01;
  card.material.double_sided = true;
  c.meshes = {mirror, card};
  o.shade = {};
  o.eye = Eigen::Vector3d(0, 0, 3);
  o.target = Eigen::Vector3d::Zero();
  o.background.setZero();
  o.light_direction = {0, 0, -1};
  o.indirect_samples = 32;
  o.indirect_bounces = 1;
  auto glossy = render_character(c, pose, o);
  expect(glossy.rgba[at] > 230 && glossy.rgba[at + 1] < 10 && glossy.rgba[at + 2] < 10,
         "Metal reflects the red object behind the camera");
  c.meshes.pop_back();
  auto empty = render_character(c, pose, o);
  expect(empty.rgba[at] < 10, "Removing reflected geometry restores black environment");
}
int main() {
  try {
    check_render<float>();
    check_render<double>();
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
  return 0;
}
