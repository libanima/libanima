// SPDX-License-Identifier: MPL-2.0
// See LICENSE in the libanima source distribution.
#include "viewer_internal.h"
#include <anima/kinematics.h>
#include <anima/rigid.h>
#include <cmath>
namespace anima {
ViewerEnvironment viewer_style(ViewerStyle style) {
  ViewerEnvironment e;
  switch (style) {
  case ViewerStyle::Preview:
    e.gradient = false;
    e.shadows = false;
    e.fill = 0;
    e.ambient = .45f;
    e.key = .7f;
    break;
  case ViewerStyle::Studio:
    break;
  case ViewerStyle::Technical:
    e.gradient = false;
    e.sky_top = e.sky_bottom = Eigen::Vector3f::Ones();
    e.grid = false;
    e.shadows = false;
    e.lighting = false;
    break;
  default:
    throw std::invalid_argument("Unknown viewer style");
  }
  return e;
}
void Viewer::set_environment(const ViewerEnvironment &e) {
  auto color = [](const Eigen::Vector3f &v) {
    return v.allFinite() && (v.array() >= 0).all() && (v.array() <= 1).all();
  };
  auto unit = [](float v) { return std::isfinite(v) && v >= 0 && v <= 1; };
  if (!color(e.sky_top) || !color(e.sky_bottom) || !color(e.grid_color) ||
      !std::isfinite(e.grid_spacing) || e.grid_spacing < 0 || e.grid_lines < 1 ||
      e.grid_lines > 200 || e.shadow_samples < 1 || e.shadow_samples > 16 ||
      (e.shadow_mode != ViewerShadowMode::Projected &&
       e.shadow_mode != ViewerShadowMode::ShadowMap) ||
      e.shadow_resolution < 256 || e.shadow_resolution > 8192 || !std::isfinite(e.shadow_bias) ||
      e.shadow_bias < 0 || e.shadow_bias > .05f || !unit(e.shadow_opacity) ||
      !unit(e.shadow_softness) || !unit(e.ambient) || !unit(e.key) || !unit(e.fill) ||
      !e.light_direction.allFinite() || e.light_direction.norm() < 1e-6f)
    throw std::invalid_argument("Invalid viewer environment");
  impl_->environment = e;
}
ViewerEnvironment Viewer::environment() const {
  return impl_->environment;
}
void Viewer::set_scene_transform(const Transform &t) {
  inverse_rigid(t);
  impl_->scene_transform = t;
}
Transform Viewer::scene_transform() const {
  return impl_->scene_transform;
}
void Viewer::set_follow_target(const ViewerFollow &t) {
  const auto &m = motion(t.layer);
  if (t.joint < -1 || t.joint >= int(m.skeleton->size()) || !t.offset.allFinite())
    throw std::invalid_argument("Invalid camera follow target");
  impl_->follow_target = t;
}
ViewerFollow Viewer::follow_target() const {
  return impl_->follow_target;
}
bool Viewer::following() const {
  return impl_->follow;
}
Eigen::Vector3f Viewer::Impl::camera_center() const {
  if (!follow || layers.empty())
    return center;
  const auto &m = layers.at(follow_target.layer).motion;
  int j = follow_target.joint < 0 ? m.skeleton->traversal().front() : follow_target.joint;
  Eigen::Vector3d p = joint_positions(display_pose(layers.at(follow_target.layer), time))[j];
  if (follow_target.joint < 0)
    p.y() = 0;
  p += follow_target.offset.cast<double>();
  return (scene_transform.translation + scene_transform.rotation * p).cast<float>();
}
Eigen::Vector3f Viewer::camera_position() const {
  auto &s = *impl_;
  Eigen::Vector3f d(std::cos(s.pitch) * std::sin(s.yaw), std::sin(s.pitch),
                    std::cos(s.pitch) * std::cos(s.yaw));
  return s.camera_center() + s.distance * d;
}
Eigen::Vector3f Viewer::camera_target() const {
  return impl_->camera_center();
}
void Viewer::look_at(const Eigen::Vector3f &eye, const Eigen::Vector3f &target) {
  if (!eye.allFinite() || !target.allFinite())
    throw std::invalid_argument("Nonfinite camera position");
  const auto d = (eye - target).eval();
  const float distance = d.norm();
  if (distance < 1e-6f)
    throw std::invalid_argument("Camera eye and target coincide");
  ViewerCamera c;
  c.center = target;
  c.distance = distance;
  c.yaw = std::atan2(d.x(), d.z());
  c.pitch = std::asin(std::clamp(d.y() / distance, -1.f, 1.f));
  set_camera(c);
  impl_->follow = false;
}
std::size_t Viewer::add_plane(double width, double depth, const std::string &label) {
  if (!std::isfinite(width) || !std::isfinite(depth) || width <= 0 || depth <= 0)
    throw std::invalid_argument("Plane dimensions must be positive");
  Character c;
  c.name = label;
  Joint j;
  j.name = "Floor";
  c.skeleton = std::make_shared<const Skeleton>(std::vector<Joint>{j});
  SkinnedMesh mesh;
  mesh.name = "Floor";
  mesh.mesh_node = 0;
  mesh.positions.resize(4, 3);
  mesh.positions << -.5, 0, -.5, -.5, 0, .5, .5, 0, .5, .5, 0, -.5;
  mesh.triangles.resize(2, 3);
  mesh.triangles << 0, 1, 2, 0, 2, 3;
  mesh.normals.resize(4, 3);
  mesh.normals.rowwise() = Eigen::RowVector3d(0, 1, 0);
  mesh.material.base_color = {.94, .97, 1, 1};
  mesh.material.double_sided = true;
  mesh.material.metallic = 0;
  mesh.material.roughness = 1;
  c.meshes = {mesh};
  Transform t;
  t.scale = {width, 1, depth};
  auto index = add_object(c, label, t);
  impl_->objects[index].plane = true;
  return index;
}
void Viewer::set_plane_size(std::size_t index, double width, double depth) {
  if (!object(index).plane)
    throw std::invalid_argument("Object is not a built-in plane");
  if (!std::isfinite(width) || !std::isfinite(depth) || width <= 0 || depth <= 0)
    throw std::invalid_argument("Plane dimensions must be positive");
  auto t = object(index).placement;
  t.scale.x() = width;
  t.scale.z() = depth;
  set_object_placement(index, t);
}
} // namespace anima
