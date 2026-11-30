// SPDX-License-Identifier: MPL-2.0
#include "viewer_internal.h"
#include <algorithm>
#include <anima/editing.h>
#include <anima/io.h>
#include <anima/kinematics.h>
#include <anima/mesh_collision.h>
#include <anima/setup.h>
#include <anima/skin_binding.h>
#include <limits>
namespace anima {
namespace {
void viewport_check(const ViewerViewport &v) {
  if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.width) ||
      !std::isfinite(v.height) || v.width <= 0 || v.height <= 0)
    throw std::invalid_argument("Invalid viewport rectangle");
}
struct CameraFrame {
  Eigen::Vector3d eye, right, up, forward;
};
CameraFrame camera_frame(const Viewer &v, ViewerView view) {
  CameraFrame c;
  c.eye = v.camera_position(view).cast<double>();
  c.forward = (v.camera_target(view).cast<double>() - c.eye).normalized();
  const auto yaw = v.view_camera(view).yaw;
  c.right = Eigen::Vector3d(std::cos(yaw), 0, -std::sin(yaw));
  c.right = (c.right-c.forward*c.forward.dot(c.right)).normalized();
  c.up = c.right.cross(c.forward);
  return c;
}
std::optional<double> triangle_hit(const ViewerRay &r, const Eigen::Vector3d &a,
                                   const Eigen::Vector3d &b, const Eigen::Vector3d &c) {
  Eigen::Vector3d u = b - a, v = c - a, p = r.direction.cross(v);
  double determinant = u.dot(p);
  if (std::abs(determinant) < 1e-12 * u.norm() * v.norm())
    return {};
  double inverse = 1 / determinant;
  Eigen::Vector3d t = r.origin - a;
  double x = t.dot(p) * inverse;
  if (x < 0 || x > 1)
    return {};
  Eigen::Vector3d q = t.cross(u);
  double y = r.direction.dot(q) * inverse;
  if (y < 0 || x + y > 1)
    return {};
  double distance = v.dot(q) * inverse;
  return distance >= 0 ? std::optional<double>(distance) : std::nullopt;
}
} // namespace
std::optional<Eigen::Vector3d> Viewer::project(const Eigen::Vector3d &point,
                                               const ViewerViewport &v) const {
  viewport_check(v);
  if (!point.allFinite())
    throw std::invalid_argument("Nonfinite projection point");
  auto c = camera_frame(*this, v.view);
  const auto scene = scene_transform();
  Eigen::Vector3d delta = scene.translation + scene.rotation * point - c.eye;
  double z = c.forward.dot(delta);
  if (z < std::max(.001, double(view_camera(v.view).distance) * .001) ||
      z > std::max(100., double(view_camera(v.view).distance) * 100.))
    return {};
  double scale = v.view == ViewerView::Perspective ? z : view_camera(v.view).distance;
  double f = 1 / std::tan(.42), nx = c.right.dot(delta) * f / (scale * v.width / v.height),
         ny = c.up.dot(delta) * f / scale;
  return Eigen::Vector3d(v.x + (nx + 1) * v.width / 2, v.y + (1 - ny) * v.height / 2, z);
}
ViewerRay Viewer::screen_ray(const Eigen::Vector2d &pixel, const ViewerViewport &v) const {
  viewport_check(v);
  if (!pixel.allFinite())
    throw std::invalid_argument("Nonfinite pointer");
  auto c = camera_frame(*this, v.view);
  auto scene = scene_transform();
  double nx = 2 * (pixel.x() - v.x) / v.width - 1, ny = 1 - 2 * (pixel.y() - v.y) / v.height;
  if (v.view != ViewerView::Perspective) {
    Eigen::Vector3d origin = c.eye + view_camera(v.view).distance*std::tan(.42)*
                                    (nx*v.width/v.height*c.right+ny*c.up);
    return {scene.rotation.conjugate()*(origin-scene.translation),scene.rotation.conjugate()*c.forward};
  }
  Eigen::Vector3d d =
      (c.forward + std::tan(.42) * (nx * v.width / v.height * c.right + ny * c.up)).normalized();
  return {scene.rotation.conjugate() * (c.eye - scene.translation), scene.rotation.conjugate() * d};
}
std::optional<ViewerPick> Viewer::pick(const Eigen::Vector2d &pixel, const ViewerViewport &v,
                                       std::size_t layer, double radius) const {
  viewport_check(v);
  if (!pixel.allFinite() || !std::isfinite(radius) || radius <= 0)
    throw std::invalid_argument("Invalid pick arguments");
  (void)impl_->layers.at(layer);
  if (pixel.x() < v.x || pixel.x() > v.x + v.width || pixel.y() < v.y || pixel.y() > v.y + v.height)
    return {};
  const auto ray = screen_ray(pixel, v);
  std::optional<ViewerPick> best;
  double score = std::numeric_limits<double>::infinity();
  auto handle = [&](ViewerSelectionKind kind, std::size_t index, const Eigen::Vector3d &point) {
    auto projected = project(point, v);
    if (!projected)
      return;
    double d = (projected->head<2>() - pixel).norm();
    if (d <= radius &&
        (d < score - 1e-6 ||
         (std::abs(d - score) < 1e-6 && (!best || projected->z() < best->distance ||
                                         (kind == ViewerSelectionKind::Target &&
                                          best->selection.kind != ViewerSelectionKind::Target &&
                                          std::abs(projected->z() - best->distance) < 1e-6))))) {
      score = d;
      best = ViewerPick{{kind, layer, index}, point, projected->z()};
    }
  };
  const auto &l = impl_->layers[layer];
  const auto pose = impl_->display_pose(l, impl_->time);
  auto positions = joint_positions(pose);
  const bool reference = impl_->mapping_reference_preview && impl_->mapping &&
                         (layer == impl_->mapping->source || layer == impl_->mapping->target);
  if (impl_->show_skeleton && l.show_skeleton)
    for (int j : impl_->visible_joints(l))
      handle(reference ? ViewerSelectionKind::ReferenceJoint : ViewerSelectionKind::Joint, j,
             positions[j]);
  double t = l.motion.start + impl_->time;
  if (impl_->show_targets) {
    for (std::size_t i = 0; i < l.targets.size(); ++i) {
      auto target = l.targets[i];
      if (t < target.begin || t > target.end)
        continue;
      auto world = target_to_world(
          target.target, target.object < 0 ? ReferenceFrame{} : object_reference(target.object), t);
      if (world.position)
        handle(ViewerSelectionKind::Target, i, *world.position);
    }
    if (impl_->mapping && layer == impl_->mapping->target)
      for (std::size_t i = 0; i < impl_->mapping->feet.size(); ++i) {
        const auto &foot = impl_->mapping->feet[i];
        auto frame = joint_frame(pose, foot.chain[2]);
        handle(ViewerSelectionKind::FootHeel, i, frame.translation + frame.rotation * foot.heel);
        handle(ViewerSelectionKind::FootToe, i, frame.translation + frame.rotation * foot.toe);
      }
  }
  if (best)
    return best; // Handles deliberately remain selectable through mesh geometry.
  double nearest = std::numeric_limits<double>::infinity();
  for (std::size_t i = 0; i < impl_->objects.size(); ++i) {
    const auto &o = impl_->objects[i];
    if (!o.visible)
      continue;
    for (const auto &mesh : o.character.meshes) {
      auto d = deform_mesh(mesh, rest_pose(o.character.skeleton));
      auto point = [&](int index) -> Eigen::Vector3d {
        return o.placement.translation +
               o.placement.rotation *
                   o.placement.scale.cwiseProduct(d.positions.row(index).transpose());
      };
      for (Eigen::Index k = 0; k < mesh.triangles.rows(); ++k) {
        auto hit = triangle_hit(ray, point(mesh.triangles(k, 0)), point(mesh.triangles(k, 1)),
                                point(mesh.triangles(k, 2)));
        if (hit && *hit < nearest) {
          nearest = *hit;
          best = ViewerPick{
              {ViewerSelectionKind::Object, layer, i}, ray.origin + *hit * ray.direction, *hit};
        }
      }
    }
  }
  return best;
}
ViewerSelection Viewer::selection() const {
  return impl_->selection;
}
std::shared_ptr<const Character> Viewer::layer_character(std::size_t layer) const {
  return impl_->layers.at(layer).character;
}
bool Viewer::paint_weights(std::size_t layer, const ViewerRay &ray, int joint, double radius,
                           double value, double opacity) {
  auto &l = impl_->layers.at(layer);
  if (!l.character || joint < 0 || std::size_t(joint) >= l.motion.skeleton->size() ||
      !ray.origin.allFinite() || !ray.direction.allFinite() || ray.direction.norm() < 1e-10 ||
      !std::isfinite(radius) || radius <= 0 || !std::isfinite(value) || value < 0 || value > 1 ||
      !std::isfinite(opacity) || opacity < 0 || opacity > 1)
    throw std::invalid_argument("Invalid weight brush, ray, or selected character");
  const auto p = impl_->display_pose(l, impl_->time);
  double depth = std::numeric_limits<double>::max() / 4;
  std::optional<std::size_t> mesh;
  Eigen::Vector3d center;
  Matrix<double> posed;
  for (std::size_t i = 0; i < l.character->meshes.size(); ++i) {
    const auto &m = l.character->meshes[i];
    auto positions =
        deform_mesh(m, p, l.skinning ? SkinningMethod::DualQuaternion : SkinningMethod::LinearBlend)
            .positions;
    auto hit = raycast(CollisionSurfaceT<double>(positions, m.triangles), ray.origin, ray.direction,
                       depth);
    if (hit) {
      mesh = i;
      depth = hit->distance;
      center = hit->point;
      posed = std::move(positions);
    }
  }
  if (!mesh)
    return false;
  auto edited = std::make_shared<Character>(*l.character);
  auto &part = edited->meshes[*mesh];
  auto bone = std::find(part.joint_nodes.begin(), part.joint_nodes.end(), joint);
  if (bone == part.joint_nodes.end())
    throw std::invalid_argument("Choose a joint from this mesh's skin palette");
  auto weights = paint_skin_weights(posed, part.weights, int(bone - part.joint_nodes.begin()),
                                    center, radius, value, opacity);
  if (weights == part.weights)
    return false;
  part.weights = std::move(weights);
  validate(part, *edited->skeleton);
  const bool own = !editing();
  if (own)
    begin_edit("Paint skin weights");
  l.character = std::move(edited);
  l.asset.clear();
  if (own)
    commit_edit();
  return true;
}
void Viewer::select(const ViewerSelection &selection) {
  auto previous = impl_->selection;
  impl_->selection = selection;
  try {
    if (selection.kind != ViewerSelectionKind::None)
      (void)selection_transform();
  } catch (...) {
    impl_->selection = previous;
    throw;
  }
  auto &s = *impl_;
  if (selection.kind != ViewerSelectionKind::None && selection.kind != ViewerSelectionKind::Object)
    s.selected = int(selection.layer);
  if (selection.kind == ViewerSelectionKind::Joint)
    s.joint = int(selection.index);
  if (selection.kind == ViewerSelectionKind::Object)
    s.selected_object = int(selection.index);
  if (selection.kind == ViewerSelectionKind::Target)
    s.selected_target = int(selection.index);
  if (selection.kind == ViewerSelectionKind::ReferenceJoint) {
    s.reference_joint = int(selection.index);
    s.reference_target = selection.layer == s.mapping->target;
  }
}
Transform Viewer::selection_transform() const {
  auto &s = *impl_;
  auto selected = s.selection;
  if (selected.kind == ViewerSelectionKind::None)
    throw std::logic_error("No viewport selection");
  if (selected.kind == ViewerSelectionKind::Object)
    return object(selected.index).placement;
  const auto &l = s.layers.at(selected.layer);
  double t = l.motion.start + s.time;
  if (selected.kind == ViewerSelectionKind::Target) {
    const auto &v = l.targets.at(selected.index);
    auto target =
        target_to_world(v.target, v.object < 0 ? ReferenceFrame{} : object_reference(v.object), t);
    auto result = joint_frame(s.display_pose(l, s.time), target.joint);
    if (target.position)
      result.translation = *target.position;
    if (target.orientation)
      result.rotation = *target.orientation;
    return result;
  }
  if (selected.kind == ViewerSelectionKind::ReferenceJoint) {
    auto p = mapping_profile();
    if (selected.layer != s.mapping->source && selected.layer != s.mapping->target)
      throw std::invalid_argument("Selection is outside the calibrated rigs");
    return joint_frame(selected.layer == s.mapping->source ? p.source_reference
                                                           : p.target_reference,
                       int(selected.index));
  }
  if (selected.kind == ViewerSelectionKind::Joint)
    return joint_frame(s.display_pose(l, s.time), int(selected.index));
  if (selected.kind == ViewerSelectionKind::FootHeel ||
      selected.kind == ViewerSelectionKind::FootToe) {
    if (!s.mapping || selected.layer != s.mapping->target)
      throw std::invalid_argument("Select a mapped target foot");
    const auto &f = s.mapping->feet.at(selected.index);
    auto result = joint_frame(s.display_pose(l, s.time), f.chain[2]);
    result.translation +=
        result.rotation * (selected.kind == ViewerSelectionKind::FootHeel ? f.heel : f.toe);
    return result;
  }
  throw std::invalid_argument("Unknown selection kind");
}
void Viewer::set_transform_mode(ViewerTransformMode mode) {
  if (mode != ViewerTransformMode::Translate && mode != ViewerTransformMode::Rotate &&
      mode != ViewerTransformMode::Scale)
    throw std::invalid_argument("Unknown transform mode");
  impl_->transform_mode = mode;
}
void Viewer::set_local_axes(bool local) {
  impl_->local_axes = local;
}
void Viewer::transform_selection(const Transform &value, ViewerTransformMode mode,
                                 const IKOptions &ik, double radius) {
  encode(value);
  if (!std::isfinite(radius) || radius < 0)
    throw std::invalid_argument("Invalid influence radius");
  if (mode != ViewerTransformMode::Translate && mode != ViewerTransformMode::Rotate &&
      mode != ViewerTransformMode::Scale)
    throw std::invalid_argument("Unknown transform mode");
  auto &s = *impl_;
  const auto selection = s.selection;
  auto current = selection_transform();
  if (selection.kind == ViewerSelectionKind::Object) {
    if (mode == ViewerTransformMode::Translate)
      current.translation = value.translation;
    else if (mode == ViewerTransformMode::Rotate)
      current.rotation = value.rotation;
    else
      current.scale = value.scale;
    set_object_placement(selection.index, current);
    return;
  }
  if (mode == ViewerTransformMode::Scale)
    throw std::invalid_argument("Scale applies to scene objects only");
  auto &l = s.layers.at(selection.layer);
  double t = l.motion.start + s.time;
  if (selection.kind == ViewerSelectionKind::Target) {
    auto targets = l.targets;
    auto &v = targets.at(selection.index);
    auto frame = v.object < 0 ? ReferenceFrame{} : object_reference(v.object);
    auto target = target_to_world(v.target, frame, t);
    if (mode == ViewerTransformMode::Translate)
      target.position = value.translation;
    else
      target.orientation = value.rotation;
    v.target = target_to_local(target, frame, t);
    set_targets(selection.layer, targets);
    return;
  }
  if (selection.kind == ViewerSelectionKind::ReferenceJoint) {
    if (mode != ViewerTransformMode::Rotate)
      throw std::invalid_argument("Reference joints rotate without changing bone lengths");
    auto p = mapping_profile();
    auto &pose = selection.layer == s.mapping->source ? p.source_reference : p.target_reference;
    int parent = pose.skeleton->joints()[selection.index].parent;
    pose.local[selection.index].rotation =
        parent < 0 ? value.rotation
                   : joint_frame(pose, parent).rotation.conjugate() * value.rotation;
    set_mapping_profile(s.mapping->source, s.mapping->target, p);
    return;
  }
  if (selection.kind == ViewerSelectionKind::FootHeel ||
      selection.kind == ViewerSelectionKind::FootToe) {
    if (mode != ViewerTransformMode::Translate)
      throw std::invalid_argument("Sole landmarks translate only");
    auto p = mapping_profile();
    auto &foot = p.feet.at(selection.index);
    auto frame = joint_frame(s.display_pose(l, s.time), foot.chain[2]);
    Eigen::Vector3d local = frame.rotation.conjugate() * (value.translation - frame.translation);
    if (selection.kind == ViewerSelectionKind::FootHeel)
      foot.heel = local;
    else
      foot.toe = local;
    set_mapping_profile(s.mapping->source, s.mapping->target, p);
    return;
  }
  if (s.mapping_reference_preview || s.mapping_motion_preview || s.rest)
    throw std::logic_error("Exit pose preview before editing motion");
  t = l.motion.start + std::round(std::clamp(s.time, 0., l.motion.duration()) / l.motion.interval) *
                           l.motion.interval;
  auto initial = sample(l.motion, t), edited = initial;
  int joint = int(selection.index), parent = initial.skeleton->joints()[joint].parent;
  std::optional<IKResult> result;
  if (mode == ViewerTransformMode::Rotate)
    edited.local[joint].rotation =
        parent < 0 ? value.rotation
                   : joint_frame(initial, parent).rotation.conjugate() * value.rotation;
  else if (parent < 0)
    edited.local[joint].translation = value.translation;
  else {
    auto options = ik;
    if (options.active_joints.empty() && options.chain.empty() &&
        options.method == IKMethod::DampedLeastSquares) {
      // Local limb default. The caller can explicitly provide a larger active set.
      options.active_joints.push_back(parent);
      int root = initial.skeleton->joints()[parent].parent;
      if (root >= 0)
        options.active_joints.push_back(root);
    }
    auto targets = world_targets(selection.layer, t);
    targets.erase(std::remove_if(targets.begin(), targets.end(),
                                 [&](const auto &q) { return q.joint == joint; }),
                  targets.end());
    IKTarget target;
    target.joint = joint;
    target.position = value.translation;
    targets.push_back(target);
    result = solve_ik(initial, targets, options);
    edited = result->pose;
  }
  auto weights = radius > 0 ? temporal_influence(l.motion.start, l.motion.interval,
                                                 l.motion.frames(), t, radius)
                            : std::vector<double>(l.motion.frames(), 0);
  if (radius == 0)
    weights[std::size_t(std::llround((t - l.motion.start) / l.motion.interval))] = 1;
  auto motion = correct_pose(l.motion, initial, edited, weights);
  l.motion = std::move(motion);
  s.changed(l);
  l.solver = result;
}
} // namespace anima
