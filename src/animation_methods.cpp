// SPDX-License-Identifier: MPL-2.0
#include <algorithm>
#include <anima/animation_methods.h>
#include <anima/kinematics.h>
#include <cmath>
#include <iomanip>
#include <locale>
#include <numeric>
#include <sstream>
namespace anima {
bool operator==(const FeatureChannel &a, const FeatureChannel &b) {
  return a.name == b.name && a.unit == b.unit && a.frame == b.frame;
}
bool operator!=(const FeatureChannel &a, const FeatureChannel &b) {
  return !(a == b);
}
bool operator==(const MetricLocation &a, const MetricLocation &b) {
  return a.frame == b.frame && a.element == b.element;
}
bool operator==(const MetricDefinition &a, const MetricDefinition &b) {
  return a.name == b.name && a.unit == b.unit && a.element_kind == b.element_kind &&
         a.settings == b.settings && a.samples == b.samples;
}
namespace {
std::string precise(double value) {
  std::ostringstream out;
  out.imbue(std::locale::classic());
  out << std::setprecision(std::numeric_limits<double>::max_digits10) << value;
  return out.str();
}
template <class S> void pose_layout(const PoseT<S> &a, const PoseT<S> &b) {
  validate(b);
  if (!compatible(*a.skeleton, *b.skeleton) || a.morph_weights.size() != b.morph_weights.size())
    throw std::invalid_argument("Method pose skeleton/morph layout differs");
  for (const auto &entry : a.morph_weights) {
    const auto it = b.morph_weights.find(entry.first);
    if (it == b.morph_weights.end() || it->second.size() != entry.second.size())
      throw std::invalid_argument("Method morph channels differ");
  }
}
template <class S> void blend_request(const BlendRequestT<S> &r) {
  if (r.poses.empty() || r.weights.size() != r.poses.size())
    throw std::invalid_argument("Blend input/weight count mismatch");
  validate(r.poses.front());
  for (const auto &p : r.poses)
    pose_layout(r.poses.front(), p);
  double sum = 0;
  for (S w : r.weights) {
    if (!std::isfinite(w) || w < 0)
      throw std::invalid_argument("Blend weights must be finite and nonnegative");
    sum += double(w);
  }
  if (!std::isfinite(sum) || sum <= 0)
    throw std::invalid_argument("Blend weights need a finite positive total");
  if (!r.masks.empty() && r.masks.size() != r.poses.size())
    throw std::invalid_argument("Blend mask input count mismatch");
  for (const auto &mask : r.masks) {
    if (!mask.empty() && mask.size() != r.poses.front().local.size())
      throw std::invalid_argument("Blend mask joint count mismatch");
    for (S w : mask)
      if (!std::isfinite(w) || w < 0 || w > 1)
        throw std::invalid_argument("Blend masks must be in [0,1]");
  }
}
void feature_layout_valid(const std::vector<FeatureChannel> &layout) {
  if (layout.empty())
    throw std::invalid_argument("Empty feature layout");
  std::set<std::string> names;
  for (const auto &channel : layout)
    if (channel.name.empty() || channel.unit.empty() || channel.frame.empty() ||
        !names.insert(channel.name).second)
      throw std::invalid_argument("Feature channels require unique names, units, and frames");
}
template <class S>
void feature_input(const MotionAssetT<S> &a, const FeatureOptions &o, const std::string &unit) {
  validate(a.motion);
  if (unit.empty() || o.root < 0 || o.root >= int(a.motion.skeleton->size()) || o.windows.empty() ||
      !o.forward.allFinite() || o.forward.norm() < 1e-8)
    throw std::invalid_argument("Invalid feature options/unit");
  for (int joint : o.joints)
    if (joint < 0 || joint >= int(a.motion.skeleton->size()))
      throw std::invalid_argument("Invalid feature joint");
  for (double t : o.windows)
    if (!std::isfinite(t))
      throw std::invalid_argument("Nonfinite feature window");
  for (double t : o.trajectory_times)
    if (!std::isfinite(t))
      throw std::invalid_argument("Nonfinite feature trajectory time");
  if (o.contacts) {
    if (!a.contacts)
      throw std::invalid_argument("Contact features require contact annotations");
    validate(*a.contacts);
    if (!a.contacts->detection_valid || !compatible(*a.motion.skeleton, *a.contacts->skeleton))
      throw std::invalid_argument(
          "Feature contacts must be current and compatible with the motion");
  }
}
template <class S> void measurement_input(const EvaluationContextT<S> &c) {
  if (!c.motion)
    throw std::invalid_argument("Missing measurement motion");
  validate(*c.motion);
  const auto &m = *c.motion;
  const auto &o = c.options;
  if (!std::isfinite(o.length_scale) || o.length_scale <= 0 || o.length_unit.empty() ||
      o.root < 0 || o.root >= int(m.skeleton->size()) ||
      (o.alignment != EvaluationAlignment::None &&
       o.alignment != EvaluationAlignment::FirstRootPlanar))
    throw std::invalid_argument("Invalid measurement scale/unit/root/alignment");
  std::set<int> joints;
  for (int j : o.joints)
    if (j < 0 || j >= int(m.skeleton->size()) || !joints.insert(j).second)
      throw std::invalid_argument("Invalid/duplicate measurement joint");
  std::set<std::size_t> transitions;
  for (auto f : o.transition_frames)
    if (!f || f >= m.frames() || !transitions.insert(f).second)
      throw std::invalid_argument("Invalid/duplicate measurement transition");
  if (c.reference) {
    validate(*c.reference);
    if (!compatible(*m.skeleton, *c.reference->skeleton) || m.frames() != c.reference->frames() ||
        std::abs(m.start - c.reference->start) > 1e-9 ||
        std::abs(m.interval - c.reference->interval) > 1e-9)
      throw std::invalid_argument("Measurement reference skeleton/sample grid differs");
  } else if (o.alignment != EvaluationAlignment::None)
    throw std::invalid_argument("Measurement alignment needs a reference");
  const auto pose = sample(m, m.start);
  (void)enforce_joint_limits(pose, o.limits);
  if (!c.obstacles.empty() && c.colliders.empty())
    throw std::invalid_argument("Measurement obstacles require colliders");
  for (const auto &collider : c.colliders)
    if (collider.joint < 0 || collider.joint >= int(m.skeleton->size()) ||
        !std::isfinite(collider.radius) || collider.radius < 0)
      throw std::invalid_argument("Invalid measurement collider");
  for (const auto &obstacle : c.obstacles)
    (void)surface_query(obstacle, Vec3<S>(Vec3<S>::Zero()));
  if (c.contacts) {
    validate(*c.contacts);
    if (!compatible(*m.skeleton, *c.contacts->skeleton) ||
        std::abs(m.start - c.contacts->start) > 1e-9 || std::abs(m.end() - c.contacts->end) > 1e-9)
      throw std::invalid_argument("Measurement contact schedule differs from motion");
  }
}
template <class S>
void metric_layout_valid(const std::vector<MetricDefinition> &layout,
                         const EvaluationContextT<S> &c) {
  std::set<std::string> names;
  for (const auto &d : layout) {
    if (d.name.empty() || d.unit.empty() || !names.insert(d.name).second)
      throw std::invalid_argument("Metrics require unique names and units");
    std::size_t elements = 0;
    if (d.element_kind == "joint")
      elements = c.motion->skeleton->size();
    else if (d.element_kind == "attachment")
      elements = c.contacts ? c.contacts->attachments.size() : 0;
    else if (d.element_kind == "collider")
      elements = c.colliders.size();
    else if (d.element_kind != "frame")
      throw std::invalid_argument("Unknown metric element kind");
    for (const auto &setting : d.settings)
      if (setting.first.empty() || setting.second.empty())
        throw std::invalid_argument("Metric settings require named values");
    std::set<std::pair<std::size_t, int>> locations;
    for (const auto &s : d.samples)
      if (s.frame >= c.motion->frames() ||
          (d.element_kind == "frame" ? s.element != -1
                                     : s.element < 0 || std::size_t(s.element) >= elements) ||
          !locations.emplace(s.frame, s.element).second)
        throw std::invalid_argument("Invalid/duplicate metric observation location");
  }
}
template <class S> std::vector<FeatureChannel> expected_features(const FeatureRequestT<S> &r) {
  return r.expected_layout.empty() ? motion_feature_layout(*r.asset, r.options, r.length_unit)
                                   : r.expected_layout;
}
template <class S> std::vector<MetricDefinition> expected_metrics(const MeasurementRequestT<S> &r) {
  return r.expected_metrics ? *r.expected_metrics : motion_metric_layout(r.context);
}
template <class A, class B> bool exact(const A &a, const B &b) {
  return a.rows() == b.rows() && a.cols() == b.cols() && (a.array() == b.array()).all();
}
template <class S> bool prepared_mesh_matches(const SkinnedMeshT<S> &a, const SkinnedMeshT<S> &b) {
  if (a.mesh_node != b.mesh_node || !exact(a.positions, b.positions) ||
      !exact(a.triangles, b.triangles) || !exact(a.weights, b.weights) ||
      a.joint_nodes != b.joint_nodes || a.inverse_bind.size() != b.inverse_bind.size() ||
      a.morph_defaults != b.morph_defaults || a.morph_targets.size() != b.morph_targets.size())
    return false;
  for (std::size_t k = 0; k < a.inverse_bind.size(); ++k)
    if (!exact(a.inverse_bind[k], b.inverse_bind[k]))
      return false;
  for (std::size_t k = 0; k < a.morph_targets.size(); ++k)
    if (!exact(a.morph_targets[k].positions, b.morph_targets[k].positions))
      return false;
  return true;
}
template <class S> void geometric_normals(DeformedMeshT<S> &out, const SkinnedMeshT<S> &mesh) {
  out.normals = vertex_normals(out.positions, mesh.triangles);
  for (Eigen::Index i = 0; i < out.tangents.rows(); ++i) {
    const Vec3<S> n = out.normals.row(i).transpose();
    Vec3<S> t = out.tangents.row(i).head(3).transpose();
    t -= n * n.dot(t);
    if (n.norm() <= S(1e-12) || t.norm() <= S(1e-12))
      throw std::domain_error("Geometric normal cannot support a tangent frame");
    out.tangents.row(i).head(3) = t.normalized().transpose();
  }
}
std::set<std::string> blend_capabilities(bool multiple) {
  std::set<std::string> caps{"masks", "morphs", "scale", "translation"};
  if (multiple)
    caps.insert("multiple_inputs");
  return caps;
}
} // namespace
template <class S>
std::vector<FeatureChannel> motion_feature_layout(const MotionAssetT<S> &a, const FeatureOptions &o,
                                                  const std::string &unit) {
  feature_input(a, o, unit);
  std::vector<FeatureChannel> out;
  const auto joint = [&](int j) {
    return std::to_string(j) + ":" + a.motion.skeleton->joints()[j].name;
  };
  const std::string root = joint(o.root);
  const std::string heading = "query-heading(Y-up,root=" + root +
                              ",forward=" + precise(o.forward.x()) + "," + precise(o.forward.y()) +
                              "," + precise(o.forward.z()) + ")";
  const std::string axes = o.root_relative ? heading : "world(Y-up)";
  const std::string position_frame =
      o.root_relative ? heading + ",origin=query-root" : "world(Y-up)";
  auto scalar = [&](const std::string &name, const std::string &u, const std::string &frame) {
    out.push_back({name, u, frame});
  };
  auto xyz = [&](const std::string &name, const std::string &u, const std::string &frame) {
    for (const char *axis : {"x", "y", "z"})
      scalar(name + "." + axis, u, frame);
  };
  for (std::size_t w = 0; w < o.windows.size(); ++w) {
    const std::string window = "window[" + std::to_string(w) + "](" + precise(o.windows[w]) + "s)";
    for (std::size_t k = 0; k < o.joints.size(); ++k) {
      const std::string base =
          window + ".joint[" + std::to_string(k) + "](" + joint(o.joints[k]) + ")";
      if (o.positions)
        xyz(base + ".position", unit, position_frame);
      if (o.velocities)
        xyz(base + ".velocity", unit + "/s", axes);
      if (o.orientations) {
        xyz(base + ".rotation.column0", "1", axes);
        xyz(base + ".rotation.column1", "1", axes);
      }
      if (o.contacts)
        scalar(base + ".contact", "1", "contact-annotation");
    }
  }
  if (o.root_features) {
    xyz("root(" + root + ").velocity", unit + "/s", axes);
    scalar("root(" + root + ").heading_velocity", "rad/s",
           "world-Y,forward=" + precise(o.forward.x()) + "," + precise(o.forward.y()) + "," +
               precise(o.forward.z()));
    scalar("root(" + root + ").height", unit, "world-Y");
  }
  for (std::size_t k = 0; k < o.trajectory_times.size(); ++k) {
    const std::string base = "trajectory[" + std::to_string(k) + "](" +
                             precise(o.trajectory_times[k]) + "s).root(" + root + ")";
    xyz(base + ".position", unit, position_frame);
    xyz(base + ".forward", "1",
        axes + ",forward=" + precise(o.forward.x()) + "," + precise(o.forward.y()) + "," +
            precise(o.forward.z()));
  }
  feature_layout_valid(out);
  return out;
}
template <class S>
std::vector<MetricDefinition> motion_metric_layout(const EvaluationContextT<S> &c) {
  measurement_input(c);
  const auto &m = *c.motion;
  const auto &o = c.options;
  auto joints = o.joints;
  if (joints.empty())
    for (std::size_t j = 0; j < m.skeleton->size(); ++j)
      joints.push_back(int(j));
  std::string selected;
  for (int j : joints)
    selected += (selected.empty() ? "" : ",") + std::to_string(j);
  const std::map<std::string, std::string> settings{
      {"alignment", o.alignment == EvaluationAlignment::None ? "none" : "first-root-planar"},
      {"length_scale", precise(o.length_scale)},
      {"root", std::to_string(o.root)},
      {"joints", selected}};
  std::vector<MetricDefinition> out;
  auto create = [&](std::string name, std::string unit, std::string kind) -> MetricDefinition & {
    out.push_back({std::move(name), std::move(unit), std::move(kind), settings, {}});
    return out.back();
  };
  auto dense = [&](std::string name, std::string unit, const std::vector<int> &elements,
                   std::string kind = "joint") -> MetricDefinition & {
    auto &d = create(std::move(name), std::move(unit), std::move(kind));
    for (std::size_t f = 0; f < m.frames(); ++f)
      for (int e : elements)
        d.samples.push_back({f, e});
    return d;
  };
  if (c.reference) {
    dense("joint_position_error", o.length_unit, joints);
    dense("root_position_error", o.length_unit, {o.root});
    dense("root_heading_error", "rad", {o.root});
    if (o.rotation_errors)
      dense("joint_rotation_error", "rad", joints);
  }
  if (!o.limits.empty()) {
    std::vector<int> elements;
    for (const auto &l : o.limits)
      elements.push_back(l.joint);
    dense("joint_limit_violation", "rad", elements);
  }
  if (!c.colliders.empty()) {
    std::vector<int> elements(c.colliders.size());
    std::iota(elements.begin(), elements.end(), 0);
    dense("penetration_depth", o.length_unit, elements, "collider")
        .settings["aggregation_over_obstacles"] = "maximum depth per collider";
  }
  if (!o.transition_frames.empty()) {
    auto frames = o.transition_frames;
    std::sort(frames.begin(), frames.end());
    for (int kind = 0; kind < (o.rotation_errors ? 2 : 1); ++kind) {
      auto &d = create(kind ? "transition_rotation_jump" : "transition_position_jump",
                       kind ? "rad" : o.length_unit, "joint");
      for (auto f : frames)
        for (int j : joints)
          d.samples.push_back({f, j});
    }
  }
  if (o.derivatives) {
    const std::string names[]{"joint_speed", "joint_acceleration", "joint_jerk"};
    for (int order = 1; order <= 3; ++order)
      if (m.frames() > std::size_t(order)) {
        auto &d = dense(names[order - 1],
                        o.length_unit + (order == 1   ? "/s"
                                         : order == 2 ? "/s^2"
                                                      : "/s^3"),
                        joints);
        d.settings["derivative_stencil"] = std::to_string(std::min<std::size_t>(5, m.frames()));
      }
  }
  if (c.contacts) {
    const auto first = out.size();
    create("contact_position_error", o.length_unit, "attachment");
    create("contact_orientation_error", "rad", "attachment");
    create("contact_sliding_speed", o.length_unit + "/s", "attachment");
    create("contact_angular_speed", "rad/s", "attachment");
    for (std::size_t i = first; i < out.size(); ++i) {
      out[i].settings["contact_reference"] = "requested attachment in its moving reference frame";
      out[i].settings["contact_schedule_start"] = precise(c.contacts->start);
    }
    // Match the support of the native smooth fades, including floating-point underflow.
    // contact_diagnostics visits attachments first and frames second.
    for (std::size_t k = 0; k < c.contacts->attachments.size(); ++k) {
      const auto &a = c.contacts->attachments[k];
      bool previous = false;
      for (std::size_t f = 0; f < m.frames(); ++f) {
        const double t = m.start + f * m.interval;
        const double strength = contact_strength(a, t);
        const bool active = strength > 0;
        if (!active) {
          previous = false;
          continue;
        }
        if (a.local_target.position) {
          out[first].samples.push_back({f, int(k)});
          if (previous)
            out[first + 2].samples.push_back({f, int(k)});
        }
        if (a.local_target.orientation) {
          out[first + 1].samples.push_back({f, int(k)});
          if (previous)
            out[first + 3].samples.push_back({f, int(k)});
        }
        previous = true;
      }
    }
  }
  metric_layout_valid(out, c);
  return out;
}
template <class S> std::set<std::string> method_requirements(const BlendRequestT<S> &r) {
  blend_request(r);
  std::set<std::string> caps{"translation", "scale"};
  if (r.poses.size() != 2)
    caps.insert("multiple_inputs");
  if (!r.masks.empty())
    caps.insert("masks");
  if (!r.poses.front().morph_weights.empty())
    caps.insert("morphs");
  return caps;
}
template <class S> std::set<std::string> method_requirements(const DeformationRequestT<S> &r) {
  if (!r.mesh)
    throw std::invalid_argument("Missing deformation mesh");
  validate(r.pose);
  validate(*r.mesh, *r.pose.skeleton);
  if (r.options.normals != NormalOutput::PreserveInput &&
      r.options.normals != NormalOutput::Geometric)
    throw std::invalid_argument("Unknown deformation normal policy");
  const auto found = r.pose.morph_weights.find(r.mesh->mesh_node);
  const auto &weights =
      found == r.pose.morph_weights.end() ? r.mesh->morph_defaults : found->second;
  if (weights.size() != r.mesh->morph_targets.size())
    throw std::invalid_argument("Deformation morph layout differs");
  std::set<std::string> caps{r.options.normals == NormalOutput::Geometric ? "geometric_normals"
                                                                          : "transported_normals"};
  if (r.options.tangents && r.mesh->tangents.size())
    caps.insert("tangents");
  if (!r.mesh->morph_targets.empty())
    caps.insert("morphs");
  for (const auto &target : r.mesh->morph_targets)
    if (target.tangents.size() && !r.mesh->tangents.size())
      throw std::invalid_argument("Tangent morph requires base tangents");
  const auto globals = forward_kinematics(r.pose);
  auto nonrigid = [](const Mat4<S> &matrix) {
    if (!matrix.allFinite())
      throw std::invalid_argument("Nonfinite deformation skin map");
    const Mat3<S> linear = matrix.template block<3, 3>(0, 0);
    return !(linear.transpose() * linear).isApprox(Mat3<S>::Identity(), S(1e-5)) ||
           std::abs(linear.determinant() - S(1)) > S(1e-5) ||
           !matrix.row(3).isApprox(Eigen::Matrix<S, 1, 4>(0, 0, 0, 1), S(1e-6));
  };
  if (r.mesh->joint_nodes.empty()) {
    if (nonrigid(globals[r.mesh->mesh_node]))
      caps.insert("affine_mesh_transform");
  } else {
    for (std::size_t k = 0; k < r.mesh->joint_nodes.size(); ++k)
      if (nonrigid(Mat4<S>(globals[r.mesh->joint_nodes[k]] * r.mesh->inverse_bind[k])))
        caps.insert("affine_skin_maps");
  }
  return caps;
}
template <class S> std::set<std::string> method_requirements(const FeatureRequestT<S> &r) {
  if (!r.asset || !std::isfinite(r.time))
    throw std::invalid_argument("Missing feature asset/invalid time");
  feature_input(*r.asset, r.options, r.length_unit);
  feature_layout_valid(expected_features(r));
  std::set<std::string> caps;
  const auto &o = r.options;
  if (o.positions)
    caps.insert("positions");
  if (o.velocities)
    caps.insert("velocities");
  if (o.orientations)
    caps.insert("orientations");
  if (o.contacts)
    caps.insert("contacts");
  if (o.root_features)
    caps.insert("root_features");
  if (o.root_relative)
    caps.insert("root_relative");
  if (!o.trajectory_times.empty())
    caps.insert("trajectory");
  if (o.windows != std::vector<double>{0})
    caps.insert("windows");
  return caps;
}
template <class S> std::set<std::string> method_requirements(const MeasurementRequestT<S> &r) {
  measurement_input(r.context);
  metric_layout_valid(expected_metrics(r), r.context);
  std::set<std::string> caps;
  const auto &c = r.context;
  if (c.reference)
    caps.insert("reference");
  if (c.contacts)
    caps.insert("contacts");
  if (!c.colliders.empty())
    caps.insert("collisions");
  if (c.options.derivatives)
    caps.insert("derivatives");
  if (!c.options.limits.empty())
    caps.insert("limits");
  if (!c.options.transition_frames.empty())
    caps.insert("transitions");
  if (c.options.alignment != EvaluationAlignment::None)
    caps.insert("alignment");
  return caps;
}
template <class S> void check_method_result(const BlendRequestT<S> &r, PoseT<S> &out) {
  pose_layout(r.poses.front(), out);
  for (std::size_t j = 0; j < out.local.size(); ++j) {
    bool active = false;
    for (std::size_t k = 0; k < r.poses.size(); ++k)
      active |= r.weights[k] > 0 && (r.masks.empty() || r.masks[k].empty() || r.masks[k][j] > 0);
    if (active)
      continue;
    const auto &a = r.poses.front().local[j];
    const auto &b = out.local[j];
    if (!a.translation.isApprox(b.translation, S(1e-6)) || !a.scale.isApprox(b.scale, S(1e-6)) ||
        angular_distance(a.rotation, b.rotation) > S(1e-5))
      throw std::invalid_argument("Blend changed a zero-total joint");
    const auto found = r.poses.front().morph_weights.find(int(j));
    if (found != r.poses.front().morph_weights.end() &&
        out.morph_weights.at(int(j)) != found->second)
      throw std::invalid_argument("Blend changed zero-total morph channels");
  }
}
template <class S>
void check_method_result(const DeformationRequestT<S> &r, DeformationResultT<S> &out) {
  const auto n = r.mesh->positions.rows();
  auto matrix = [&](const Matrix<S> &m, int columns) {
    if (m.rows() != n || m.cols() != columns || !m.allFinite())
      throw std::invalid_argument("Invalid deformed attribute dimensions/data");
  };
  matrix(out.mesh.positions, 3);
  matrix(out.mesh.normals, 3);
  if (r.options.tangents && r.mesh->tangents.size())
    matrix(out.mesh.tangents, 4);
  else if (out.mesh.tangents.size())
    throw std::invalid_argument("Unexpected deformation tangents");
  for (Eigen::Index i = 0; i < n; ++i) {
    const S length = out.mesh.normals.row(i).norm();
    if (length > S(1e-6) && std::abs(length - S(1)) > S(2e-4))
      throw std::invalid_argument("Deformed normals must be unit or zero");
    if (out.mesh.tangents.size()) {
      const auto t = out.mesh.tangents.row(i).template head<3>();
      if (std::abs(t.norm() - S(1)) > S(2e-4) || length < S(1e-6) ||
          std::abs(t.dot(out.mesh.normals.row(i))) > S(2e-4) ||
          std::abs(std::abs(out.mesh.tangents(i, 3)) - S(1)) > S(2e-4))
        throw std::invalid_argument("Invalid deformed tangent frame");
    }
  }
  if (r.options.normals == NormalOutput::Geometric &&
      !out.mesh.normals.isApprox(vertex_normals(out.mesh.positions, r.mesh->triangles), S(2e-4)))
    throw std::invalid_argument("Deformation normals do not match output triangles");
  if (!out.rank_diagnostics_available && !out.rank_deficient_vertices.empty())
    throw std::invalid_argument("Rank diagnostics supplied without availability");
  std::set<int> ranks;
  for (int v : out.rank_deficient_vertices)
    if (v < 0 || v >= n || !ranks.insert(v).second)
      throw std::invalid_argument("Invalid/duplicate rank-deficient vertex");
}
template <class S> void check_method_result(const FeatureRequestT<S> &r, FeatureResultT<S> &out) {
  feature_layout_valid(out.layout);
  if (out.layout != expected_features(r) || out.values.size() != Eigen::Index(out.layout.size()) ||
      !out.values.allFinite())
    throw std::invalid_argument("Feature result layout/dimensions/data differ from contract");
}
template <class S>
void check_method_result(const MeasurementRequestT<S> &r, EvaluationResult &out) {
  const auto definitions = expected_metrics(r);
  if (out.metrics.size() != definitions.size())
    throw std::invalid_argument("Measurement result omitted/added metric series");
  const auto &c = r.context;
  for (std::size_t k = 0; k < definitions.size(); ++k) {
    const auto &d = definitions[k];
    const auto &m = out.metrics[k];
    if (m.name != d.name || m.unit != d.unit || m.element_kind != d.element_kind ||
        m.settings != d.settings || m.input_id != c.input_id || m.reference_id != c.reference_id ||
        m.samples.size() != d.samples.size())
      throw std::invalid_argument("Measurement series metadata/observations differ from contract");
    for (std::size_t i = 0; i < m.samples.size(); ++i) {
      const auto &s = m.samples[i];
      const double time = c.motion->start + d.samples[i].frame * c.motion->interval;
      // Bound round-off without allowing a neighboring sample on a tiny grid.
      const double tolerance =
          std::min(c.motion->interval * .01,
                   16 * std::numeric_limits<double>::epsilon() * std::max(1., std::abs(time)));
      if (s.frame != d.samples[i].frame || s.element != d.samples[i].element ||
          !std::isfinite(s.time) || !std::isfinite(s.value) || std::abs(s.time - time) > tolerance)
        throw std::invalid_argument("Measurement sample time/location/value violates contract");
    }
  }
  for (const auto &warning : out.warnings)
    if (warning.empty())
      throw std::invalid_argument("Empty measurement warning");
}
template <class S> BlendMethodAdapterT<S> make_weighted_blend_method() {
  return {{"Weighted quaternion blend",
           "Normalized masked translation, scale, morph, and quaternion blending.", "",
           "Uses the native weighted_blend rotation average.", blend_capabilities(true),
           "anima.blend.weighted", 1},
          [](const BlendRequestT<S> &r) { return weighted_blend(r.poses, r.weights, r.masks); }};
}
template <class S> BlendMethodAdapterT<S> make_pairwise_blend_method() {
  return {{"Pairwise SLERP blend", "Two-input shortest-arc SLERP with normalized per-input masks.",
           "",
           "Effective interpolation is second weight divided by the joint's total; zero total "
           "keeps first.",
           blend_capabilities(false), "anima.blend.pairwise", 1},
          [](const BlendRequestT<S> &r) {
            if (r.poses.size() != 2)
              throw std::invalid_argument("Pairwise blending requires exactly two inputs");
            const double sum = double(r.weights[0]) + double(r.weights[1]);
            std::vector<S> mask(r.poses.front().local.size());
            for (std::size_t j = 0; j < mask.size(); ++j) {
              // Normalize before masking, matching weighted_blend and avoiding overflow.
              const S a = S(double(r.weights[0]) / sum) *
                          (r.masks.empty() || r.masks[0].empty() ? S(1) : r.masks[0][j]);
              const S b = S(double(r.weights[1]) / sum) *
                          (r.masks.empty() || r.masks[1].empty() ? S(1) : r.masks[1][j]);
              mask[j] = a + b > 0 ? b / (a + b) : S(0);
            }
            return blend(r.poses[0], r.poses[1], S(1), mask);
          }};
}
template <class S> DeformationMethodAdapterT<S> make_deformation_method(SkinningMethod method) {
  if (method != SkinningMethod::LinearBlend && method != SkinningMethod::DualQuaternion)
    throw std::invalid_argument("Unknown deformation method");
  const bool dq = method == SkinningMethod::DualQuaternion;
  std::set<std::string> capabilities{"geometric_normals", "transported_normals", "tangents",
                                     "morphs", "affine_mesh_transform"};
  if (!dq)
    capabilities.insert("affine_skin_maps");
  return {{dq ? "Dual quaternion skinning" : "Linear blend skinning",
           "Native skinning with explicit normal and tangent output policies.", "", "",
           capabilities, dq ? "anima.deform.dqs" : "anima.deform.lbs", 1},
          [method](const DeformationRequestT<S> &r) {
            DeformationResultT<S> out;
            if (!r.options.tangents && r.mesh->tangents.size()) {
              auto mesh = *r.mesh;
              mesh.tangents.resize(0, 0);
              for (auto &target : mesh.morph_targets)
                target.tangents.resize(0, 0);
              out.mesh = deform_mesh(mesh, r.pose, method);
            } else
              out.mesh = deform_mesh(*r.mesh, r.pose, method);
            if (r.options.normals == NormalOutput::Geometric)
              geometric_normals(out.mesh, *r.mesh);
            return out;
          }};
}
template <class S>
DeformationMethodAdapterT<S> make_delta_mush_method(const DeltaMushModelT<S> &model) {
  if (!model.skeleton)
    throw std::invalid_argument("Missing prepared Delta Mush skeleton");
  validate(model.mesh, *model.skeleton);
  return {{"Prepared Direct Delta Mush",
           "Evaluate cached full-SVD Direct Delta Mush moments.",
           "Le and Lewis, Direct Delta Mush (2019)",
           "Native full-SVD v0, geometric normals, fixed prepared morph shape, and proper rigid "
           "skin maps.",
           {"geometric_normals", "morphs"},
           "anima.deform.delta_mush",
           1},
          [model](const DeformationRequestT<S> &r) {
            if (!prepared_mesh_matches(model.mesh, *r.mesh))
              throw std::invalid_argument(
                  "Prepared Delta Mush geometry/binding differs; reprepare the mesh");
            DeformationResultT<S> out;
            out.mesh = deform_delta_mush(model, r.pose, &out.rank_deficient_vertices);
            out.rank_diagnostics_available = true;
            return out;
          }};
}
template <class S> FeatureMethodAdapterT<S> make_feature_method() {
  return {{"Motion features",
           "Native windowed joint, root, contact, and trajectory features.",
           "",
           "",
           {"positions", "velocities", "orientations", "contacts", "root_features", "root_relative",
            "trajectory", "windows"},
           "anima.features.motion",
           1},
          [](const FeatureRequestT<S> &r) {
            auto layout = motion_feature_layout(*r.asset, r.options, r.length_unit);
            if (!r.expected_layout.empty() && r.expected_layout != layout)
              throw std::invalid_argument(
                  "Native feature method does not implement the requested layout");
            return FeatureResultT<S>{motion_features(*r.asset, r.time, r.options),
                                     std::move(layout)};
          }};
}
template <class S> MeasurementMethodAdapterT<S> make_measurement_method() {
  return {
      {"Motion measurements",
       "Native reference, derivative, transition, limit, and contact measurements.",
       "",
       "",
       {"reference", "contacts", "collisions", "derivatives", "limits", "transitions", "alignment"},
       "anima.measure.evaluate",
       1},
      [](const MeasurementRequestT<S> &r) {
        if (r.expected_metrics && *r.expected_metrics != motion_metric_layout(r.context))
          throw std::invalid_argument(
              "Native measurement method does not implement the requested metrics");
        return evaluate_motion(r.context);
      }};
}
template <class S>
MethodDiagnostics method_diagnostics(const BlendRequestT<S> &r, const PoseT<S> &out) {
  return {"completed",
          {{"inputs", "count", "request", double(r.poses.size())},
           {"joints", "count", "skeleton", double(out.local.size())}},
          {}};
}
template <class S>
MethodDiagnostics method_diagnostics(const DeformationRequestT<S> &r,
                                     const DeformationResultT<S> &out) {
  MethodDiagnostics d{"completed",
                      {{"vertices", "count", "mesh", double(out.mesh.positions.rows())},
                       {"rank_deficient_vertices", "count", "mesh",
                        out.rank_diagnostics_available
                            ? std::optional<double>(double(out.rank_deficient_vertices.size()))
                            : std::nullopt}},
                      {}};
  if (r.options.normals == NormalOutput::Geometric) {
    std::size_t zero = 0;
    for (Eigen::Index i = 0; i < out.mesh.normals.rows(); ++i)
      zero += out.mesh.normals.row(i).squaredNorm() == S(0);
    d.measurements.push_back({"zero_normals", "count", "mesh", double(zero)});
  }
  return d;
}
template <class S>
MethodDiagnostics method_diagnostics(const FeatureRequestT<S> &r, const FeatureResultT<S> &out) {
  return {"completed",
          {{"dimensions", "count", "feature-layout", double(out.values.size())},
           {"query_time", "s", "motion-timeline", r.time}},
          {}};
}
template <class S>
MethodDiagnostics method_diagnostics(const MeasurementRequestT<S> &, const EvaluationResult &out) {
  std::size_t observations = 0, empty = 0;
  for (const auto &metric : out.metrics) {
    observations += metric.samples.size();
    empty += metric.samples.empty();
  }
  return {"completed",
          {{"series", "count", "metrics", double(out.metrics.size())},
           {"observations", "count", "metrics", double(observations)},
           {"empty_series", "count", "metrics", double(empty)}},
          out.warnings};
}
#define INSTANTIATE(S)                                                                             \
  template std::vector<FeatureChannel> motion_feature_layout(                                      \
      const MotionAssetT<S> &, const FeatureOptions &, const std::string &);                       \
  template std::vector<MetricDefinition> motion_metric_layout(const EvaluationContextT<S> &);      \
  template std::set<std::string> method_requirements(const BlendRequestT<S> &);                    \
  template std::set<std::string> method_requirements(const DeformationRequestT<S> &);              \
  template std::set<std::string> method_requirements(const FeatureRequestT<S> &);                  \
  template std::set<std::string> method_requirements(const MeasurementRequestT<S> &);              \
  template void check_method_result(const BlendRequestT<S> &, PoseT<S> &);                         \
  template void check_method_result(const DeformationRequestT<S> &, DeformationResultT<S> &);      \
  template void check_method_result(const FeatureRequestT<S> &, FeatureResultT<S> &);              \
  template void check_method_result(const MeasurementRequestT<S> &, EvaluationResult &);           \
  template MethodDiagnostics method_diagnostics(const BlendRequestT<S> &, const PoseT<S> &);       \
  template MethodDiagnostics method_diagnostics(const DeformationRequestT<S> &,                    \
                                                const DeformationResultT<S> &);                    \
  template MethodDiagnostics method_diagnostics(const FeatureRequestT<S> &,                        \
                                                const FeatureResultT<S> &);                        \
  template MethodDiagnostics method_diagnostics(const MeasurementRequestT<S> &,                    \
                                                const EvaluationResult &);                         \
  template BlendMethodAdapterT<S> make_weighted_blend_method();                                    \
  template BlendMethodAdapterT<S> make_pairwise_blend_method();                                    \
  template DeformationMethodAdapterT<S> make_deformation_method(SkinningMethod);                   \
  template DeformationMethodAdapterT<S> make_delta_mush_method(const DeltaMushModelT<S> &);        \
  template FeatureMethodAdapterT<S> make_feature_method();                                         \
  template MeasurementMethodAdapterT<S> make_measurement_method();
INSTANTIATE(float)
INSTANTIATE(double)
#undef INSTANTIATE
} // namespace anima
