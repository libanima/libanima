// SPDX-License-Identifier: MPL-2.0
#include "procedural.h"
#ifdef ANIMA_CLASSICAL_VIEWER
#include <anima/viewer.h>
#endif
#include <iostream>
using namespace anima;
std::shared_ptr<const Skeleton> chain_rig(int count) {
  std::vector<Joint> joints(count);
  for (int j = 0; j < count; ++j) {
    joints[j].name = j == 0 ? "Forearm" : j == count - 1 ? "Wrist" : "Twist" + std::to_string(j);
    joints[j].parent = j - 1;
    joints[j].rest.translation =
        j ? Eigen::Vector3d(1. / (count - 1), 0, 0) : Eigen::Vector3d(-.5, 1, 0);
  }
  return std::make_shared<const Skeleton>(joints);
}
Character orientation_markers(std::shared_ptr<const Skeleton> rig) {
  Character c;
  c.skeleton = rig;
  c.name = "Chain orientation markers";
  auto globals = forward_kinematics(rest_pose(rig));
  for (std::size_t j = 0; j < rig->size(); ++j) {
    auto mesh = examples::box({.035, .26, .025}, {.3, .46, .64, 1}).meshes[0];
    for (Eigen::Index r = 0; r < mesh.positions.rows(); ++r) {
      Eigen::Vector3d p = mesh.positions.row(r).transpose();
      p.y() -= .13;
      p += globals[j].block<3, 1>(0, 3);
      mesh.positions.row(r) = p.transpose();
    }
    mesh.joint_nodes = {int(j)};
    mesh.inverse_bind = {globals[j].inverse()};
    mesh.weights = Eigen::MatrixXd::Ones(mesh.positions.rows(), 1);
    c.meshes.push_back(mesh);
  }
  validate(c);
  return c;
}
int main(int argc, char **argv) {
  try {
    auto source = chain_rig(2), target = chain_rig(5);
    SampledMotion motion;
    motion.skeleton = source;
    motion.interval = 1. / 30;
    for (int f = 0; f <= 60; ++f) {
      auto pose = rest_pose(source);
      pose.local[1].rotation =
          Eigen::AngleAxisd(1.8 * f * motion.interval, Eigen::Vector3d::UnitX());
      motion.local.insert(motion.local.end(), pose.local.begin(), pose.local.end());
    }
    auto map = map_by_name(*source, *target);
    auto profile = make_retarget_profile(source, target, map);
    auto baseline = retarget(motion, profile).motion;
    profile.options.rotation_chains.push_back(make_rotation_chain(
        profile.source_reference, 0, 1, profile.target_reference, 0, 4, ChainRotationMode::Twist));
    auto distributed = retarget(motion, profile).motion;
    double position_error = 0, rotation_error = 0;
    for (std::size_t f = 0; f < motion.frames(); ++f) {
      auto a = sample(baseline, f * motion.interval), b = sample(distributed, f * motion.interval);
      auto ga = forward_kinematics(a), gb = forward_kinematics(b);
      position_error = std::max(position_error,
                                (ga.back().block<3, 1>(0, 3) - gb.back().block<3, 1>(0, 3)).norm());
      rotation_error = std::max(
          rotation_error,
          Eigen::Quaterniond(Eigen::Matrix3d(ga.back().block<3, 3>(0, 0)))
              .angularDistance(Eigen::Quaterniond(Eigen::Matrix3d(gb.back().block<3, 3>(0, 0)))));
    }
    if (position_error > 1e-9 || rotation_error > 1e-9)
      throw std::runtime_error("Terminal transform changed");
    std::cout << "Source joints: 2; target joints: 5\nMaximum terminal position change: "
              << position_error << " m\nMaximum terminal orientation change: " << rotation_error
              << " rad\n";
    if (argc > 1) {
#ifdef ANIMA_CLASSICAL_VIEWER
      Viewer viewer;
      auto character = orientation_markers(target);
      auto neutral = character;
      for (auto &mesh : neutral.meshes)
        mesh.material.base_color = {.48, .55, .62, 1};
      viewer.add_character(neutral, baseline, "Endpoint transfer");
      viewer.add_character(character, distributed, "Distributed twist");
      viewer.set_mesh_visible(true);
      viewer.set_color(0, {.48f, .55f, .62f});
      viewer.set_color(1, {.30f, .46f, .64f});
      viewer.set_head_joint(0, -1);
      viewer.set_head_joint(1, -1);
      viewer.set_camera({{0, 1, 0}, .2f, .35f, 1.3f});
      viewer.set_time(1);
      viewer.set_playing(false);
      auto environment = viewer_style(ViewerStyle::Studio);
      environment.grid = false;
      viewer.set_environment(environment);
      ViewerOptions options;
      options.title = "libanima | Chain rotation transfer";
      options.width = 1500;
      options.height = 500;
      if (argc == 3 && std::string(argv[1]) == "--capture") {
        options.visible = false;
        options.frame_limit = 3;
        options.show_controls = false;
        options.capture = argv[2];
        options.throw_on_render_error = true;
      } else if (argc == 3 && std::string(argv[1]) == "--sequence") {
        // Fixed-rate capture below.
      } else if (argc == 2 && std::string(argv[1]) == "--view")
        viewer.set_playing(true);
      else
        throw std::invalid_argument("Use --view, --capture file.png, or --sequence directory");
      if (argc == 3 && std::string(argv[1]) == "--sequence") {
        ViewerCapture sequence;
        sequence.width = 1500;
        sequence.height = 500;
        sequence.fps = 30;
        sequence.begin = 0;
        sequence.end = 2;
        viewer.capture_sequence(argv[2], sequence);
      } else
        viewer.launch(options);
#else
      throw std::invalid_argument("Enable the viewer for --view or --capture");
#endif
    }
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
