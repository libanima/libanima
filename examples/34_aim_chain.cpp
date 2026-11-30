// SPDX-License-Identifier: MPL-2.0
#include "procedural.h"
#ifdef ANIMA_CLASSICAL_VIEWER
#include <anima/viewer.h>
#endif
#include <iostream>
using namespace anima;
int main(int argc, char **argv) {
  try {
    auto procedural = examples::locomotion("humanoid", 0, 1);
    auto motion = procedural.motion;
    auto base = sample(motion, .4);
    auto rig = motion.skeleton;
    const auto reference = rest_pose(rig);
    for (const auto &leg : procedural.legs)
      for (int j : leg)
        base.local[j] = reference.local[j];
    auto positions = joint_positions(base);
    double lowest = positions[procedural.feet.front()].y();
    for (int foot : procedural.feet)
      lowest = std::min(lowest, positions[foot].y());
    base.local[0].translation.y() += .02 - lowest;
    AimChainOptions options;
    options.joints = {rig->find_joint("Chest"), rig->find_joint("Neck"), rig->find_joint("Head")};
    options.weights = {1, 2, 3};
    // Eye point on this procedural stick head, relative to its joint.
    // User rigs can use a captured local point instead.
    options.local_origin = {.025, .10, .035};
    options.world_up = Eigen::Vector3d::UnitY();
    const Eigen::Vector3d target(.7, 1.65, 1.2);
    auto result = aim_chain(base, target, options);
    if (!result.reached)
      throw std::runtime_error("Aiming did not reach the target");
    std::cout << "Final angular error: " << result.angular_error << " rad\n";
#ifdef ANIMA_CLASSICAL_VIEWER
    if (argc > 1) {
      Viewer viewer;
      for (const auto &entry : std::vector<std::pair<const char *, Pose>>{
               {"Input pose", base}, {"Weighted offset aim", result.pose}}) {
        SampledMotion pose_motion;
        pose_motion.skeleton = rig;
        pose_motion.local = entry.second.local;
        auto globals = forward_kinematics(entry.second);
        auto frame = globals[options.joints.back()];
        Eigen::Vector3d origin =
            frame.block<3, 3>(0, 0) * options.local_origin + frame.block<3, 1>(0, 3);
        Eigen::Vector3d direction = frame.block<3, 3>(0, 0) * options.local_forward;
        auto ray = examples::box({.008, (target - origin).norm(), .008}, {.3, .46, .64, 1});
        auto rotation = Eigen::Quaterniond::FromTwoVectors(Eigen::Vector3d::UnitY(), direction);
        Character character;
        character.name = entry.first;
        character.skeleton = rig;
        auto mesh = ray.meshes.front();
        for (Eigen::Index v = 0; v < mesh.positions.rows(); ++v) {
          mesh.positions.row(v) =
              (origin + rotation * Eigen::Vector3d(mesh.positions.row(v))).transpose();
          mesh.normals.row(v) = (rotation * Eigen::Vector3d(mesh.normals.row(v))).transpose();
        }
        mesh.joint_nodes = rig->traversal();
        for (int j : mesh.joint_nodes)
          mesh.inverse_bind.push_back(globals[j].inverse());
        mesh.weights = Eigen::MatrixXd::Zero(mesh.positions.rows(), rig->size());
        mesh.weights.col(0).setOnes();
        character.meshes.push_back(mesh);
        auto layer = viewer.add_character(character, pose_motion, entry.first);
        viewer.set_color(layer, layer == 0 ? Eigen::Vector3f(.48f, .55f, .62f)
                                           : Eigen::Vector3f(.3f, .46f, .64f));
      }
      auto target_box = examples::box({.055, .055, .055}, {.82, .53, .24, 1});
      Transform target_transform;
      target_transform.translation = target - Eigen::Vector3d(0, .0275, 0);
      viewer.add_object(target_box, "Aim target", target_transform);
      viewer.set_mesh_visible(true);
      viewer.set_skeleton_visible(true);
      viewer.set_playing(false);
      viewer.set_camera({{.25f, .95f, .35f}, -.55f, .2f, 2.9f});
      auto env = viewer_style(ViewerStyle::Studio);
      env.grid = false;
      viewer.set_environment(env);
      ViewerOptions display;
      display.title = "libanima | Weighted aiming";
      display.width = 1450;
      display.height = 750;
      if (argc == 3 && std::string(argv[1]) == "--capture") {
        display.visible = false;
        display.frame_limit = 3;
        display.show_controls = false;
        display.capture = argv[2];
        display.throw_on_render_error = true;
      } else if (argc != 2 || std::string(argv[1]) != "--view")
        throw std::invalid_argument("Use --view or --capture file.png");
      viewer.launch(display);
    }
#else
    if (argc > 1)
      throw std::invalid_argument("Enable the viewer for display");
#endif
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
