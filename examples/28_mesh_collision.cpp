// SPDX-License-Identifier: MPL-2.0
#include "method_view.h"
#include "procedural.h"
#include "rigged_capsules.h"
#include <iostream>
int main(int argc, char **argv) {
  using namespace anima;
  try {
    auto fixture = examples::locomotion("humanoid", 0, 1, 30);
    auto character = examples::rigged_capsules(fixture.motion.skeleton);
    auto input = fixture.motion;
    auto calibration = sample(input, 0);
    const int shoulder = input.skeleton->find_joint("LeftShoulder"),
              elbow = input.skeleton->find_joint("LeftElbow"),
              wrist = input.skeleton->find_joint("LeftWrist");
    calibration.local[shoulder].rotation =
        Quat<double>(Eigen::AngleAxisd(-.6, Eigen::Vector3d::UnitZ()));
    calibration.local[elbow].rotation =
        Quat<double>(Eigen::AngleAxisd(.6, Eigen::Vector3d::UnitZ()));
    calibration.local[wrist].rotation = Quat<double>::Identity();
    auto joints = joint_positions(calibration);
    auto obstacle = examples::box({.12, .14, .22}, {.76, .78, .81, 1});
    auto obstacle_pose = rest_pose(obstacle.skeleton);
    // Position this fixture from the actual forearm, not imported-asset landmarks.
    obstacle_pose.local[0].translation =
        .4 * joints[elbow] + .6 * joints[wrist] + Eigen::Vector3d(0, .01, 0);
    auto collider = collision_surface(obstacle, obstacle_pose);
    MeshCorrectionOptions options;
    options.collision.clearance = .005;
    options.solver.active_joints = {elbow};
    options.solver.max_iterations = 30;
    options.solver.limits = {{elbow, Eigen::Vector3d::UnitZ(), 0, -.5, .9}};
    auto corrected = input;
    std::size_t initial_collisions = 0, remaining = 0;
    double before = 0, after = 0, foot_error = 0, angular_step = 0;
    auto previous_input = calibration;
    auto previous_corrected = calibration;
    for (std::size_t f = 0; f < input.frames(); ++f) {
      auto pose = calibration;
      double time = input.start + f * input.interval;
      pose.local[elbow].rotation = Quat<double>(Eigen::AngleAxisd(
          .6 + .025 * std::sin(2 * std::acos(-1.) * time), Eigen::Vector3d::UnitZ()));
      std::copy(pose.local.begin(), pose.local.end(), input.frame(f).begin());
      auto input_report =
          mesh_collisions(collision_surface(character, pose), collider, options.collision);
      // Carry the previous correction forward with the input's local rotation
      // increment. Independent solves can choose different escape directions.
      auto seed = pose;
      if (f)
        seed.local[elbow].rotation = normalized<double>(
            previous_corrected.local[elbow].rotation *
            previous_input.local[elbow].rotation.conjugate() * pose.local[elbow].rotation);
      auto result = correct_mesh_collisions(character, seed,
                                            std::vector<CollisionSurface>{collider}, {}, options);
      initial_collisions += input_report.has_intersections();
      remaining += !result.collision_free;
      before = std::max(before, double(input_report.deepest_witness));
      after = std::max(after, double(result.after[0].deepest_witness));
      if (f)
        angular_step =
            std::max(angular_step, previous_corrected.local[elbow].rotation.angularDistance(
                                       result.pose.local[elbow].rotation));
      previous_input = pose;
      previous_corrected = result.pose;
      std::copy(result.pose.local.begin(), result.pose.local.end(), corrected.frame(f).begin());
      auto a = joint_positions(pose), b = joint_positions(result.pose);
      for (int foot : fixture.feet)
        foot_error = std::max(foot_error, (a[foot] - b[foot]).norm());
    }
    std::cout << "Initially colliding frames: " << initial_collisions << " / " << input.frames()
              << "\nRemaining collision/clearance failures: " << remaining
              << "\nDeepest sampled penetration: " << before << " -> " << after
              << " m\nFoot displacement: " << foot_error
              << " m\nMaximum elbow step: " << angular_step << " rad\n";
    if (!initial_collisions || remaining || foot_error > 1e-10 || angular_step > .05)
      throw std::runtime_error("Mesh correction example failed");
    if (argc > 1) {
#ifdef ANIMA_CLASSICAL_VIEWER
      auto blue = character;
      for (auto &m : blue.meshes)
        m.material.base_color = {.34, .52, .70, 1};
      Viewer viewer;
      viewer.add_character(character, input, "Input");
      viewer.add_character(blue, corrected, "Corrected");
      viewer.add_object(obstacle, "Obstacle", obstacle_pose.local[0]);
      viewer.set_mesh_visible(true);
      viewer.set_skeleton_visible(false);
      method_view(viewer, argc, argv, .25);
#else
      throw std::invalid_argument("Build with ANIMA_BUILD_VIEWER for preview");
#endif
    }
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
