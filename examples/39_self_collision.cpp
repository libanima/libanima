// SPDX-License-Identifier: MPL-2.0
#include "method_view.h"
#include "procedural.h"
#include "rigged_capsules.h"
#include <iostream>
using namespace anima;
int main(int argc, char **argv) {
  try {
    auto fixture = examples::locomotion("humanoid", 0, 1, 10);
    auto character = examples::rigged_capsules(fixture.motion.skeleton, 1, 12);
    auto pose = rest_pose(fixture.motion.skeleton);
    int shoulder = pose.skeleton->find_joint("LeftShoulder"),
        elbow = pose.skeleton->find_joint("LeftElbow");
    // Deliberately place the forearm through the trunk to demonstrate correction.
    pose.local[shoulder].rotation = Quat<double>(Eigen::AngleAxisd(-2.1, Eigen::Vector3d::UnitZ()));
    pose.local[elbow].rotation = Quat<double>(Eigen::AngleAxisd(-.8, Eigen::Vector3d::UnitZ()));
    int right = pose.skeleton->find_joint("RightShoulder");
    pose.local[right].rotation = Quat<double>(Eigen::AngleAxisd(1.4, Eigen::Vector3d::UnitZ()));
    pose.local[0].translation.y() += .055;
    SelfCollisionOptions options;
    // Select the demonstrated forearm/trunk surfaces; adjoining capsule overlaps
    // are intentional construction joints, not skin penetration defects.
    for (std::size_t i = 0; i < character.meshes.size(); ++i)
      if (character.meshes[i].name == "LeftWrist surface" ||
          character.meshes[i].name == "Chest surface")
        options.meshes.push_back(i);
    // Each capsule is convex and rigidly weighted to one joint, so its own
    // triangles cannot self-penetrate. Clearance applies between the two pieces.
    for (auto i : options.meshes)
      options.collision.ignored_mesh_pairs.push_back({i, i});
    options.solver.active_joints = {shoulder, elbow};
    options.collision.clearance = .008;
    options.solver.max_iterations = 40;
    auto result = correct_self_mesh_collisions(character, pose, {}, options);
    std::cout << "Input intersections: " << result.before[0].has_intersections()
              << "; corrected: " << result.collision_free << "; steps: " << result.iterations
              << '\n';
    if (!result.before[0].has_intersections() || !result.collision_free)
      throw std::runtime_error("Self-collision demonstration did not clear the selected surfaces");
    auto before = joint_positions(pose), after = joint_positions(result.pose);
    for (int foot : fixture.feet)
      if ((before[foot] - after[foot]).norm() > 1e-10)
        throw std::runtime_error("Support moved");
    auto input = fixture.motion, corrected = input;
    for (std::size_t f = 0; f < input.frames(); ++f) {
      std::copy(pose.local.begin(), pose.local.end(), input.frame(f).begin());
      std::copy(result.pose.local.begin(), result.pose.local.end(), corrected.frame(f).begin());
    }
#ifdef ANIMA_CLASSICAL_VIEWER
    if (argc > 1) {
      auto blue = character;
      for (auto &m : blue.meshes)
        m.material.base_color = {.3, .46, .64, 1};
      Viewer viewer;
      viewer.add_character(character, input, "Input");
      viewer.add_character(blue, corrected, "Local self-collision correction");
      viewer.set_mesh_visible(true);
      viewer.set_skeleton_visible(false);
      method_view(viewer, argc, argv, 0);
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
