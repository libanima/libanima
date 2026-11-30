// SPDX-License-Identifier: MPL-2.0
#include "rigged_capsules.h"
#include "workflow_common.h"
#include <anima/io.h>
using namespace anima;
int main(int argc, char **argv) {
  try {
    workflows::Args args(argc, argv);
    auto fixture = examples::locomotion("humanoid", 0, 12, 12);
    auto pose = workflows::standing(fixture);
    auto character = examples::rigged_capsules(pose.skeleton, 1, 8);
    auto moving = workflows::recording(pose.skeleton, 8);
    for (int f = 0; f <= 96; ++f)
      workflows::append(moving, pose);
    int shoulder = pose.skeleton->find_joint("LeftShoulder"),
        elbow = pose.skeleton->find_joint("LeftElbow");
    std::vector<std::size_t> arm;
    for (std::size_t i = 0; i < character.meshes.size(); ++i) {
      character.meshes[i].material.base_color = {.30, .46, .64, 1};
      if (character.meshes[i].name == "LeftWrist surface")
        arm.push_back(i);
    }
    workflows::require(arm.size() == 1, "Missing forearm surface");
    Character obstacle;
    Joint j;
    j.name = "Obstacle";
    obstacle.skeleton = std::make_shared<const Skeleton>(std::vector<Joint>{j});
    SkinnedMesh mesh;
    mesh.name = "Moving obstacle";
    mesh.mesh_node = 0;
    mesh.positions.resize(8, 3);
    mesh.positions << -1, -1, -1, 1, -1, -1, 1, 1, -1, -1, 1, -1, -1, -1, 1, 1, -1, 1, 1, 1, 1, -1,
        1, 1;
    mesh.positions *= .05;
    mesh.triangles.resize(12, 3);
    mesh.triangles << 0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 4, 7, 0, 7, 3, 1, 2, 6, 1, 6, 5, 0, 1,
        5, 0, 5, 4, 3, 7, 6, 3, 6, 2;
    mesh.material.base_color = {.55, .59, .64, 1};
    mesh.material.metallic = 0;
    mesh.material.roughness = .8;
    obstacle.meshes = {mesh};
    auto obstacle_motion = workflows::recording(obstacle.skeleton, 8);
    Eigen::Vector3d center = joint_positions(pose)[elbow] * .45 +
                             joint_positions(pose)[pose.skeleton->find_joint("LeftWrist")] * .55;
    for (int f = 0; f <= 96; ++f) {
      auto p = rest_pose(obstacle.skeleton);
      const double t = double(f) / 8;
      // Three crossings alternate direction and pass different parts of the forearm.
      p.local[0].translation =
          center + Eigen::Vector3d(.045, .055 * std::sin(2 * std::acos(-1.) * t / 12),
                                   .32 * std::cos(std::acos(-1.) * t / 4));
      workflows::append(obstacle_motion, p);
    }
    auto assembly = assemble_motions<double>({character, obstacle}, {moving, obstacle_motion},
                                             {"character", "object"});
    MotionGeometryPair pair{arm, assembly.parts[1].meshes()};
    GeometryMotionOptions options;
    options.temporal.solver.variables = PoseVariables{{shoulder, elbow}, {}};
    options.temporal.solver.limits = {{shoulder, Eigen::Vector3d::UnitX(), 1.8, -1.2, 1.2},
                                      {elbow, Eigen::Vector3d::UnitY(), 0, -2.4, 0}};
    options.temporal.max_iterations = 12;
    options.temporal.acceleration_weight = .01;
    options.safety_margin = .015;
    options.collision.max_queries = 20000;
    auto result = refine_geometry_motion(assembly.character, assembly.motion, {pair},
                                         MotionConstraintScheduleT<double>{}, options);
    workflows::require(result.before.has_collision(), "Example must contain an input collision");
    workflows::require(result.collision_free, "Motion clearance unresolved");
    auto edited = extract_motion(assembly, 0, result.motion);
    double maximum_joint_step = 0;
    for (std::size_t f = 1; f < edited.frames(); ++f) {
      auto previous = joint_positions(sample(edited, edited.start + (f - 1) * edited.interval));
      auto current = joint_positions(sample(edited, edited.start + f * edited.interval));
      for (std::size_t k = 0; k < current.size(); ++k)
        maximum_joint_step = std::max(maximum_joint_step, (current[k] - previous[k]).norm());
    }
    std::filesystem::create_directories(args.output);
    save_bvh(args.output / "geometry-motion.bvh", edited);
    write_json(args.output / "result.json",
               {{"clear", result.collision_free},
                {"duration_seconds", result.motion.end() - result.motion.start},
                {"obstacle_crossings", 3},
                {"maximum_joint_step", maximum_joint_step},
                {"iterations", result.iterations},
                {"refinements", result.refinements},
                {"frames", result.motion.frames()},
                {"queries", result.after.queries}});
    std::cout << "Moving-obstacle clearance verified over " << result.after.intervals.size()
              << " intervals\n";
#ifdef ANIMA_WORKFLOW_VIEWER
    if (args.visual()) {
      Viewer v;
      auto original = assembly.character;
      for (std::size_t i = 0; i < character.meshes.size(); ++i)
        original.meshes[i].material.base_color = {.48, .55, .62, 1};
      v.add_character(original, assembly.motion, "Input");
      v.add_character(assembly.character, result.motion, "Geometry-aware motion");
      v.set_mesh_visible(true);
      v.set_skeleton_visible(false);
      workflows::style(v);
      v.set_root_trails_visible(false);
      // A near-front view exposes the lateral gap between the forearm and box.
      v.set_camera({{.08f, .9f, 0}, .18f, .18f, 3.1f});
      workflows::show(v, args, 2);
    }
#endif
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
