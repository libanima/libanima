// SPDX-License-Identifier: MPL-2.0
#include "rigged_capsules.h"
#include "workflow_common.h"
#include <anima/io.h>
using namespace anima;
int main(int argc, char **argv) {
  try {
    workflows::Args args(argc, argv);
    auto fixture = examples::locomotion("humanoid", 0, 3, 12);
    auto pose = sample(fixture.motion, 0);
    auto character = examples::rigged_capsules(pose.skeleton, 1, 8);
    auto rig = setup_gait(pose, fixture.feet);
    ProceduralGaitController controller(rig, biped_gait(BipedGait::Walk), {});
    auto gait = record_gait<double>(
        controller,
        [](double) {
          GaitControl c;
          c.speed = .12;
          c.period = 1;
          return c;
        },
        3, 12);
    const auto &moving = gait.motion;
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
    auto obstacle_motion = workflows::recording(obstacle.skeleton, 12);
    Eigen::Vector3d center = deform_mesh(character.meshes[arm[0]], sample(moving, moving.start))
                                 .positions.colwise()
                                 .mean()
                                 .transpose();
    for (int f = 0; f <= 36; ++f) {
      auto p = rest_pose(obstacle.skeleton);
      const double t = double(f) / 12;
      const Eigen::Vector3d root =
          sample(moving, t).local[0].translation - moving.frame(0)[0].translation;
      p.local[0].translation =
          center + root + Eigen::Vector3d(.045, 0, .32 * std::cos(std::acos(-1.) * t));
      workflows::append(obstacle_motion, p);
    }
    GaitClearanceOptions options;
    options.actor_meshes = arm;
    options.geometry.temporal.solver.variables = PoseVariables{{shoulder, elbow}, {}};
    for (const auto &limb : rig.limbs)
      for (int joint : limb.chain)
        options.geometry.temporal.solver.variables->rotations.push_back(joint);
    options.geometry.temporal.solver.limits = {{shoulder, Eigen::Vector3d::UnitX(), 1.8, -1.2, 1.2},
                                               {elbow, Eigen::Vector3d::UnitY(), 0, -2.4, 0}};
    options.geometry.temporal.max_iterations = 12;
    options.geometry.temporal.acceleration_weight = .01;
    options.geometry.safety_margin = .015;
    options.geometry.collision.max_queries = 20000;
    const auto corrected =
        refine_gait_motion<double>(character, gait, {{obstacle, obstacle_motion}}, options);
    const auto &assembly = corrected.scene;
    const auto &result = corrected.geometry;
    workflows::require(result.constraints_satisfied, "Stance preservation failed");
    workflows::require(result.before.has_collision(), "Example must contain an input collision");
    workflows::require(result.collision_free, "Motion clearance unresolved");
    auto edited = extract_motion(assembly, 0, result.motion);
    double maximum_stance_error = 0;
    for (const auto &d : contact_diagnostics(edited, gait.contacts))
      maximum_stance_error = std::max(maximum_stance_error, d.position_error);
    workflows::require(maximum_stance_error < 1e-4, "Stance anchor moved");
    double maximum_joint_step = 0;
    for (std::size_t f = 1; f < edited.frames(); ++f) {
      auto previous = joint_positions(sample(edited, edited.start + (f - 1) * edited.interval));
      auto current = joint_positions(sample(edited, edited.start + f * edited.interval));
      for (std::size_t k = 0; k < current.size(); ++k)
        maximum_joint_step = std::max(maximum_joint_step, (current[k] - previous[k]).norm());
    }
    std::filesystem::create_directories(args.output);
    MotionAsset asset;
    asset.motion = edited;
    save_motion(args.output / "gait-clearance.anima", asset);
    write_json(args.output / "stance-anchors.json", encode(gait.contacts));
    write_json(args.output / "result.json",
               {{"clear", result.collision_free},
                {"maximum_stance_error", maximum_stance_error},
                {"duration_seconds", result.motion.end() - result.motion.start},
                {"obstacle_crossings", 3},
                {"maximum_joint_step", maximum_joint_step},
                {"iterations", result.iterations},
                {"refinements", result.refinements},
                {"frames", result.motion.frames()},
                {"queries", result.after.queries}});
    std::cout << "Procedural stance and body clearance verified over "
              << result.after.intervals.size() << " intervals\n";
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
      v.set_camera({{.08f, .95f, 0}, -.65f, .12f, 2.9f});
      workflows::show(v, args, 1.5);
    }
#endif
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
