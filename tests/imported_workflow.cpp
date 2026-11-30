// SPDX-License-Identifier: MPL-2.0
#include "../examples/procedural.h"
#include <anima/anima.h>
#include <anima/gltf.h>
#include <iomanip>
#include <iostream>
using namespace anima;
namespace {
void require(bool value, const char *message) {
  if (!value)
    throw std::runtime_error(message);
}
void round_trip(const Character &character, const SampledMotion &motion,
                const std::filesystem::path &path) {
  auto output = character;
  output.clips = {to_clip(motion)};
  save_gltf(path, output);
  auto restored = load_gltf(path);
  require(restored.meshes.size() == output.meshes.size(), "Export changed mesh count");
  require(restored.clips.size() == 1, "Export changed clip count");
  double error = 0;
  // Include both source samples and their midpoints: check interpolation as well
  // as serialization, using deformed world vertices instead of local channels.
  for (std::size_t f = 0; f < 2 * motion.frames() - 1; ++f) {
    double time = motion.start + .5 * f * motion.interval;
    auto before = sample(motion, time), after = sample(restored.clips[0], time);
    for (std::size_t m = 0; m < output.meshes.size(); ++m) {
      auto a = deform_mesh(output.meshes[m], before).positions;
      auto b = deform_mesh(restored.meshes[m], after).positions;
      require(a.rows() == b.rows(), "Export changed vertex count");
      error = std::max(error, (a - b).rowwise().norm().maxCoeff());
    }
  }
  require(error < 2e-5, "Export changed deformed motion beyond float tolerance");
  std::cout << path.filename().string() << " max world vertex error: " << error << " m\n";
}
} // namespace
int main(int argc, char **argv) {
  try {
    if (argc != 3)
      throw std::invalid_argument("Usage: imported_workflow asset-directory output-directory");
    const std::filesystem::path assets = argv[1], out = argv[2];
    std::filesystem::create_directories(out);
    for (const char *name : {"CesiumMan", "Fox", "RiggedSimple"}) {
      auto character = load_gltf(assets / (std::string(name) + ".glb"));
      for (std::size_t c = 0; c < character.clips.size(); ++c) {
        auto source = resample(character.clips[c], 30);
        auto edited = blend(source, smooth(source, 2), .35, EventPolicy::First);
        edited = retime(edited, 1.2);
        require(edited.frames() == source.frames(), "Editing changed sample count");
        require(std::abs(edited.duration() * 1.2 - source.duration()) < 1e-10,
                "Retiming changed duration incorrectly");
        for (std::size_t f = 0; f < edited.frames(); ++f) {
          auto pose = sample(edited, edited.start + f * edited.interval);
          auto surface = collision_surface(character, pose);
          auto vertices = deform_mesh(character.meshes.front(), pose).positions;
          auto hit = mesh_distance(surface, Eigen::Vector3d(vertices.row(0)));
          require(hit && hit->distance < 1e-6, "Collision snapshot disagrees with deformation");
          require(
              (skin_point(pose, bind_landmark(character, pose, SurfaceLandmark(hit->landmark))) -
               hit->point)
                      .norm() < 1e-6,
              "Collision material point lost after editing");
        }
        round_trip(character, edited, out / (std::string(name) + "-" + std::to_string(c) + ".glb"));
      }
    }
    // Human-specific setup remains explicit about joint identities. Geometry,
    // local landmark offsets, limb lengths, and axes are computed by the library.
    auto human = load_gltf(assets / "CesiumMan.glb");
    auto calibration = rest_pose(human.skeleton);
    int left = human.skeleton->find_joint("leg_joint_L_3"),
        right = human.skeleton->find_joint("leg_joint_R_3"),
        elbow = human.skeleton->find_joint("Skeleton_arm_joint_L__3_"),
        wrist = human.skeleton->find_joint("Skeleton_arm_joint_L__2_");
    FootLandmarkHints l, r;
    l.ankle = left;
    l.toe_joint = human.skeleton->find_joint("leg_joint_L_5");
    r.ankle = right;
    r.toe_joint = human.skeleton->find_joint("leg_joint_R_5");
    auto feet =
        setup_foot_landmarks(calibration, std::vector<FootLandmarkHints>{l, r}, {}, human.meshes);
    require(feet.complete(), "Imported foot setup unresolved");
    auto limb = setup_limb(sample(human.clips[0], human.clips[0].start), wrist);
    require(limb.chain[1] == elbow && limb.upper_length > 0 && limb.lower_length > 0,
            "Imported limb ancestry incorrect");
    require(std::abs(bone_axis(*human.skeleton, elbow, wrist).norm() - 1) < 1e-10,
            "Imported local axis not normalized");
    auto source = resample(human.clips[0], 30);
    auto edit = offset_joint(
        source, elbow, Eigen::Vector3d::Zero().eval(),
        Quat<double>(Eigen::AngleAxisd(.08, bone_axis(*human.skeleton, elbow, wrist))));
    auto combined = blend(source, edit, .4, EventPolicy::First);
    auto collision_input = combined;
    auto box = examples::box({.05, .05, .05}, {.7, .7, .7, 1});
    auto box_pose = rest_pose(box.skeleton);
    box_pose.local[0].translation =
        joint_positions(sample(source, source.start))[wrist] - Eigen::Vector3d(0, .025, 0);
    auto obstacle = collision_surface(box, box_pose);
    MeshCorrectionOptions collision_options;
    collision_options.collision.clearance = .003;
    collision_options.solver.active_joints = {limb.chain[0], elbow, wrist};
    std::size_t colliding = 0, unresolved = 0, repaired = 0;
    // Restore the source wrist trajectory while preserving both feet at their
    // source positions. These are sampled moving targets, not inferred plants.
    PriorityIKOptions solver;
    solver.active_joints = {limb.chain[0], elbow};
    solver.max_iterations = 100;
    double maximum = 0, maximum_correction = 0;
    std::size_t escape_attempts = 0;
    for (std::size_t f = 0; f < combined.frames(); ++f) {
      double time = combined.start + f * combined.interval;
      auto reference = sample(source, time), pose = sample(combined, time);
      IKPriority support, action;
      support.targets = {capture_target(reference, left), capture_target(reference, right)};
      action.targets = {capture_target(reference, wrist)};
      auto result = solve_ik_prioritized(pose, std::vector<IKPriority>{support, action}, solver);
      require(result.levels[0].satisfied, "Imported support targets changed during arm edit");
      require(result.levels[1].satisfied, "Imported wrist restoration failed");
      maximum = std::max(
          maximum, (joint_positions(result.pose)[wrist] - *action.targets[0].position).norm());
      std::copy(result.pose.local.begin(), result.pose.local.end(),
                collision_input.frame(f).begin());
      auto corrected =
          correct_mesh_collisions(human, result.pose, std::vector<CollisionSurface>{obstacle},
                                  std::vector<IKPriority>{support}, collision_options);
      escape_attempts += corrected.escape_attempts;
      require(corrected.escape_attempts <= collision_options.max_escape_attempts,
              "Mesh correction exceeded escape budget");
      for (int j : collision_options.solver.active_joints)
        maximum_correction = std::max(
            maximum_correction, rotation_log(normalized(result.pose.local[j].rotation.conjugate() *
                                                        corrected.pose.local[j].rotation))
                                    .norm());
      colliding += corrected.before[0].has_intersections();
      unresolved += !corrected.collision_free;
      repaired += corrected.before[0].has_intersections() && corrected.collision_free;
      // An independent box-interior test must agree with a claimed clear pose.
      // The local solver may stall; reporting that outcome is part of the API.
      auto deformed = deform_mesh(human.meshes[0], corrected.pose).positions;
      Eigen::Vector3d low = box_pose.local[0].translation + Eigen::Vector3d(-.025, 0, -.025);
      Eigen::Vector3d high = low + Eigen::Vector3d(.05, .05, .05);
      bool interior_vertex = false;
      for (Eigen::Index v = 0; v < deformed.rows(); ++v) {
        Eigen::Vector3d x = deformed.row(v);
        interior_vertex |=
            (x.array() > low.array() + 1e-6).all() && (x.array() < high.array() - 1e-6).all();
      }
      require(!interior_vertex || !corrected.collision_free,
              "Collision solver falsely reported an interior vertex as clear");
      require(corrected.collision_free || corrected.status != SolverStatus::Converged,
              "Unresolved collision reported convergence");
      if (!corrected.collision_free)
        std::cout << "Unresolved frame " << f << ": depth " << corrected.after[0].deepest_witness
                  << ", witnesses " << corrected.after[0].penetrations.size() << ", steps "
                  << corrected.iterations << std::endl;
      require(corrected.preserved[0].satisfied, "Mesh correction moved preserved feet");
      std::copy(corrected.pose.local.begin(), corrected.pose.local.end(),
                combined.frame(f).begin());
    }
    std::cout << "Imported obstacle: " << colliding << " colliding poses; " << unresolved
              << " unresolved poses\n";
    require(colliding > 0, "Imported collision path not exercised");
    require(repaired > 0, "Imported collision correction never repaired a colliding pose");
    require(unresolved == 0, "Imported-arm regression still has unresolved poses");
    require(maximum_correction < .25, "Imported-arm correction introduced a large joint twist");
    round_trip(human, combined, out / "CesiumMan-corrected.glb");
    auto input_character = human;
    input_character.clips = {to_clip(collision_input)};
    save_gltf(out / "CesiumMan-collision-input.glb", input_character);
    std::cout << "Largest joint correction: " << maximum_correction
              << " rad; coherent escape trials: " << escape_attempts << '\n';
    std::cout << "Imported automatic foot/limb setup passed; maximum wrist target residual: "
              << maximum << " m\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
