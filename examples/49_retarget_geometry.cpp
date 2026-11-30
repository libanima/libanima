// SPDX-License-Identifier: MPL-2.0
#include "rigged_capsules.h"
#include "workflow_common.h"
#include <anima/character_setup.h>
#include <anima/gltf.h>
#include <anima/io.h>
#include <anima/asset_io.h>
#include <fstream>
#include <set>
using namespace anima;

// A local correction recipe for a forward reaching action. The original target
// skin supplies the seed extent and the final triangle-intersection query.
// Region membership is reviewed separately from skeleton mapping.
namespace geometry_example {
struct Selection {
  Character character;
  std::vector<int> groups;
};
bool descendant(const Skeleton &s, int j, int ancestor) {
  while (j >= 0) {
    if (j == ancestor)
      return true;
    j = s.joints()[j].parent;
  }
  return false;
}
SkinnedMesh subset(const SkinnedMesh &m, const std::vector<Eigen::Vector3i> &faces) {
  auto out = m;
  std::map<int, int> indices;
  for (auto face : faces)
    for (int k = 0; k < 3; ++k)
      indices.emplace(face[k], 0);
  int count = 0;
  for (auto &kv : indices)
    kv.second = count++;
  auto copy_rows = [&](const Matrix<double> &src, Matrix<double> &dst) {
    if (!src.rows()) {
      dst.resize(0, 0);
      return;
    }
    dst.resize(count, src.cols());
    for (auto kv : indices)
      dst.row(kv.second) = src.row(kv.first);
  };
  copy_rows(m.positions, out.positions);
  copy_rows(m.normals, out.normals);
  copy_rows(m.tangents, out.tangents);
  copy_rows(m.texcoords, out.texcoords);
  copy_rows(m.colors, out.colors);
  out.weights.resize(count, m.weights.cols());
  for (auto kv : indices)
    out.weights.row(kv.second) = m.weights.row(kv.first);
  for (std::size_t i = 0; i < m.morph_targets.size(); ++i) {
    copy_rows(m.morph_targets[i].positions, out.morph_targets[i].positions);
    copy_rows(m.morph_targets[i].normals, out.morph_targets[i].normals);
    copy_rows(m.morph_targets[i].tangents, out.morph_targets[i].tangents);
  }
  out.triangles.resize(faces.size(), 3);
  for (std::size_t f = 0; f < faces.size(); ++f)
    for (int k = 0; k < 3; ++k)
      out.triangles(f, k) = indices.at(faces[f][k]);
  return out;
}
Selection select_regions(const Character &target, const RetargetProfile &profile) {
  auto mapped = [&](const char *name) {
    int source = profile.source_reference.skeleton->find_joint(name);
    for (std::size_t j = 0; j < profile.map.target_to_source.size(); ++j)
      if (profile.map.target_to_source[j] == source && source >= 0)
        return int(j);
    throw std::runtime_error(std::string("Map required joint: ") + name);
  };
  int forearm = mapped("LeftElbow"), spine = mapped("Spine"), left = mapped("LeftShoulder"),
      right = mapped("RightShoulder"), neck = mapped("Neck");
  Selection out;
  out.character.skeleton = target.skeleton;
  for (const auto &mesh : target.meshes) {
    if (!mesh.weights.cols())
      continue;
    for (int group = 0; group < 2; ++group) {
      std::vector<Eigen::Vector3i> faces;
      for (int f = 0; f < mesh.triangles.rows(); ++f) {
        double weight = 0;
        for (int k = 0; k < 3; ++k)
          for (std::size_t j = 0; j < mesh.joint_nodes.size(); ++j) {
            int joint = mesh.joint_nodes[j];
            bool belongs = group == 0 ? descendant(*target.skeleton, joint, forearm)
                                      : descendant(*target.skeleton, joint, spine) &&
                                            !descendant(*target.skeleton, joint, left) &&
                                            !descendant(*target.skeleton, joint, right) &&
                                            !descendant(*target.skeleton, joint, neck);
            if (belongs)
              weight += mesh.weights(mesh.triangles(f, k), j);
          }
        // A triangle belongs to a region when its mean region weight exceeds 1/2.
        if (weight > 1.5)
          faces.push_back(mesh.triangles.row(f));
      }
      if (!faces.empty()) {
        auto part = subset(mesh, faces);
        part.name = group == 0 ? "Left forearm and hand" : "Torso";
        out.character.meshes.push_back(std::move(part));
        out.groups.push_back(group);
      }
    }
  }
  workflows::require(std::count(out.groups.begin(), out.groups.end(), 0) &&
                         std::count(out.groups.begin(), out.groups.end(), 1),
                     "Review skin weights and anatomical region selection");
  return out;
}
SampledMotion reach_motion() {
  auto fixture = examples::locomotion("humanoid", 0, 1, 15);
  auto base = workflows::standing(fixture);
  auto s = base.skeleton;
  int shoulder = s->find_joint("LeftShoulder"), elbow = s->find_joint("LeftElbow"),
      wrist = s->find_joint("LeftWrist"), chest = s->find_joint("Chest");
  auto x = joint_positions(base);
  auto motion = workflows::recording(s, 15);
  for (int f = 0; f <= 180; ++f) {
    const double t = f / 15.;
    // Two smooth approach/withdrawal cycles, with a small lateral reach variation.
    const double u = .5 - .5 * std::cos(2 * std::acos(-1.) * t / 6.);
    IKTarget goal;
    goal.joint = wrist;
    goal.position = x[chest] + Eigen::Vector3d(.20 - .28 * u, -.16 + .06 * u, .34 - .24 * u);
    IKOptions options;
    options.method = IKMethod::TwoBone;
    options.chain = {shoulder, elbow, wrist};
    options.pole_target = x[shoulder] + Eigen::Vector3d(.15, -.4, .15);
    auto solve = solve_ik(base, {goal}, options);
    workflows::require(solve.status == SolverStatus::Converged, "Source reach failed");
    workflows::append(motion, solve.pose);
  }
  motion.name = "Reach across the torso";
  return motion;
}
RetargetProfile rocketbox_profile(const SampledMotion &motion, const Character &target) {
  SkeletonMap map;
  map.target_to_source.assign(target.skeleton->size(), -1);
  auto pair = [&](const std::string &source, const std::string &name) {
    int j = target.skeleton->find_joint(name);
    workflows::require(j >= 0, "Provide --profile for a non-Rocketbox skeleton");
    map.target_to_source[j] = motion.skeleton->find_joint(source);
  };
  pair("Root", "Bip01");
  pair("Spine", "Bip01 Spine1");
  pair("Chest", "Bip01 Spine2");
  pair("Neck", "Bip01 Neck");
  pair("Head", "Bip01 Head");
  ReferenceCalibrationOptions calibration;
  for (const std::string side : {"Left", "Right"}) {
    std::string p = side == "Left" ? "Bip01 L " : "Bip01 R ";
    pair(side + "Shoulder", p + "UpperArm");
    pair(side + "Elbow", p + "Forearm");
    pair(side + "Wrist", p + "Hand");
    pair(side + "Hip", p + "Thigh");
    pair(side + "Knee", p + "Calf");
    pair(side + "Ankle", p + "Foot");
    for (const std::string part : {"UpperArm", "Forearm", "Thigh", "Calf", "Foot"})
      calibration.target_joints.push_back(target.skeleton->find_joint(p + part));
  }
  RetargetOptions options;
  options.source_root = 0;
  options.target_root = target.skeleton->find_joint("Bip01");
  auto profile = make_retarget_profile(motion.skeleton, target.skeleton, map, options);
  profile.source_reference =
      calibrate_reference(profile.source_reference, profile.target_reference, map, calibration)
          .source;
  return profile;
}
MeshCollisionOptions region_query(const Selection &selected) {
  MeshCollisionOptions query;
  query.clearance = .003;
  query.containment = false;
  for (std::size_t i = 0; i < selected.groups.size(); ++i)
    for (std::size_t j = i; j < selected.groups.size(); ++j)
      if (selected.groups[i] == selected.groups[j])
        query.ignored_mesh_pairs.push_back({i, j});
  return query;
}
struct ReachClearanceOptions {
  double approach_margin = .03; // metres; anticipate contact before a triangle crossing.
  double wrist_offset_fraction = .5, pole_offset_fraction = .55; // limb-length fractions.
};
PriorityIKResult separate_forward(const Selection &selected, const Pose &pose,
                                  const PriorityIKOptions &solver, int wrist,
                                  const ReachClearanceOptions &settings = {}) {
  auto approach = region_query(selected);
  approach.clearance = settings.approach_margin;
  if (self_mesh_collisions(collision_surface(selected.character, pose), approach).pairs.empty()) {
    PriorityIKResult unchanged;
    unchanged.pose = pose;
    unchanged.status = SolverStatus::Converged;
    unchanged.levels.resize(1);
    unchanged.levels[0].satisfied = true;
    return unchanged;
  }
  double front = -1e9;
  for (std::size_t m = 0; m < selected.groups.size(); ++m)
    if (selected.groups[m] == 1)
      front = std::max(front,
                       deform_mesh(selected.character.meshes[m], pose).positions.col(2).maxCoeff());
  auto positions = joint_positions(pose);
  IKTarget reach;
  reach.joint = wrist;
  auto desired = positions[wrist];
  const double forearm_length = (positions[wrist] - positions[solver.active_joints[1]]).norm();
  const double upper_length =
      (positions[solver.active_joints[1]] - positions[solver.active_joints[0]]).norm();
  desired.z() = std::max(desired.z(), front + settings.wrist_offset_fraction * forearm_length);
  reach.position = desired;
  IKOptions arm;
  arm.method = IKMethod::TwoBone;
  arm.chain = {solver.active_joints[0], solver.active_joints[1], wrist};
  arm.pole_target =
      positions[arm.chain[1]] + Eigen::Vector3d(0, 0, settings.pole_offset_fraction * upper_length);
  auto seed = solve_ik(pose, {reach}, arm).pose;
  SelfCollisionOptions options;
  options.collision = region_query(selected);
  options.solver = solver;
  options.solver.max_iterations = 15;
  options.max_iterations = 12;
  options.max_step_radians = .06;
  options.max_total_radians = .35;
  auto corrected = correct_self_mesh_collisions(selected.character, seed, {}, options);
  PriorityIKResult result;
  result.pose = corrected.pose;
  result.status = corrected.status;
  result.levels.resize(1);
  result.levels[0].satisfied = corrected.collision_free;
  return result;
}

void self_test() {
  auto source = reach_motion();
  auto target = examples::rigged_capsules(source.skeleton, 2.5, 12);
  auto map = map_by_name(*source.skeleton, *source.skeleton);
  auto profile = make_retarget_profile(source.skeleton, source.skeleton, map);
  auto selected = select_regions(target, profile);
  auto pose = sample(source, 3.);
  auto original = pose;
  auto query = region_query(selected);
  auto before = self_mesh_collisions(collision_surface(selected.character, pose), query);
  PriorityIKOptions solver;
  solver.active_joints = {source.skeleton->find_joint("LeftShoulder"),
                          source.skeleton->find_joint("LeftElbow")};
  auto solved = separate_forward(selected, pose, solver, source.skeleton->find_joint("LeftWrist"));
  auto after = self_mesh_collisions(collision_surface(selected.character, solved.pose), query);
  workflows::require(before.has_intersections(), "Regression must exercise an actual crossing");
  workflows::require(!after.has_intersections() && after.pairs.empty(),
                     "Actual mesh crossing remains");
  for (std::size_t j = 0; j < pose.local.size(); ++j) {
    workflows::require(pose.local[j].matrix().isApprox(original.local[j].matrix()),
                       "Input changed");
    if (std::find(solver.active_joints.begin(), solver.active_joints.end(), int(j)) ==
        solver.active_joints.end())
      workflows::require(pose.local[j].matrix().isApprox(solved.pose.local[j].matrix()),
                         "Inactive joint changed");
  }
  std::cout << "Procedural target: actual crossing removed; input and inactive joints preserved\n";
}

} // namespace geometry_example

int main(int argc, char **argv) {
  try {
    if (argc == 2 && std::string(argv[1]) == "--self-test") {
      geometry_example::self_test();
      return 0;
    }
    std::filesystem::path target_path, texture_dir, output = "retarget-geometry-output",
                                                    profile_path, capture, sequence;
    bool view = false, cached = false;
    for (int i = 1; i < argc; ++i) {
      std::string key = argv[i];
      if (key == "--view") {
        view = true;
        continue;
      }
      if (key == "--cached") {
        cached = true;
        continue;
      }
      workflows::require(i + 1 < argc, "Missing option value");
      std::string value = argv[++i];
      if (key == "--target")
        target_path = value;
      else if (key == "--textures")
        texture_dir = value;
      else if (key == "--profile")
        profile_path = value;
      else if (key == "--output")
        output = value;
      else if (key == "--capture")
        capture = value;
      else if (key == "--sequence")
        sequence = value;
      else
        throw std::invalid_argument("Unknown option " + key);
    }
    workflows::require(
        !target_path.empty(),
        "Use --target model.glb (or FBX with adapter) --textures directory --output directory");
    AssetLoadOptions import;
    import.fbx.texture_directory = texture_dir;
    import.fbx.strict_textures = !texture_dir.empty();
    auto asset = load_asset(target_path, import);
    for (const auto &warning : asset.warnings) std::cerr << warning << '\n';
    auto target = prepare_retarget_target(asset.character).character;
    // Keep this Rocketbox example's established preview material choices.
    // File decoding and UV orientation belong to the shared importer.
    if (!texture_dir.empty()) for (auto &mesh : target.meshes) {
      mesh.material.base_color.setOnes();
      mesh.material.metallic=0; mesh.material.roughness=.9;
      if (mesh.material.name.find("opacity") != std::string::npos) {
        mesh.material.alpha_mode=AlphaMode::Mask;
        mesh.material.double_sided=true;
      }
    }
    std::filesystem::create_directories(output);
    auto source = geometry_example::reach_motion();
    auto profile = profile_path.empty() ? geometry_example::rocketbox_profile(source, target)
                                        : load_retarget_profile(profile_path);
    save_retarget_profile(output / "profile.json", profile);
    auto baseline = retarget(source, profile).motion;
    // Stationary demonstration: place the lowest visible shoe vertex on the floor.
    auto rest = sample(baseline, 0.);
    double ground = 1e9;
    for (const auto &mesh : target.meshes) {
      auto deformed = deform_mesh(mesh, rest);
      for (int f = 0; f < mesh.triangles.rows(); ++f)
        for (int k = 0; k < 3; ++k)
          ground = std::min(ground, deformed.positions(mesh.triangles(f, k), 1));
    }
    for (std::size_t f = 0; f < baseline.frames(); ++f)
      baseline.frame(f)[0].translation.y() -= ground;
    auto selected = geometry_example::select_regions(target, profile);
    auto query = geometry_example::region_query(selected);
    int shoulder = -1, elbow = -1, wrist = -1;
    for (std::size_t j = 0; j < profile.map.target_to_source.size(); ++j) {
      if (profile.map.target_to_source[j] == source.skeleton->find_joint("LeftShoulder"))
        shoulder = int(j);
      if (profile.map.target_to_source[j] == source.skeleton->find_joint("LeftElbow"))
        elbow = int(j);
      if (profile.map.target_to_source[j] == source.skeleton->find_joint("LeftWrist"))
        wrist = int(j);
    }
    workflows::require(shoulder >= 0 && elbow >= 0, "Map the active arm joints");
    PriorityIKOptions solver;
    solver.active_joints = {shoulder, elbow};
    solver.max_iterations = 35;
    solver.position_tolerance = 2e-4;
    auto corrected = baseline;
    if (cached) {
      corrected = load_motion(output / "corrected.anima").motion;
      workflows::require(corrected.frames() == baseline.frames() &&
                             compatible(*corrected.skeleton, *baseline.skeleton),
                         "Cached motion does not match the target");
    } else {
      std::vector<bool> changed(baseline.frames(), false);
      for (std::size_t f = 0; f < baseline.frames(); ++f) {
        double time = f * baseline.interval;
        auto pose = sample(baseline, time);
        auto solve = geometry_example::separate_forward(selected, pose, solver, wrist);
        changed[f] =
            pose.local[shoulder].rotation.angularDistance(solve.pose.local[shoulder].rotation) >
                1e-8 ||
            pose.local[elbow].rotation.angularDistance(solve.pose.local[elbow].rotation) > 1e-8;
        std::copy(solve.pose.local.begin(), solve.pose.local.end(), corrected.frame(f).begin());
      }
      // Retain gradual arm motion across independently satisfied geometric poses.
      // Smoothing is followed by a new full triangle query; its output is never
      // assumed collision-free simply because the unsmoothed poses were clear.
      corrected = smooth(corrected, 3, 1.5);
      for (std::size_t f = 0; f < corrected.frames(); ++f) {
        bool affected = false;
        for (int d = -3; d <= 3; ++d)
          if (int(f) + d >= 0 && int(f) + d < int(changed.size()))
            affected |= changed[int(f) + d];
        if (!affected)
          std::copy(baseline.frame(f).begin(), baseline.frame(f).end(), corrected.frame(f).begin());
      }
      for (std::size_t f = 0; f < corrected.frames(); ++f)
        for (std::size_t j = 0; j < corrected.skeleton->size(); ++j)
          if (int(j) != shoulder && int(j) != elbow)
            corrected.frame(f)[j] = baseline.frame(f)[j];
    }
    Json rows = Json::array();
    std::size_t before_frames = 0, after_frames = 0, clearance_failures = 0;
    double max_step = 0, max_change = 0, max_support_change = 0, min_separation = 1e9;
    for (std::size_t f = 0; f < baseline.frames(); ++f) {
      double time = f * baseline.interval;
      auto p = sample(baseline, time), result = sample(corrected, time);
      auto before = self_mesh_collisions(collision_surface(selected.character, p), query);
      auto after = self_mesh_collisions(collision_surface(selected.character, result), query);
      before_frames += before.has_intersections();
      after_frames += after.has_intersections();
      clearance_failures += !after.pairs.empty();
      double forearm_front = 1e9, torso_front = -1e9;
      for (std::size_t m = 0; m < selected.groups.size(); ++m) {
        auto x = deform_mesh(selected.character.meshes[m], result).positions;
        if (selected.groups[m] == 0)
          forearm_front = std::min(forearm_front, x.col(2).minCoeff());
        else
          torso_front = std::max(torso_front, x.col(2).maxCoeff());
      }
      min_separation = std::min(min_separation, forearm_front - torso_front);
      for (std::size_t j = 0; j < p.local.size(); ++j) {
        double change = p.local[j].rotation.angularDistance(result.local[j].rotation);
        max_change = std::max(max_change, change);
        if (int(j) != shoulder && int(j) != elbow)
          workflows::require(change < 1e-7 &&
                                 p.local[j].translation.isApprox(result.local[j].translation),
                             "Correction modified an inactive joint");
        if (f)
          max_step = std::max(max_step, corrected.frame(f - 1)[j].rotation.angularDistance(
                                            result.local[j].rotation));
      }
      auto a = joint_positions(p), b = joint_positions(result);
      for (std::size_t j = 0; j < profile.map.target_to_source.size(); ++j)
        if (profile.map.target_to_source[j] == source.skeleton->find_joint("LeftAnkle") ||
            profile.map.target_to_source[j] == source.skeleton->find_joint("RightAnkle"))
          max_support_change = std::max(max_support_change, (a[j] - b[j]).norm());
      rows.push_back({{"time", time},
                      {"before_intersecting", before.has_intersections()},
                      {"after_intersecting", after.has_intersections()},
                      {"before_pairs", before.pairs.size()},
                      {"after_pairs", after.pairs.size()},
                      {"forearm_torso_forward_gap_m", forearm_front - torso_front}});
      if (f % 30 == 0)
        std::cout << f << '/' << baseline.frames() << " checked frames\n" << std::flush;
    }
    save_motion(output / "source.anima", MotionAsset{"source", source});
    save_motion(output / "baseline.anima", MotionAsset{"baseline", baseline});
    save_motion(output / "corrected.anima", MotionAsset{"corrected", corrected});
    Json report = {
        {"frames", baseline.frames()},
        {"duration", baseline.end()},
        {"before_intersecting_frames", before_frames},
        {"after_intersecting_frames", after_frames},
        {"after_clearance_violation_frames", clearance_failures},
        {"maximum_joint_change_radians", max_change},
        {"maximum_joint_step_radians", max_step},
        {"maximum_ankle_displacement_m", max_support_change},
        {"minimum_forward_gap_m", min_separation},
        {"smoothing_radius_frames", 3},
        {"smoothing_sigma_frames", 1.5},
        {"scope", "Selected actual forearm/hand and torso triangles; forward reach seed and local "
                  "triangle correction; no whole-body or continuous collision guarantee."},
        {"frames_report", rows}};
    if (!cached)
      write_json(output / "report.json", report);
    std::cout << before_frames << " intersecting frames before; " << after_frames
              << " after; maximum ankle displacement " << max_support_change << " m\n";
    workflows::require(
        clearance_failures == 0 && max_step <= .25,
        "Unresolved geometry or abrupt arm transition; inspect report.json before display");
#ifdef ANIMA_WORKFLOW_VIEWER
    if (view || !capture.empty() || !sequence.empty()) {
      Viewer viewer;
      viewer.add_character(target, baseline, "Skeletal transfer");
      viewer.add_character(target, corrected, "Geometry correction");
      workflows::style(viewer);
      viewer.set_root_trails_visible(false);
      viewer.set_mesh_visible(true);
      viewer.set_skeleton_visible(false);
      viewer.look_at({1.7f, 1.55f, 2.8f}, {0, .95f, 0});
      ViewerCapture settings;
      settings.width = 1440;
      settings.height = 800;
      settings.begin = 3;
      settings.fps = 15;
      if (!capture.empty())
        viewer.capture_image(capture, settings);
      if (!sequence.empty()) {
        settings.width = 1440;
        settings.height = 800;
        settings.begin = 0;
        settings.end = baseline.end();
        viewer.capture_sequence(sequence, settings);
      }
      if (view) {
        viewer.set_playing(true);
        ViewerOptions options;
        options.title = "libanima | Geometry-aware retargeting";
        viewer.launch(options);
      }
    }
#else
    workflows::require(!view && capture.empty() && sequence.empty(), "Enable the viewer build");
#endif
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
