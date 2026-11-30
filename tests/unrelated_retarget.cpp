// SPDX-License-Identifier: MPL-2.0
#include "../examples/retarget_setup_file.h"
#include <anima/anima.h>
#include <anima/asset_io.h>
#include <anima/gltf.h>
#include <anima/io.h>
#include <algorithm>
#include <array>
#include <filesystem>
#include <iostream>
#include <limits>
#include <map>
#include <set>

using namespace anima;
namespace {
void require(bool value, const std::string &message) {
  if (!value)
    throw std::runtime_error(message);
}
struct Args {
  std::filesystem::path assets, source, target, setup, output, textures;
  std::string up = "y";
  double units = 1;
  Args(int argc, char **argv) {
#ifdef ANIMA_TEST_ASSETS
    assets = ANIMA_TEST_ASSETS;
#endif
    for (int i = 1; i < argc; ++i) {
      const std::string key = argv[i];
      if (i + 1 == argc)
        throw std::invalid_argument("Missing value for " + key);
      const std::string value = argv[++i];
      if (key == "--assets") assets = value;
      else if (key == "--source") source = value;
      else if (key == "--target") target = value;
      else if (key == "--setup") setup = value;
      else if (key == "--output") output = value;
      else if (key == "--source-up") up = value;
      else if (key == "--source-units") units = std::stod(value);
      else if (key == "--target-textures") textures = value;
      else throw std::invalid_argument("Unknown argument " + key);
    }
    require(!assets.empty(), "Supply --assets or define ANIMA_TEST_ASSETS");
    assets = std::filesystem::absolute(assets).lexically_normal();
    if (source.empty()) source = assets / "humanoid-hands.bvh";
    if (target.empty()) target = assets / "khronos/CesiumMan.glb";
    if (setup.empty()) setup = assets / "retargeting/humanoid-hands-to-cesium.json";
    if (output.empty()) output = assets.parent_path() / "local-output/unrelated-retarget-output";
    require(std::isfinite(units) && units > 0, "Source units must be positive");
  }
};
bool within(const std::filesystem::path &path, const std::filesystem::path &directory) {
  const auto p = std::filesystem::weakly_canonical(path);
  const auto d = std::filesystem::weakly_canonical(directory);
  auto at = p.begin();
  for (auto part = d.begin(); part != d.end(); ++part, ++at)
    if (at == p.end() || *at != *part)
      return false;
  return true;
}
bool same_transform(const TransformT<double> &a, const TransformT<double> &b) {
  return a.translation == b.translation && a.rotation.coeffs() == b.rotation.coeffs() &&
         a.scale == b.scale;
}
struct SkeletonSnapshot {
  std::vector<JointT<double>> joints;
  std::vector<int> traversal;
  explicit SkeletonSnapshot(const Skeleton &rig) : joints(rig.joints()), traversal(rig.traversal()) {}
  void check(const Skeleton &rig, const std::string &where) const {
    require(joints.size() == rig.size() && traversal == rig.traversal(),
            where + ": skeleton size or traversal changed");
    for (std::size_t j = 0; j < joints.size(); ++j) {
      const auto &a = joints[j], &b = rig.joints()[j];
      require(a.name == b.name && a.parent == b.parent && a.end_site == b.end_site &&
                  a.labels == b.labels && same_transform(a.rest, b.rest),
              where + ": skeleton joint changed: " + a.name);
    }
  }
};
// Retain only the values whose preservation this test asserts. No mesh vertices,
// textures, source clips, or duplicate per-frame snapshots are copied here.
struct InputSnapshot {
  SkeletonSnapshot source_rig, target_rig;
  std::vector<TransformT<double>> source_local;
  std::map<int, Matrix<double>> source_morph;
  double source_start, source_interval;
  std::vector<std::vector<Mat4<double>>> target_inverse_bind;
  std::vector<std::vector<int>> target_joint_nodes;
  InputSnapshot(const SampledMotion &source, const Character &target)
      : source_rig(*source.skeleton), target_rig(*target.skeleton), source_local(source.local),
        source_morph(source.morph_weights), source_start(source.start), source_interval(source.interval) {
    for (const auto &mesh : target.meshes) {
      target_inverse_bind.push_back(mesh.inverse_bind);
      target_joint_nodes.push_back(mesh.joint_nodes);
    }
  }
  void check(const SampledMotion &source, const Character &target, const std::string &stage) const {
    source_rig.check(*source.skeleton, stage + " source");
    target_rig.check(*target.skeleton, stage + " target");
    require(source.local.size() == source_local.size() && source.start == source_start &&
                source.interval == source_interval, stage + ": source sample count or timing changed");
    for (std::size_t i = 0; i < source_local.size(); ++i)
      require(same_transform(source_local[i], source.local[i]),
              stage + ": source local transform sample changed");
    require(source_morph.size() == source.morph_weights.size(), stage + ": source morph tracks changed");
    for (const auto &[node, values] : source_morph) {
      const auto found = source.morph_weights.find(node);
      require(found != source.morph_weights.end() && values.rows() == found->second.rows() &&
                  values.cols() == found->second.cols() && values == found->second,
              stage + ": source morph samples changed");
    }
    require(target.meshes.size() == target_inverse_bind.size(), stage + ": target mesh count changed");
    for (std::size_t m = 0; m < target.meshes.size(); ++m) {
      require(target.meshes[m].joint_nodes == target_joint_nodes[m] &&
                  target.meshes[m].inverse_bind.size() == target_inverse_bind[m].size(),
              stage + ": target skin palette changed");
      for (std::size_t j = 0; j < target_inverse_bind[m].size(); ++j)
        require(target.meshes[m].inverse_bind[j] == target_inverse_bind[m][j],
                stage + ": target inverse bind changed");
    }
  }
  Json scope() const {
    std::size_t binds = 0;
    for (const auto &palette : target_inverse_bind) binds += palette.size();
    return {{"source_local_transform_samples", source_local.size()},
            {"source_morph_tracks", source_morph.size()},
            {"source_skeleton_joints", source_rig.joints.size()},
            {"target_skeleton_joints", target_rig.joints.size()},
            {"target_inverse_bind_matrices", binds},
            {"checked_fields", "Source TRS/morph samples and timing; source/target joint names, parents, rest TRS, end sites, labels, and traversal; target skin palette indices and inverse binds."}};
  }
};
Pose frame_pose(const SampledMotion &motion, std::size_t frame) {
  Pose pose;
  pose.skeleton = motion.skeleton;
  pose.local.assign(motion.frame(frame).begin(), motion.frame(frame).end());
  for (const auto &[node, values] : motion.morph_weights) {
    auto &weights = pose.morph_weights[node];
    for (Eigen::Index k = 0; k < values.cols(); ++k)
      weights.push_back(values(frame, k));
  }
  return pose;
}
// Independent parent-walk oracle. This deliberately avoids library FK and
// Transform::matrix(), including their shared traversal and composition code.
std::vector<Eigen::Matrix4d> geometry(const Pose &pose) {
  std::vector<Eigen::Matrix4d> result(pose.local.size(), Eigen::Matrix4d::Identity());
  for (std::size_t joint = 0; joint < pose.local.size(); ++joint)
    for (int j = int(joint); j >= 0; j = pose.skeleton->joints()[j].parent) {
      Eigen::Matrix4d local = Eigen::Matrix4d::Identity();
      for (int axis = 0; axis < 3; ++axis)
        local.block<3, 1>(0, axis) =
            pose.local[j].rotation * (Eigen::Vector3d::Unit(axis) * pose.local[j].scale[axis]);
      local.block<3, 1>(0, 3) = pose.local[j].translation;
      result[joint] = (local * result[joint]).eval();
    }
  return result;
}
Eigen::Vector3d origin(const Eigen::Matrix4d &matrix) { return matrix.block<3, 1>(0, 3); }
Eigen::Quaterniond channel_rotation(const Pose &pose, int joint) {
  Eigen::Quaterniond q = Eigen::Quaterniond::Identity();
  for (int j = joint; j >= 0; j = pose.skeleton->joints()[j].parent)
    q = (pose.local[j].rotation.normalized() * q).normalized();
  return q;
}
Eigen::Vector3d vertex_oracle(const SkinnedMeshT<double> &mesh, const Pose &pose,
                              const std::vector<Eigen::Matrix4d> &world, Eigen::Index vertex) {
  Eigen::Vector4d point;
  point << mesh.positions.row(vertex).transpose(), 1;
  const auto found = pose.morph_weights.find(mesh.mesh_node);
  const auto &weights = found == pose.morph_weights.end() ? mesh.morph_defaults : found->second;
  for (std::size_t k = 0; k < weights.size(); ++k)
    if (mesh.morph_targets[k].positions.size())
      point.head<3>() += weights[k] * mesh.morph_targets[k].positions.row(vertex).transpose();
  Eigen::Vector4d transformed = Eigen::Vector4d::Zero();
  if (mesh.joint_nodes.empty()) transformed = world[mesh.mesh_node] * point;
  else
    for (std::size_t j = 0; j < mesh.joint_nodes.size(); ++j)
      if (mesh.weights(vertex, j) != 0)
        transformed += mesh.weights(vertex, j) * world[mesh.joint_nodes[j]] *
                       mesh.inverse_bind[j] * point;
  return transformed.head<3>();
}
double local_difference(const Pose &a, const Pose &b) {
  require(a.local.size() == b.local.size(), "Round trip changed joint count");
  double error = 0;
  for (std::size_t j = 0; j < a.local.size(); ++j) {
    error = std::max(error, (a.local[j].translation - b.local[j].translation).norm());
    error = std::max(error, (a.local[j].scale - b.local[j].scale).norm());
    error = std::max(error, (a.local[j].rotation.toRotationMatrix() -
                             b.local[j].rotation.toRotationMatrix()).norm());
  }
  return error;
}
std::map<std::string, int> explicit_roles(const Json &setup, const char *key, const Skeleton &rig) {
  std::map<std::string, int> roles;
  if (setup.contains(key))
    for (const auto &entry : setup.at(key)) {
      const auto role = entry.at("role").get<std::string>();
      const auto joint = entry.at("joint").get<std::string>();
      const int index = rig.find_joint(joint);
      if (role.empty()) continue; // Explicit semantic opt-out, not an anatomical assignment.
      require(index >= 0 && roles.emplace(role, index).second,
              "Invalid or duplicate explicit role " + role);
    }
  return roles;
}
struct Limb {
  std::string name;
  std::array<int, 3> source, target;
};
std::vector<Limb> limbs(const std::map<std::string, int> &source,
                        const std::map<std::string, int> &target, const SkeletonMap &map) {
  std::vector<Limb> result;
  for (const auto &side : {std::string("left"), std::string("right")})
    for (bool leg : {false, true}) {
      const std::array<std::string, 3> names = leg
          ? std::array<std::string, 3>{"thigh", "shin", "foot"}
          : std::array<std::string, 3>{"upper_arm", "forearm", "hand"};
      Limb limb;
      limb.name = side + (leg ? ".knee" : ".elbow");
      bool valid = true;
      for (int k = 0; k < 3; ++k) {
        const auto a = source.find(side + "." + names[k]), b = target.find(side + "." + names[k]);
        if (a == source.end() || b == target.end() || map.target_to_source[b->second] != a->second) {
          valid = false;
          break;
        }
        limb.source[k] = a->second;
        limb.target[k] = b->second;
      }
      if (valid) result.push_back(limb);
    }
  return result;
}
struct Bend {
  double angle = 0, sine = 0;
  Eigen::Vector3d normal = Eigen::Vector3d::Zero();
  bool defined = false;
};
Bend bend(const Pose &pose, const std::vector<Eigen::Matrix4d> &world,
          const std::array<int, 3> &chain) {
  Bend result;
  const Eigen::Vector3d a = origin(world[chain[1]]) - origin(world[chain[0]]),
                        b = origin(world[chain[2]]) - origin(world[chain[1]]);
  if (a.norm() <= 1e-10 || b.norm() <= 1e-10) return result;
  const Eigen::Vector3d u = a.normalized(), v = b.normalized();
  result.angle = std::acos(std::clamp(u.dot(v), -1., 1.));
  result.sine = u.cross(v).norm();
  result.defined = result.sine > 1e-4;
  if (result.defined)
    result.normal = channel_rotation(pose, chain[0]).conjugate() * u.cross(v).normalized();
  return result;
}
Json bend_json(const Bend &current, const Bend &reference) {
  Json result = {{"flexion_rad", current.angle}, {"plane_defined", current.defined},
                 {"reference_plane_defined", reference.defined}};
  result["reference_plane_dot"] = current.defined && reference.defined
      ? Json(std::clamp(current.normal.dot(reference.normal), -1., 1.)) : Json(nullptr);
  return result;
}
Json jumps(const Pose &current, const std::vector<Eigen::Matrix4d> &world,
           const Pose *previous, const std::vector<Eigen::Matrix4d> *before) {
  double angular = 0, spatial = 0;
  if (previous)
    for (std::size_t j = 0; j < current.local.size(); ++j) {
      angular = std::max(angular, rotation_log(normalized(
          current.local[j].rotation * previous->local[j].rotation.conjugate())).norm());
      spatial = std::max(spatial, (origin(world[j]) - origin((*before)[j])).norm());
    }
  return {{"max_local_rotation_step_rad", angular}, {"max_joint_position_step_m", spatial}};
}
std::string joint_name(const Skeleton &rig, int joint) {
  return joint < 0 ? std::string{} : rig.joints().at(joint).name;
}
std::size_t malformed_setups(const Json &valid, const SampledMotion &source,
                             const std::shared_ptr<const Skeleton> &target) {
  std::size_t checks = 0;
  auto reject = [&](const Json &document) {
    bool rejected = false;
    try { (void)examples::decode_retarget_setup(document, source, target); }
    catch (const std::invalid_argument &) { rejected = true; }
    require(rejected, "Malformed reviewed setup was accepted");
    ++checks;
  };
  auto bad = valid;
  bad["unexpected"] = true; reject(bad);
  bad = valid; bad["version"] = 2; reject(bad);
  bad = valid; bad["version"] = 1.5; reject(bad);
  bad = valid; bad["source_root"] = "__missing_source_joint__"; reject(bad);
  bad = valid; bad["source_roles"] = Json::object(); reject(bad);
  const Json role = {{"joint", source.skeleton->joints().front().name}, {"role", "pelvis"}};
  bad = valid; bad["source_roles"] = Json::array({role, role}); reject(bad);
  bad = valid; bad["source_roles"] = Json::array({role});
  bad["source_roles"][0]["unexpected"] = 0; reject(bad);
  const Json pair = {{"source", source.skeleton->joints().front().name},
                     {"target", target->joints().front().name}};
  bad = valid; bad["pairs"] = Json::array({pair, pair}); reject(bad);
  bad = valid; bad["world_alignment"] = Json::array({0, 0, 0, 0}); reject(bad);
  bad = valid; bad["root_scale"] = -1; bad.erase("root_scale_chains"); reject(bad);
  bad = valid; bad["root_scale_chains"] = Json::array(); bad.erase("root_scale"); reject(bad);
  bad = valid; bad["scale_mode"] = "unknown"; reject(bad);
  bad = valid; bad["source_reference_root"] = "unknown"; reject(bad);
  bad = valid; bad["calibration_joints"] = Json::array({"__missing_target_joint__"}); reject(bad);
  bad = valid; bad["rotation_chains"] = Json::array({Json{{"mode", "unknown"}}}); reject(bad);
  return checks;
}
} // namespace

int main(int argc, char **argv) {
  Json report = {{"status", "running"}};
  std::filesystem::path output;
  try {
    const Args args(argc, argv);
    const bool external = !within(args.source, args.assets) || !within(args.target, args.assets);
    require(!external || within(args.output, args.assets.parent_path() / "local-output"),
            "External asset outputs must stay under local-output");
    output = args.output;
    std::filesystem::create_directories(output);
    AssetLoadOptions source_options, target_options;
    source_options.fps = target_options.fps = 30;
    source_options.fbx.bake_rate = target_options.fbx.bake_rate = 30;
    source_options.bvh.basis = up_axis_basis(args.up);
    source_options.bvh.unit_scale = args.units;
    target_options.fbx.texture_directory = args.textures;
    const auto source_asset = load_asset(args.source, source_options);
    const auto target_asset = load_asset(args.target, target_options);
    const auto &source = source_asset.motion.motion;
    const auto &character = target_asset.character;
    require(source.frames() > 1 && !character.meshes.empty(), "Need source animation and target skin");
    const InputSnapshot inputs(source, character);
    const auto setup_document = read_json(args.setup);
    const auto setup = examples::decode_retarget_setup(setup_document, source, character.skeleton);
    report["malformed_setup_checks"] = malformed_setups(setup_document, source, character.skeleton);
    const auto &profile = setup.profile;
    const auto source_roles = explicit_roles(setup_document, "source_roles", *source.skeleton);
    const auto target_roles = explicit_roles(setup_document, "target_roles", *character.skeleton);
    const auto diagnostic_limbs = limbs(source_roles, target_roles, profile.map);
    const auto result = retarget(source, profile);
    inputs.check(source, character, "after retarget");
    report["input_preservation"] = inputs.scope();
    report["input_preservation"]["verified_stages"] = Json::array({"after_retarget"});
    const auto &motion = result.motion;
    require(motion.frames() == source.frames() && motion.start == source.start &&
                motion.interval == source.interval, "Retarget changed source timing");
    require(motion.skeleton == character.skeleton, "Retarget replaced target skeleton/bind identity");
    require(profile.options.source_root >= 0 && profile.options.target_root >= 0,
            "Reviewed motion roots are required for this workflow check");
    Json mappings = Json::array(), unmapped = Json::array(), unused_source = Json::array();
    std::set<int> used, manual_targets;
    if (setup_document.contains("pairs"))
      for (const auto &pair : setup_document.at("pairs")) {
        const int t = character.skeleton->find_joint(pair.at("target").get<std::string>()),
                  s = pair.at("source").is_null() ? -1 :
                      source.skeleton->find_joint(pair.at("source").get<std::string>());
        require(t >= 0 && (s >= 0 || pair.at("source").is_null()) &&
                    profile.map.target_to_source[t] == s,
                "Explicit named correspondence was not applied");
        manual_targets.insert(t);
      }
    for (const auto &[role, target] : target_roles) {
      const auto found = source_roles.find(role);
      if (found != source_roles.end() && !manual_targets.count(target))
        require(profile.map.target_to_source[target] == found->second,
                "Explicit semantic correspondence was not applied: " + role);
    }
    for (std::size_t t = 0; t < profile.map.target_to_source.size(); ++t) {
      const int s = profile.map.target_to_source[t];
      if (s >= 0) {
        used.insert(s);
        mappings.push_back({{"source", source.skeleton->joints()[s].name},
                            {"target", character.skeleton->joints()[t].name}});
      } else unmapped.push_back(character.skeleton->joints()[t].name);
    }
    for (std::size_t s = 0; s < source.skeleton->size(); ++s)
      if (!used.count(int(s))) unused_source.push_back(source.skeleton->joints()[s].name);
    require(!mappings.empty(), "No declared correspondence mapped");
    const bool public_fixture =
        std::filesystem::weakly_canonical(args.source) ==
            std::filesystem::weakly_canonical(args.assets / "humanoid-hands.bvh") &&
        std::filesystem::weakly_canonical(args.target) ==
            std::filesystem::weakly_canonical(args.assets / "khronos/CesiumMan.glb");
    if (public_fixture)
      require(source.skeleton->size() != character.skeleton->size(),
              "Public independent-rig fixture unexpectedly has matching hierarchy size");
    report["inputs"] = {{"source", std::filesystem::absolute(args.source).string()},
                         {"target", std::filesystem::absolute(args.target).string()},
                         {"setup", std::filesystem::absolute(args.setup).string()},
                         {"source_up", args.up}, {"source_unit_m", args.units},
                         {"keyed_clip_sampling_hz", 30}, {"external_assets", external},
                         {"source_joints", source.skeleton->size()},
                         {"target_joints", character.skeleton->size()},
                         {"frames", source.frames()}, {"interval_s", source.interval},
                         {"duration_s", source.duration()}};
    report["provenance"] = public_fixture
        ? Json{{"source", "Original procedural libanima fixture; assets/README.txt"},
               {"target", "Independently authored CesiumMan; assets/khronos/ATTRIBUTION.txt"},
               {"asset_record", "assets/khronos/ATTRIBUTION.txt"}}
        : Json{{"source", "Caller-supplied asset; provenance retained outside this numerical check"},
               {"target", "Caller-supplied asset; provenance retained outside this numerical check"}};
    report["mapping"] = {{"mapped_count", mappings.size()}, {"pairs", mappings},
                           {"unmapped_target", unmapped}, {"unused_source", unused_source}};
    report["warnings"] = {{"source_import", source_asset.warnings},
                            {"target_import", target_asset.warnings}, {"retarget", result.warnings}};
    const auto source_reference = geometry(profile.source_reference),
               target_reference = geometry(profile.target_reference);
    Json edges = Json::array(), skipped_edges = Json::array();
    double calibration_error = 0;
    require(setup.calibration.target_edges.size() == setup.calibration.direction_residuals.size(),
            "Calibration edge/residual sizes differ");
    for (std::size_t k = 0; k < setup.calibration.target_edges.size(); ++k) {
      const auto edge = setup.calibration.target_edges[k];
      const int a = profile.map.target_to_source[edge[0]], b = profile.map.target_to_source[edge[1]];
      const Eigen::Vector3d from = profile.options.world_alignment *
          (origin(source_reference[b]) - origin(source_reference[a])),
          to = origin(target_reference[edge[1]]) - origin(target_reference[edge[0]]);
      require(from.norm() > 0 && to.norm() > 0, "Fitted calibration edge has zero length");
      const double measured = std::acos(std::clamp(from.normalized().dot(to.normalized()), -1., 1.));
      calibration_error = std::max(calibration_error,
          std::abs(measured - setup.calibration.direction_residuals[k]));
      edges.push_back({{"source_parent", joint_name(*source.skeleton, a)},
                       {"source_child", joint_name(*source.skeleton, b)},
                       {"target_parent", joint_name(*character.skeleton, edge[0])},
                       {"target_child", joint_name(*character.skeleton, edge[1])},
                       {"direction_residual_rad", measured}});
    }
    for (const auto &edge : setup.calibration.edge_diagnostics)
      skipped_edges.push_back({{"target_parent", joint_name(*character.skeleton, edge.target_parent)},
          {"target_child", joint_name(*character.skeleton, edge.target_child)},
          {"source_parent", joint_name(*source.skeleton, edge.source_parent)},
          {"source_child", joint_name(*source.skeleton, edge.source_child)},
          {"status", edge.status == ReferenceEdgeStatus::BypassedAncestor
                         ? "bypassed_ancestor" : "no_compatible_ancestor"}});
    report["calibration"] = {{"edges", edges}, {"edge_diagnostics", skipped_edges},
                               {"oracle_max_residual_difference_rad", calibration_error},
                               {"twist_unconstrained_count", setup.calibration.twist_unconstrained.size()}};
    require(calibration_error < 1e-7, "Calibration direction report disagrees with parent-walk oracle");
    save_retarget_profile(output / "profile.json", profile);
    const auto replay = retarget(source, load_retarget_profile(output / "profile.json")).motion;
    inputs.check(source, character, "after profile replay");
    report["input_preservation"]["verified_stages"].push_back("after_profile_replay");
    MotionAsset native;
    native.id = "unrelated-retarget";
    native.motion = motion;
    save_motion(output / "retargeted.anima", native);
    const auto native_reload = load_motion(output / "retargeted.anima").motion;
    require(native_reload.frames() == motion.frames() && native_reload.start == motion.start &&
                native_reload.interval == motion.interval, "Native round trip changed timing");
    auto animated = character;
    animated.clips = {to_clip(motion)};
    const auto write_report = save_gltf(output / "retargeted.glb", animated);
    const auto gltf_reload = load_gltf(output / "retargeted.glb");
    require(gltf_reload.clips.size() == 1 && gltf_reload.meshes.size() == character.meshes.size(),
            "glTF round trip changed clip or mesh count");
    std::vector<Bend> source_bends, target_bends;
    for (const auto &limb : diagnostic_limbs) {
      source_bends.push_back(bend(profile.source_reference, source_reference, limb.source));
      target_bends.push_back(bend(profile.target_reference, target_reference, limb.target));
    }
    Json frame_diagnostics = Json::array();
    double root_error = 0, source_root_path = 0, target_root_path = 0,
           fk_error = 0, skin_error = 0, profile_error = 0, native_error = 0,
           gltf_error = 0, max_coordinate = 0, max_rotation_step = 0, max_joint_step = 0;
    std::size_t vertex_samples = 0, skin_oracle_samples = 0;
    Pose source_previous, target_previous;
    std::vector<Eigen::Matrix4d> source_before, target_before;
    for (std::size_t f = 0; f < motion.frames(); ++f) {
      const auto source_pose = frame_pose(source, f), target_pose = frame_pose(motion, f);
      const auto source_world = geometry(source_pose), target_world = geometry(target_pose);
      const auto library_world = forward_kinematics(target_pose);
      for (std::size_t j = 0; j < target_world.size(); ++j)
        fk_error = std::max(fk_error, (library_world[j] - target_world[j]).norm());
      const int sr = profile.options.source_root, tr = profile.options.target_root;
      if (f) {
        source_root_path += (origin(source_world[sr]) - origin(source_before[sr])).norm();
        target_root_path += (origin(target_world[tr]) - origin(target_before[tr])).norm();
      }
      const Eigen::Vector3d expected = origin(target_reference[tr]) + profile.options.root_scale *
          (profile.options.world_alignment * (origin(source_world[sr]) - origin(source_reference[sr])));
      root_error = std::max(root_error, (origin(target_world[tr]) - expected).norm());
      profile_error = std::max(profile_error, local_difference(target_pose, frame_pose(replay, f)));
      native_error = std::max(native_error, local_difference(target_pose, frame_pose(native_reload, f)));
      const auto restored_pose = sample(gltf_reload.clips[0], motion.start + f * motion.interval);
      for (std::size_t m = 0; m < character.meshes.size(); ++m) {
        const auto &mesh = character.meshes[m];
        const auto vertices = deform_mesh(mesh, target_pose).positions,
                   restored = deform_mesh(gltf_reload.meshes[m], restored_pose).positions;
        require(vertices.allFinite() && restored.allFinite(), "Nonfinite all-frame deformation");
        require(vertices.rows() == restored.rows(), "glTF changed mesh vertex count");
        vertex_samples += std::size_t(vertices.rows());
        max_coordinate = std::max(max_coordinate, vertices.cwiseAbs().maxCoeff());
        gltf_error = std::max(gltf_error, (vertices - restored).rowwise().norm().maxCoeff());
        const Eigen::Index checks = std::min<Eigen::Index>(16, vertices.rows());
        for (Eigen::Index k = 0; k < checks; ++k) {
          const Eigen::Index vertex = checks > 1 ? k * (vertices.rows() - 1) / (checks - 1) : 0;
          skin_error = std::max(skin_error,
              (vertices.row(vertex).transpose() - vertex_oracle(mesh, target_pose, target_world, vertex)).norm());
          ++skin_oracle_samples;
        }
      }
      Json frame = {{"frame", f}, {"time_s", motion.start + f * motion.interval},
                     {"source_steps", jumps(source_pose, source_world,
                         f ? &source_previous : nullptr, f ? &source_before : nullptr)},
                     {"target_steps", jumps(target_pose, target_world,
                         f ? &target_previous : nullptr, f ? &target_before : nullptr)},
                     {"limbs", Json::array()}};
      max_rotation_step = std::max(max_rotation_step,
          frame["target_steps"]["max_local_rotation_step_rad"].get<double>());
      max_joint_step = std::max(max_joint_step,
          frame["target_steps"]["max_joint_position_step_m"].get<double>());
      for (std::size_t l = 0; l < diagnostic_limbs.size(); ++l) {
        const auto &limb = diagnostic_limbs[l];
        frame["limbs"].push_back({{"name", limb.name},
            {"source", bend_json(bend(source_pose, source_world, limb.source), source_bends[l])},
            {"target", bend_json(bend(target_pose, target_world, limb.target), target_bends[l])}});
      }
      frame_diagnostics.push_back(std::move(frame));
      source_previous = source_pose; target_previous = target_pose;
      source_before = source_world; target_before = target_world;
    }
    double inverse_bind_change = 0, inverse_bind_roundtrip = 0;
    for (std::size_t m = 0; m < character.meshes.size(); ++m) {
      require(character.meshes[m].inverse_bind.size() == animated.meshes[m].inverse_bind.size() &&
                  character.meshes[m].inverse_bind.size() == gltf_reload.meshes[m].inverse_bind.size(),
              "Target inverse-bind palette size changed");
      for (std::size_t j = 0; j < character.meshes[m].inverse_bind.size(); ++j) {
        inverse_bind_change = std::max(inverse_bind_change,
            (inputs.target_inverse_bind[m][j] - animated.meshes[m].inverse_bind[j]).norm());
        inverse_bind_roundtrip = std::max(inverse_bind_roundtrip,
            (character.meshes[m].inverse_bind[j] - gltf_reload.meshes[m].inverse_bind[j]).norm());
      }
    }
    const double numeric_tolerance = 1e-10 * std::max(1., max_coordinate),
                 gltf_tolerance = 5e-5 + 2e-6 * max_coordinate;
    report["numerical"] = {{"root_world_error_m", root_error}, {"fk_matrix_oracle_error", fk_error},
        {"skin_oracle_error_m", skin_error}, {"profile_replay_error", profile_error},
        {"native_channel_error", native_error}, {"gltf_vertex_error_m", gltf_error},
        {"target_inverse_bind_change", inverse_bind_change},
        {"gltf_inverse_bind_error", inverse_bind_roundtrip},
        {"numeric_tolerance", numeric_tolerance}, {"gltf_vertex_tolerance_m", gltf_tolerance},
        {"deformed_vertex_samples", vertex_samples}, {"oracle_vertex_samples", skin_oracle_samples},
        {"gltf_write_float_error", write_report.max_float_absolute_error}};
    const auto source_first = geometry(frame_pose(source, 0)), target_first = geometry(frame_pose(motion, 0));
    report["root_motion"] = {{"source_path_length_m", source_root_path},
        {"target_path_length_m", target_root_path}, {"configured_scale", profile.options.root_scale},
        {"source_net_displacement_m", (origin(source_before[profile.options.source_root]) -
                                       origin(source_first[profile.options.source_root])).norm()},
        {"target_net_displacement_m", (origin(target_before[profile.options.target_root]) -
                                       origin(target_first[profile.options.target_root])).norm()}};
    report["motion_diagnostics"] = {{"explicit_limb_count", diagnostic_limbs.size()},
        {"maximum_local_rotation_step_rad", max_rotation_step},
        {"maximum_joint_position_step_m", max_joint_step},
        {"meaning", "Reference-plane signs and temporal steps are diagnostics, not anatomical or perceptual validation. Straight reference limbs have no defined bend plane."}};
    write_json(output / "frame-diagnostics.json", frame_diagnostics);
    require(root_error < numeric_tolerance && fk_error < numeric_tolerance &&
                skin_error < numeric_tolerance && profile_error < numeric_tolerance &&
                native_error < numeric_tolerance, "Affine or serialization numeric oracle failed");
    require(inverse_bind_change == 0, "Retarget workflow altered target inverse binds");
    require(gltf_error < gltf_tolerance, "glTF deformation round trip exceeded declared tolerance");
    report["status"] = "passed";
    write_json(output / "summary.json", report);
    std::cout << Json{{"status", "passed"}, {"frames", motion.frames()},
                     {"mapped", mappings.size()}, {"root_error_m", root_error},
                     {"gltf_error_m", gltf_error}, {"output", output.string()}}.dump() << '\n';
    return 0;
  } catch (const std::exception &error) {
    report["status"] = "failed";
    report["error"] = error.what();
    if (!output.empty() && std::filesystem::is_directory(output))
      write_json(output / "summary.json", report);
    std::cerr << report.dump() << '\n';
    return 1;
  }
}
