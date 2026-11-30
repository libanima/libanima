// SPDX-License-Identifier: MPL-2.0
#include "../examples/procedural.h"
#include <anima/io.h>
#include <iostream>
using namespace anima;
int main(int argc, char **argv) {
  try {
    if (argc != 2)
      return 1;
    std::filesystem::create_directories(argv[1]);
    auto m = examples::locomotion("humanoid", .45, 1, 30).motion;
    auto p = make_retarget_profile(m.skeleton, m.skeleton, map_by_name(*m.skeleton, *m.skeleton));
    p.options.source_root = p.options.target_root = 0;
    p.options.root_scale = 1.2;
    p.source_reference.local[1].rotation = Eigen::AngleAxisd(.12, Eigen::Vector3d::UnitZ());
    p.feet = setup_foot_landmarks(p.target_reference,
                                  std::vector<int>{m.skeleton->find_joint("LeftAnkle"),
                                                   m.skeleton->find_joint("RightAnkle")})
                 .limbs();
    p.cleanup.ground_height = 0;
    auto chain = make_rotation_chain(p.source_reference, m.skeleton->find_joint("LeftElbow"),
                                     m.skeleton->find_joint("LeftWrist"), p.target_reference,
                                     m.skeleton->find_joint("LeftElbow"),
                                     m.skeleton->find_joint("LeftWrist"), ChainRotationMode::Twist);
    chain.source_axis = Eigen::Vector3d::UnitY();
    p.options.rotation_chains = {chain};
    auto file = std::filesystem::path(argv[1]) / "profile.json";
    save_retarget_profile(file, p);
    auto q = load_retarget_profile(file);
    auto a = retarget(m, p).motion, b = retarget(m, q).motion;
    for (std::size_t k = 0; k < a.local.size(); ++k)
      if (!a.local[k].matrix().isApprox(b.local[k].matrix(), 1e-12))
        throw std::runtime_error("Profile changed output");
    if (q.feet.size() != 2 || q.options.root_scale != 1.2 || !q.cleanup.ground_height ||
        q.source_reference.local[1].rotation.angularDistance(p.source_reference.local[1].rotation) >
            1e-12)
      throw std::runtime_error("Profile fields lost");
    if (q.options.rotation_chains.size() != 1 || !q.options.rotation_chains[0].source_axis ||
        q.options.rotation_chains[0].mode != ChainRotationMode::Twist)
      throw std::runtime_error("Rotation chain profile lost");
    auto legacy = encode(p);
    legacy["version"] = 1;
    legacy.erase("rotation_chains");
    legacy.erase("scale_mode");
    legacy["cleanup"].erase("method");
    legacy["cleanup"].erase("temporal");
    if (!decode_retarget_profile(legacy).options.rotation_chains.empty())
      throw std::runtime_error("Legacy profile gained chains");
    auto version2 = encode(p);
    version2["version"] = 2;
    version2.erase("scale_mode");
    version2["cleanup"].erase("method");
    version2["cleanup"].erase("temporal");
    auto decoded2 = decode_retarget_profile(version2);
    if (decoded2.options.rotation_chains.size() != p.options.rotation_chains.size() ||
        decoded2.options.scale_mode != RetargetScaleMode::RelativeLocal)
      throw std::runtime_error("Version 2 profile changed default policy or chains");
    auto migrated2 = migrate_retarget_profile(version2);
    if (migrated2.at("version") != 4 || migrated2.at("scale_mode") != "relative_local" ||
        migrated2.at("rotation_chains") != version2.at("rotation_chains") ||
        migrate_retarget_profile(migrated2) != migrated2)
      throw std::runtime_error("Version 2 migration changed chains or lost idempotence");
    // Exercise nonunit references and animated scales through both saved policies.
    auto scaled_joints = m.skeleton->joints();
    scaled_joints[0].rest.scale = Eigen::Vector3d(-1.2, .8, 1.4);
    auto scaled_rig = std::make_shared<const Skeleton>(scaled_joints);
    auto scaled_profile =
        make_retarget_profile(scaled_rig, scaled_rig, map_by_name(*scaled_rig, *scaled_rig));
    SampledMotion scaled_motion;
    scaled_motion.skeleton = scaled_rig;
    scaled_motion.local = rest_pose(scaled_rig).local;
    scaled_motion.local[0].scale = Eigen::Vector3d(-1.5, 1.1, .9);
    for (auto mode : {RetargetScaleMode::RelativeLocal, RetargetScaleMode::TargetRest}) {
      scaled_profile.options.scale_mode = mode;
      auto encoded = encode(scaled_profile);
      auto restored = decode_retarget_profile(encoded);
      if (encoded.at("version") != 4 || restored.options.scale_mode != mode)
        throw std::runtime_error("Scale policy was not serialized");
      auto moved = retarget(scaled_motion, restored).motion;
      const Eigen::Vector3d want = mode == RetargetScaleMode::RelativeLocal
                                       ? scaled_motion.local[0].scale
                                       : scaled_joints[0].rest.scale;
      if (!moved.local[0].scale.isApprox(want, 1e-12))
        throw std::runtime_error("Restored scale policy changed retarget behavior");
    }
    auto reject = [&](Json j) {
      bool failed = false;
      try {
        decode_retarget_profile(j);
      } catch (const std::exception &) {
        failed = true;
      }
      if (!failed)
        throw std::runtime_error("Invalid profile accepted");
    };
    p.cleanup.method = FootskateMethod::WholeBody;
    p.cleanup.temporal.acceleration_weight = .007;
    p.cleanup.temporal.fixed_frames = {1, 5};
    p.cleanup.temporal.world_joints = {0, 1};
    p.cleanup.temporal.solver.variables = PoseVariables{{1, 2}, {0}};
    p.cleanup.temporal.solver.translation_bounds = {{0, {-1, -2, -3}, {1, 2, 3}}};
    p.cleanup.temporal.derivative_limits = {
        {0, TemporalDerivativeSpace::WorldPosition, 1, .8, 1e-5},
        {1, TemporalDerivativeSpace::LocalRotation, 2, 3., 2e-5}};
    auto numerical = encode(p);
    if (encode(decode_retarget_profile(numerical)) != numerical)
      throw std::runtime_error("Numerical cleanup profile settings lost");
    auto malformed_limit = numerical;
    malformed_limit["cleanup"]["temporal"]["derivative_limits"][0]["order"] = 3;
    reject(malformed_limit);
    auto previous_limits = numerical;
    previous_limits["cleanup"]["temporal"].erase("derivative_limits");
    if (!decode_retarget_profile(previous_limits).cleanup.temporal.derivative_limits.empty())
      throw std::runtime_error("Older profile gained derivative constraints");
    auto j = encode(p);
    j["version"] = 7;
    reject(j);
    j = encode(p);
    j["scale_mode"] = "unknown";
    reject(j);
    j = encode(p);
    j.erase("scale_mode");
    reject(j);
    j = encode(p);
    j["version"] = 3.5;
    reject(j);
    j = encode(p);
    j["map"]["target_to_source"][1] = 100000;
    reject(j);
    j = encode(p);
    j["feet"][0]["chain"][2] = 100000;
    reject(j);
    j = encode(p);
    j["source_reference"]["local"] = Json::array();
    reject(j);
    std::cout << "Profile round trip, retarget equivalence, and malformed-input checks passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
