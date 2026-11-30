// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include <anima/anima.h>
#ifdef HAVE_ANIMA_PARALLEL
#include <anima/batch.h>
#endif
#ifdef HAVE_ANIMA_IO
#include <anima/io.h>
#endif
#ifdef HAVE_ANIMA_FBX
#include <anima/fbx.h>
#endif
#ifdef HAVE_ANIMA_ONNX
#include <anima/inference.h>
#include <anima/phase_inference.h>
#endif
#ifdef HAVE_ANIMA_VIEWER
#include <anima/gpu_skinning.h>
#include <anima/viewer.h>
#endif
#ifdef HAVE_ANIMA_GLTF
#include <anima/gltf.h>
#endif
#ifdef HAVE_ANIMA_USD
#include <anima/usd.h>
#endif
#include <iostream>
int main(int argc, char **argv) {
  if (argc != 2)
    return 1;
  if (anima::version().major != ANIMA_VERSION_MAJOR ||
      anima::version_string() != std::string(ANIMA_VERSION_STRING))
    return 1;
  std::vector<anima::Joint> joints(1);
  joints[0].name = "root";
  std::shared_ptr<const anima::Skeleton> skeleton = std::make_shared<const anima::Skeleton>(joints);
  const auto pose = anima::rest_pose(skeleton);
  const auto dynamic_rig = anima::make_articulated_dynamics(pose);
  auto dynamics = anima::rest_dynamics(dynamic_rig.model);
  anima::step_dynamics(dynamic_rig.model, dynamics, .02);
  if (anima::dynamics_pose(dynamic_rig, dynamics).local[0].translation.y() >=
      pose.local[0].translation.y())
    return 1;
  const auto captured = anima::capture_attachment(pose, 0, 0., 0., 1.);
  if (!anima::point_to_world(anima::Mat4<double>::Identity().eval(),
                             *captured.local_target.position)
           .isZero())
    return 1;
  const auto hand_setup = anima::setup_hand_landmarks(pose, 0);
  if (hand_setup.palm.point && !anima::skin_point(pose, *hand_setup.palm.point).allFinite())
    return 1;
  if (!anima::bone_axis(*skeleton, 0, -1,
                        std::optional<anima::Vec3<double>>(Eigen::Vector3d::UnitX()))
           .isApprox(Eigen::Vector3d::UnitX()))
    return 1;
  const auto empty_feet = anima::setup_foot_landmarks(pose, std::vector<int>{});
  if (!empty_feet.complete() || !empty_feet.limbs().empty())
    return 1;
  const auto matrices = anima::forward_kinematics(pose);
  // Exercise the exported affine/orientation APIs from the relocated package.
  auto scaled_pose = pose;
  scaled_pose.local[0].scale = {-2., .5, 0.};
  scaled_pose.local[0].rotation =
      anima::Quat<double>(Eigen::AngleAxisd(.3, Eigen::Vector3d::UnitY()));
  std::vector<anima::Quat<double>> scaled_rotations;
  anima::forward_rotations(
      *skeleton, anima::Span<anima::Transform>(scaled_pose.local.data(), scaled_pose.local.size()),
      scaled_rotations);
  if (anima::angular_distance(scaled_rotations[0], scaled_pose.local[0].rotation) > 1e-10 ||
      anima::angular_distance(anima::forward_rotations(scaled_pose)[0], scaled_rotations[0]) >
          1e-10)
    return 1;
  anima::SampledMotion scaled_motion;
  scaled_motion.skeleton = skeleton;
  scaled_motion.local = scaled_pose.local;
  const auto identity_map = anima::map_by_name(*skeleton, *skeleton);
  auto scaled_transferred = anima::retarget(scaled_motion, skeleton, identity_map);
  if (!scaled_transferred.motion.local[0].matrix().isApprox(scaled_pose.local[0].matrix(), 1e-10))
    return 1;
  anima::RetargetOptions fixed_scale;
  fixed_scale.scale_mode = anima::RetargetScaleMode::TargetRest;
  if (!anima::retarget(scaled_motion, skeleton, identity_map, fixed_scale)
           .motion.local[0]
           .scale.isOnes())
    return 1;
  anima::SampledMotion motion;
  motion.skeleton = skeleton;
  motion.local = pose.local;
  const anima::MotionPlugin plugin(argv[1]);
  if (plugin.name() != "offset" || plugin.apply(motion).frame(0)[0].translation.x() != .25)
    return 1;
  auto clearance_motion = motion;
  clearance_motion.local.insert(clearance_motion.local.end(), pose.local.begin(), pose.local.end());
  if (!anima::motion_clearance(clearance_motion,
                               {{anima::joint_point<double>(0), anima::Plane{}, 0., 1.}})
           .clear())
    return 1;
  auto bounded_motion = motion;
  bounded_motion.local.insert(bounded_motion.local.end(), pose.local.begin(), pose.local.end());
  bounded_motion.local.insert(bounded_motion.local.end(), pose.local.begin(), pose.local.end());
  anima::WholeBodyTemporalOptions derivative_options;
  derivative_options.derivative_limits = {
      {0, anima::TemporalDerivativeSpace::WorldPosition, 1, .5, 1e-5}};
  if (!anima::refine_whole_body(bounded_motion, {}, derivative_options).derivative_limits_satisfied)
    return 1;
  if (!anima::measure_temporal_limits(bounded_motion, derivative_options.derivative_limits)
           .front()
           .satisfied)
    return 1;
  const auto observability =
      anima::motion_observability(bounded_motion, anima::MotionObservations{});
  if (observability.size() != 3 || observability[1].rank != 0 || observability[1].nullity == 0)
    return 1;
  if (!anima::resolve_contact_conflicts(anima::ContactTargetsT<double>{}).accepted)
    return 1;
  auto packed = anima::compress_motion(motion);
  const auto quality_packed = anima::compress_motion_quality(motion);
  if (!quality_packed.report.passed || quality_packed.report.selected_joints != 1)
    return 1;
  if (!anima::sample(packed, 0.).local[0].matrix().isIdentity())
    return 1;
  anima::StateMachine packed_machine;
  packed_machine.states = {{"packed", {}, {}, packed}};
  anima::StateMachineState packed_state;
  if (!anima::update_state_machine(packed_machine, packed_state, {}, 0.)
           .pose.local[0]
           .matrix()
           .isIdentity())
    return 1;
  anima::BlendTree packed_tree;
  packed_tree.compressed_clips = {packed};
  anima::BlendNode packed_leaf;
  packed_leaf.kind = anima::BlendNodeKind::CompressedClip;
  packed_tree.nodes = {packed_leaf};
  anima::BlendTreeState packed_tree_state;
  if (!anima::update_blend_tree(packed_tree, packed_tree_state, {}, 0.)
           .pose.local[0]
           .matrix()
           .isIdentity())
    return 1;
  auto hierarchy = anima::reduce_keys_hierarchy(motion);
  if (!hierarchy.within_tolerance || hierarchy.retained_frames.size() != 1)
    return 1;
  anima::AimChainOptions aim_options;
  aim_options.joints = {0};
  auto aimed = anima::aim_chain(pose, anima::Vec3<double>(1, 0, 1), aim_options);
  if (!aimed.reached)
    return 1;
  auto prop = anima::capture_prop_attachment(pose, 0, anima::Transform{});
  if (!anima::prop_placement(pose, prop).matrix().isIdentity())
    return 1;
  anima::PropertyTracks properties;
  if (!anima::sample_properties(properties, 0.).empty())
    return 1;
  anima::RootExtractionOptions extraction;
  extraction.rotation = anima::RootRotation::Full;
  if (anima::extract_root_motion(motion, 0, extraction).in_place.frames() != 1)
    return 1;
#ifdef HAVE_ANIMA_PARALLEL
  std::vector<anima::SamplingRequest> sample_requests{{&motion, 0.}, {&packed, 0.}};
  auto parallel = anima::sample_batch(sample_requests, {2, true});
  if (parallel.size() != 2 || !parallel[1].globals[0].isIdentity())
    return 1;
#endif
  auto proposed = anima::suggest_mapping(*skeleton, *skeleton);
  auto profile = anima::make_retarget_profile(skeleton, skeleton, proposed.map);
  auto calibrated =
      anima::calibrate_reference(profile.source_reference, profile.target_reference, profile.map);
  profile.source_reference = calibrated.source;
  auto preview = anima::preview_retarget(motion, profile);
  if (!preview.satisfied || preview.motion.frames() != 1)
    return 1;
#ifdef HAVE_ANIMA_IO
  const auto packed_file = std::filesystem::current_path() / "installed-packed.anima";
  anima::save_compressed_motion(packed_file, packed);
  auto installed_packed = anima::load_compressed_motion(packed_file);
  std::filesystem::remove(packed_file);
  if (!anima::sample(installed_packed, 0.).local[0].matrix().isIdentity())
    return 1;
  auto stored_profile =
      anima::decode_retarget_profile(anima::migrate_retarget_profile(anima::encode(profile)));
  if (anima::retarget(motion, stored_profile).motion.frames() != 1)
    return 1;
#endif
  std::vector<anima::Mat4<double>> reusable;
  anima::forward_kinematics(*motion.skeleton, motion.frame(0), reusable);
#ifdef HAVE_ANIMA_VIEWER
  static_assert(!std::is_copy_constructible_v<anima::GpuSkinner>);
  // Preserve positional initialization of the pre-existing ViewerOptions fields.
  anima::ViewerOptions options{800, 600, "Consumer", false, 1, 0, {}};
  if (options.throw_on_render_error || options.frame_limit != 1)
    return 1;
  anima::Viewer viewer;
  viewer.add_motion(motion);
  viewer.set_skeleton_visible(0, false);
  if (viewer.skeleton_visible(0))
    return 1;
  viewer.set_skeleton_visible(0, true);
  viewer.set_color(0, Eigen::Vector3f(.3f, .46f, .64f));
  viewer.set_deformation(0, anima::SkinningMethod::DualQuaternion, anima::SkinningBackend::GPU);
  const auto floor = viewer.add_plane(4, 5);
  viewer.set_plane_size(floor, 6, 7);
  viewer.set_environment(anima::viewer_style(anima::ViewerStyle::Studio));
  viewer.set_follow_target({0, -1, {0, .9f, 0}});
  viewer.set_follow(true);
  if (!viewer.camera_target().isApprox(Eigen::Vector3f(0, .9f, 0)))
    return 1;
#endif
  auto phase = anima::advance_phase(anima::PhaseChannel{.9, 1, 1, 0}, .2);
  if (std::abs(phase.phase - .1) > 1e-10 || anima::phase_bone_names().size() != 22)
    return 1;
#ifdef HAVE_ANIMA_ONNX
  if (anima::phase_inbetween_contract().inputs[0].shape[1] != 784)
    return 1;
#endif
  anima::MotionClip clip;
  clip.skeleton = skeleton;
  auto sampled = anima::resample(clip, 60);
  auto split = anima::extract_root_motion(sampled, 0);
  auto restored = anima::apply_root_motion(split.in_place, split.root);
  if (restored.frames() != 1)
    return 1;
#ifdef HAVE_ANIMA_GLTF
  // Taking and using the public adapter symbol verifies the installed static link.
  auto loader = &anima::load_gltf<double>;
  try {
    loader("nonexistent-anima-test.glb", {});
    return 1;
  } catch (const std::filesystem::filesystem_error &) {
  }
#endif
  auto keyed = anima::to_clip(motion);
  anima::Character atlas_character;
  atlas_character.skeleton = skeleton;
  const auto prepared_geometry = anima::prepare_deformation_geometry(atlas_character);
  if (anima::collision_surface(prepared_geometry, pose).positions().rows() != 0)
    return 1;
  auto atlas = anima::build_surface_atlas(atlas_character, atlas_character,
                                          anima::map_by_name(*skeleton, *skeleton));
  if (!atlas.correspondences.empty())
    return 1;
  auto collision = anima::collision_surface(atlas_character, pose);
  if (anima::mesh_distance(collision, anima::Vec3<double>::Zero().eval()))
    return 1;
  auto reduced = anima::reduce_keys(motion);
  auto twice = anima::repeat(motion, 2);
  anima::MotionGraphOptions graph_options;
  graph_options.window = 2;
  const auto graph =
      anima::build_motion_graph(std::vector<anima::SampledMotion>{twice}, graph_options);
  const auto graph_walk = anima::walk_motion_graph(graph, anima::MotionGraphState{}, 1);
  if (graph_walk.motion.frames() != 2)
    return 1;
  try {
    anima::cleanup_footskate(twice, std::vector<anima::FootLimb>{},
                             std::vector<anima::FootPlant>{});
    return 1;
  } catch (const std::invalid_argument &) {
    // The installed cleanup symbol is linked and validates its limb contract.
  }
  auto warped = anima::time_warp(twice, anima::TimeMap{{0, twice.end()}, {0, twice.end()}}, 30);
  auto batch = anima::forward_kinematics(warped);
  auto dual = anima::to_dual_quaternion(anima::Transform{});
  if (keyed.channels.size() != 3 || reduced.channels.size() != 3 || batch.size() != 2 ||
      !anima::from_dual_quaternion(dual).matrix().isIdentity())
    return 1;
  Eigen::MatrixXd parameters(2, 1);
  parameters << 0, 1;
  auto rbf = anima::fit_rbf(parameters);
  Eigen::VectorXd parameter(1);
  parameter << .5;
  auto interpolated = anima::interpolate_pose(rbf, std::vector<anima::Pose>{pose, pose}, parameter);
  auto bands = anima::decompose_motion(twice, 2);
  if (anima::reconstruct_motion(bands).frames() != twice.frames())
    return 1;
  auto registration = anima::register_motion(twice, twice);
  if (anima::apply_registration(twice, registration, 30).frames() != twice.frames())
    return 1;
  anima::Matrix<double> relationship_points(1, 3);
  relationship_points << 1, 0, 0;
  std::vector<anima::SurfaceDescriptor> descriptors(1);
  auto encoding = anima::encode_relationships(relationship_points, descriptors, 1.);
  if (!anima::decode_relationships(encoding, descriptors)[0])
    return 1;
  // Link the installed corrective symbols without constructing an unrelated asset.
  try {
    anima::deform_pose_space(anima::PoseSpaceModel{}, pose);
    return 1;
  } catch (const std::invalid_argument &) {
  }
  auto blended = anima::blend_space_1d<double>({pose, pose}, {0, 1}, .5);
  auto velocity = anima::zero_velocity(blended);
  auto transition = anima::begin_inertialization(pose, velocity, blended, velocity, .3);
  auto result_pose = anima::inertialize(transition, blended, .15);
  anima::IKTarget target;
  target.joint = 0;
  target.orientation = Eigen::Quaterniond::Identity();
  anima::IKState state;
  const auto result = anima::solve_ik(result_pose, std::vector<anima::IKTarget>{target}, state);
  if (result.status != anima::SolverStatus::Converged)
    return 1;
  anima::IKPriority primary;
  primary.targets = {target};
  auto prioritized = anima::solve_ik_prioritized(pose, std::vector<anima::IKPriority>{primary});
  auto point = anima::joint_point<double>(0, Eigen::Vector3d(1, 0, 0));
  primary.point_targets.push_back({point, Eigen::Vector3d(1, 0, 0), 1});
  auto surface_ik = anima::solve_ik_prioritized(pose, std::vector<anima::IKPriority>{primary});
  anima::Character surface_character;
  surface_character.skeleton = skeleton;
  anima::SurfaceRetargetOptions surface_options;
  surface_options.solver.active_joints = {0};
  surface_options.correspondences = {{point, point}};
  anima::SurfaceContact surface_contact;
  surface_contact.local_point = Eigen::Vector3d(1, 0, 0);
  surface_options.contacts = {surface_contact};
  auto surface_motion =
      anima::retarget_surfaces(surface_character, motion, surface_character,
                               anima::map_by_name(*skeleton, *skeleton), surface_options);
  if (surface_ik.status != anima::SolverStatus::Converged ||
      surface_motion.reports[0].contacts[0].requested_error > 1e-10)
    return 1;
  anima::SampledMotion temporal_motion = motion;
  temporal_motion.local.insert(temporal_motion.local.end(), pose.local.begin(), pose.local.end());
  temporal_motion.local.insert(temporal_motion.local.end(), pose.local.begin(), pose.local.end());
  anima::TemporalOptions temporal_options;
  temporal_options.solver.active_joints = {0};
  auto temporal = anima::refine_temporal(temporal_motion, {}, temporal_options);
  if (temporal.motion.frames() != 3 || temporal.after.objective != 0)
    return 1;
  if (prioritized.status != anima::SolverStatus::Converged)
    return 1;
  std::vector<anima::Joint> splice_joints(2);
  splice_joints[0].name = "root";
  splice_joints[1].name = "child";
  splice_joints[1].parent = 0;
  auto splice_pose = anima::rest_pose(std::make_shared<const anima::Skeleton>(splice_joints));
  anima::SampledMotion splice_clip;
  splice_clip.skeleton = splice_pose.skeleton;
  splice_clip.local = splice_pose.local;
  anima::SpliceOptions splice_options;
  splice_options.mask = {0, 1};
  auto spliced = anima::splice_motion(splice_clip, splice_clip, splice_options);
  if (spliced.motion.frames() != 1 || spliced.reports[0].status != anima::SolverStatus::Converged)
    return 1;
  const auto mapping = anima::map_by_name(*skeleton, *skeleton);
  auto transferred = anima::retarget_pose(pose, skeleton, mapping);
  anima::ConstraintSet requests;
  requests.skeleton = skeleton;
  auto schedule = anima::contact_schedule(requests);
  auto contact_result = anima::correct_contacts(motion, schedule);
  auto query =
      anima::surface_query<double>(anima::Geometry(anima::Sphere{}), Eigen::Vector3d(2, 0, 0));
  if (!transferred.mapping.valid() || contact_result.motion.frames() != 1 || query.distance != 1)
    return 1;
  Eigen::MatrixXd influences(1, 3);
  influences << .6, .3, .1;
  const auto pruned = anima::prune_weights(influences, 2);
  if (std::abs(pruned.removed_mass[0] - .1) > 1e-12)
    return 1;
  anima::MotionAsset asset;
  asset.id = "one";
  asset.motion = motion;
  auto database = anima::build_database<double>({asset});
  anima::FeatureIndex index(database);
  auto neighbors = index.search(database.raw.row(0).transpose());
  anima::MotionMatchingState matching_state;
  anima::MotionMatchingOptions matching_options;
  matching_options.min_remaining = 0;
  const auto matching = anima::update_motion_matching(
      database, anima::FeatureVectorT<double>(database.raw.row(0).transpose()), matching_state, 0.,
      matching_options);
  if (!matching.frame || !matching.source_events.empty() || !matching.active_events.empty())
    return 1;
  anima::PlaybackState player;
  auto frame = anima::update_player(motion, player, 0.);
  anima::EvaluationContext context;
  context.motion = &motion;
  context.reference = &motion;
  auto metrics = anima::evaluate_motion(context);
  if (neighbors.neighbors.size() != 1 || metrics.metrics.empty() ||
      anima::batch_indices(5, 2).size() != 3 || frame.pose.local.size() != 1)
    return 1;
#ifdef HAVE_ANIMA_IO
  auto restored_asset = anima::bundle_motion(anima::motion_bundle(asset));
  if (restored_asset.id != asset.id || anima::encode(metrics).is_null())
    return 1;
#endif
#ifdef HAVE_ANIMA_FBX
  const auto fbx_file = std::filesystem::current_path() / "installed-export.fbx";
  anima::Character fbx_character;
  fbx_character.skeleton = skeleton;
  fbx_character.clips = {anima::to_clip(motion)};
  const auto written = anima::save_fbx(fbx_file, fbx_character);
  const auto loaded_fbx = anima::load_fbx(fbx_file);
  std::filesystem::remove(fbx_file);
  if (!written.bytes || loaded_fbx.skeleton->find_joint("root") < 0 || loaded_fbx.clips.size() != 1)
    return 1;
  try {
    anima::load_fbx("nonexistent-anima-test.fbx");
    return 1;
  } catch (const std::exception &) {
  }
#endif
#ifdef HAVE_ANIMA_ONNX
  anima::InferenceContract contract;
  contract.inputs = {{"input", anima::ArrayType::Float32, {1, 3}, "features"}};
  contract.outputs = {{"output", anima::ArrayType::Float32, {1, 3}, "features"}};
  try {
    anima::OnnxModel model("nonexistent-anima-test.onnx", contract);
    return 1;
  } catch (const std::exception &) {
  }
#endif
#ifdef HAVE_ANIMA_USD
  try {
    anima::load_usd("nonexistent-anima-test.usda");
    return 1;
  } catch (const std::exception &) {
  }
#endif
  std::cout << "Installed package linked and ran\n";
  return matrices.size() == 1 && matrices[0].isIdentity() && reusable[0].isIdentity() ? 0 : 1;
}
