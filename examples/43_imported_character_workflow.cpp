#include <anima/asset_io.h>
// SPDX-License-Identifier: MPL-2.0
#include "rigged_capsules.h"
#include "humanoid_walk.h"
#include "workflow_common.h"
#include "retarget_setup_file.h"
#include "retarget_ground_support.h"
#include "retarget_locomotion.h"
#include "retarget_surface_motion.h"
#include "running_posture.h"
#include <set>
#include <sstream>
#include <anima/gltf.h>
#include <anima/io.h>
using namespace anima;
namespace {
bool toe_role(const std::string &role) {
  return role.size() > 4 && role.compare(role.size() - 4, 4, ".toe") == 0;
}
FootSetup source_foot_setup(const Pose &reference, const std::vector<SkinnedMesh> &meshes,
                           const std::vector<int> &ankles, const RetargetProfile &profile,
                           const MappingSuggestions &mapping) {
  if (meshes.empty())
    return setup_foot_landmarks(reference, examples::stick_sole_hints(reference, ankles));
  const auto positions = joint_positions(reference);
  const auto &joints = reference.skeleton->joints();
  std::vector<FootLandmarkHints> hints;
  for (int ankle : ankles) {
    FootLandmarkHints hint;
    hint.ankle = ankle;
    std::set<int> toes;
    auto add_descendant = [&](int joint) {
      if (joint < 0 || joint >= int(joints.size()) || joint == ankle)
        return;
      int parent = joints[joint].parent;
      while (parent >= 0 && parent != ankle)
        parent = joints[parent].parent;
      if (parent == ankle)
        toes.insert(joint);
    };
    for (std::size_t s = 0; s < mapping.source_roles.size(); ++s)
      if (toe_role(mapping.source_roles[s]))
        add_descendant(int(s));
    // A saved profile carries correspondence rather than semantic role hints.
    // Recognized target toe roles can still identify the source toe through its map.
    for (std::size_t t = 0; t < mapping.target_roles.size(); ++t)
      if (toe_role(mapping.target_roles[t]))
        add_descendant(profile.map.target_to_source.at(t));
    workflows::require(toes.size() <= 1,
                       "Multiple source toe correspondences descend from one ankle; review the roles and mapping");
    if (toes.size() == 1) {
      const Eigen::Vector3d forward = positions[*toes.begin()] - positions.at(ankle);
      // Only supply direction: toe_joint would replace the mesh-derived sole point.
      if (forward.x() * forward.x() + forward.z() * forward.z() >= 1e-12)
        hint.forward = forward;
    }
    hints.push_back(hint);
  }
  return setup_foot_landmarks(reference, hints, {}, meshes);
}
struct SurfaceSupport {
  double minimum_height = std::numeric_limits<double>::infinity();
  double maximum_planted_gap = 0;
  std::size_t planted_samples = 0;
};
SurfaceSupport inspect_support(const Character &character, const SampledMotion &motion,
                               const std::vector<FootLimb> &feet,
                               const std::vector<FootPlant> &plants, double ground,
                               double minimum_foot_weight) {
  using Vertex = std::pair<std::size_t, Eigen::Index>;
  std::vector<std::vector<Vertex>> selections(feet.size());
  for (std::size_t foot = 0; foot < feet.size(); ++foot) {
    auto belongs = [&](int joint) {
      while (joint >= 0 && joint != feet[foot].chain[2])
        joint = character.skeleton->joints()[joint].parent;
      return joint >= 0;
    };
    for (std::size_t m = 0; m < character.meshes.size(); ++m) {
      const auto &mesh = character.meshes[m];
      for (Eigen::Index vertex = 0; vertex < mesh.positions.rows(); ++vertex) {
        double weight = mesh.joint_nodes.empty() ? double(belongs(mesh.mesh_node)) : 0;
        for (std::size_t j = 0; j < mesh.joint_nodes.size(); ++j)
          if (belongs(mesh.joint_nodes[j]))
            weight += mesh.weights(vertex, j);
        if (weight >= minimum_foot_weight)
          selections[foot].emplace_back(m, vertex);
      }
    }
    workflows::require(
        !selections[foot].empty(),
        "No foot-weighted target surface for verification; review the foot selection");
  }
  SurfaceSupport report;
  for (std::size_t frame = 0; frame < motion.frames(); ++frame) {
    const double time = motion.start + frame * motion.interval;
    const auto pose = sample(motion, time);
    std::vector<Matrix<double>> vertices;
    for (const auto &mesh : character.meshes) {
      vertices.push_back(deform_mesh(mesh, pose).positions);
      if (vertices.back().rows())
        report.minimum_height = std::min(report.minimum_height, vertices.back().col(1).minCoeff());
    }
    for (const auto &plant : plants)
      if (time >= plant.begin - 1e-10 && time <= plant.end + 1e-10) {
        double bottom = std::numeric_limits<double>::infinity();
        for (const auto &[mesh, vertex] : selections.at(plant.limb))
          bottom = std::min(bottom, vertices[mesh](vertex, 1));
        report.maximum_planted_gap =
            std::max(report.maximum_planted_gap, std::abs(bottom - ground));
        ++report.planted_samples;
      }
  }
  return report;
}
} // namespace
int main(int argc, char **argv) {
  try {
    workflows::Args args(argc, argv);
    // Output artifacts must not replace a supplied asset or setup/profile.
    std::vector<std::string> reserved_outputs = {
        "animated.glb", "retargeted.anima", "retargeted.bvh", "profile.json", "mapping-report.json"};
    if (args.source.empty()) {
      reserved_outputs.push_back("source.glb");
      reserved_outputs.push_back("source.bvh");
    }
    if (args.target.empty())
      reserved_outputs.push_back("target.glb");
    for (const auto &name : reserved_outputs)
      for (const auto &input : {args.source, args.target, args.setup, args.profile})
        if (!input.empty() && std::filesystem::weakly_canonical(args.output / name) ==
                                  std::filesystem::weakly_canonical(input))
          throw std::invalid_argument("Choose an output directory separate from the input files");
    std::filesystem::create_directories(args.output);
    examples::HumanoidWalkOptions walk;
    auto fixture = args.source.empty() ? examples::humanoid_walk(walk, 4.4, 60)
                                      : examples::locomotion("humanoid", 0, .1, 30);
    const bool generated_source = args.source.empty();
    // With no arguments, create original files, then use the same import path as user assets.
    if (args.source.empty()) {
      args.source = args.output / "source.glb";
      auto source_character = examples::rigged_capsules(fixture.motion.skeleton);
      source_character.clips = {examples::humanoid_walk_clip(fixture.motion)};
      save_gltf(args.source, source_character);
      // Also retain a BVH for users who need a motion-only input.
      auto bvh_motion = fixture.motion;
      bvh_motion.events.clear(); // BVH cannot represent events; original fixture remains intact.
      save_bvh(args.output / "source.bvh", bvh_motion);
      // The procedural source has rolling feet. Its original capsule surfaces
      // provide the support trajectory, rather than forcing a flat sole.
      if (args.contacts != "none" &&
          std::find(argv+1, argv+argc, std::string("--source-support")) == argv+argc)
        args.source_support = true;
    }
    if (args.target.empty()) {
      auto joints = fixture.motion.skeleton->joints();
      for (auto &j : joints) {
        j.name = "avatar:" + j.name;
        j.rest.translation *= 1.08;
      }
      auto rig = std::make_shared<const Skeleton>(joints);
      args.target = args.output / "target.glb";
      save_gltf(args.target, examples::rigged_capsules(rig));
    }
    AssetLoadOptions source_options;
    source_options.bvh = args.bvh_options();
    source_options.fps = generated_source ? 60 : 30;
    auto source_asset = load_asset(args.source, source_options);
    auto source = source_asset.motion.motion;
    AssetLoadOptions target_options;
    target_options.fbx.texture_directory = args.textures;
    target_options.fbx.strict_textures = !args.textures.empty();
    auto target_asset = load_asset(args.target, target_options);
    auto imported = target_asset.character;
    auto inspection = inspect_character(imported);
    if (args.prepare_target)
      workflows::require(inspection.can_prepare_target,
                         "Target preparation failed; inspect the imported rig or choose --prepare-target off");
    auto target = args.prepare_target ? prepare_retarget_target(imported).character : imported;
    // Explicit preview/export choice for legacy textured materials with a dark tint.
    // The default keeps imported factors, and neither choice changes the input asset.
    std::vector<std::string> material_overrides;
    if (args.material == "textured")
      for (auto &mesh : target.meshes)
        if (mesh.material.base_color_image) {
          mesh.material.base_color.head<3>().setOnes();
          material_overrides.push_back(mesh.material.name);
        }
    auto mapping = suggest_mapping(*source.skeleton, *target.skeleton);
    ReferenceCalibration refs;
    RetargetProfile profile;
    if (!args.profile.empty()) {
      profile = load_retarget_profile(args.profile);
      workflows::require(compatible(*profile.target_reference.skeleton, *target.skeleton),
                         "Profile target differs from imported/prepared target");
    } else if (!args.setup.empty()) {
      auto setup = examples::load_retarget_setup(args.setup, source, target.skeleton);
      profile = std::move(setup.profile);
      mapping = std::move(setup.suggestions);
      refs = std::move(setup.calibration);
    } else {
      workflows::require(mapping.source_root >= 0 && mapping.target_root >= 0,
                         "Review unresolved motion roots; supply --setup named-setup.json or --profile profile.json");
      RetargetOptions o;
      o.source_root = mapping.source_root;
      o.target_root = mapping.target_root;
      profile = make_retarget_profile(source.skeleton, target.skeleton, mapping.map, o);
      refs = calibrate_reference(profile.source_reference, profile.target_reference, profile.map);
      profile.source_reference = refs.source;
    }
    mapping.map = profile.map;
    std::vector<int> source_feet, target_feet;
    for (std::size_t t = 0; t < mapping.target_roles.size(); ++t) {
      int source_joint = mapping.map.target_to_source[t];
      if ((mapping.target_roles[t] == "left.foot" || mapping.target_roles[t] == "right.foot") &&
          source_joint >= 0) {
        source_feet.push_back(source_joint);
        target_feet.push_back(int(t));
      }
    }
    std::optional<ContactTrack> contacts;
    std::optional<examples::TravelEstimate> travel;
    FootLandmarkOptions target_landmarks;
    // This example uses a rigid flat-sole contact model. These settings and the
    // ankle-local hints below remain editable for a different character.
    target_landmarks.project_to_support_plane = true;
    if (args.contacts != "none" && source_feet.size() == 2 && profile.feet.empty()) {
      const auto source_reference = rest_pose(source.skeleton);
      auto source_setup = source_foot_setup(source_reference, source_asset.character.meshes,
                                             source_feet, profile, mapping);
      if (args.cycle_travel) {
        travel = examples::add_cycle_travel(source, source_setup.limbs(),
                                             profile.options.source_root, 0, args.contact_height);
        source = travel->motion;
      }
      std::vector<FootLandmarkHints> target_hints;
      const auto target_positions = joint_positions(profile.target_reference);
      for (int ankle : target_feet) {
        FootLandmarkHints hint;
        hint.ankle = ankle;
        // Named setup roles also supply direction for rigs with opaque toe names.
        // Keep geometry in charge of the sole surface, rather than using the toe joint as a point.
        std::vector<int> toes;
        for (std::size_t t = 0; t < mapping.target_roles.size(); ++t) {
          if (!toe_role(mapping.target_roles[t]))
            continue;
          int parent = target.skeleton->joints()[t].parent;
          while (parent >= 0 && parent != ankle)
            parent = target.skeleton->joints()[parent].parent;
          if (parent == ankle)
            toes.push_back(int(t));
        }
        workflows::require(toes.size() <= 1,
                           "Multiple target toe roles descend from one ankle; review the roles");
        if (toes.size() == 1) {
          const Eigen::Vector3d forward = target_positions[toes.front()] - target_positions[ankle];
          if (forward.x() * forward.x() + forward.z() * forward.z() >= 1e-12)
            hint.forward = forward;
        }
        // Set hint.heel/hint.toe here to override either automatic surface estimate.
        target_hints.push_back(hint);
      }
      if (target.meshes.empty())
        target_hints = examples::stick_sole_hints(profile.target_reference, target_feet);
      auto target_setup = setup_foot_landmarks(profile.target_reference, target_hints,
                                               target_landmarks, target.meshes);
      if (!target.meshes.empty())
        for (const auto &foot : target_setup.feet)
          for (const auto *point : {&foot.heel, &foot.toe})
            workflows::require(
                point->source == FootLandmarkSource::Geometry ||
                    point->source == FootLandmarkSource::Supplied,
                "Target sole could not be estimated from its mesh; supply foot hints");
      profile.feet = target_setup.limbs();
      profile.cleanup.ground_height = 0;
      ContactDetectionOptions detection;
      detection.max_speed = args.contact_speed;
      detection.max_height = args.contact_height;
      if (!args.source_support)
        contacts = detect_foot_contacts(source, source_setup.limbs(), detection);
      // Displacement scale is an editable proportion choice, estimated from leg lengths.
      auto length = [](const Pose &p, const FootLimb &foot) {
        auto x = joint_positions(p);
        return (x[foot.chain[0]] - x[foot.chain[1]]).norm() +
               (x[foot.chain[1]] - x[foot.chain[2]]).norm();
      };
      if (args.setup.empty() && args.profile.empty())
        profile.options.root_scale = length(profile.target_reference, profile.feet[0]) /
                                     length(rest_pose(source.skeleton), source_setup.limbs()[0]);
    }
    if (args.contacts != "none" && !profile.feet.empty() && !contacts) {
      std::vector<int> ankles;
      for (const auto &foot : profile.feet) {
        int joint = profile.map.target_to_source.at(foot.chain[2]);
        workflows::require(joint >= 0, "Map every target foot before detecting contacts");
        ankles.push_back(joint);
      }
      const auto reference = rest_pose(source.skeleton);
      auto source_setup = source_foot_setup(reference, source_asset.character.meshes,
                                             ankles, profile, mapping);
      workflows::require(source_setup.complete(), "Supply source foot landmarks for contact detection");
      if (args.cycle_travel && !travel) {
        travel = examples::add_cycle_travel(source, source_setup.limbs(),
                                             profile.options.source_root, 0, args.contact_height);
        source = travel->motion;
      }
      ContactDetectionOptions detection;
      detection.max_speed = args.contact_speed;
      detection.max_height = args.contact_height;
      if (!args.source_support)
        contacts = detect_foot_contacts(source, source_setup.limbs(), detection);
    }
    workflows::require(!args.cycle_travel || bool(travel),
                       "Cycle travel needs mapped feet and usable source sole landmarks");
    const double imported_interval = source.interval;
    if (args.contact_fps) {
      workflows::require(args.source_support || (contacts && !contacts->contacts.empty()),
                         "Contact resampling needs detected stance intervals");
      workflows::require(*args.contact_fps >= 1/source.interval - 1e-8,
                         "Contact sampling must retain or increase the imported rate");
      const double duration = source.end()-source.start;
      const double steps = std::ceil(duration * *args.contact_fps - 1e-9);
      source = resample(to_clip(source), steps/duration);
    }
    auto preview = preview_retarget(source, profile, contacts ? &*contacts : nullptr);
    std::optional<examples::SurfaceMotionResult> surface_motion;
    if (args.source_support) {
      workflows::require(!profile.feet.empty() && profile.cleanup.ground_height,
                         "Source support needs mapped feet and a ground plane");
      workflows::require(profile.cleanup.limits.empty() && profile.options.limits.empty(),
                         "Source support does not accept joint limits; use constrained retargeting");
      std::vector<int> ankles;
      for (const auto &foot : profile.feet) {
        int joint = profile.map.target_to_source.at(foot.chain[2]);
        workflows::require(joint >= 0, "Map every target foot for source support");
        ankles.push_back(joint);
      }
      const auto feet = source_foot_setup(rest_pose(source.skeleton), source_asset.character.meshes,
                                          ankles, profile, mapping).limbs();
      surface_motion = examples::transfer_surface_motion(
          source_asset.character, source, feet, target, preview.baseline, profile.feet,
          profile.cleanup.root, profile.options.world_alignment, *profile.cleanup.ground_height,
          args.surface_tolerance.value_or(profile.cleanup.position_tolerance));
      preview.motion = surface_motion->motion;
      preview.satisfied = surface_motion->satisfied;
    }
    std::optional<examples::FootSurfaceClearance> surface_clearance;
    if (preview.contacts_applied && profile.cleanup.ground_height) {
      if (args.flat_soles) {
        examples::orient_flat_footplants(profile.target_reference, profile.feet, preview.plants);
        auto rigid = examples::rigid_sole_motion(preview.baseline, profile.target_reference,
                                                  profile.feet, preview.plants,
                                                  profile.cleanup.blend_duration);
        auto flat = cleanup_footskate(rigid, profile.feet, preview.plants, profile.cleanup);
        preview.motion = std::move(flat.motion);
        preview.reports = std::move(flat.reports);
        preview.satisfied = flat.satisfied;
      }
      if (!target.meshes.empty()) {
        examples::FootSurfaceClearanceOptions options;
        options.ground_height = *profile.cleanup.ground_height;
        options.tolerance = args.surface_tolerance.value_or(profile.cleanup.position_tolerance);
        options.min_foot_weight = target_landmarks.min_foot_weight;
        options.solver.limits = profile.cleanup.limits;
        surface_clearance = examples::clear_unplanted_foot_surface(
            target, preview.motion, profile.feet, preview.plants, options);
        preview.motion = surface_clearance->motion;
        preview.satisfied = preview.satisfied && surface_clearance->satisfied;
      }
    }
    if (args.running_posture) {
      auto role = [&](const std::string &name) {
        auto it = std::find(mapping.target_roles.begin(), mapping.target_roles.end(), name);
        if (it == mapping.target_roles.end())
          throw std::invalid_argument("Running posture needs target role: " + name);
        return int(it-mapping.target_roles.begin());
      };
      examples::RunningPostureRig rig;
      rig.root = profile.options.target_root;
      rig.torso = role("spine");
      rig.arms = {{{role("left.upper_arm"), role("left.forearm"), role("left.hand")},
                   {role("right.upper_arm"), role("right.forearm"), role("right.hand")}}};
      rig.protected_joints = {role("left.thigh"), role("right.thigh")};
      examples::RunningPostureOptions options;
      const auto first = joint_positions(sample(preview.motion, preview.motion.start));
      const auto last = joint_positions(sample(preview.motion, preview.motion.end()));
      options.forward = last[rig.root]-first[rig.root];
      options.forward.y() = 0;
      workflows::require(options.forward.norm() > 1e-6,
                         "Running posture needs traveling motion to infer heading; use --cycle-travel on for an in-place cycle");
      preview.motion = examples::edit_running_posture(preview.motion, rig, options);
    }
    std::optional<SurfaceSupport> support;
    if ((preview.contacts_applied || surface_motion) && !target.meshes.empty() && profile.cleanup.ground_height)
      support = inspect_support(target, preview.motion, profile.feet, preview.plants,
                                *profile.cleanup.ground_height, target_landmarks.min_foot_weight);
    Json report = {{"mapped", 0},
                   {"unmapped", Json::array()},
                   {"contacts_applied", preview.contacts_applied},
                   {"satisfied", preview.satisfied}};
    report["target_surface_checked"] = bool(support);
    if (support) {
      const bool surface_satisfied =
          (support->planted_samples || surface_motion) &&
          support->minimum_height >= *profile.cleanup.ground_height - args.surface_tolerance.value_or(profile.cleanup.position_tolerance) &&
          support->maximum_planted_gap <= args.surface_tolerance.value_or(profile.cleanup.position_tolerance);
      report["correction_satisfied"] = preview.satisfied;
      report["target_surface_satisfied"] = surface_satisfied;
      report["satisfied"] = preview.satisfied && surface_satisfied;
    }
    report["flat_soles"] = args.flat_soles && !args.source_support;
    report["source_surface_support"] = bool(surface_motion);
    report["running_posture_edited"] = args.running_posture;
    if (surface_motion) {
      report["source_surface_frames"] = Json::array();
      for (const auto &frame : surface_motion->frames)
        report["source_surface_frames"].push_back({
            {"source_clearance_m", frame.source_clearance},
            {"requested_clearance_m", frame.requested_clearance},
            {"clearance_error_m", frame.clearance_error},
            {"root_shift_y_m", frame.root_shift_y}, {"endpoint_error_m", frame.endpoint_error}});
    }
    report["surface_tolerance_m"] = args.surface_tolerance.value_or(profile.cleanup.position_tolerance);
    report["anchor_tolerance_m"] = profile.cleanup.position_tolerance;
    report["imported_interval_s"] = imported_interval;
    report["correction_interval_s"] = source.interval;
    report["foot_plants"] = Json::array();
    for (const auto &plant : preview.plants) {
      Json entry = {{"limb", plant.limb}, {"begin_s", plant.begin}, {"end_s", plant.end}};
      if (plant.heel)
        entry["heel_world_m"] = {plant.heel->x(), plant.heel->y(), plant.heel->z()};
      if (plant.toe)
        entry["toe_world_m"] = {plant.toe->x(), plant.toe->y(), plant.toe->z()};
      report["foot_plants"].push_back(std::move(entry));
    }
    if (surface_clearance) {
      report["mesh_ground_frames"] = Json::array();
      for (const auto &frame : surface_clearance->frames)
        report["mesh_ground_frames"].push_back({
            {"frame", frame.frame}, {"passes", frame.passes}, {"constraints", frame.constraints},
            {"limb_lifts", frame.limb_lifts},
            {"minimum_height_before_m", frame.minimum_height_before},
            {"minimum_height_m", frame.minimum_height},
            {"plant_position_error_m", frame.maximum_plant_position_error},
            {"plant_orientation_error_rad", frame.maximum_plant_orientation_error},
            {"joint_limit_error_rad", frame.maximum_limit_error},
            {"solver_status", int(frame.solver_status)},
            {"unresolved_vertices", frame.unresolved_vertices},
            {"satisfied", frame.satisfied}, {"message", frame.message}});
    }
    if (preview.contacts_applied && !profile.cleanup.ground_height)
      report["target_surface_check_reason"] = "No fixed ground height in the supplied profile";
    report["calibration_direction_residuals_rad"] = refs.direction_residuals;
    report["calibration_edges"] = refs.target_edges;
    report["calibration_edge_diagnostics"] = Json::array();
    for (const auto &edge : refs.edge_diagnostics)
      report["calibration_edge_diagnostics"].push_back({
          {"target_parent", edge.target_parent}, {"target_child", edge.target_child},
          {"source_parent", edge.source_parent}, {"source_child", edge.source_child},
          {"status", edge.status == ReferenceEdgeStatus::BypassedAncestor
                         ? "bypassed_ancestor" : "no_compatible_ancestor"}});
    report["source_warnings"] = source_asset.warnings;
    report["target_warnings"] = target_asset.warnings;
    report["target_prepared"] = args.prepare_target;
    report["material_mode"] = args.material;
    report["material_rgb_overrides"] = material_overrides;
    report["contacts_requested"] = args.contacts;
    report["cycle_travel_applied"] = bool(travel);
    if (travel) {
      report["estimated_travel_velocity_m_per_s"] =
          {travel->velocity.x(), travel->velocity.y(), travel->velocity.z()};
      report["travel_supporting_samples"] = travel->supporting_samples;
    }
    report["contact_detection_ran"] = bool(contacts);
    report["detected_contact_intervals"] = contacts ? contacts->contacts.size() : 0;
    report["mapped_contact_intervals"] = preview.target_contacts.contacts.size();
    report["unmapped_contact_indices"] = preview.unmapped_contacts;
    if (contacts && contacts->detection) {
      const auto &d = *contacts->detection;
      report["contact_detection_settings"] = {
          {"ground_height_m", d.ground_height}, {"maximum_height_m", d.max_height},
          {"maximum_speed_m_per_s", d.max_speed}, {"minimum_duration_s", d.min_duration}};
    }
    if (surface_motion)
      report["contact_status"] = "source_surface_guidance";
    else if (preview.contacts_applied)
      report["contact_status"] = "applied";
    else if (args.contacts == "none") {
      report["contact_status"] = "disabled";
      report["contact_skip_reason"] = "Contact correction disabled by --contacts none";
    } else if (!contacts) {
      report["contact_status"] = "unavailable_feet";
      report["contact_skip_reason"] =
          "No supplied profile feet or mapped pair of foot roles; review the setup";
    } else if (contacts->contacts.empty()) {
      report["contact_status"] = "no_contacts_detected";
      report["contact_skip_reason"] =
          "No source intervals passed the foot height, world-speed, and duration thresholds; "
          "inspect source landmarks, ground, and motion before changing detector settings";
    } else {
      report["contact_status"] = "unmapped_contacts";
      report["contact_skip_reason"] = "Detected source contacts have no mapped target foot";
    }
    if (!preview.contacts_applied && !surface_motion)
      report["target_surface_check_reason"] =
          "No mapped contact intervals were applied; this example did not run target floor checks";
    report["setup_file"] = args.setup.string();
    report["profile_file"] = args.profile.string();
    if (support) {
      report["minimum_target_mesh_height_m"] = support->minimum_height;
      report["maximum_planted_surface_gap_m"] = support->maximum_planted_gap;
      report["planted_surface_samples"] = support->planted_samples;
    }
    int mapped = 0;
    for (std::size_t j = 0; j < profile.map.target_to_source.size(); ++j)
      if (profile.map.target_to_source[j] >= 0)
        ++mapped;
      else
        report["unmapped"].push_back(target.skeleton->joints()[j].name);
    report["mapped"] = mapped;
    write_json(args.output / "mapping-report.json", report);
    save_retarget_profile(args.output / "profile.json", profile);
    if (!report.at("satisfied").get<bool>())
      for (const auto *name : {"animated.glb", "retargeted.anima", "retargeted.bvh"})
        std::filesystem::remove(args.output / name);
    workflows::require(preview.satisfied,
                       "Unresolved correction retained in report; inspect before exporting");
    if (support)
      workflows::require(
          report.at("target_surface_satisfied").get<bool>(),
          "Target mesh support is unresolved; inspect geometry and manual foot hints");
    target.clips = {generated_source ? examples::humanoid_walk_clip(preview.motion) : to_clip(preview.motion)};
    save_gltf(args.output / "animated.glb", target);
    save_motion(args.output / "retargeted.anima", MotionAsset{"retargeted", preview.motion});
    try {
      std::ostringstream checked_bvh;
      write_bvh(checked_bvh, preview.motion);
      save_bvh(args.output / "retargeted.bvh", preview.motion);
      report["bvh_exported"] = true;
    } catch (const std::invalid_argument &e) {
      report["bvh_exported"] = false;
      report["bvh_export_reason"] = e.what();
      // This reserved output must not retain a previous run's unrelated motion.
      std::filesystem::remove(args.output / "retargeted.bvh");
    }
    write_json(args.output / "mapping-report.json", report);
    auto reloaded = load_gltf(args.output / "animated.glb");
    workflows::require(!reloaded.clips.empty(), "Exported animation missing");
    std::cout << mapped << " mapped joints; " << preview.plants.size()
              << " foot plants; GLB and native motion exported\n";
    if (report.contains("contact_skip_reason"))
      std::cout << report.at("contact_skip_reason").get<std::string>() << '\n';
#ifdef ANIMA_WORKFLOW_VIEWER
    if (args.visual()) {
      Viewer v;
      if (generated_source) {
        auto displayed = source_asset.character;
        for (auto &mesh : displayed.meshes)
          mesh.material.base_color = {.30, .46, .64, 1};
        v.add_character(displayed, source, "Procedural source");
      } else {
        v.add_motion(source, "Imported source");
      }
      v.add_character(target, preview.motion, args.prepare_target ? "Prepared target" : "Imported target");
      v.set_mapping_profile(0, 1, profile);
      v.set_mesh_visible(true);
      v.set_skeleton_visible(true);
      // The numerical target is its imported mesh. A thicker debug stick overlay
      // would have a different contact surface, so keep only the source skeleton.
      v.set_skeleton_visible(1, target.meshes.empty());
      if (generated_source)
        v.set_skeleton_visible(0, false);
      workflows::style(v);
      v.look_at({2.8f, 1.9f, 3.8f}, {0, .9f, .45f});
      if (generated_source) {
        ViewerFollow follow;
        follow.layer = 0;
        follow.offset = {0, .86f, 0};
        v.set_follow_target(follow);
        v.set_follow(true);
        v.set_root_trails_visible(false);
        auto camera = v.camera();
        camera.distance = 3.6f;
        camera.yaw = .6f;
        camera.pitch = .12f;
        v.set_camera(camera);
      }
      workflows::show(v, args, .8);
    }
#endif
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
