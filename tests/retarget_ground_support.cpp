// SPDX-License-Identifier: MPL-2.0
#include "../examples/retarget_ground_support.h"
#include "../examples/retarget_locomotion.h"
#include "../examples/retarget_surface_motion.h"
#include "../examples/running_posture.h"
#include "../examples/procedural.h"
#include <Eigen/LU>
#include <anima/rotations.h>
#include <iostream>

using namespace anima;
namespace {
int checks = 0;
void require(bool condition, const char *message) {
  ++checks;
  if (!condition)
    throw std::runtime_error(message);
}
template <class F> void rejects(F function, const char *message) {
  bool rejected = false;
  try {
    function();
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  require(rejected, message);
}
struct Fixture {
  Character character;
  std::vector<FootLimb> feet;
};
Fixture fixture() {
  std::vector<Joint> joints(11);
  for (int j = 0; j < int(joints.size()); ++j)
    joints[j].name = "node" + std::to_string(j);
  joints[0].rest.translation = {0, 1.05, 0};
  for (int side = 0; side < 2; ++side) {
    const int hip = 1 + side * 4, knee = hip + 1, ankle = hip + 2, toe = hip + 3;
    joints[hip].parent = 0;
    joints[hip].rest.translation = {side ? .2 : -.2, 0, 0};
    joints[knee].parent = hip;
    joints[knee].rest.translation = {0, -.5, .1};
    joints[ankle].parent = knee;
    joints[ankle].rest.translation = {0, -.5, -.1};
    joints[toe].parent = ankle;
    joints[toe].rest.translation = {0, 0, .2};
  }
  joints[9].parent = 0;
  joints[9].rest.translation = {0, .3, 0};
  joints[10].parent = 9;
  joints[10].rest.translation = {.2, .2, 0};
  Fixture result;
  result.character.skeleton = std::make_shared<const Skeleton>(joints);
  result.feet = {{{1, 2, 3}, {0, -.05, -.1}, {0, -.05, .2}},
                 {{5, 6, 7}, {0, -.05, -.1}, {0, -.05, .2}}};
  const auto globals = forward_kinematics(rest_pose(result.character.skeleton));
  for (int side = 0; side < 2; ++side) {
    const int ankle = result.feet[side].chain[2], toe = ankle + 1;
    SkinnedMesh mesh;
    mesh.mesh_node = ankle;
    mesh.joint_nodes = {ankle, toe};
    mesh.inverse_bind = {globals[ankle].inverse(), globals[toe].inverse()};
    mesh.positions.resize(4, 3);
    mesh.weights = Matrix<double>::Zero(4, 2);
    int row = 0;
    for (double x : {-.08, .08})
      for (double z : {-.1, .2}) {
        mesh.positions.row(row) =
            (globals[ankle].block<3, 1>(0, 3) + Eigen::Vector3d(x, -.05, z)).transpose();
        mesh.weights(row, 1) = z > 0 ? .25 : 0;
        mesh.weights(row, 0) = 1 - mesh.weights(row, 1);
        ++row;
      }
    mesh.triangles.resize(2, 3);
    mesh.triangles << 0, 1, 2, 1, 3, 2;
    if (side) {
      MorphTargetT<double> morph;
      morph.positions = Matrix<double>::Zero(4, 3);
      morph.positions.col(1).setConstant(-.006);
      mesh.morph_targets.push_back(morph);
      mesh.morph_defaults = {0};
    }
    result.character.meshes.push_back(std::move(mesh));
  }
  validate(result.character);
  return result;
}
SampledMotion clip(const Pose &pose) {
  SampledMotion motion;
  motion.skeleton = pose.skeleton;
  motion.interval = .1;
  for (int f = 0; f < 4; ++f)
    motion.local.insert(motion.local.end(), pose.local.begin(), pose.local.end());
  return motion;
}
std::vector<FootPlant> plant_left(const Pose &reference, const std::vector<FootLimb> &feet,
                                 double end) {
  const auto &foot = feet[0];
  return {{0, 0, end, skin_point(reference, joint_point<double>(foot.chain[2], foot.heel)),
           skin_point(reference, joint_point<double>(foot.chain[2], foot.toe)), {}}};
}
double minimum(const Character &character, const Pose &pose) {
  double low = std::numeric_limits<double>::infinity();
  for (const auto &mesh : character.meshes)
    low = std::min(low, double(deform_mesh(mesh, pose).positions.col(1).minCoeff()));
  return low;
}
void flat_orientation() {
  const auto data = fixture();
  const auto reference = rest_pose(data.character.skeleton);
  auto tilted = reference;
  tilted.local[3].rotation = rotation_exp<double>({0, 0, .25});
  auto motion = clip(tilted);
  auto plants = plant_left(reference, data.feet, motion.end());
  FootskateOptions options;
  options.ground_height = 0;
  options.max_stretch = 1;
  const auto two_points = cleanup_footskate(motion, data.feet, plants, options);
  require(two_points.satisfied && minimum(data.character, sample(two_points.motion, 0)) < -.01,
          "Two sole anchors must expose the unconstrained roll regression");
  const auto original = plants;
  examples::orient_flat_footplants(reference, data.feet, plants);
  require(plants[0].orientation &&
              plants[0].orientation->angularDistance(Eigen::Quaterniond::Identity()) < 1e-12 &&
              *plants[0].heel == *original[0].heel && *plants[0].toe == *original[0].toe &&
              plants[0].begin == original[0].begin && plants[0].end == original[0].end,
          "Flat orientation must retain anchors and contact timing");
  const auto flat = cleanup_footskate(motion, data.feet, plants, options);
  require(flat.satisfied && minimum(data.character, sample(flat.motion, 0)) >= -1e-8,
          "Flat orientation must remove rigid sole roll penetration");
  auto explicit_plants = plants;
  explicit_plants[0].orientation = rotation_exp<double>({0, .3, 0});
  const auto chosen = explicit_plants[0].orientation->coeffs().eval();
  examples::orient_flat_footplants(reference, data.feet, explicit_plants);
  require(explicit_plants[0].orientation->coeffs() == chosen,
          "Caller-supplied plant orientation must remain exact");
  auto invalid = original;
  invalid.push_back(original[0]);
  invalid[1].toe->y() += .01;
  rejects([&] { examples::orient_flat_footplants(reference, data.feet, invalid); },
          "Nonplanar anchors must be rejected");
  require(!invalid[0].orientation && !invalid[1].orientation,
          "Rejected orientation setup must not partly change plants");
  rejects([&] { examples::orient_flat_footplants(reference, data.feet, plants,
                                                Eigen::Vector3d::Zero()); },
          "Invalid plane normal must be rejected");
}
void rigid_toes() {
  auto data = fixture();
  const auto reference = rest_pose(data.character.skeleton);
  auto pose = reference;
  pose.local[4].rotation = rotation_exp<double>({.4, 0, 0});
  pose.local[8].rotation = rotation_exp<double>({.3, 0, 0});
  pose.local[9].rotation = rotation_exp<double>({0, .2, 0});
  auto motion = clip(pose);
  motion.local.clear();
  for (int f = 0; f <= 10; ++f)
    motion.local.insert(motion.local.end(), pose.local.begin(), pose.local.end());
  auto plants = plant_left(reference, data.feet, .6);
  plants[0].begin = .4;
  const auto rigid = examples::rigid_sole_motion(motion, reference, data.feet, plants, .2);
  for (std::size_t f = 0; f < motion.frames(); ++f) {
    for (std::size_t j = 0; j < pose.local.size(); ++j) {
      const auto &a = rigid.frame(f)[j], &b = motion.frame(f)[j];
      require(a.translation == b.translation && a.scale == b.scale,
              "Toe stabilization must preserve translations and scales");
      if (j != 4)
        require(a.rotation.coeffs() == b.rotation.coeffs(),
                "Toe stabilization must preserve the other foot and body");
    }
    if (f >= 4 && f <= 6)
      require(rigid.frame(f)[4].rotation.angularDistance(reference.local[4].rotation) < 1e-12,
              "The planted toe must use the calibration rotation");
    if (f <= 2 || f >= 8)
      require(rigid.frame(f)[4].rotation.angularDistance(pose.local[4].rotation) < 1e-12,
              "Toe stabilization must preserve distant swing poses");
  }
  require(std::abs(rigid.frame(3)[4].rotation.angularDistance(reference.local[4].rotation)-.2) < 1e-12,
          "Toe transition must interpolate rather than snap");
  rejects([&] { examples::rigid_sole_motion(motion, reference, data.feet, plants, -.1); },
          "Negative toe blend duration must be rejected");


}
void source_surface_motion() {
  auto data=fixture();
  auto source=clip(rest_pose(data.character.skeleton));
  source.local.clear(); source.interval=.05;
  for (int f=0; f<=20; ++f) {
    auto pose=rest_pose(data.character.skeleton);
    pose.local[0].translation.y()+=.08*std::pow(std::sin(f*std::acos(-1.)/20),2);
    pose.local[0].translation.z()+=.03*f;
    source.local.insert(source.local.end(),pose.local.begin(),pose.local.end());
  }
  auto baseline=source;
  for (std::size_t f=0; f<baseline.frames(); ++f) {
    baseline.frame(f)[1].rotation=rotation_exp<double>({.25,0,0});
    baseline.frame(f)[2].rotation=rotation_exp<double>({-.25,0,0});
    baseline.frame(f)[9].rotation=rotation_exp<double>({0,.2,0});
  }
  auto target=data.character;
  for (auto &mesh:target.meshes) mesh.positions.col(1).array()-=.03;
  const auto before=baseline.local;
  const auto result=examples::transfer_surface_motion(data.character,source,data.feet,
                                                       target,baseline,data.feet,0);
  require(result.satisfied,"Surface guidance must recover clearance across different sole geometry");
  require(result.motion.frames()==source.frames() && result.motion.interval==source.interval,
          "Surface guidance must retain source timing");
  for (std::size_t f=0; f<source.frames(); ++f) {
    const auto &report=result.frames[f];
    for (double error:report.clearance_error)
      require(std::abs(error)<1e-5,"Source surface heights must survive the transfer");
    require(std::abs(result.motion.frame(f)[0].translation.x()-baseline.frame(f)[0].translation.x())<1e-12 &&
            std::abs(result.motion.frame(f)[0].translation.z()-baseline.frame(f)[0].translation.z())<1e-12,
            "Surface guidance must preserve horizontal root travel");
    require(result.motion.frame(f)[9].rotation.angularDistance(baseline.frame(f)[9].rotation)<1e-12,
            "Surface guidance must preserve upper-body motion");
  }
  require(result.frames[10].requested_clearance[0]>.079,
          "Surface guidance must preserve a source airborne phase rather than force grounding");
  require(minimum(target,sample(result.motion,.5))>.079,
          "Retained airborne clearance must appear on the deformed target mesh");
  require(baseline.local[0].translation==before[0].translation,
          "Source support must not mutate its supplied baseline");
  auto wrong=baseline; wrong.interval*=2;
  rejects([&]{examples::transfer_surface_motion(data.character,source,data.feet,
                                                target,wrong,data.feet,0);},
          "Surface guidance must reject mismatched timelines");
  auto empty=target; empty.meshes.clear();
  rejects([&]{examples::transfer_surface_motion(data.character,source,data.feet,
                                                empty,baseline,data.feet,0);},
          "Surface guidance must reject absent target foot geometry");
}
void running_posture() {
  const auto data = examples::locomotion("humanoid", .4, 1., 30.);
  const auto &source = data.motion;
  auto joint = [&](const std::string &name) { return source.skeleton->find_joint(name); };
  examples::RunningPostureRig rig;
  rig.root = 0; rig.torso = joint("Spine");
  rig.arms = {{{joint("LeftShoulder"), joint("LeftElbow"), joint("LeftWrist")},
               {joint("RightShoulder"), joint("RightElbow"), joint("RightWrist")}}};
  for (const auto &leg : data.legs) rig.protected_joints.push_back(leg[0]);
  const auto edited = examples::edit_running_posture(source, rig);
  require(edited.frames() == source.frames() && edited.interval == source.interval,
          "Posture editing must retain the motion timeline");
  const Eigen::Quaterniond yaw(Eigen::AngleAxisd(.8, Eigen::Vector3d::UnitY()));
  auto rotated = source;
  for (std::size_t f=0; f<source.frames(); ++f) {
    rotated.frame(f)[0].translation = yaw*source.frame(f)[0].translation;
    rotated.frame(f)[0].rotation = yaw*source.frame(f)[0].rotation;
  }
  examples::RunningPostureOptions options; options.forward = yaw*Eigen::Vector3d::UnitZ();
  const auto turned = examples::edit_running_posture(rotated, rig, options);
  for (std::size_t f=0; f<source.frames(); ++f) {
    const auto before = joint_positions(sample(source, source.start+f*source.interval));
    const auto after = joint_positions(sample(edited, edited.start+f*edited.interval));
    const auto world = joint_positions(sample(turned, turned.start+f*turned.interval));
    require((after[joint("Chest")]-after[rig.torso]).z() >
                (before[joint("Chest")]-before[rig.torso]).z()+.01,
            "Positive torso lean must incline toward the inferred travel heading");
    for (const auto &leg : data.legs)
      for (int j : leg)
        require((before[j]-after[j]).norm()<1e-10,
                "Upper-body editing must retain planted and swinging leg positions");
    for (std::size_t j=0; j<before.size(); ++j)
      require((world[j]-yaw*after[j]).norm()<1e-10,
              "Posture correction must follow heading rather than fixed world joint axes");
    for (const auto &arm : rig.arms) {
      const auto a=(after[arm[1]]-after[arm[0]]).normalized().eval();
      const auto b=(after[arm[2]]-after[arm[1]]).normalized().eval();
      require(std::acos(std::clamp(a.dot(b),-1.,1.))>1.2,
              "The edited running pose must visibly bend the elbows");
    }
  }
  auto bad = rig; bad.torso = 0;
  rejects([&]{examples::edit_running_posture(source,bad);},
          "An upper-body correction must not rotate the whole body");
  bad = rig; bad.protected_joints.push_back(rig.arms[0][0]);
  rejects([&]{examples::edit_running_posture(source,bad);},
          "A protected branch inside the edited torso must be rejected");
}
void cycle_travel() {
  const auto data = examples::locomotion("humanoid", .4, 2., 30.);
  const auto reference = rest_pose(data.motion.skeleton);
  const auto setup = setup_foot_landmarks(reference, examples::stick_sole_hints(reference, data.feet));
  RootExtractionOptions options;
  options.rotation = RootRotation::None;
  auto source = extract_root_motion(data.motion, 0, options).in_place;
  auto result = examples::add_cycle_travel(source, setup.limbs(), 0);
  require((result.velocity-Eigen::Vector3d(0, 0, .4)).norm() < 1e-6,
          "An in-place cycle must recover its known stance travel speed");
  require(result.motion.frames() == source.frames() && result.motion.interval == source.interval &&
              result.motion.start == source.start && result.motion.events.size() == source.events.size(),
          "Travel conversion must retain timing and metadata");
  for (std::size_t f = 0; f < source.frames(); ++f)
    for (std::size_t j = 0; j < source.skeleton->size(); ++j) {
      require(result.motion.frame(f)[j].rotation.angularDistance(source.frame(f)[j].rotation) < 1e-12,
              "Travel conversion must retain pose rotations");
      require(result.motion.frame(f)[j].translation.isApprox(data.motion.frame(f)[j].translation, 1e-6),
              "Recovered travel must match the original known motion");
    }
  const Eigen::Quaterniond yaw(Eigen::AngleAxisd(.8, Eigen::Vector3d::UnitY()));
  for (std::size_t f = 0; f < source.frames(); ++f) {
    source.frame(f)[0].rotation = yaw*source.frame(f)[0].rotation;
    source.frame(f)[0].translation = yaw*source.frame(f)[0].translation;
  }
  const auto turned = examples::add_cycle_travel(source, setup.limbs(), 0);
  require(turned.velocity.isApprox(yaw*result.velocity, 1e-6),
          "Travel estimation must follow a globally rotated cycle");
  rejects([&] { examples::add_cycle_travel(source, setup.limbs(), 0, 10.); },
          "Missing near-ground samples must not fabricate travel");
}
void surface_clearance() {
  const auto data = fixture();
  const auto reference = rest_pose(data.character.skeleton);
  auto pose = reference;
  pose.local[7].rotation = rotation_exp<double>({0, 0, .12});
  pose.local[8].rotation = rotation_exp<double>({.08, 0, 0});
  pose.local[9].rotation = rotation_exp<double>({.2, 0, 0});
  pose.local[10].rotation = rotation_exp<double>({0, .3, 0});
  auto motion = clip(pose);
  motion.morph_weights[7].resize(4, 1);
  motion.morph_weights[7] << .25, .5, .75, .5;
  motion.events = {{"preserved", .1, .2}};
  const auto source = motion;
  auto plants = plant_left(reference, data.feet, motion.end());
  examples::orient_flat_footplants(reference, data.feet, plants);
  examples::FootSurfaceClearanceOptions options;
  options.tolerance = 1e-5;
  options.max_constraints_per_pass = 2;
  options.solver.position_tolerance = 1e-6;
  options.solver.max_iterations = 120;
  // The planted ankle has a valid limit. It must be checked, then excluded from
  // the movable-variable solver without changing its rotation.
  options.solver.limits = {{3, Eigen::Vector3d::UnitZ(), 0, 0, 0}};
  const auto cleared = examples::clear_unplanted_foot_surface(data.character, motion,
                                                              data.feet, plants, options);
  require(cleared.satisfied && cleared.frames.size() == motion.frames(),
          "Swing-foot skin and morph clearance must meet the final surface check");
  bool moved = false;
  for (std::size_t f = 0; f < motion.frames(); ++f) {
    const auto &report = cleared.frames[f];
    require(report.minimum_height_before < -.005 && report.minimum_height >= -options.tolerance &&
                report.unresolved_vertices == 0 && report.passes > 0 &&
                (report.constraints > 0 || report.limb_lifts > 0) &&
                report.maximum_plant_position_error < 1e-12 &&
                report.maximum_plant_orientation_error < 1e-12,
            "Surface and planted-contact diagnostics must describe the returned pose");
    auto before = sample(motion, f * motion.interval);
    auto after = sample(cleared.motion, f * motion.interval);
    require(std::abs(minimum(data.character, after) - report.minimum_height) < 1e-10,
            "Final diagnostics must use actual morph-deformed geometry");
    for (std::size_t j = 0; j < motion.skeleton->size(); ++j) {
      const auto &a = cleared.motion.frame(f)[j], &b = motion.frame(f)[j];
      require(a.translation == b.translation && a.scale == b.scale,
              "Clearance must preserve every local translation and scale");
      if (j != 5 && j != 6 && j != 7)
        require(a.rotation.coeffs() == b.rotation.coeffs(),
                "Planted, toe, root, and upper-body local rotations must stay exact");
      else
        moved |= a.rotation.angularDistance(b.rotation) > 1e-6;
      require(motion.frame(f)[j].matrix() == source.frame(f)[j].matrix(),
              "Input motion must remain unchanged");
    }
    const auto old_world = forward_kinematics(before), new_world = forward_kinematics(after);
    require(old_world[9].isApprox(new_world[9], 1e-12) &&
                old_world[10].isApprox(new_world[10], 1e-12),
            "Upper-body world transforms must remain fixed");
  }
  require(moved && cleared.motion.morph_weights.at(7) == source.morph_weights.at(7) &&
              cleared.motion.events.size() == 1 && cleared.motion.events[0].name == "preserved",
          "Clearance must move only allowed rotations and preserve morphs and events");

  // No contact interval covers these samples. The hierarchy must omit its
  // absent preservation task rather than pass an empty priority to the solver.
  const auto unplanted = examples::clear_unplanted_foot_surface(data.character, motion,
                                                                data.feet, {}, options);
  require(unplanted.satisfied && unplanted.frames.size() == motion.frames(),
          "Penetrating samples without active plants must support clearance");
  for (std::size_t f = 0; f < motion.frames(); ++f) {
    require(unplanted.frames[f].passes > 0 && unplanted.frames[f].unresolved_vertices == 0 &&
                minimum(data.character, sample(unplanted.motion, f * motion.interval)) >=
                    -options.tolerance,
            "No-plant clearance must verify the returned mesh surface");
    for (int joint : {0, 4, 8, 9, 10})
      require(unplanted.motion.frame(f)[joint].matrix() == motion.frame(f)[joint].matrix(),
              "No-plant clearance must retain root, toes, and upper body");
  }

  auto locked = options;
  locked.solver.limits.insert(locked.solver.limits.end(),
                              {{5, Eigen::Vector3d::UnitZ(), 0, 0, 0},
                               {6, Eigen::Vector3d::UnitZ(), 0, 0, 0},
                               {7, Eigen::Vector3d::UnitZ(), 0, .12, .12}});
  const auto impossible = examples::clear_unplanted_foot_surface(data.character, motion,
                                                                 data.feet, plants, locked);
  require(!impossible.satisfied && impossible.frames[0].unresolved_vertices > 0 &&
              impossible.frames[0].minimum_height < -options.tolerance,
          "Unreachable clearance must remain an explicit failure");
  for (std::size_t i = 0; i < motion.local.size(); ++i)
    require(impossible.motion.local[i].matrix().isApprox(motion.local[i].matrix(), 1e-12),
            "Unreachable geometry must not move locked channels");

  auto bad_locked = options;
  bad_locked.solver.limits.push_back({9, Eigen::Vector3d::UnitX(), 0, 0, 0});
  const auto violation = examples::clear_unplanted_foot_surface(data.character, motion,
                                                                data.feet, plants, bad_locked);
  require(!violation.satisfied && violation.frames[0].passes == 0 &&
              violation.frames[0].maximum_limit_error > .19,
          "A pre-existing locked-joint limit violation must not be dropped");

  auto unrelated = data.character;
  SkinnedMesh fixed;
  fixed.mesh_node = 0;
  fixed.positions.resize(1, 3);
  fixed.positions << 0, -2, 0;
  unrelated.meshes.push_back(fixed);
  const auto outside = examples::clear_unplanted_foot_surface(unrelated, motion,
                                                              data.feet, plants, options);
  require(!outside.satisfied && outside.frames[0].minimum_height < -.9 &&
              outside.frames[0].unresolved_vertices > 0,
          "Final full-mesh scan must retain penetration outside selectable foot regions");
  auto invalid_options = options;
  invalid_options.solver.variables = PoseVariables{{0}, {0}};
  rejects([&] { examples::clear_unplanted_foot_surface(data.character, motion,
                                                      data.feet, plants, invalid_options); },
          "Caller variables must not silently enable root/body changes");
}
} // namespace
int main() {
  try {
    flat_orientation();
    surface_clearance();
    rigid_toes();
    cycle_travel();
    source_surface_motion();
    running_posture();
    std::cout << checks << " flat sole and bounded foot surface checks passed\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
