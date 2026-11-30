// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once
#include <anima/anima.h>
#include <array>
// Original, deterministic kinematic examples. No learned or captured motion is used.
// Foot constraints are geometric; these examples do not implement dynamics or balance control.
namespace examples {
struct ProceduralMotion {
  anima::SampledMotion motion;
  std::vector<int> feet;
  std::vector<std::array<int, 3>> legs;
};
struct RigBuilder {
  std::vector<anima::Joint> joints;
  int add(const std::string &name, int parent, const Eigen::Vector3d &offset, bool end = false) {
    anima::Joint j;
    j.name = name;
    j.parent = parent;
    j.rest.translation = offset;
    j.end_site = end;
    joints.push_back(j);
    return int(joints.size()) - 1;
  }
};
// Geometric support for the original rounded stick examples. The viewer draws
// each joint sphere at this radius; incident cylinders have smaller radii and
// cannot extend below the lowest endpoint sphere. This is Y-up surface support,
// not an anatomical foot model or a balance/dynamics test.
inline double stick_foot_bottom(const anima::Pose &pose, int ankle) {
  const auto geometry = anima::stick_geometry(*pose.skeleton);
  const auto positions = anima::joint_positions(pose);
  if (ankle < 0 || ankle >= int(positions.size()))
    throw std::invalid_argument("Invalid stick foot");
  double bottom = std::numeric_limits<double>::infinity();
  for (std::size_t j = 0; j < positions.size(); ++j) {
    int ancestor = int(j);
    while (ancestor >= 0 && ancestor != ankle)
      ancestor = pose.skeleton->joints()[ancestor].parent;
    if (ancestor == ankle)
      bottom = std::min(bottom, positions[j].y() - geometry.joint_radii[j]);
  }
  return bottom;
}
inline anima::Pose ground_stick_pose(anima::Pose pose, const std::vector<int> &feet,
                                     double floor_height = 0) {
  if (feet.empty() || !std::isfinite(floor_height) || pose.skeleton->joints()[0].parent >= 0)
    throw std::invalid_argument("Grounding needs feet, a finite floor, and a root at index zero");
  double bottom = std::numeric_limits<double>::infinity();
  for (int foot : feet)
    bottom = std::min(bottom, stick_foot_bottom(pose, foot));
  pose.local[0].translation.y() += floor_height - bottom;
  return pose;
}
// Return ordinary editable overrides, derived from the displayed ankle and toe
// sphere bottoms in the calibration pose. Callers can replace either offset
// before passing these hints to setup_foot_landmarks().
inline std::vector<anima::FootLandmarkHints> stick_sole_hints(const anima::Pose &calibration,
                                                              const std::vector<int> &feet) {
  const auto resolved = anima::setup_foot_landmarks(calibration, feet);
  const auto world = anima::forward_kinematics(calibration);
  const auto geometry = anima::stick_geometry(*calibration.skeleton);
  std::vector<anima::FootLandmarkHints> hints;
  for (std::size_t i = 0; i < feet.size(); ++i) {
    int ankle = feet[i], toe = resolved.feet[i].toe.joint;
    if (toe < 0)
      throw std::invalid_argument("Stick sole setup requires an unambiguous toe joint");
    anima::FootLandmarkHints hint;
    hint.ankle = ankle;
    const Eigen::Vector3d heel_world =
        world[ankle].block<3, 1>(0, 3) - Eigen::Vector3d(0, geometry.joint_radii[ankle], 0);
    const Eigen::Vector3d toe_world =
        world[toe].block<3, 1>(0, 3) - Eigen::Vector3d(0, geometry.joint_radii[toe], 0);
    hint.heel = anima::point_to_local(world[ankle], heel_world);
    hint.toe = anima::point_to_local(world[ankle], toe_world);
    hints.push_back(hint);
  }
  return hints;
}
inline ProceduralMotion locomotion(const std::string &kind, double speed = .45, double duration = 3,
                                   double fps = 60, double floor_height = 0) {
  using namespace anima;
  if ((kind != "humanoid" && kind != "humanoid-hands" && kind != "quadruped" && kind != "trex") ||
      !std::isfinite(speed) || speed < 0 || speed > 1 || !std::isfinite(duration) ||
      duration <= 0 || duration > 60 || !std::isfinite(fps) || fps < 10 || fps > 240 ||
      !std::isfinite(floor_height))
    throw std::invalid_argument("Invalid procedural example settings");
  RigBuilder b;
  ProceduralMotion out;
  const bool quad = kind == "quadruped", dinosaur = kind == "trex";
  const double height = quad ? .67 : dinosaur ? .83 : .88;
  int root = b.add("Root", -1, {0, height, 0});
  std::vector<int> arms, elbows, tail;
  if (quad) {
    int back = b.add("Back", root, {0, .04, -.32}), chest = b.add("Chest", root, {0, .04, .35});
    int neck = b.add("Neck", chest, {0, .18, .12}), head = b.add("Head", neck, {0, .11, .17});
    b.add("HeadTip", head, {0, -.04, .20}, true);
    tail.push_back(b.add("Tail", back, {0, .04, -.25}));
    b.add("TailTip", tail[0], {0, .05, -.30}, true);
  } else if (dinosaur) {
    int spine = b.add("Spine", root, {0, .14, .20}), chest = b.add("Chest", spine, {0, .14, .24});
    int neck = b.add("Neck", chest, {0, .21, .13}), head = b.add("Head", neck, {0, .06, .18});
    b.add("HeadTip", head, {0, 0, .30}, true);
    int t = b.add("Tail", root, {0, .02, -.30});
    tail.push_back(t);
    t = b.add("TailMid", t, {0, -.04, -.35});
    tail.push_back(t);
    b.add("TailTip", t, {0, -.03, -.40}, true);
    for (int side : {-1, 1}) {
      int shoulder =
          b.add(side < 0 ? "RightShoulder" : "LeftShoulder", chest, {side * .15, -.03, .02});
      arms.push_back(shoulder);
      int elbow = b.add(side < 0 ? "RightElbow" : "LeftElbow", shoulder, {side * .04, -.13, .07});
      elbows.push_back(elbow);
      int wrist = b.add(side < 0 ? "RightWrist" : "LeftWrist", elbow, {0, .03, .12});
      b.add(side < 0 ? "RightClaw" : "LeftClaw", wrist, {0, -.02, .06}, true);
    }
  } else {
    int spine = b.add("Spine", root, {0, .20, 0}), chest = b.add("Chest", spine, {0, .20, 0});
    int neck = b.add("Neck", chest, {0, .075, 0}), head = b.add("Head", neck, {0, .075, 0});
    b.add("HeadTip", head, {0, .13, 0}, true);
    for (int side : {-1, 1}) {
      int shoulder =
          b.add(side < 0 ? "RightShoulder" : "LeftShoulder", chest, {side * .18, .04, 0});
      arms.push_back(shoulder);
      int elbow = b.add(side < 0 ? "RightElbow" : "LeftElbow", shoulder, {side * .28, 0, 0});
      elbows.push_back(elbow);
      int wrist = b.add(side < 0 ? "RightWrist" : "LeftWrist", elbow, {side * .25, 0, 0});
      b.add(side < 0 ? "RightHand" : "LeftHand", wrist, {side * .09, 0, 0}, true);
    }
  }
  std::vector<double> phases, foot_x, foot_z;
  for (int pair = 0; pair < (quad ? 2 : 1); ++pair)
    for (int side : {-1, 1}) {
      const std::string prefix =
          (quad ? (pair == 0 ? "Front" : "Back") : "") + std::string(side < 0 ? "Right" : "Left");
      const double x = side * (quad       ? .23
                               : dinosaur ? .19
                                          : .13),
                   z = quad ? (pair == 0 ? .38 : -.38) : 0;
      const int hip = b.add(prefix + "Hip", root, {x, -.04, z});
      const double upper = quad       ? .35
                           : dinosaur ? .39
                                      : .43,
                   lower = quad       ? .35
                           : dinosaur ? .40
                                      : .43;
      const int knee = b.add(prefix + "Knee", hip, {0, -upper, 0}),
                ankle = b.add(prefix + "Ankle", knee, {0, -lower, 0});
      b.add(prefix + "Toe", ankle, {0, 0, quad ? .12 : dinosaur ? .24 : .16}, true);
      out.legs.push_back({hip, knee, ankle});
      out.feet.push_back(ankle);
      foot_x.push_back(x);
      foot_z.push_back(z);
      phases.push_back(quad ? ((pair == 0) == (side < 0) ? 0 : .5) : (side < 0 ? 0 : .5));
    }
  struct FingerJoint {
    int joint;
    double side, gain;
  };
  std::vector<FingerJoint> fingers;
  // Append fingers after the body so existing humanoid joint indices and motion stay intact.
  if (kind == "humanoid-hands") {
    const std::array<std::string, 5> names = {"Thumb", "Index", "Middle", "Ring", "Little"};
    for (int side : {-1, 1}) {
      const std::string prefix = side < 0 ? "Right" : "Left";
      int wrist = -1, palm = -1;
      for (std::size_t j = 0; j < b.joints.size(); ++j) {
        if (b.joints[j].name == prefix + "Wrist")
          wrist = int(j);
        if (b.joints[j].name == prefix + "Hand")
          palm = int(j);
      }
      b.joints[palm].end_site = false;
      b.joints[palm].rest.translation = Eigen::Vector3d(side * .045, 0, 0);
      for (int digit = 0; digit < 5; ++digit) {
        const bool thumb = digit == 0;
        const std::string name = prefix + names[digit];
        const Eigen::Vector3d offset =
            thumb ? Eigen::Vector3d(side * .035, 0, .044)
                  : Eigen::Vector3d(side * .040, 0, (.0575 - .023 * digit));
        const Eigen::Vector3d direction =
            Eigen::Vector3d(side * (thumb ? .70 : 1), 0, thumb ? .72 : (.05 - .02 * digit))
                .normalized();
        const double length = thumb ? .030 : digit == 4 ? .027 : digit == 2 ? .038 : .034;
        int base = b.add(name + "Base", thumb ? wrist : palm, offset);
        int middle = b.add(name + "Middle", base, direction * length);
        int distal = b.add(name + "Distal", middle, direction * (length * .72));
        b.add(name + "Tip", distal, direction * (length * .52), true);
        fingers.push_back({base, double(side), thumb ? .30 : .65});
        fingers.push_back({middle, double(side), thumb ? .40 : 1.0});
        fingers.push_back({distal, double(side), thumb ? .30 : .70});
      }
    }
  }
  out.motion.skeleton = std::make_shared<const Skeleton>(b.joints);
  out.motion.interval = 1 / fps;
  out.motion.name = kind;
  const auto count = std::size_t(std::floor(duration * fps)) + 1;
  constexpr double period = 1.1, stance = .65;
  const auto calibration = rest_pose(out.motion.skeleton);
  const auto calibration_positions = joint_positions(calibration);
  std::vector<double> stance_centers;
  for (int foot : out.feet)
    stance_centers.push_back(floor_height + calibration_positions[foot].y() -
                             stick_foot_bottom(calibration, foot));
  // Keep both legs reachable over the complete stride without stretching bones.
  // The cubic swing's extremum is slightly beyond the stance endpoint. Use that
  // horizontal bound and the lowest foot height to find one constant root height.
  const double extremum = (1 - std::sqrt(1 - 2 * (1 - stance) / 3)) / 2;
  const double horizontal = speed * period *
                            (stance / 2 + (1 - stance) * extremum - 3 * extremum * extremum +
                             2 * extremum * extremum * extremum);
  double root_height = height + floor_height;
  for (std::size_t leg = 0; leg < out.legs.size(); ++leg) {
    const auto &chain = out.legs[leg];
    const double length =
        (calibration_positions[chain[1]] - calibration_positions[chain[0]]).norm() +
        (calibration_positions[chain[2]] - calibration_positions[chain[1]]).norm();
    const double reach = length * (1 - 1e-6); // Retain a nondegenerate knee bend.
    if (horizontal >= reach)
      throw std::runtime_error("Procedural stride exceeds leg reach");
    const double hip_offset = calibration_positions[chain[0]].y() - height;
    root_height =
        std::min(root_height, stance_centers[leg] +
                                  std::sqrt(reach * reach - horizontal * horizontal) - hip_offset);
  }
  const double pi = std::acos(-1.);
  for (std::size_t frame = 0; frame < count; ++frame) {
    const double time = frame / fps;
    auto p = rest_pose(out.motion.skeleton);
    p.local[root].translation.y() = root_height;
    p.local[root].translation.z() = speed * time;
    const double curl = .55 * (.5 - .5 * std::cos(2 * pi * time / duration));
    for (const auto &finger : fingers)
      p.local[finger.joint].rotation = Eigen::Quaterniond(
          Eigen::AngleAxisd(-finger.side * finger.gain * curl, Eigen::Vector3d::UnitZ()));
    if (!quad && !dinosaur)
      for (std::size_t a = 0; a < arms.size(); ++a) {
        double side = a == 0 ? -1 : 1;
        Eigen::Vector3d direction(side * .08, -1, side * .28 * std::sin(2 * pi * time / period));
        p.local[arms[a]].rotation =
            Eigen::Quaterniond::FromTwoVectors(Eigen::Vector3d(side, 0, 0), direction.normalized());
        // Both forearms flex toward the character's +Z direction. The mirrored
        // upper-arm axes require opposite signs, with the left elbow negative.
        p.local[elbows[a]].rotation =
            Eigen::Quaterniond(Eigen::AngleAxisd(-side * .15, Eigen::Vector3d::UnitY()));
      }
    for (int t : tail)
      p.local[t].rotation = Eigen::Quaterniond(
          Eigen::AngleAxisd(.06 * std::sin(2 * pi * time / period), Eigen::Vector3d::UnitY()));
    for (std::size_t leg = 0; leg < out.legs.size(); ++leg) {
      const double cycle = std::floor(time / period + phases[leg]),
                   phase = time / period + phases[leg] - cycle;
      double z = speed * period * (cycle - phases[leg] + stance / 2) + foot_z[leg],
             y = stance_centers[leg];
      if (phase > stance) {
        const double u = (phase - stance) / (1 - stance);
        z += speed * period * u * u * (3 - 2 * u);
        y += (quad ? .075 : .10) * std::pow(std::sin(pi * u), 2);
      }
      IKTarget target;
      target.joint = out.feet[leg];
      target.position = Eigen::Vector3d(foot_x[leg], y, z);
      target.orientation = Eigen::Quaterniond::Identity();
      IKOptions options;
      options.method = IKMethod::TwoBone;
      options.chain = {out.legs[leg][0], out.legs[leg][1], out.legs[leg][2]};
      const auto hip = joint_positions(p)[out.legs[leg][0]];
      // Front legs of a quadruped bend back; other knees bend forward.
      options.pole_target = hip + Eigen::Vector3d(0, 0, quad && leg < 2 ? -1 : 1);
      auto solved = solve_ik(p, {target}, options);
      if (solved.status != SolverStatus::Converged)
        throw std::runtime_error("Procedural foot exceeds leg reach");
      p = std::move(solved.pose);
    }
    out.motion.local.insert(out.motion.local.end(), p.local.begin(), p.local.end());
  }
  for (std::size_t leg = 0; leg < out.feet.size(); ++leg)
    for (int cycle = -1; cycle < int(duration / period) + 2; ++cycle) {
      double start = (cycle - phases[leg]) * period, end = start + stance * period;
      start = std::max(0., start);
      end = std::min(out.motion.end(), end);
      if (end > start)
        out.motion.events.push_back({b.joints[out.feet[leg]].name + " stance", start, end});
    }
  validate(out.motion);
  return out;
}
inline ProceduralMotion hand(double duration = 3, double fps = 60) {
  using namespace anima;
  RigBuilder b;
  ProceduralMotion out;
  if (!std::isfinite(duration) || duration <= 0 || duration > 60 || !std::isfinite(fps) ||
      fps < 10 || fps > 240)
    throw std::invalid_argument("Invalid hand timing");
  int wrist = b.add("Wrist", -1, {0, .35, 0}), palm = b.add("Palm", wrist, {0, 0, .045});
  std::vector<int> flex;
  const std::array<std::string, 5> names = {"Thumb", "Index", "Middle", "Ring", "Little"};
  for (int f = 0; f < 5; ++f) {
    int base = b.add(names[f] + "Base", palm,
                     {f == 0 ? -.044 : (f - 2.5) * .023, 0, f == 0 ? -.010 : .040});
    const double length = f == 0 ? .030 : f == 4 ? .027 : f == 2 ? .038 : .034;
    Eigen::Vector3d direction =
        (f == 0 ? Eigen::Vector3d(-.72, 0, .70) : Eigen::Vector3d(.02 * f - .05, 0, 1))
            .normalized();
    int middle = b.add(names[f] + "Middle", base, direction * length),
        tip = b.add(names[f] + "Tip", middle, direction * (length * .72));
    b.add(names[f] + "End", tip, direction * (length * .52), true);
    flex.push_back(base);
    flex.push_back(middle);
    flex.push_back(tip);
  }
  out.motion.skeleton = std::make_shared<const Skeleton>(b.joints);
  out.motion.interval = 1 / fps;
  out.motion.name = "hand";
  for (std::size_t f = 0; f <= std::size_t(std::floor(duration * fps)); ++f) {
    auto p = rest_pose(out.motion.skeleton);
    const double curl = .48 * (.5 - .5 * std::cos(2 * std::acos(-1.) * f / fps / duration));
    for (std::size_t j = 0; j < flex.size(); ++j)
      p.local[flex[j]].rotation = Eigen::Quaterniond(
          Eigen::AngleAxisd(curl * (j % 3 == 0 ? .8 : 1),
                            j < 3 ? Eigen::Vector3d::UnitZ() : Eigen::Vector3d::UnitX()));
    out.motion.local.insert(out.motion.local.end(), p.local.begin(), p.local.end());
  }
  validate(out.motion);
  return out;
}
inline anima::Character box(const Eigen::Vector3d &size,
                            const Eigen::Vector4d &color = {.65, .69, .74, 1}) {
  using namespace anima;
  Character c;
  c.name = "Box";
  Joint j;
  j.name = "Object";
  c.skeleton = std::make_shared<const Skeleton>(std::vector<Joint>{j});
  SkinnedMesh mesh;
  mesh.mesh_node = 0;
  mesh.positions.resize(8, 3);
  for (int i = 0; i < 8; ++i)
    mesh.positions.row(i) =
        Eigen::Vector3d((i & 1) ? .5 : -.5, (i & 2) ? 1 : 0, (i & 4) ? .5 : -.5).cwiseProduct(size);
  mesh.triangles.resize(12, 3);
  mesh.triangles << 0, 2, 3, 0, 3, 1, 4, 5, 7, 4, 7, 6, 0, 4, 6, 0, 6, 2, 1, 3, 7, 1, 7, 5, 0, 1, 5,
      0, 5, 4, 2, 6, 7, 2, 7, 3;
  mesh.normals = vertex_normals(mesh.positions, mesh.triangles);
  mesh.material.base_color = color;
  mesh.material.metallic = 0;
  c.meshes = {mesh};
  validate(c);
  return c;
}
} // namespace examples
