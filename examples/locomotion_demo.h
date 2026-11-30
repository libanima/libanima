// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "workflow_common.h"
#include <array>
#include <fstream>

// Original kinematic clips for a controller demonstration. The jump trajectory is
// authored; no dynamics engine, captured animation, or learned model is involved.
namespace locomotion_demo {
using namespace anima;
constexpr double pi = 3.14159265358979323846;
enum Mode { Idle, Walk, Run, Left, Right, Back, ModeCount };
inline const char *name(int mode) {
  static const char *names[] = {"Idle",          "Walk",           "Run",
                                "Sidestep left", "Sidestep right", "Walk backward"};
  return names[mode];
}
inline double smooth(double x) {
  x = std::clamp(x, 0., 1.);
  return x * x * (3 - 2 * x);
}
inline double period(int mode) {
  return mode == Run ? .72 : 1.1;
}
inline Eigen::Vector3d velocity(int mode) {
  switch (mode) {
  case Walk:
    return {0, 0, .65};
  case Run:
    return {0, 0, 1.45};
  case Left:
    return {.22, 0, 0};
  case Right:
    return {-.22, 0, 0};
  case Back:
    return {0, 0, -.45};
  default:
    return Eigen::Vector3d::Zero();
  }
}
inline std::vector<double> stance_centers(const examples::ProceduralMotion &rig) {
  const auto calibration = rest_pose(rig.motion.skeleton);
  const auto points = joint_positions(calibration);
  std::vector<double> heights;
  for (int foot : rig.feet)
    heights.push_back(points[foot].y() - examples::stick_foot_bottom(calibration, foot));
  return heights;
}
inline void foot(Pose &pose, const std::array<int, 3> &leg, const Eigen::Vector3d &target,
                 const Quat<double> &orientation, const Eigen::Vector3d &forward) {
  IKTarget goal;
  goal.joint = leg[2];
  goal.position = target;
  goal.orientation = orientation;
  IKOptions options;
  options.method = IKMethod::TwoBone;
  options.chain = {leg[0], leg[1], leg[2]};
  options.pole_target = joint_positions(pose)[leg[0]] + forward;
  auto solved = solve_ik(pose, {goal}, options);
  workflows::require(solved.status == SolverStatus::Converged,
                     "Foot target exceeds fixed-length leg reach");
  pose = std::move(solved.pose);
}
inline SampledMotion clip(const examples::ProceduralMotion &rig, int mode) {
  auto out = workflows::recording(rig.motion.skeleton, 60);
  out.name = name(mode);
  const bool running = mode == Run;
  const double stance = running ? .38 : .65;
  const auto displacement = velocity(mode) * period(mode);
  const auto heights = stance_centers(rig);
  for (int f = 0; f <= 60; ++f) {
    const double phase = f / 60.;
    auto pose = workflows::standing(rig);
    pose.local[0].translation += displacement * phase;
    if (mode != Idle) {
      // A running cycle has two short aerial intervals; its pelvis rises during them.
      double half = std::fmod(phase, .5);
      double flight = running && half > stance ? std::sin(pi * (half - stance) / (.5 - stance)) : 0;
      pose.local[0].translation.y() = running ? .79 + .08 * flight : .86;
      int spine = pose.skeleton->find_joint("Spine");
      pose.local[spine].rotation =
          Quat<double>(Eigen::AngleAxisd(running ? .12 : .025, Eigen::Vector3d::UnitX()));
      for (int side : {-1, 1}) {
        std::string prefix = side < 0 ? "Right" : "Left";
        int shoulder = pose.skeleton->find_joint(prefix + "Shoulder");
        int elbow = pose.skeleton->find_joint(prefix + "Elbow");
        const double swing = side * (running ? .62 : .29) * std::sin(2 * pi * phase);
        Eigen::Vector3d direction(side * .12, -1, swing);
        pose.local[shoulder].rotation =
            Quat<double>::FromTwoVectors(Eigen::Vector3d(side, 0, 0), direction.normalized());
        // Local arm X is the bone axis. Rotating about local Y bends the elbow forward.
        pose.local[elbow].rotation = Quat<double>(
            Eigen::AngleAxisd(-side * (running ? 1.0 : .18), Eigen::Vector3d::UnitY()));
      }
      for (std::size_t leg = 0; leg < rig.legs.size(); ++leg) {
        const double offset = leg == 0 ? 0 : .5;
        const double cycle = std::floor(phase + offset);
        const double u = phase + offset - cycle;
        Eigen::Vector3d target = displacement * (cycle - offset + stance / 2);
        target.x() += leg == 0 ? -.13 : .13;
        target.y() = heights[leg];
        if (u > stance) {
          double a = (u - stance) / (1 - stance);
          target += displacement * smooth(a);
          target.y() += (running ? .24 : .105) * std::pow(std::sin(pi * a), 2);
        }
        foot(pose, rig.legs[leg], target, Quat<double>::Identity(), Eigen::Vector3d::UnitZ());
      }
    }
    workflows::append(out, pose);
  }
  if (mode != Idle) {
    out.events = {{"right support", 0, stance}, {"left support", .5, std::min(1., .5 + stance)}};
  }
  validate(out);
  return out;
}
struct Input {
  int mode = Idle;
  double turn = 0, action = 0;
  bool jump = false;
};
inline Input showcase_input(double t) {
  Input i;
  if (t < 1.5)
    i.mode = Idle;
  else if (t < 6) {
    i.mode = Walk;
    i.turn = t > 4 ? -.25 : 0;
  } else if (t < 10) {
    i.mode = Run;
    i.turn = .28;
  } else if (t < 11.5)
    i.mode = Idle;
  else if (t < 14.5)
    i.mode = Left;
  else if (t < 17.5)
    i.mode = Right;
  else if (t < 21.5)
    i.mode = Back;
  else if (t < 25.5) {
    i.mode = Idle;
    i.jump = t >= 22.5 && t < 22.6;
  } else if (t < 29.5) {
    i.mode = Walk;
    i.turn = -.2;
    i.action = .65;
  }
  return i;
}
struct Controller {
  examples::ProceduralMotion rig = examples::locomotion("humanoid", .45, 1.1, 30);
  std::vector<double> heights = stance_centers(rig);
  BlendTree tree;
  BlendTreeState state;
  Transform placement;
  std::array<double, ModeCount> weights{{1, 0, 0, 0, 0, 0}};
  std::array<bool, 2> planted{{false, false}};
  std::array<Eigen::Vector3d, 2> anchors;
  std::array<Quat<double>, 2> foot_orientations;
  double jump_time = -1, clock = 0, max_anchor_error = 0;
  bool jump_down = false;
  std::optional<Pose> previous, jump_start;
  Controller() {
    for (int mode = 0; mode < ModeCount; ++mode) {
      tree.compressed_clips.push_back(compress_motion(clip(rig, mode)));
      BlendNode node;
      node.kind = BlendNodeKind::CompressedClip;
      node.clip = mode;
      node.playback.extract_root = true;
      tree.nodes.push_back(node);
    }
    BlendNode mix;
    mix.kind = BlendNodeKind::Weighted;
    for (int mode = 0; mode < ModeCount; ++mode) {
      mix.children.push_back(mode);
      mix.weight_parameters.push_back(name(mode));
    }
    tree.nodes.push_back(mix);
    tree.root = ModeCount;
  }
  void reset() {
    state.reset();
    placement = {};
    weights = {{1, 0, 0, 0, 0, 0}};
    planted = {{false, false}};
    jump_time = -1;
    clock = max_anchor_error = 0;
    previous.reset();
    jump_start.reset();
    jump_down = false;
  }
  Pose jump_pose(double t) {
    auto pose = place_pose(workflows::standing(rig), placement);
    // Settle, crouch, take off, tuck, land, and recover with continuous height.
    double root_height = .86, lift = 0, tuck = 0, arms = 0;
    if (t < .35)
      root_height = .925 - .235 * smooth(t / .35);
    else if (t < .55) {
      root_height = .69 + .17 * smooth((t - .35) / .2);
      arms = smooth((t - .35) / .2);
    } else if (t < 1.25) {
      const double u = (t - .55) / .7;
      lift = .42 * 4 * u * (1 - u);
      tuck = .11 * std::pow(std::sin(pi * u), 2);
      root_height += lift;
      arms = 1 - .5 * smooth(u);
    } else if (t < 1.5) {
      root_height -= .16 * smooth((t - 1.25) / .25);
      arms = .5 * (1 - smooth((t - 1.25) / .25));
    } else
      root_height = .70 + .225 * smooth((t - 1.5) / .55);
    pose.local[0].translation.y() = root_height;
    for (int side : {-1, 1}) {
      const std::string prefix = side < 0 ? "Right" : "Left";
      int shoulder = pose.skeleton->find_joint(prefix + "Shoulder");
      int elbow = pose.skeleton->find_joint(prefix + "Elbow");
      Eigen::Vector3d direction(side * .15, -1 + 1.1 * arms, .9 * arms);
      pose.local[shoulder].rotation =
          Quat<double>::FromTwoVectors(Eigen::Vector3d(side, 0, 0), direction.normalized());
      pose.local[elbow].rotation =
          Quat<double>(Eigen::AngleAxisd(-side * .25 * arms, Eigen::Vector3d::UnitY()));
    }
    // Blend the body first, then solve the same world-space foot goals. Blending
    // already-solved leg rotations can move planted feet below the floor.
    if (t < .2 && jump_start)
      pose = blend(*jump_start, pose, smooth(t / .2));
    for (std::size_t leg = 0; leg < rig.legs.size(); ++leg) {
      Eigen::Vector3d target =
          placement.translation +
          placement.rotation *
              Eigen::Vector3d(leg == 0 ? -.13 : .13, heights[leg] + lift + tuck,
                              .025 * std::sin(pi * std::clamp((t - .55) / .7, 0., 1.)));
      foot(pose, rig.legs[leg], target, placement.rotation,
           placement.rotation * Eigen::Vector3d::UnitZ());
    }
    return pose;
  }
  Pose step(double dt, const Input &input) {
    workflows::require(std::isfinite(dt) && dt >= 0 && dt <= .1,
                       "Controller timestep must be in [0, 0.1]");
    workflows::require(input.mode >= 0 && input.mode < ModeCount, "Unknown locomotion mode");
    if (input.jump && !jump_down && jump_time < 0) {
      jump_time = 0;
      jump_start = previous;
      planted = {{false, false}};
    }
    jump_down = input.jump;
    clock += dt;
    if (jump_time >= 0) {
      jump_time += dt;
      auto pose = jump_pose(jump_time);
      if (jump_time >= 2.1) {
        jump_time = -1;
        state.reset();
        weights = {{1, 0, 0, 0, 0, 0}};
      }
      previous = pose;
      return pose;
    }
    RuntimeInput runtime;
    double cycle_period = 0;
    const double response = 1 - std::exp(-dt * 8);
    for (int mode = 0; mode < ModeCount; ++mode) {
      weights[mode] += response * ((input.mode == mode ? 1. : 0.) - weights[mode]);
      runtime.parameters[name(mode)] = weights[mode];
      cycle_period += weights[mode] * period(mode);
    }
    for (int mode = 0; mode < ModeCount; ++mode)
      tree.nodes[mode].playback.speed = 1 / cycle_period;
    auto frame = update_blend_tree(tree, state, runtime, dt);
    placement.rotation =
        (placement.rotation *
         Quat<double>(Eigen::AngleAxisd(input.turn * dt, Eigen::Vector3d::UnitY())))
            .normalized();
    placement.translation += placement.rotation * frame.root_delta.translation;
    auto pose = place_pose(frame.pose, placement);
    if (input.action > 0) {
      int shoulder = pose.skeleton->find_joint("LeftShoulder"),
          elbow = pose.skeleton->find_joint("LeftElbow");
      auto reference = pose, gesture = pose;
      gesture.local[shoulder].rotation =
          Quat<double>(Eigen::AngleAxisd(-.25, Eigen::Vector3d::UnitZ()));
      gesture.local[elbow].rotation =
          Quat<double>(Eigen::AngleAxisd(.3 + .3 * std::sin(clock * 5), Eigen::Vector3d::UnitZ()));
      std::vector<double> mask(pose.local.size(), 0);
      mask[shoulder] = mask[elbow] = 1;
      pose = blend(pose, gesture, input.action, mask);
    }
    auto positions = joint_positions(pose);
    for (std::size_t leg = 0; leg < rig.legs.size(); ++leg) {
      const auto foot_position = positions[rig.feet[leg]];
      if (foot_position.y() > heights[leg] + .020 || weights[Idle] > .9)
        planted[leg] = false;
      if (!planted[leg] && foot_position.y() < heights[leg] + .004 && weights[Idle] < .9) {
        planted[leg] = true;
        anchors[leg] = foot_position;
        anchors[leg].y() = heights[leg];
        foot_orientations[leg] = placement.rotation;
      }
      if (planted[leg]) {
        const auto hip = joint_positions(pose)[rig.legs[leg][0]];
        // Release before full extension during direction or gait transitions.
        if ((anchors[leg] - hip).norm() > .85)
          planted[leg] = false;
        else {
          foot(pose, rig.legs[leg], anchors[leg], foot_orientations[leg],
               placement.rotation * Eigen::Vector3d::UnitZ());
          max_anchor_error = std::max(max_anchor_error,
                                      (joint_positions(pose)[rig.feet[leg]] - anchors[leg]).norm());
        }
      }
    }
    // Quaternion blending can lower a swing foot even when both input clips are clear.
    // Correct the final pose, not just the inputs or the contact metric.
    for (std::size_t leg = 0; leg < rig.legs.size(); ++leg) {
      Eigen::Vector3d target = joint_positions(pose)[rig.feet[leg]];
      if (target.y() < heights[leg]) {
        target.y() = heights[leg];
        foot(pose, rig.legs[leg], target, placement.rotation,
             placement.rotation * Eigen::Vector3d::UnitZ());
      }
    }
    validate(pose);
    previous = pose;
    return pose;
  }
};
} // namespace locomotion_demo
