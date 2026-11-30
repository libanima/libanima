// SPDX-License-Identifier: MPL-2.0
#include "workflow_common.h"
#include <fstream>
using namespace anima;
int main(int argc, char **argv) {
  try {
    workflows::Args args(argc, argv);
    auto fixture = examples::locomotion("humanoid", 0, 1, 30);
    auto base = sample(fixture.motion, 0);
    auto positions = joint_positions(base);
    auto transforms = forward_kinematics(base);
    auto source = workflows::recording(base.skeleton);
    // A small authored jump isolates root adaptation while both feet are airborne.
    // No physics or recorded human motion is used in this example.
    for (int f = 0; f <= 180; ++f) {
      double t = f / 30., u = std::clamp((t - 2.4) / 1.2, 0., 1.);
      auto p = base;
      p.local[0].translation.z() += .7 * u;
      double lift = .55 * std::sin(std::acos(-1.) * u);
      double crouch = 0;
      if (t > 1.7 && t < 2.4)
        crouch = .08 * std::pow(std::sin(std::acos(-1.) * (t - 1.7) / .7), 2);
      if (t > 3.6 && t < 4.3)
        crouch = .08 * std::pow(std::sin(std::acos(-1.) * (t - 3.6) / .7), 2);
      p.local[0].translation.y() += lift - crouch;
      if (crouch > 0) {
        for (std::size_t i = 0; i < fixture.feet.size(); ++i) {
          // Capture the bend from the placed pose. A pole from the original
          // world position would lie behind the knee after the forward jump.
          auto limb = setup_limb(p, fixture.feet[i]);
          IKTarget target;
          target.joint = fixture.feet[i];
          target.position = positions[target.joint] + Eigen::Vector3d(0, 0, .7 * u);
          target.orientation = Quat<double>(transforms[target.joint].block<3, 3>(0, 0));
          auto solve = solve_ik(p, {target}, two_bone_options(limb));
          workflows::require(solve.status == SolverStatus::Converged,
                             "Jump crouch target unreachable");
          p = solve.pose;
        }
      }
      for (const std::string side : {"Right", "Left"}) {
        int shoulder = p.skeleton->find_joint(side + "Shoulder");
        p.local[shoulder].rotation = normalized(Quat<double>(
            Eigen::AngleAxisd(-.55 * std::sin(std::acos(-1.) * u), Eigen::Vector3d::UnitX()) *
            p.local[shoulder].rotation));
      }
      workflows::append(source, p);
    }
    RootWarp warp;
    warp.begin = 2.4;
    warp.end = 3.6;
    warp.target = sample(source, warp.end).local[0];
    warp.target.translation += Eigen::Vector3d(.45, 0, .25);
    warp.target.rotation = Quat<double>(Eigen::AngleAxisd(.4, Eigen::Vector3d::UnitY()));
    auto edited = warp_root(source, warp);
    double endpoint =
        (sample_root_warp(source, warp.end, warp).local[0].matrix() - warp.target.matrix()).norm();
    workflows::require(endpoint < 1e-10, "Root target was missed");
    double drift = 0;
    for (int f = 109; f <= 180; ++f) {
      auto a = joint_positions(sample(edited, f / 30.)), b = joint_positions(sample(edited, 3.6));
      for (int foot : fixture.feet)
        drift = std::max(drift, (a[foot] - b[foot]).norm());
    }
    workflows::require(drift < 1e-4, "Landing feet slide");
    double minimum_bend = 1e9, maximum_knee_step = 0;
    for (const auto *motion : {&source, &edited}) {
      for (std::size_t f = 0; f < motion->frames(); ++f) {
        auto pose = sample(*motion, motion->start + f * motion->interval);
        auto points = joint_positions(pose);
        for (const auto &leg : fixture.legs) {
          const Eigen::Vector3d line = (points[leg[2]] - points[leg[0]]).normalized();
          const Eigen::Vector3d bend =
              points[leg[1]] - points[leg[0]] - line * line.dot(points[leg[1]] - points[leg[0]]);
          minimum_bend =
              std::min(minimum_bend, bend.dot(pose.local[0].rotation * Eigen::Vector3d::UnitZ()));
          if (f)
            maximum_knee_step = std::max(maximum_knee_step,
                                         angular_distance(pose.local[leg[1]].rotation,
                                                          motion->frame(f - 1)[leg[1]].rotation));
        }
      }
    }
    workflows::require(minimum_bend > .01 && maximum_knee_step < .15,
                       "Jump knee reversed or changed discontinuously");
    std::filesystem::create_directories(args.output);
    save_bvh(args.output / "source.bvh", source);
    save_bvh(args.output / "warped.bvh", edited);
    std::cout << "Warp endpoint matrix error " << endpoint << "; landing foot drift " << drift
              << " m; minimum forward knee bend " << minimum_bend << " m; maximum knee step "
              << maximum_knee_step << " rad\n";
#ifdef ANIMA_WORKFLOW_VIEWER
    if (args.visual()) {
      Viewer v;
      v.add_motion(source, "Original jump");
      v.add_motion(edited, "Warped landing");
      workflows::style(v);
      auto environment = v.environment();
      environment.grid = true;
      environment.grid_spacing = .25f;
      environment.grid_color = {.72f, .76f, .82f};
      v.set_environment(environment);
      v.set_color(0, {.48f, .55f, .62f});
      v.set_color(1, {.30f, .46f, .64f});
      v.set_overlay(false);
      v.set_root_trails_visible(false);
      v.look_at({2.5f, 1.8f, 3.5f}, {0, 1.15f, .45f});
      workflows::show(v, args, 3.0);
    }
#endif
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
