// SPDX-License-Identifier: MPL-2.0
#include "workflow_common.h"
using namespace anima;
int main(int argc, char **argv) {
  try {
    workflows::Args args(argc, argv);
    if (args.rig != "quadruped" && args.rig != "trex" && args.rig != "hand")
      throw std::invalid_argument("Choose quadruped, trex, or hand");
    auto fixture =
        args.rig == "hand" ? examples::hand(2, 30) : examples::locomotion(args.rig, .3, 8, 30);
    if (args.rig == "hand") {
      // Four grips at the original two-second tempo, with different closure strengths.
      auto cycle = fixture.motion;
      fixture.motion = workflows::recording(cycle.skeleton);
      const std::array<double, 4> strengths{{.55, 1., .75, .4}};
      const auto rest = rest_pose(cycle.skeleton);
      for (int f = 0; f <= 240; ++f) {
        double time = f / 30.;
        auto pose = sample(cycle, std::fmod(time, 2.));
        workflows::append(fixture.motion, blend(rest, pose, strengths[std::min(3, int(time / 2))]));
      }
    }
    auto result = fixture.motion;
    double max_error = 0;
    if (args.rig == "hand") {
      int base = result.skeleton->find_joint("IndexBase"),
          middle = result.skeleton->find_joint("IndexMiddle"),
          tip = result.skeleton->find_joint("IndexTip");
      for (std::size_t f = 0; f < result.frames(); ++f) {
        auto p = sample(fixture.motion, f * result.interval);
        auto points = joint_positions(p);
        // Rotate the target around the base to retain the original reachable distance.
        Eigen::Vector3d target =
            points[base] +
            Eigen::AngleAxisd(.12 * std::sin(std::acos(-1.) * f / 60.), Eigen::Vector3d::UnitX()) *
                (points[tip] - points[base]);
        IKTarget t;
        t.joint = tip;
        t.position = target;
        IKOptions o;
        o.method = IKMethod::TwoBone;
        o.chain = {base, middle, tip};
        auto r = solve_ik(p, {t}, o);
        max_error = std::max(max_error, r.position_residuals[0]);
        std::copy(r.pose.local.begin(), r.pose.local.end(), result.frame(f).begin());
      }
      workflows::require(max_error < 1e-5, "Finger target unresolved");
    } else {
      auto setup = setup_foot_landmarks(rest_pose(result.skeleton), fixture.feet);
      workflows::require(setup.complete(), "Explicit foot setup incomplete");
      int tail = result.skeleton->find_joint("Tail");
      auto mask = subtree_mask(*result.skeleton, tail);
      auto reference = rest_pose(result.skeleton), edit = reference;
      for (std::size_t f = 0; f < result.frames(); ++f) {
        edit.local[tail].rotation =
            Quat<double>(Eigen::AngleAxisd(.18 * std::sin(f * .08), Eigen::Vector3d::UnitY()));
        auto original = sample(fixture.motion, f * result.interval);
        auto p = additive_blend(original, edit, reference, 1., mask);
        for (int foot : fixture.feet)
          max_error = std::max(max_error,
                               (joint_positions(p)[foot] - joint_positions(original)[foot]).norm());
        std::copy(p.local.begin(), p.local.end(), result.frame(f).begin());
      }
      workflows::require(max_error < 1e-10, "Tail mask changed feet");
    }
    validate(result);
    std::cout << args.rig << ": " << result.skeleton->size() << " joints; maximum "
              << (args.rig == "hand" ? "tip target residual" : "foot displacement") << " "
              << max_error << " m\n";
#ifdef ANIMA_WORKFLOW_VIEWER
    if (args.visual()) {
      Viewer v;
      v.add_motion(fixture.motion, "Source");
      v.add_motion(result, "Selected-chain edit");
      workflows::style(v);
      v.set_root_trails_visible(false);
      v.set_plane_size(0, 200, 200);
      if (args.rig == "hand") {
        auto environment = v.environment();
        environment.shadow_mode = ViewerShadowMode::Projected;
        environment.shadow_softness = .002f;
        v.set_environment(environment);
      }
      if (args.rig == "hand")
        v.look_at({.29f, .72f, .43f}, {0, .35f, .10f});
      else {
        v.look_at({3.3f, 2.0f, 3.4f}, {0, .6f, .3f});
        v.set_follow_target({0, -1, {0, .6f, 0}});
        v.set_follow(true);
      }
      if (!args.capture.empty()) {
        ViewerCapture capture;
        capture.width = 1280;
        capture.height = 720;
        capture.begin = .8;
        v.capture_image(args.capture, capture);
      }
      if (!args.sequence.empty()) {
        ViewerCapture capture;
        capture.width = 1280;
        capture.height = 720;
        capture.fps = 30;
        capture.begin = 0;
        capture.end = result.end();
        v.capture_sequence(args.sequence, capture);
      }
      if (args.view || !args.interface.empty()) {
        auto live = args;
        live.capture.clear();
        live.sequence.clear();
        workflows::show(v, live, .8);
      }
    }
#endif
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
