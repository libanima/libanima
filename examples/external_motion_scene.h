// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "workflow_common.h"
#include <anima/motion_input_io.h>
namespace examples::external_motion {
using namespace anima;
inline SampledMotion reach() {
  auto fixture = examples::locomotion("humanoid", 0, 1, 10);
  const auto base = workflows::standing(fixture);
  const auto s = base.skeleton;
  int shoulder = s->find_joint("LeftShoulder"), elbow = s->find_joint("LeftElbow"),
      wrist = s->find_joint("LeftWrist"), chest = s->find_joint("Chest");
  const auto x = joint_positions(base);
  auto motion = workflows::recording(s, 10);
  for (int f = 0; f <= 60; ++f) {
    const double u = .5 - .5 * std::cos(2 * std::acos(-1.) * f / 60.);
    auto goal = capture_target(base, wrist);
    goal.orientation.reset();
    goal.position = x[chest] + Vec3<double>(.20 - .28 * u, -.16 + .06 * u, .34 - .24 * u);
    IKOptions o;
    o.method = IKMethod::TwoBone;
    o.chain = {shoulder, elbow, wrist};
    o.pole_target = x[shoulder] + Vec3<double>(.15, -.4, .15);
    auto r = solve_ik(base, {goal}, o);
    workflows::require(r.status == SolverStatus::Converged, "Source reach target unresolved");
    workflows::append(motion, r.pose);
  }
  return motion;
}
inline void input_files(const SampledMotion &m, const std::filesystem::path &dir) {
  std::vector<std::string> names;
  // Deliberately reverse the array columns to demonstrate named correspondence.
  for (auto it = m.skeleton->joints().rbegin(); it != m.skeleton->joints().rend(); ++it)
    names.push_back(it->name);
  const auto n = names.size();
  Matrix<double> q(m.frames(), 4 * n), t(m.frames(), 3 * n), p(m.frames(), 3 * n),
      c = Matrix<double>::Ones(m.frames(), n);
  for (std::size_t f = 0; f < m.frames(); ++f) {
    auto x = joint_positions(sample(m, m.start + f * m.interval));
    for (std::size_t k = 0; k < n; ++k) {
      int j = m.skeleton->find_joint(names[k]);
      const auto &v = m.frame(f)[j];
      q.block<1, 4>(f, 4 * k) = v.rotation.coeffs().transpose();
      t.block<1, 3>(f, 3 * k) = v.translation.transpose();
      p.block<1, 3>(f, 3 * k) = x[j].transpose();
      if (names[k] == "LeftWrist" && f >= 28 && f <= 32) {
        c(f, k) = 0;
        p.block<1, 3>(f, 3 * k).setConstant(std::numeric_limits<double>::quiet_NaN());
      }
    }
  }
  write_npz(dir / "tracks.npz", {{"rotations", numeric_array(q)},
                                 {"translations", numeric_array(t)},
                                 {"positions", numeric_array(p)},
                                 {"confidence", numeric_array(c)}});
  Json common = {{"format", "libanima.motion-input"},
                 {"version", 1},
                 {"skeleton", encode(*m.skeleton)},
                 {"joints", names},
                 {"start", m.start},
                 {"interval", m.interval},
                 {"unit_scale", 1.},
                 {"basis", {1, 0, 0, 0, 1, 0, 0, 0, 1}}};
  auto rotations = common;
  rotations["kind"] = "rotations";
  rotations["quaternion_order"] = "xyzw";
  rotations["rotation_space"] = "local";
  rotations["rotations"] = {{"path", "tracks.npz"}, {"key", "rotations"}};
  rotations["local_translations"] = {{"path", "tracks.npz"}, {"key", "translations"}};
  write_json(dir / "rotations.json", rotations);
  auto positions = common;
  positions["kind"] = "positions";
  positions["positions"] = {{"path", "tracks.npz"}, {"key", "positions"}};
  positions["confidence"] = {{"path", "tracks.npz"}, {"key", "confidence"}};
  write_json(dir / "positions.json", positions);
  auto neutral = workflows::standing(examples::locomotion("humanoid", 0, 1, 10));
  auto initial = workflows::recording(m.skeleton, 1. / m.interval);
  initial.start = m.start;
  for (std::size_t f = 0; f < m.frames(); ++f)
    workflows::append(initial, neutral);
  save_motion(dir / "initial.anima", MotionAsset{"standing-prior", initial});
}
#ifdef ANIMA_WORKFLOW_VIEWER
// Match still and video aspect ratios to avoid a layout jump when playback starts.
inline void show(Viewer &viewer, const workflows::Args &args, double time = 3.) {
  viewer.set_time(time);
  ViewerCapture capture;
  capture.width = 1280;
  capture.height = 720;
  capture.fps = 15;
  capture.begin = time;
  if (!args.capture.empty()) {
    std::filesystem::create_directories(
        args.capture.parent_path().empty() ? "." : args.capture.parent_path());
    viewer.capture_image(args.capture, capture);
  }
  if (!args.sequence.empty()) {
    capture.begin = viewer.motion(0).start;
    capture.end = viewer.motion(0).end();
    viewer.capture_sequence(args.sequence, capture);
  }
  auto window = args;
  window.capture.clear();
  window.sequence.clear();
  if (window.view || !window.interface.empty())
    workflows::show(viewer, window, time);
}
#endif
} // namespace examples::external_motion
