// SPDX-License-Identifier: MPL-2.0
// See LICENSE in the libanima source distribution.
#include <anima/anima.h>
#include <iostream>
using namespace anima;
int checks = 0;
void check(bool value, const char *message) {
  ++checks;
  if (!value)
    throw std::runtime_error(message);
}
template <class F> void rejects(F f) {
  bool caught = false;
  try {
    f();
  } catch (const std::invalid_argument &) {
    caught = true;
  }
  check(caught, "Malformed splice request accepted");
}
template <class S> void run() {
  std::vector<JointT<S>> js(7);
  for (int j = 0; j < 7; ++j) {
    js[j].name = "joint" + std::to_string(j);
    js[j].parent = j ? (j == 4 ? 0 : j - 1) : -1;
    if (j)
      js[j].rest.translation = Vec3<S>(S(.4), 0, 0);
  }
  auto p = rest_pose(std::make_shared<const SkeletonT<S>>(js));
  p.local[1].rotation = rotation_exp<S>(Vec3<S>(0, 0, S(.4)));
  p.local[2].rotation = rotation_exp<S>(Vec3<S>(0, 0, S(.5)));
  SampledMotionT<S> base;
  base.skeleton = p.skeleton;
  base.start = 3;
  base.interval = .1;
  base.name = "base";
  for (int f = 0; f < 5; ++f) {
    p.local[0].translation = Vec3<S>(S(f) * S(.1), 0, 0);
    base.local.insert(base.local.end(), p.local.begin(), p.local.end());
  }
  base.events = {{"base", 3, 3.2}};
  base.morph_weights[0] = Matrix<S>::Constant(5, 1, S(.3));
  auto action = base;
  action.name = "action";
  action.events = {{"action", 3.1, 3.4}};
  action.morph_weights[0].setConstant(S(.8));
  for (int f = 0; f < 5; ++f) {
    action.frame(f)[0].translation += Vec3<S>(4, 2, -3);
    action.frame(f)[0].rotation = rotation_exp<S>(Vec3<S>(0, S(.7), 0));
    action.frame(f)[1].rotation = rotation_exp<S>(Vec3<S>(0, 0, S(-.2)));
    action.frame(f)[4].rotation = rotation_exp<S>(Vec3<S>(0, S(.3), S(.2)));
    action.frame(f)[5].rotation = rotation_exp<S>(Vec3<S>(0, 0, S(.6)));
  }
  SpliceOptionsT<S> options;
  options.mask = std::vector<S>(7, 1);
  options.influence = {0, S(.5), 1, S(.5), 0};
  options.preserve_joints = {3};
  options.action_joints = {6};
  options.events = EventPolicy::Merge;
  options.ik.max_iterations = 120;
  auto out = splice_motion(base, action, options);
  const double tolerance = std::is_same<S, float>::value ? 1.1e-4 : 1.001e-4;
  for (int f = 0; f < 5; ++f) {
    const auto bg = forward_kinematics(sample(base, base.start + f * base.interval));
    const auto og = forward_kinematics(sample(out.motion, base.start + f * base.interval));
    check((og[3].template block<3, 1>(0, 3) - bg[3].template block<3, 1>(0, 3)).norm() < tolerance,
          "Splice moved protected endpoint");
    check(out.reports[f].levels[out.reports[f].action_level].position_residuals[0] < tolerance,
          "Root-relative donor goal not reached");
    check(out.motion.frame(f)[0].matrix() == base.frame(f)[0].matrix(),
          "Splice stole root transform");
    for (int j = 0; j < 7; ++j)
      check(out.motion.frame(f)[j].translation == base.frame(f)[j].translation,
            "Splice changed local translation");
  }
  check(out.motion.events.size() == 2 && out.motion.events[0].name == "base",
        "Event policy ignored");
  check(out.motion.morph_weights.at(0) == base.morph_weights.at(0), "Morph ownership ignored");
  // Moving or turning the donor's recording frame cannot change the splice.
  auto relocated = action;
  for (int f = 0; f < 5; ++f) {
    relocated.frame(f)[0].rotation = rotation_exp<S>(Vec3<S>(0, S(-1.2), 0));
    relocated.frame(f)[0].translation = Vec3<S>(S(-5), S(.7), S(8));
  }
  auto invariant = splice_motion(base, relocated, options);
  for (std::size_t i = 0; i < out.motion.local.size(); ++i)
    check(out.motion.local[i].matrix().isApprox(invariant.motion.local[i].matrix(), S(1e-4)),
          "Donor recording placement changed the splice");
  // Independent midpoint oracle: rotate both links before computing FK. The
  // resulting endpoint lies on the kinematic blend path, not a chord between tips.
  auto midpoint = sample(base, 3.1);
  midpoint.local[4].rotation = slerp(base.frame(1)[4].rotation, action.frame(1)[4].rotation, S(.5));
  midpoint.local[5].rotation = slerp(base.frame(1)[5].rotation, action.frame(1)[5].rotation, S(.5));
  auto expected_midpoint = forward_kinematics(midpoint)[6].template block<3, 1>(0, 3).eval();
  auto actual_midpoint =
      forward_kinematics(sample(out.motion, 3.1))[6].template block<3, 1>(0, 3).eval();
  check((actual_midpoint - expected_midpoint).norm() < tolerance,
        "Action influence did not follow interpolated-pose kinematics");
  for (int f : {0, 4})
    for (int j = 0; j < 7; ++j)
      check(out.motion.frame(f)[j].matrix().isApprox(base.frame(f)[j].matrix(), S(1e-5)),
            "Zero influence changed endpoint");
  // The contact conflicts with the lower-priority donor goal, and must win.
  ContactScheduleT<S> schedule;
  schedule.skeleton = base.skeleton;
  schedule.start = base.start;
  schedule.end = base.end();
  AttachmentT<S> attachment;
  attachment.begin = base.start;
  attachment.end = base.end();
  attachment.local_target.joint = 6;
  attachment.local_target.orientation = Quat<S>::Identity();
  schedule.attachments = {attachment};
  out = splice_motion(base, action, options, &schedule);
  for (const auto &r : out.reports)
    check(r.levels[r.contact_level].orientation_residuals[0] < tolerance,
          "Action goal damaged contact priority");
  check(out.contacts.size() == 5, "Missing contact diagnostics");
  // Unreachable requests return residuals rather than silently disappearing.
  schedule.attachments[0].local_target.position = Vec3<S>(50, 50, 50);
  out = splice_motion(base, action, options, &schedule);
  check(out.reports[0].status != SolverStatus::Converged &&
            out.reports[0].levels[0].position_residuals[0] > 10,
        "Infeasible contact hidden");
  auto bad_action = action;
  bad_action.start += .01;
  rejects([&] { splice_motion(base, bad_action, options); });
  auto bad = options;
  bad.mask.clear();
  rejects([&] { splice_motion(base, action, bad); });
  bad = options;
  bad.ik.active_joints = {0};
  rejects([&] { splice_motion(base, action, bad); });
  bad = options;
  bad.influence[0] = S(-1);
  rejects([&] { splice_motion(base, action, bad); });
  bad = options;
  bad.action_joints = {6, 6};
  rejects([&] { splice_motion(base, action, bad); });
  schedule.end += .1;
  rejects([&] { splice_motion(base, action, options, &schedule); });
}
int main() {
  try {
    run<double>();
    run<float>();
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
  std::cout << checks << " splicing checks passed\n";
}
