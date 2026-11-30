// SPDX-License-Identifier: MPL-2.0
// See LICENSE in the libanima source distribution.
#include <Eigen/Cholesky>
#include <anima/anima.h>
#include <iostream>
#include <limits>
using namespace anima;
int checks = 0;
void check(bool b, const char *message) {
  ++checks;
  if (!b)
    throw std::runtime_error(message);
}
template <class F> void rejects(F fn) {
  bool caught = false;
  try {
    fn();
  } catch (const std::invalid_argument &) {
    caught = true;
  }
  check(caught, "Invalid temporal request accepted");
}
template <class S> void run() {
  std::vector<JointT<S>> js(4);
  for (int j = 0; j < 4; ++j) {
    js[j].name = "joint" + std::to_string(j);
    js[j].parent = j - 1;
    if (j > 1)
      js[j].rest.translation = Vec3<S>(1, 0, 0);
  }
  auto skeleton = std::make_shared<const SkeletonT<S>>(js);
  SampledMotionT<S> motion;
  motion.skeleton = skeleton;
  motion.interval = .1;
  motion.start = 2;
  constexpr int n = 13;
  Eigen::VectorXd angles(n);
  for (int f = 0; f < n; ++f) {
    auto p = rest_pose(skeleton);
    angles[f] = .2 * std::sin(.5 * f) + (f == 0 || f == n - 1 ? 0 : (f % 2 ? .04 : -.04));
    p.local[1].rotation = rotation_exp<S>(Vec3<S>(0, 0, S(angles[f])));
    motion.local.insert(motion.local.end(), p.local.begin(), p.local.end());
  }
  motion.events = {{"hold", motion.start, motion.end()}};
  motion.morph_weights[0] = Matrix<S>::Constant(n, 1, S(.3));
  TemporalOptions options;
  options.solver.active_joints = {1};
  options.acceleration_weight = .002;
  options.max_iterations = 30;
  options.max_step_radians = 1;
  options.relative_tolerance = 1e-9;
  auto out = refine_temporal(motion, FrameConstraintsT<S>{}, options);
  // Independent exact scalar quadratic solution for a commuting SO(3) trajectory.
  Eigen::MatrixXd d2 = Eigen::MatrixXd::Zero(n - 2, n);
  for (int f = 0; f < n - 2; ++f) {
    d2(f, f) = 1;
    d2(f, f + 1) = -2;
    d2(f, f + 2) = 1;
  }
  Eigen::MatrixXd h = Eigen::MatrixXd::Identity(n, n) + options.acceleration_weight /
                                                            std::pow(motion.interval, 4) *
                                                            d2.transpose() * d2;
  const Eigen::MatrixXd interior = h.block(1, 1, n - 2, n - 2);
  Eigen::VectorXd rhs = angles.segment(1, n - 2) - h.block(1, 0, n - 2, 1) * angles[0] -
                        h.block(1, n - 1, n - 2, 1) * angles[n - 1];
  const Eigen::VectorXd exact = interior.ldlt().solve(rhs);
  for (int f = 1; f < n - 1; ++f) {
    const auto v = rotation_log(out.motion.frame(f)[1].rotation);
    check(std::abs(v.z() - exact[f - 1]) < S(2e-5),
          "Coupled optimizer differs from exact scalar solution");
    check(std::abs(v.x()) + std::abs(v.y()) < S(1e-6),
          "Scalar solve introduced off-axis rotations");
  }
  check(out.after.angular_acceleration_rms < out.before.angular_acceleration_rms * .4,
        "Temporal acceleration not reduced");
  check(out.after.objective < out.before.objective, "Temporal objective not reduced");
  check(out.constraints_satisfied, "Empty temporal constraints unsatisfied");
  check(out.motion.morph_weights.at(0) == motion.morph_weights.at(0),
        "Temporal refinement altered morph tracks");
  check(out.motion.events.size() == motion.events.size(), "Temporal refinement altered events");
  for (std::size_t k = 1; k < out.objective_history.size(); ++k)
    check(out.objective_history[k] < out.objective_history[k - 1],
          "Temporal cost did not decrease");
  for (int f : {0, n - 1})
    check(out.motion.frame(f)[1].rotation.coeffs() == motion.frame(f)[1].rotation.coeffs(),
          "Pinned pose changed");
  for (int f = 0; f < n; ++f)
    for (int j = 0; j < 4; ++j) {
      check(out.motion.frame(f)[j].translation == motion.frame(f)[j].translation,
            "Temporal solve changed bone offsets");
      if (j != 1)
        check(out.motion.frame(f)[j].rotation.coeffs() == motion.frame(f)[j].rotation.coeffs(),
              "Inactive joint changed");
    }
  options.fixed_frames = {6};
  auto pin = refine_temporal(motion, FrameConstraintsT<S>{}, options);
  check(pin.motion.frame(6)[1].rotation.coeffs() == motion.frame(6)[1].rotation.coeffs(),
        "Interior pin changed");
  options.fixed_frames = {6, 6};
  rejects([&] { refine_temporal(motion, FrameConstraintsT<S>{}, options); });
  options.fixed_frames.clear();
  options.pose_weight = 0;
  rejects([&] { refine_temporal(motion, FrameConstraintsT<S>{}, options); });
  options.pose_weight = 1;
  rejects([&] { refine_temporal(motion, FrameConstraintsT<S>(2), options); });
  auto bad = motion;
  bad.frame(2)[0].scale.x() = std::numeric_limits<S>::quiet_NaN();
  rejects([&] { refine_temporal(bad, FrameConstraintsT<S>{}, options); });

  // Redundant arm motion with a fixed endpoint and alternating swivel, including
  // noncommuting rotations. Root motion follows the moving contact object.
  auto pose = rest_pose(skeleton);
  pose.local[1].rotation = rotation_exp<S>(Vec3<S>(0, 0, S(.5)));
  pose.local[2].rotation = rotation_exp<S>(Vec3<S>(0, 0, S(-1.1)));
  const Vec3<S> endpoint = joint_positions(pose)[3];
  const Vec3<S> axis = endpoint.normalized();
  motion.local.clear();
  motion.morph_weights.clear();
  SurfaceContactScheduleT<S> schedule;
  schedule.landmarks = {joint_point<S>(3)};
  SurfaceContactT<S> contact;
  contact.begin = motion.start;
  contact.end = motion.start + (n - 1) * motion.interval;
  contact.local_point = endpoint;
  contact.reference.times.clear();
  contact.reference.transforms.clear();
  for (int f = 0; f < n; ++f) {
    auto p = pose;
    const S angle = (f == 0 || f == n - 1) ? 0 : S(f % 2 ? .07 : -.07);
    p.local[1].rotation =
        normalized<S>(rotation_exp<S>(Vec3<S>(angle * axis)) * pose.local[1].rotation);
    p.local[0].translation = Vec3<S>(S(.02 * std::sin(f * .2)), 0, 0);
    motion.local.insert(motion.local.end(), p.local.begin(), p.local.end());
    TransformT<S> object;
    object.translation = p.local[0].translation;
    contact.reference.times.push_back(motion.start + f * motion.interval);
    contact.reference.transforms.push_back(object);
  }
  schedule.contacts = {contact};
  CharacterT<S> character;
  character.skeleton = skeleton;
  options = TemporalOptions{};
  options.solver.active_joints = {1, 2, 3};
  options.max_iterations = 15;
  auto refined = refine_surface_contacts(character, motion, schedule, options);
  check(refined.after.angular_acceleration_rms < refined.before.angular_acceleration_rms * .25,
        "Contact refinement did not reduce swivel jitter");
  check(refined.after.objective < refined.before.objective, "Constrained objective not reduced");
  for (int f = 0; f < n; ++f) {
    check(refined.contacts[f][0].requested_error < S(1.06e-4), "Temporal step damaged contact");
    check(refined.contacts[f][0].velocity_valid == (f > 0), "Moving-frame velocity validity wrong");
    if (f)
      check(refined.contacts[f][0].sliding_speed < S(.0022), "Temporal contact slid");
    check(refined.motion.frame(f)[0].matrix() == motion.frame(f)[0].matrix(),
          "Temporal solve changed root motion");
  }
  // Fades refer to the unmodified input, so repeated iterations cannot drift goals.
  schedule.contacts[0].fade_in = .4;
  schedule.contacts[0].fade_out = .4;
  schedule.contacts[0].local_point.y() += S(.015);
  auto fade = refine_surface_contacts(character, motion, schedule, options);
  check(fade.contacts.front().empty() && fade.contacts.back().empty(),
        "Zero-strength contact retained");
  check(fade.contacts[1][0].requested_error > fade.contacts[1][0].effective_error + S(.005),
        "Faded target diagnostic wrong");
  check(!fade.contacts[1][0].velocity_valid, "Sliding spans an inactive interval");
  auto tasks = surface_constraints(character, motion, schedule);
  check(tasks[1][0].point_targets[0].position ==
            surface_constraints(character, motion, schedule)[1][0].point_targets[0].position,
        "Fade compilation not deterministic");
  schedule.contacts[0].begin = motion.start - 1;
  rejects([&] { refine_surface_contacts(character, motion, schedule, options); });
  schedule.contacts[0] = contact;
  schedule.contacts[0].local_point *= S(10);
  options.max_iterations = 1;
  auto impossible = refine_surface_contacts(character, motion, schedule, options);
  check(!impossible.constraints_satisfied && impossible.contacts[0][0].requested_error > S(1),
        "Unreachable pinned contact concealed");
  check(impossible.motion.frame(0)[1].rotation.coeffs() == motion.frame(0)[1].rotation.coeffs(),
        "Unreachable pinned frame changed");
  JointLimit limit;
  limit.joint = 1;
  limit.max_swing = 0;
  limit.min_twist = limit.max_twist = 0;
  options.solver.limits = {limit};
  rejects([&] { refine_temporal(motion, FrameConstraintsT<S>{}, options); });
}
int main() {
  try {
    run<float>();
    run<double>();
    std::cout << checks << " temporal checks passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
