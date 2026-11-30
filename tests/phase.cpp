// SPDX-License-Identifier: MPL-2.0
// See LICENSE in the libanima source distribution.
#include <anima/anima.h>
#include <iostream>
using namespace anima;
int checks = 0;
void check(bool b, const char *message) {
  ++checks;
  if (!b)
    throw std::runtime_error(message);
}
template <class F> void rejects(F f) {
  bool bad = false;
  try {
    f();
  } catch (const std::invalid_argument &) {
    bad = true;
  }
  check(bad, "Invalid phase request accepted");
}
template <class S> void run() {
  PhaseChannelT<S> c{S(.9), S(2), S(1.5), S(.3)};
  auto advanced = advance_phase(c, .2);
  check(std::abs(advanced.phase - S(.2)) < S(1e-6), "Phase wrap");
  check(std::abs(phase_embedding(c).norm() - S(2)) < S(1e-6), "Phase amplitude");
  check(std::abs(phase_signal(c, .2) - (S(2) * std::sin(S(6.283185307) * S(.2)) + S(.3))) < S(2e-6),
        "Latent signal");
  auto d = c;
  d.phase = S(.1);
  check(std::min(interpolate_phase(c, d, S(.5)).phase,
                 S(1) - interpolate_phase(c, d, S(.5)).phase) < S(1e-6),
        "Circular seam");
  d.phase = S(.8);
  check(std::abs(interpolate_phase(c, d, S(.5), true).phase - S(.35)) < S(1e-6),
        "Forward-cycle interpolation");
  d.amplitude = -1;
  rejects([&] { phase_embedding(d); });
  rejects([&] { advance_phase(c, std::numeric_limits<double>::infinity()); });
  PhaseInbetweenStateT<S> state;
  state.time = 2;
  state.frame.bones.resize(22);
  state.frame.velocities.resize(22, Vec3<S>::Zero());
  for (int j = 0; j < 22; ++j)
    state.frame.bones[j].translation = Vec3<S>(S(.02 * j), S(1), 0);
  for (int i = 0; i < 61; ++i)
    for (int k = 0; k < 5; ++k)
      state.phases[i][k] = {S(.2), S(1), S(1), S(0)};
  PhaseTargetT<S> target{3, state.frame};
  target.frame.root.transform.translation.x() = S(2);
  auto x = phase_inbetween_features(state, target);
  check(x.size() == 784, "Feature size");
  check(std::abs(x[0] + S(2)) < S(1e-6) && std::abs(x[6] - S(2)) < S(1e-6),
        "Target-relative trajectory and time");
  check(std::abs(x[91 + 1] - S(1)) < S(1e-6), "Bone input position");
  check(std::abs(x[654] - std::sin(S(6.283185307) * S(.2))) < S(1e-6), "Phase gating order");
  // Rigid translation/yaw covariance of all world-space input groups.
  auto moved = state;
  auto goal = target;
  Quat<S> q(Eigen::AngleAxis<S>(S(.7), Vec3<S>::UnitY()));
  Vec3<S> offset(S(3), 0, S(-4));
  auto move_root = [&](PhaseRootT<S> &r) {
    r.transform.translation = q * r.transform.translation + offset;
    r.transform.rotation = q * r.transform.rotation;
    r.velocity = q * r.velocity;
  };
  auto move_frame = [&](PhaseFrameT<S> &f) {
    move_root(f.root);
    for (int j = 0; j < 22; ++j) {
      f.bones[j].translation = q * f.bones[j].translation + offset;
      f.bones[j].rotation = q * f.bones[j].rotation;
      f.velocities[j] = q * f.velocities[j];
    }
  };
  move_frame(moved.frame);
  move_frame(goal.frame);
  for (auto &r : moved.trajectory)
    move_root(r);
  auto xm = phase_inbetween_features(moved, goal);
  for (int i = 0; i < 784; ++i)
    check(std::abs(x[i] - xm[i]) < S(2e-6), "World-frame invariance");
  // Analytic constant-pose decoder fixture, not a trained-model validation.
  std::vector<S> y(757, 0);
  std::size_t n = 0;
  auto root = [&]() {
    y[n + 3] = 1;
    n += 6;
  };
  root();
  root();
  for (int k = 0; k < 12; ++k)
    root();
  for (int j = 0; j < 22; ++j) {
    y[n] = S(.02 * j);
    y[n + 1] = 1;
    y[n + 5] = 1;
    y[n + 7] = 1;
    n += 12;
  }
  for (int j = 0; j < 22; ++j) {
    y[n + 5] = 1;
    y[n + 7] = 1;
    n += 12;
  }
  for (int k = 0; k < 5; ++k)
    y[n++] = S(.25);
  for (int k = 0; k < 35; ++k) {
    y[n + 1] = 1;
    y[n + 2] = 1;
    y[n + 3] = 1;
    n += 4;
  }
  check(n == 757, "Output layout");
  auto decoded = decode_phase_inbetween(state, target, y, S(0));
  check((decoded.frame.bones[0].translation - Vec3<S>(0, 1, 0)).norm() < S(1e-6),
        "Decoder posture");
  check(std::abs(decoded.contacts[30][0] - S(.0625)) < S(1e-6), "Contact smoothstep");
  check(std::abs(decoded.phases[30][0].phase - S(7. / 60.)) < S(1e-6),
        "Frequency integration and phase stabilization");
  check(decoded.frame.bones[0].rotation.angularDistance(Quat<S>::Identity()) < S(1e-6),
        "Forward/up reconstruction");
  auto midway = decode_phase_inbetween(state, target, y, S(.5));
  check(std::abs(midway.frame.root.transform.translation.x() - S(.5)) < S(1e-6),
        "Squared bidirectional blend");
  auto invalid = y;
  invalid.pop_back();
  rejects([&] { decode_phase_inbetween(state, target, invalid, S(0)); });
  invalid = y;
  invalid[10] = std::numeric_limits<S>::quiet_NaN();
  rejects([&] { decode_phase_inbetween(state, target, invalid, S(0)); });
  std::vector<JointT<S>> joints(22);
  for (int j = 0; j < 22; ++j) {
    joints[j].name = phase_bone_names()[j];
    joints[j].parent = j ? 0 : -1;
    joints[j].rest.translation = Vec3<S>(S(.02 * j), j ? 0 : 1, 0);
  }
  std::shared_ptr<const SkeletonT<S>> skeleton = std::make_shared<const SkeletonT<S>>(joints);
  auto pose = phase_pose(state.frame, skeleton);
  auto global = joint_positions(pose);
  for (int j = 0; j < 22; ++j)
    check((global[j] - state.frame.bones[j].translation).norm() < S(1e-6), "World to local pose");
  int calls = 0;
  PhasePredictorT<S> predictor = [&](const std::vector<S> &input) {
    ++calls;
    check(input.size() == 784, "Predictor input");
    return y;
  };
  PhaseGuideT<S> guide = [](double) { return std::array<PhaseRootT<S>, 7>{}; };
  target.time = state.time + 3. / 30.;
  auto generated = inbetween_phases(state, target, skeleton, guide, predictor);
  check(calls == 3 && generated.motion.frames() == 4, "Autoregressive step count");
  const auto final = phase_pose(target.frame, skeleton);
  for (int j = 0; j < 22; ++j) {
    check((generated.motion.frame(0)[j].matrix() - pose.local[j].matrix()).norm() == 0,
          "Exact initial pose");
    check((generated.motion.frame(3)[j].matrix() - final.local[j].matrix()).norm() == 0,
          "Exact final pose");
  }
  check(std::abs(generated.state.time - target.time) < 1e-10, "Final time");
  target.time += .001;
  rejects([&] { inbetween_phases(state, target, skeleton, guide, predictor); });
  auto bad = state;
  bad.frame.bones.pop_back();
  rejects([&] { phase_inbetween_features(bad, target); });
  bad = state;
  bad.contacts[0][0] = S(2);
  rejects([&] { phase_inbetween_features(bad, target); });
  PhaseInbetweenOptions options;
  options.phase_stability = 2;
  rejects([&] { decode_phase_inbetween(state, target, y, S(0), options); });
}
int main() {
  try {
    run<float>();
    run<double>();
    std::cout << checks << " phase checks passed\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
