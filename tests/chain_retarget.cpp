// SPDX-License-Identifier: MPL-2.0
#include <anima/anima.h>
#include <iostream>
using namespace anima;
int checks = 0;
void check(bool b, const char *s) {
  ++checks;
  if (!b)
    throw std::runtime_error(s);
}
template <class F> void rejects(F f) {
  bool bad = false;
  try {
    f();
  } catch (const std::exception &) {
    bad = true;
  }
  check(bad, "Expected rejection");
}
template <class S> std::shared_ptr<const SkeletonT<S>> rig(int n) {
  std::vector<JointT<S>> j(n);
  for (int i = 0; i < n; ++i) {
    j[i].name = "node" + std::to_string(i);
    j[i].parent = i - 1;
    if (i)
      j[i].rest.translation.x() = S(1) / S(n - 1);
  }
  return std::make_shared<const SkeletonT<S>>(j);
}
template <class S> Quat<S> world(const PoseT<S> &p, int j) {
  Quat<S> q = p.local[j].rotation;
  for (int parent = p.skeleton->joints()[j].parent; parent >= 0;
       parent = p.skeleton->joints()[parent].parent)
    q = p.local[parent].rotation * q;
  return q.normalized();
}
template <class S> void run() {
  auto source = rig<S>(2), target = rig<S>(5);
  auto sr = rest_pose(source), tr = rest_pose(target);
  auto c = make_rotation_chain(sr, 0, 1, tr, 0, 4, ChainRotationMode::Twist);
  check(c.source.size() == 2 && c.target.size() == 5, "Endpoint helper builds full chains");
  auto parameters = chain_parameters(tr, c.target);
  check(std::abs(parameters[2] - .5) < 1e-6, "Automatic arc length parameters");
  auto pose = sr;
  pose.local[1].rotation = Quat<S>(Eigen::AngleAxis<S>(S(1.2), Vec3<S>::UnitX()));
  SampledMotionT<S> m;
  m.skeleton = source;
  m.local = pose.local;
  SkeletonMap map;
  map.target_to_source = {0, -1, -1, -1, 1};
  RetargetOptions o;
  o.rotation_chains = {c};
  auto transfer = retarget(m, target, map, o);
  auto out = sample(transfer.motion, 0);
  check(transfer.unmapped_target_joints.empty(), "Distributed helpers are reported as handled");
  for (int j = 0; j < 5; ++j) {
    auto expected = Quat<S>(Eigen::AngleAxis<S>(S(j * .3), Vec3<S>::UnitX()));
    check(world(out, j).angularDistance(expected) < S(2e-5), "Twist distributed over helper nodes");
  }
  auto p0 = joint_positions(tr), p1 = joint_positions(out);
  for (int j = 0; j < 5; ++j)
    check((p0[j] - p1[j]).norm() < S(2e-5), "Axial twist preserves straight chain positions");
  o.rotation_chains[0].target_parameters = {0, .1, .3, .7, 1};
  out = sample(retarget(m, target, map, o).motion, 0);
  check(world(out, 2).angularDistance(Quat<S>(Eigen::AngleAxis<S>(S(.36), Vec3<S>::UnitX()))) <
            S(2e-5),
        "Manual cumulative distribution");
  // Root swing moves the whole chain, while terminal flex stays at the terminal joint.
  pose.local[0].rotation = Quat<S>(Eigen::AngleAxis<S>(S(.4), Vec3<S>::UnitZ()));
  pose.local[1].rotation = Quat<S>(Eigen::AngleAxis<S>(S(.3), Vec3<S>::UnitY())) *
                           Quat<S>(Eigen::AngleAxis<S>(S(1.2), Vec3<S>::UnitX()));
  m.local = pose.local;
  auto baseline = sample(retarget(m, target, map).motion, 0);
  o.rotation_chains = {c};
  out = sample(retarget(m, target, map, o).motion, 0);
  check(world(out, 4).angularDistance(world(baseline, 4)) < S(2e-5), "Terminal flex preserved");
  check(world(out, 0).angularDistance(world(baseline, 0)) < S(2e-5), "Root swing preserved");
  auto expected = world(baseline, 0) * Quat<S>(Eigen::AngleAxis<S>(S(.6), Vec3<S>::UnitX()));
  check(world(out, 2).angularDistance(expected) < S(2e-5),
        "Intermediate helper receives twist without terminal flex");
  // Full rotation interpolation is useful for a spine with a different number of nodes.
  c.mode = ChainRotationMode::Full;
  pose = sr;
  pose.local[1].rotation = Quat<S>(Eigen::AngleAxis<S>(S(.6), Vec3<S>::UnitZ()));
  auto full = transfer_chain_rotations(pose, sr, tr, tr, std::vector<RotationChain>{c});
  check(world(full, 2).angularDistance(Quat<S>(Eigen::AngleAxis<S>(S(.3), Vec3<S>::UnitZ()))) <
            S(2e-5),
        "Full chain interpolation");
  for (std::size_t j = 0; j < full.local.size(); ++j)
    check(full.local[j].translation.isApprox(tr.local[j].translation),
          "Full transfer keeps local translations");
  // Nontrivial target reference axes and source world alignment.
  auto joints = target->joints();
  joints[0].rest.rotation = Quat<S>(Eigen::AngleAxis<S>(S(.5), Vec3<S>::UnitY()));
  auto rotated = std::make_shared<const SkeletonT<S>>(joints);
  auto rr = rest_pose(rotated);
  Eigen::Quaterniond alignment(Eigen::AngleAxisd(.3, Eigen::Vector3d::UnitX()));
  full = transfer_chain_rotations(pose, sr, rr, rr, std::vector<RotationChain>{c}, alignment);
  auto delta = Quat<S>(alignment.cast<S>()) *
               Quat<S>(Eigen::AngleAxis<S>(S(.3), Vec3<S>::UnitZ())) *
               Quat<S>(alignment.cast<S>()).conjugate();
  check(world(full, 2).angularDistance(delta * world(rr, 2)) < S(2e-5),
        "Reference frame and alignment");
  // Nonuniform/reflected affine transforms must not be converted to quaternions.
  // A zero base scale is valid here because only orientation channels are changed.
  auto scaled_sr = sr, scaled_pose = pose, scaled_rr = rr, scaled_base = rr;
  scaled_sr.local[0].scale = Vec3<S>(S(-2), S(.7), S(1.3));
  scaled_sr.local[0].rotation = Quat<S>(Eigen::AngleAxis<S>(S(.2), Vec3<S>::UnitZ()));
  scaled_sr.local[1].rotation = Quat<S>(Eigen::AngleAxis<S>(S(.15), Vec3<S>::UnitY()));
  scaled_pose = scaled_sr;
  scaled_pose.local[0].rotation *= Quat<S>(Eigen::AngleAxis<S>(S(.35), Vec3<S>::UnitY()));
  scaled_pose.local[1].rotation *= Quat<S>(Eigen::AngleAxis<S>(S(.6), Vec3<S>::UnitX()));
  scaled_pose.local[0].scale = Vec3<S>(S(-1.1), S(1.8), S(.9));
  scaled_rr.local[0].scale = Vec3<S>(S(1.5), S(.6), S(-.8));
  scaled_rr.local[1].rotation = Quat<S>(Eigen::AngleAxis<S>(S(.4), Vec3<S>::UnitZ()));
  scaled_base = scaled_rr;
  scaled_base.local[2].scale = Vec3<S>(S(.8), S(-1.2), S(1.4));
  scaled_base.local[4].scale.setZero();
  auto scaled_chain = make_rotation_chain(scaled_sr, 0, 1, scaled_rr, 0, 4);
  scaled_chain.source_parameters = {0, 1};
  scaled_chain.target_parameters = {0, .25, .5, .75, 1};
  auto scaled_out = transfer_chain_rotations(scaled_pose, scaled_sr, scaled_base, scaled_rr,
                                             std::vector<RotationChain>{scaled_chain}, alignment);
  const Quat<S> align = alignment.cast<S>();
  const Quat<S> d0 = (align * world(scaled_pose, 0) * world(scaled_sr, 0).conjugate() *
                       align.conjugate()).normalized();
  const Quat<S> d1 = (align * world(scaled_pose, 1) * world(scaled_sr, 1).conjugate() *
                       align.conjugate()).normalized();
  for (int j = 0; j < 5; ++j) {
    const Quat<S> want = d0.slerp(S(j) / S(4), d1) * world(scaled_rr, j);
    check(world(scaled_out, j).angularDistance(want) < S(3e-5),
          "Scaled chain uses channel orientations");
    check(scaled_out.local[j].scale == scaled_base.local[j].scale,
          "Chain keeps signed and zero base scale channels");
    check(scaled_out.local[j].translation == scaled_base.local[j].translation,
          "Scaled chain keeps local translations");
  }
  auto lengths = tr;
  lengths.local[0].scale = Vec3<S>(S(-2), S(.7), S(1.3));
  lengths.local[1].scale = Vec3<S>(S(3), S(1), S(1));
  const auto scaled_parameters = chain_parameters(lengths, c.target);
  check(std::abs(scaled_parameters[1] - .1) < 1e-6 &&
            std::abs(scaled_parameters[2] - .4) < 1e-6 &&
            std::abs(scaled_parameters[3] - .7) < 1e-6,
        "Chain parameters use affine reference lengths");
  auto twist_sr = sr, twist_tr = rr;
  twist_sr.local[0].scale = Vec3<S>(S(-2), S(.7), S(1.3));
  twist_sr.local[0].rotation = Quat<S>(Eigen::AngleAxis<S>(S(.2), Vec3<S>::UnitZ()));
  twist_tr.local[0].scale = Vec3<S>(S(-1.5), S(.6), S(.8));
  auto twist_pose = twist_sr, twist_base = twist_tr;
  const Vec3<S> negative_x = -Vec3<S>::UnitX();
  twist_pose.local[1].rotation = Quat<S>(Eigen::AngleAxis<S>(S(1.2), negative_x));
  twist_pose.local[0].scale = Vec3<S>(S(-1.1), S(1.8), S(.9));
  twist_base.local[0].rotation =
      Quat<S>(Eigen::AngleAxis<S>(S(.3), Vec3<S>::UnitZ())) * twist_tr.local[0].rotation;
  twist_base.local[2].scale = Vec3<S>(S(.8), S(-1.2), S(1.4));
  twist_base.local[4].rotation = Quat<S>(Eigen::AngleAxis<S>(S(1.2), negative_x));
  twist_base.local[4].scale.setZero();
  auto twist_chain = make_rotation_chain(twist_sr, 0, 1, twist_tr, 0, 4,
                                         ChainRotationMode::Twist);
  auto twist_out = transfer_chain_rotations(twist_pose, twist_sr, twist_base, twist_tr,
                                            std::vector<RotationChain>{twist_chain});
  for (int j = 0; j < 5; ++j) {
    const Quat<S> want = world(twist_base, 0) *
                         Quat<S>(Eigen::AngleAxis<S>(S(j * .3), negative_x));
    check(world(twist_out, j).angularDistance(want) < S(3e-5),
          "Reflected twist uses geometric axes and channel orientations");
    check(twist_out.local[j].scale == twist_base.local[j].scale,
          "Twist transfer keeps signed and zero base scales");
  }
  // A continuous clip crosses the principal-angle boundary without helper flips.
  c.mode = ChainRotationMode::Twist;
  o.rotation_chains = {c};
  m.local.clear();
  for (int f = 0; f < 17; ++f) {
    auto p = sr;
    p.local[1].rotation = Quat<S>(Eigen::AngleAxis<S>(S(f * .25), Vec3<S>::UnitX()));
    m.local.insert(m.local.end(), p.local.begin(), p.local.end());
  }
  auto continuous = retarget(m, target, map, o).motion;
  for (int f = 0; f < 17; ++f)
    check(world(sample(continuous, f * m.interval), 2)
                  .angularDistance(Quat<S>(Eigen::AngleAxis<S>(S(f * .125), Vec3<S>::UnitX()))) <
              S(2e-5),
          "Continuous twist crosses pi");
  auto zero = target->joints();
  zero[2].rest.translation.setZero();
  auto z = rest_pose(std::make_shared<const SkeletonT<S>>(zero));
  auto zp = chain_parameters(z, c.target);
  check(zp == std::vector<double>({0, .25, .5, .75, 1}),
        "Zero-length helper uses uniform parameters");
  auto bad = c;
  bad.target_parameters = {0, .1, .1, .5, 1};
  rejects([&] { transfer_chain_rotations(pose, sr, tr, tr, std::vector<RotationChain>{bad}); });
  rejects([&] { transfer_chain_rotations(pose, sr, tr, tr, std::vector<RotationChain>{c, c}); });
  bad = c;
  bad.target = {1, 0};
  rejects([&] { transfer_chain_rotations(pose, sr, tr, tr, std::vector<RotationChain>{bad}); });
  auto bent = tr;
  bent.local[2].translation.y() += S(.1);
  rejects([&] { transfer_chain_rotations(pose, sr, bent, bent, std::vector<RotationChain>{c}); });
  pose = sr;
  pose.local[1].rotation = Quat<S>(Eigen::AngleAxis<S>(S(std::acos(-1.)), Vec3<S>::UnitY()));
  rejects([&] { transfer_chain_rotations(pose, sr, tr, tr, std::vector<RotationChain>{c}); });
  auto missing = map;
  missing.target_to_source[4] = -1;
  rejects([&] { retarget(m, target, missing, o); });
}
int main() {
  try {
    run<float>();
    run<double>();
    std::cout << checks << " chain transfer checks passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
