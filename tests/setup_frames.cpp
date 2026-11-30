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
  bool b = false;
  try {
    f();
  } catch (const std::exception &) {
    b = true;
  }
  check(b, "Invalid frame accepted");
}
template <class S> void run() {
  using V = Vec3<S>;
  using Q = Quat<S>;
  TransformT<S> f;
  f.translation = V(2, 3, 4);
  f.rotation = Q(Eigen::AngleAxis<S>(S(.8), V::UnitY()));
  f.scale = V(2, 3, 4);
  V p(S(.2), S(.4), S(.7));
  auto m = f.matrix();
  check(point_to_local(m, point_to_world(m, p)).isApprox(p, S(1e-5)), "Affine point roundtrip");
  check(direction_to_local(m, direction_to_world(m, p)).isApprox(p, S(1e-5)),
        "Affine vector roundtrip");
  check((point_to_world(m, p) - direction_to_world(m, p)).isApprox(f.translation, S(1e-5)),
        "Vector translation");
  m(0, 0) = m(1, 0) = m(2, 0) = 0;
  const V collapsed = V::UnitX();
  check(direction_to_world(m, collapsed).isZero() &&
            point_to_world(m, collapsed).isApprox(f.translation),
        "Forward maps of singular affine frames");
  rejects([&] { direction_to_local(m, p); });
  rejects([&] { point_to_local(m, p); });
  ReferenceFrameT<S> ref;
  f.scale.setOnes();
  ref.transforms = {f};
  IKTargetT<S> t;
  t.joint = 1;
  t.position = p;
  t.orientation = Q(Eigen::AngleAxis<S>(S(.4), V::UnitX()));
  t.position_weight = S(3);
  t.orientation_weight = S(2);
  auto local = target_to_local(t, ref, .4);
  auto world = target_to_world(local, ref, .4);
  check(world.position->isApprox(p, S(1e-5)), "Target position roundtrip");
  check(world.orientation->angularDistance(*t.orientation) < S(1e-5),
        "Target orientation roundtrip");
  check(world.position_weight == 3 && world.orientation_weight == 2, "Weights changed");
  t.position.reset();
  check(!target_to_world(t, ref, 0).position, "Absent position created");
  t.position_weight = 0;
  check(target_to_world(t, ref, 0).position_weight == 0, "Unused position weight changed");
  auto position_only = world;
  position_only.orientation.reset();
  position_only.orientation_weight = 0;
  check(target_to_local(position_only, ref, 0).orientation_weight == 0,
        "Unused orientation weight changed");
  t.orientation.reset();
  rejects([&] { target_to_world(t, ref, 0); });
  std::vector<JointT<S>> js(2);
  js[0].name = "root";
  js[1].name = "tip";
  js[1].parent = 0;
  js[1].rest.translation = V(1, 0, 0);
  auto sk = std::make_shared<const SkeletonT<S>>(js);
  auto pose = rest_pose(sk);
  pose.local[0] = f;
  auto a = capture_attachment(pose, 1, .4, 0, 1, ref, true);
  check(a.local_target.position->isApprox(V(1, 0, 0), S(1e-5)), "Attachment offset");
  check(a.local_target.orientation->angularDistance(Q::Identity()) < S(1e-5),
        "Attachment rotation");
  auto captured = capture_target(pose, 1, true);
  ReferenceFrameT<S> moving;
  moving.times = {0, 1};
  moving.transforms = {f, f};
  moving.transforms[1].translation += V(1, 2, 3);
  auto b = reframe_attachment(a, moving, .4);
  auto w = target_to_world(b.local_target, b.reference, .4);
  check(w.position->isApprox(*captured.position, S(1e-5)), "Reference swap jumps");
  check(w.orientation->angularDistance(*captured.orientation) < S(1e-5), "Reference swap rotates");
  auto later = target_to_world(b.local_target, b.reference, .8);
  check((*later.position - *w.position).isApprox(V(S(.4), S(.8), S(1.2)), S(1e-5)),
        "Moving attachment lost motion");
  ContactScheduleT<S> schedule;
  schedule.skeleton = sk;
  schedule.start = 0;
  schedule.end = 1;
  schedule.attachments = {b};
  auto evaluated = contact_targets(pose, schedule, .4);
  check(evaluated.requested[0].position->isApprox(*w.position, S(1e-5)),
        "Schedule convention differs");
  CharacterT<S> c;
  c.skeleton = sk;
  SurfaceLandmarkT<S> point = joint_point<S>(1, V(S(.2), 0, 0));
  auto surface = capture_surface_contact(c, pose, point, 2, .4, 0, 1, moving);
  auto r = sample(moving, .4);
  V actual = r.translation + r.rotation * surface.local_point;
  check(actual.isApprox(skin_point(pose, std::get<SkinPointT<S>>(point)), S(1e-5)),
        "Surface capture convention");
  check(surface.correspondence == 2, "Surface index changed");
  rejects([&] { capture_attachment(pose, 1, 0, 1, 0); });
  pose.local[0].scale = V(1, 2, 1);
  auto scaled = pose;
  scaled.local[0].scale = V(2, 3, 4);
  Mat4<S> prop_world = Mat4<S>::Identity();
  prop_world(0, 1) = S(.7);
  prop_world(0, 3) = S(7);
  const auto mount = capture_affine_attachment(scaled, 1, prop_world);
  check(prop_placement(scaled, mount).isApprox(prop_world, S(1e-5)),
        "Affine prop capture changed the placement");
  scaled.local[0].scale = V(-2, 1, 0);
  check(
      prop_placement(scaled, mount).isApprox(forward_kinematics(scaled)[1] * mount.local, S(1e-5)),
      "Affine prop did not inherit animated signed scale");
  check(capture_target(pose, 1).position->isApprox(joint_positions(pose)[1], S(1e-5)),
        "Scaled target capture changed the affine position");
  ref.transforms[0].scale = V(2, 2, 2);
  rejects([&] { target_to_local(captured, ref, 0); });
}
int main() {
  try {
    run<float>();
    run<double>();
    std::cout << checks << " coordinate and attachment checks passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
