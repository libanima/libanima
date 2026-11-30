// SPDX-License-Identifier: MPL-2.0
#include <anima/anima.h>
#include <iostream>
using namespace anima;
void check(bool b, const char *m) {
  if (!b)
    throw std::runtime_error(m);
}
template <class S> void run() {
  std::vector<JointT<S>> js(2);
  js[0].name = "root";
  js[1].name = "tip";
  js[1].parent = 0;
  js[1].rest.translation = Vec3<S>(0, 1, 0);
  SampledMotionT<S> m;
  m.skeleton = std::make_shared<const SkeletonT<S>>(js);
  m.interval = .1;
  auto p = rest_pose(m.skeleton);
  for (int f = 0; f < 3; ++f)
    m.local.insert(m.local.end(), p.local.begin(), p.local.end());
  MotionFitOptions o;
  PoseVariables variables;
  variables.rotations = {0};
  o.solver.variables = variables;
  MotionObservationsT<S> obs;
  for (int f = 0; f < 3; ++f)
    obs.positions.push_back(joint_position_observation<S>(f, 1, Vec3<S>(0, 1, 0)));
  auto report = motion_observability(m, obs, o);
  for (const auto &r : report)
    check(r.rank == 2 && r.nullity == 1 && r.movable_dofs == 3, "missing twist not identified");
  for (int f = 0; f < 3; ++f) {
    OrientationObservationT<S> v;
    v.frame = f;
    v.joint = 0;
    obs.orientations.push_back(v);
  }
  report = motion_observability(m, obs, o);
  for (const auto &r : report)
    check(r.rank == 3 && r.nullity == 0, "orientation did not resolve twist");
  for (auto &v : obs.orientations)
    v.confidence = 0;
  report = motion_observability(m, obs, o);
  check(report[0].nullity == 1, "zero confidence counted as evidence");
  o.pin_endpoints = true;
  report = motion_observability(m, {}, o);
  check(report[0].prescribed_frame && report[0].nullity == 3,
        "prior/fixed frame misreported as observation");
  ContactTargetsT<S> t;
  IKTargetT<S> a;
  a.joint = 1;
  a.position = Vec3<S>(0, 1, 0);
  auto b = a;
  b.position->x() = 1;
  t.effective = {a, b, a};
  t.indices = {2, 5, 9};
  t.conflicts = {{2, 5, 1, 1, 0}, {5, 9, 1, 1, 0}};
  auto rejected = resolve_contact_conflicts(t);
  check(!rejected.accepted && rejected.targets.empty(), "conflict silently accepted");
  auto first = resolve_contact_conflicts(t, ContactConflictPolicy::KeepFirst);
  check(first.retained_attachments == std::vector<size_t>({2, 9}) &&
            first.omitted_attachments == std::vector<size_t>({5}),
        "explicit first policy");
  auto last = resolve_contact_conflicts(t, ContactConflictPolicy::KeepLast);
  check(last.retained_attachments == std::vector<size_t>({2, 9}), "explicit last policy");
  t.effective.pop_back();
  t.indices.pop_back();
  t.conflicts.pop_back();
  last = resolve_contact_conflicts(t, ContactConflictPolicy::KeepLast);
  check(last.retained_attachments == std::vector<size_t>({5}) &&
            last.omitted_attachments == std::vector<size_t>({2}),
        "last policy retained wrong request");
}
int main() {
  try {
    run<float>();
    run<double>();
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
  std::cout << "Workflow diagnostics checks passed\n";
}
