// SPDX-License-Identifier: MPL-2.0
#include <anima/kinematics.h>
#include <anima/reference_cases.h>
namespace anima {
namespace {
template <class S> std::shared_ptr<const SkeletonT<S>> rig(S first = S(1), S second = S(1)) {
  JointT<S> a, b, c;
  a.name = "root";
  b.name = "middle";
  c.name = "tip";
  b.parent = 0;
  b.rest.translation = {first, 0, 0};
  c.parent = 1;
  c.rest.translation = {second, 0, 0};
  return std::make_shared<const SkeletonT<S>>(std::vector<JointT<S>>{a, b, c});
}
} // namespace
template <class S> std::vector<IKReferenceCaseT<S>> ik_reference_cases() {
  IKReferenceCaseT<S> bent;
  bent.name = "reachable";
  bent.description = "Bent two-link chain reaching an interior target.";
  bent.request.initial = rest_pose(rig<S>());
  bent.request.initial.local[1].rotation = Eigen::AngleAxis<S>(S(.3), Vec3<S>::UnitZ());
  bent.request.targets = {{2, Vec3<S>(S(1.4), S(.8), 0), {}}};
  bent.request.options.max_iterations = 200;
  bent.request.options.position_tolerance = 1e-4;
  bent.methods = {IKMethod::DampedLeastSquares, IKMethod::CCD, IKMethod::FABRIK, IKMethod::TwoBone};
  std::vector<IKReferenceCaseT<S>> out{bent};
  auto straight = bent;
  straight.name = "straight-start";
  straight.description = "Straight initial chain with an off-axis target.";
  straight.request.initial = rest_pose(rig<S>());
  out.push_back(straight);
  auto unreachable = bent;
  unreachable.name = "outside-reach";
  unreachable.description =
      "Target at distance three from a chain of total length two; error is at least one.";
  unreachable.request.targets[0].position = Vec3<S>(3, 0, 0);
  unreachable.expected_reachable = false;
  unreachable.minimum_max_error = 1;
  out.push_back(unreachable);
  auto conflict = bent;
  conflict.name = "conflicting-targets";
  conflict.description =
      "One tip has two targets 1.2 metres apart; the largest residual is at least 0.6.";
  conflict.request.targets = {{2, Vec3<S>(S(1.4), S(.6), 0), {}},
                              {2, Vec3<S>(S(1.4), S(-.6), 0), {}}};
  conflict.methods = {IKMethod::DampedLeastSquares};
  conflict.expected_reachable = false;
  conflict.minimum_max_error = S(.6);
  out.push_back(conflict);
  return out;
}
template <class S> RetargetRequestT<S> retarget_reference_case() {
  RetargetRequestT<S> r;
  r.source = rest_pose(rig<S>());
  r.target = rig<S>(S(.7), S(1.3));
  r.source.local[0].rotation = Eigen::AngleAxis<S>(S(.4), Vec3<S>::UnitY());
  r.source.local[1].rotation = Eigen::AngleAxis<S>(S(.6), Vec3<S>::UnitZ());
  r.mapping = map_by_name(*r.source.skeleton, *r.target);
  return r;
}
template <class S> ContactRefinementRequestT<S> contact_reference_case() {
  ContactRefinementRequestT<S> r;
  auto pose = rest_pose(rig<S>());
  pose.local[1].rotation = Eigen::AngleAxis<S>(S(.6), Vec3<S>::UnitZ());
  r.motion.skeleton = pose.skeleton;
  r.motion.interval = 1. / 30;
  r.options.solver.active_joints = {0, 1};
  IKPriorityT<S> level;
  level.targets = {{2, joint_positions(pose)[2], {}}};
  for (int f = 0; f < 5; ++f) {
    r.motion.local.insert(r.motion.local.end(), pose.local.begin(), pose.local.end());
    r.constraints.push_back({level});
  }
  return r;
}
#define I(S)                                                                                       \
  template std::vector<IKReferenceCaseT<S>> ik_reference_cases();                                  \
  template RetargetRequestT<S> retarget_reference_case();                                          \
  template ContactRefinementRequestT<S> contact_reference_case();
I(float) I(double)
#undef I
} // namespace anima
