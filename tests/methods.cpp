// SPDX-License-Identifier: MPL-2.0
#include <anima/kinematics.h>
#include <anima/methods.h>
#include <anima/rotations.h>
#include <iostream>
using namespace anima;
void require(bool b, const char *m) {
  if (!b)
    throw std::runtime_error(m);
}
template <class F> void rejects(F f) {
  bool yes = false;
  try {
    f();
  } catch (const std::invalid_argument &) {
    yes = true;
  }
  require(yes, "Expected rejection");
}
template <class S> void run() {
  JointT<S> a, b;
  b.parent = 0;
  b.rest.translation = {1, 0, 0};
  a.name = "root";
  b.name = "tip";
  auto skeleton = std::make_shared<const SkeletonT<S>>(std::vector<JointT<S>>{a, b});
  auto pose = rest_pose(skeleton);
  IKRequestT<S> r;
  r.initial = pose;
  r.targets = {{1, Vec3<S>(.8, .6, 0), {}}};
  r.options.position_tolerance = 1e-4;
  auto builtin = make_ik_method<S>(IKMethod::DampedLeastSquares);
  auto out = builtin(r);
  require(out.result.position_residuals[0] < S(1e-4), "Builtin adapter");
  bool called = false;
  IKMethodAdapterT<S> custom({"Custom damped IK", "Example wrapper", "", "", {"position"}},
                             [&](const IKRequestT<S> &request) {
                               called = true;
                               auto o = request.options;
                               o.damping = .02;
                               return solve_ik(request.initial, request.targets, o);
                             });
  auto c = custom(r);
  require(called && c.method.name == "Custom damped IK", "Custom dispatch identity");
  r.targets[0].orientation = Quat<S>::Identity();
  called = false;
  rejects([&] { custom(r); });
  require(!called, "Unsupported request called algorithm");
  r.targets[0].orientation.reset();
  IKMethodAdapterT<S> bad({"Bad report", "", "", "", {"position"}}, [](const IKRequestT<S> &r) {
    IKResultT<S> out;
    out.pose = r.initial;
    out.status = SolverStatus::Converged;
    return out;
  });
  rejects([&] { bad(r); });
  RetargetRequestT<S> ret;
  ret.source = pose;
  ret.target = skeleton;
  ret.mapping = map_by_name(*skeleton, *skeleton);
  auto target = make_retarget_method<S>()(ret);
  require(compatible(*target.result.pose.skeleton, *skeleton), "Retarget adapter");
  ContactRefinementRequestT<S> temporal;
  temporal.motion.skeleton = skeleton;
  temporal.motion.interval = .1;
  for (int f = 0; f < 3; ++f)
    for (auto t : pose.local)
      temporal.motion.local.push_back(t);
  auto result = make_contact_refinement_method<S>()(temporal);
  require(result.result.motion.frames() == 3, "Temporal adapter");
  ContactRefinementAdapterT<S> changed({"Bad timeline", "", "", "", {"temporal", "fixed_frames"}},
                                       [](const ContactRefinementRequestT<S> &r) {
                                         TemporalResultT<S> out;
                                         out.motion = r.motion;
                                         out.motion.interval *= 2;
                                         return out;
                                       });
  rejects([&] { changed(temporal); });
  // Scale capability is checked before custom dispatch; built-ins use the same
  // affine geometry and rotation-channel conventions as the direct solvers.
  r.initial.local[0].scale = Vec3<S>(-2, 1, .5);
  auto desired = r.initial;
  desired.local[0].rotation = Quat<S>(Eigen::AngleAxis<S>(S(.2), Vec3<S>::UnitZ()));
  r.targets = {{1, Vec3<S>(forward_kinematics(desired)[1].template block<3, 1>(0, 3)),
                forward_rotations(desired)[1]}};
  r.options.orientation_tolerance = 1e-4;
  auto scaled = builtin(r);
  require(scaled.result.position_residuals[0] < S(1e-4) &&
              scaled.result.orientation_residuals[0] < S(1e-4), "Scaled adapter residuals");
  r.targets[0].orientation.reset();
  called = false;
  rejects([&] { custom(r); });
  require(!called, "Scale-unsupported request called custom algorithm");
  rejects([&] { make_ik_method<S>(IKMethod::CCD)(r); });
  ret.source = r.initial;
  auto scaled_target = make_retarget_method<S>()(ret);
  require(scaled_target.result.pose.local[0].scale.isApprox(r.initial.local[0].scale),
          "Retarget adapter lost scale");
  for (size_t f = 0; f < temporal.motion.frames(); ++f)
    temporal.motion.frame(f)[0].scale = Vec3<S>(S(1.1 + .1 * f), 1, 1);
  auto scaled_time = make_contact_refinement_method<S>()(temporal);
  for (size_t f = 0; f < temporal.motion.frames(); ++f)
    require(scaled_time.result.motion.frame(f)[0].scale.isApprox(temporal.motion.frame(f)[0].scale),
            "Refinement adapter lost animated scale");
}
int main() {
  try {
    run<float>();
    run<double>();
    std::cout << "Method adapters passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
