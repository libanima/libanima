// SPDX-License-Identifier: MPL-2.0
#include <anima/ik.h>
#include <anima/kinematics.h>
#include <anima/rotations.h>
#include <iostream>
using namespace anima;
void require(bool b, const char *m) {
  if (!b)
    throw std::runtime_error(m);
}
template <class S> void run() {
  JointT<S> a, b, c;
  a.name = "root";
  b.name = "middle";
  c.name = "tip";
  b.parent = 0;
  b.rest.translation = {1, 0, 0};
  c.parent = 1;
  c.rest.translation = {1, 0, 0};
  auto skeleton = std::make_shared<const SkeletonT<S>>(std::vector<JointT<S>>{a, b, c});
  auto pose = rest_pose(skeleton);
  pose.local[1].rotation = Eigen::AngleAxis<S>(S(.3), Vec3<S>::UnitZ());
  std::vector<IKTargetT<S>> targets{{2, Vec3<S>(S(1.4), S(.8), 0), {}}};
  for (auto method :
       {IKMethod::DampedLeastSquares, IKMethod::CCD, IKMethod::FABRIK, IKMethod::TwoBone}) {
    IKOptions o;
    o.method = method;
    if (method != IKMethod::DampedLeastSquares)
      o.chain = {0, 1, 2};
    auto plain = solve_ik(pose, targets, o);
    require(plain.trace.empty(), "Trace enabled by default");
    o.record_trace = true;
    auto traced = solve_ik(pose, targets, o);
    require(traced.trace.size() >= 2 && traced.trace.front().iteration == 0 &&
                traced.trace.back().final,
            "Trace endpoints");
    require(traced.status == plain.status && traced.iterations == plain.iterations,
            "Tracing altered termination");
    for (size_t j = 0; j < pose.local.size(); ++j) {
      require(traced.pose.local[j].matrix().isApprox(plain.pose.local[j].matrix(), S(1e-7)),
              "Tracing altered pose");
      require(traced.trace.back().pose.local[j].matrix().isApprox(traced.pose.local[j].matrix(),
                                                                  S(1e-7)),
              "Final trace differs from result");
    }
    for (const auto &step : traced.trace) {
      S error = (joint_positions(step.pose)[2] - *targets[0].position).norm();
      require(std::abs(error - step.position_residuals[0]) < S(1e-5),
              "Trace residual not measured at stored pose");
    }
    o.max_iterations = 0;
    auto stopped = solve_ik(pose, targets, o);
    require(stopped.trace.size() == 2 && stopped.status != SolverStatus::Converged,
            "Zero-iteration trace");
  }
}
int main() {
  try {
    run<float>();
    run<double>();
    std::cout << "IK traces passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
