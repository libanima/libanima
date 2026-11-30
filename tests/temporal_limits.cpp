// SPDX-License-Identifier: MPL-2.0
#include <anima/anima.h>
#include <iostream>
using namespace anima;
void check(bool b, const char *m) {
  if (!b)
    throw std::runtime_error(m);
}
template <class S> void run() {
  std::vector<JointT<S>> js(1);
  js[0].name = "root";
  SampledMotionT<S> m;
  m.skeleton = std::make_shared<const SkeletonT<S>>(js);
  m.interval = .1;
  for (int f = 0; f < 9; ++f) {
    auto p = rest_pose(m.skeleton);
    p.local[0].translation.x() = f == 4 ? S(.3) : S(0);
    p.local[0].rotation = rotation_exp<S>(Vec3<S>(0, 0, f == 4 ? S(.4) : S(0)));
    m.local.push_back(p.local[0]);
  }
  WholeBodyTemporalOptions o;
  o.max_iterations = 100;
  o.derivative_limits = {{0, TemporalDerivativeSpace::WorldPosition, 1, .3, 1e-4},
                         {0, TemporalDerivativeSpace::WorldPosition, 2, 2., 1e-4},
                         {0, TemporalDerivativeSpace::LocalRotation, 1, .5, 1e-4},
                         {0, TemporalDerivativeSpace::LocalRotation, 2, 3., 1e-4}};
  const auto measured = measure_temporal_limits(m, o.derivative_limits);
  const double expected[] = {3, 60, 4, 80};
  for (std::size_t i = 0; i < measured.size(); ++i)
    check(!measured[i].satisfied && std::abs(measured[i].peak - expected[i]) < 1e-4,
          "Measured derivative differs from known impulse");
  auto out = refine_whole_body(m, {}, o);
  check(out.derivative_limits_satisfied && out.constraints_satisfied,
        "feasible derivative bounds not reached");
  for (const auto &r : out.derivative_reports)
    check(r.satisfied && r.peak <= r.limit.maximum + r.limit.tolerance, "derivative bound hidden");
  for (int f : {0, 8})
    check(out.motion.frame(f)[0].matrix() == m.frame(f)[0].matrix(),
          "temporal limit moved fixed endpoint");
  for (size_t f = 0; f < m.frames(); ++f)
    o.fixed_frames.push_back(f);
  auto impossible = refine_whole_body(m, {}, o);
  check(!impossible.constraints_satisfied && !impossible.derivative_limits_satisfied &&
            impossible.status != SolverStatus::Converged,
        "impossible limits accepted");
  check(impossible.derivative_reports[0].frame > 0, "missing violation location");
  o.derivative_limits[0].maximum = -1;
  bool rejected = false;
  try {
    refine_whole_body(m, {}, o);
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  check(rejected, "invalid derivative limit");
}
int main() {
  try {
    run<float>();
    run<double>();
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
  std::cout << "Temporal limit checks passed\n";
}
