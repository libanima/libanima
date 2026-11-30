// SPDX-License-Identifier: MPL-2.0
#include <anima/reference_cases.h>
#include <anima/rotations.h>
#include <iostream>
using namespace anima;
void require(bool b, const char *m) {
  if (!b)
    throw std::runtime_error(m);
}
template <class S> void run() {
  for (const auto &c : ik_reference_cases<S>())
    for (auto method : c.methods) {
      auto r = make_ik_method<S>(method)(c.request_for(method)).result;
      S maximum = *std::max_element(r.position_residuals.begin(), r.position_residuals.end());
      require(maximum + S(1e-5) >= c.minimum_max_error, "Analytic error bound violated");
      require((r.status == SolverStatus::Converged) == c.expected_reachable,
              "Unexpected fixture outcome");
    }
  auto r = retarget_reference_case<S>();
  auto transferred = make_retarget_method<S>()(r).result;
  for (std::size_t j = 0; j < r.source.local.size(); ++j) {
    require(angular_distance(r.source.local[j].rotation, transferred.pose.local[j].rotation) <
                S(1e-5),
            "Rest-aligned rotations changed");
    require(transferred.pose.local[j].translation.isApprox(r.target->joints()[j].rest.translation,
                                                           S(1e-5)),
            "Target lengths changed");
  }
  auto input = contact_reference_case<S>();
  auto refined = make_contact_refinement_method<S>()(input).result;
  require(refined.constraints_satisfied && refined.after.objective < 1e-10,
          "Feasible static fixture changed");
  for (std::size_t i = 0; i < input.motion.local.size(); ++i)
    require(angular_distance(input.motion.local[i].rotation, refined.motion.local[i].rotation) <
                S(1e-5),
            "Static pose changed");
}
int main() {
  try {
    run<float>();
    run<double>();
    std::cout << "Reference cases passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
