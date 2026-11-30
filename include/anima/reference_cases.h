// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "methods.h"
namespace anima {
/// Small original diagnostic fixtures, not a performance or perceptual benchmark.
/// All dimensions are metres; each case retains its own request and expectation.
template <class S> struct IKReferenceCaseT {
  std::string name, description;
  IKRequestT<S> request;
  S minimum_max_error = 0; // Analytic lower bound on the largest target residual.
  bool expected_reachable = true;
  std::vector<IKMethod> methods;
  /// Copy the input with explicit native chain settings for the selected method.
  /// The base request is suitable for DLS and custom simultaneous-target solvers.
  IKRequestT<S> request_for(IKMethod method) const {
    if (std::find(methods.begin(), methods.end(), method) == methods.end())
      throw std::invalid_argument("Method does not support this reference case");
    auto r = request;
    r.options.method = method;
    if (method != IKMethod::DampedLeastSquares)
      r.options.chain = {0, 1, 2};
    return r;
  }
};
template <class S = double> std::vector<IKReferenceCaseT<S>> ik_reference_cases();
/// Two links with unequal changed lengths and an oblique source pose. With no
/// corrective targets, rest-oriented transfer preserves the local rotations.
template <class S = double> RetargetRequestT<S> retarget_reference_case();
/// Five identical bent poses, with the tip held at its initial world position.
/// The input is already feasible and has zero temporal cost; it must stay fixed.
template <class S = double> ContactRefinementRequestT<S> contact_reference_case();
using IKReferenceCase = IKReferenceCaseT<double>;
} // namespace anima
