// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "evaluation.h"
#include "parameters.h"
namespace anima {
struct MethodDescriptor {
  std::string name, description, reference, adaptation;
  std::set<std::string> capabilities;
  std::string id; // Stable configuration identity; empty for legacy/custom adapters.
  int version = 1;
};
struct MethodDiagnostic {
  std::string name, unit, frame;
  std::optional<double> value; // Absent means unavailable, not a measured zero.
};
struct MethodDiagnostics {
  std::string outcome;
  std::vector<MethodDiagnostic> measurements;
  std::vector<std::string> warnings;
};
void validate_method_diagnostics(const MethodDiagnostics &diagnostics);
/// Generic extension point; overload for an application's request/result types.
template <class Request, class Result>
MethodDiagnostics method_diagnostics(const Request &, const Result &) {
  return {};
}
template <class S> struct IKRequestT {
  PoseT<S> initial;
  std::vector<IKTargetT<S>> targets;
  IKOptions options;
  std::vector<IKTermT<S>> custom_terms;
};
template <class S> struct RetargetRequestT {
  PoseT<S> source;
  std::shared_ptr<const SkeletonT<S>> target;
  SkeletonMap mapping;
  ConstrainedRetargetOptions options;
  std::vector<IKTargetT<S>> targets; // Already expressed in target world coordinates.
};
template <class S> struct ContactRefinementRequestT {
  SampledMotionT<S> motion;
  FrameConstraintsT<S> constraints;
  TemporalOptions options;
};
template <class S> std::set<std::string> method_requirements(const IKRequestT<S> &);
template <class S> std::set<std::string> method_requirements(const RetargetRequestT<S> &);
template <class S> std::set<std::string> method_requirements(const ContactRefinementRequestT<S> &);
template <class S> void check_method_result(const IKRequestT<S> &, IKResultT<S> &);
template <class S> void check_method_result(const RetargetRequestT<S> &, RetargetPoseResultT<S> &);
template <class S>
void check_method_result(const ContactRefinementRequestT<S> &, TemporalResultT<S> &);
template <class S>
MethodDiagnostics method_diagnostics(const IKRequestT<S> &, const IKResultT<S> &);
template <class S>
MethodDiagnostics method_diagnostics(const RetargetRequestT<S> &, const RetargetPoseResultT<S> &);
template <class S>
MethodDiagnostics method_diagnostics(const ContactRefinementRequestT<S> &,
                                     const TemporalResultT<S> &);
template <class Result> struct MethodRun {
  MethodDescriptor method; // Identity of this adapter, including a custom implementation.
  Result result; // Existing typed result; nested method fields describe delegated native solvers.
  MethodDiagnostics diagnostics;
};
/// Register code by passing a callable; no dynamic loader or library fork needed.
/// Capabilities are checked before dispatch. Exceptions propagate. The callable
/// owns captured state; use independent instances for concurrent mutable state.
/// Shape/finite-data checks are not proof that a custom algorithm implements its
/// claimed semantics. IK target residuals are independently recomputed.
template <class Request, class Result> class AnimationMethod {
public:
  AnimationMethod(MethodDescriptor descriptor, std::function<Result(const Request &)> operation)
      : descriptor_(std::move(descriptor)), operation_(std::move(operation)) {
    if (descriptor_.name.empty() || descriptor_.version <= 0 || !operation_)
      throw std::invalid_argument("Invalid method adapter");
  }
  const MethodDescriptor &descriptor() const { return descriptor_; }
  MethodRun<Result> operator()(const Request &request) const {
    for (const auto &requirement : method_requirements(request))
      if (!descriptor_.capabilities.count(requirement))
        throw std::invalid_argument(descriptor_.name + " does not support " + requirement);
    auto result = operation_(request);
    check_method_result(request, result);
    auto diagnostics = method_diagnostics(request, result);
    validate_method_diagnostics(diagnostics);
    return {descriptor_, std::move(result), std::move(diagnostics)};
  }

private:
  MethodDescriptor descriptor_;
  std::function<Result(const Request &)> operation_;
};
template <class S> using IKMethodAdapterT = AnimationMethod<IKRequestT<S>, IKResultT<S>>;
template <class S>
using RetargetMethodAdapterT = AnimationMethod<RetargetRequestT<S>, RetargetPoseResultT<S>>;
template <class S>
using ContactRefinementAdapterT = AnimationMethod<ContactRefinementRequestT<S>, TemporalResultT<S>>;
template <class S = double> IKMethodAdapterT<S> make_ik_method(IKMethod method);
template <class S = double> RetargetMethodAdapterT<S> make_retarget_method();
template <class S = double> ContactRefinementAdapterT<S> make_contact_refinement_method();
using IKRequest = IKRequestT<double>;
using RetargetRequest = RetargetRequestT<double>;
using ContactRefinementRequest = ContactRefinementRequestT<double>;
using IKMethodAdapter = IKMethodAdapterT<double>;
using RetargetMethodAdapter = RetargetMethodAdapterT<double>;
using ContactRefinementAdapter = ContactRefinementAdapterT<double>;
} // namespace anima
