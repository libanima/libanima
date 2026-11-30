// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "methods.h"
#include "procedural_controller.h"

namespace anima {
struct ControllerRequest {
  RuntimeInput input;
  double dt = 0;
};
template <class S> struct ControllerStepT {
  ControllerFrameT<S> frame;
  bool accepted = true;
};
void check_controller_request(const ControllerRequest &request);
template <class S>
void check_controller_step(const ControllerStepT<S> &step, const SkeletonT<S> &skeleton,
                           RootOwnership root_owner);

/// Optional value-state adapter for native or application controllers.
/// A copy is a checkpoint. reset() restores the supplied initial state and callable.
/// Rejected/throwing updates do not commit the adapter's owned state. This requires
/// independent value semantics: mutations through shared pointers, external
/// resources, or references captured by an application callable cannot be undone.
/// This adapter copies state for safety; use direct update_* functions when the
/// application manages its own state and requires allocation-sensitive execution.
template <class S> class ControllerMethodT {
  struct Operation {
    virtual ~Operation() = default;
    virtual std::unique_ptr<Operation> clone() const = 0;
    virtual ControllerStepT<S> update(const ControllerRequest &) = 0;
    virtual void reset() = 0;
  };
  template <class State, class Function> struct Model final : Operation {
    State state, initial;
    std::function<ControllerStepT<S>(State &, const ControllerRequest &)> function,
        initial_function;
    Model(State s, Function f)
        : state(s), initial(std::move(s)), function(f), initial_function(std::move(f)) {
      if (!function)
        throw std::invalid_argument("Empty controller operation");
    }
    std::unique_ptr<Operation> clone() const override { return std::make_unique<Model>(*this); }
    ControllerStepT<S> update(const ControllerRequest &r) override { return function(state, r); }
    void reset() override {
      state = initial;
      function = initial_function;
    }
  };

public:
  template <class State, class Function>
  ControllerMethodT(MethodDescriptor descriptor, std::shared_ptr<const SkeletonT<S>> skeleton,
                    RootOwnership root_owner, State initial, Function operation)
      : descriptor_(std::move(descriptor)), skeleton_(std::move(skeleton)), root_owner_(root_owner),
        operation_(
            std::make_unique<Model<State, Function>>(std::move(initial), std::move(operation))) {
    if (descriptor_.name.empty() || descriptor_.version <= 0 || !skeleton_ ||
        !descriptor_.capabilities.count("controller") ||
        (root_owner_ != RootOwnership::Pose && root_owner_ != RootOwnership::Separate))
      throw std::invalid_argument("Invalid controller adapter");
    validate(rest_pose(skeleton_));
  }
  ControllerMethodT(const ControllerMethodT &other)
      : descriptor_(other.descriptor_), skeleton_(other.skeleton_), root_owner_(other.root_owner_),
        operation_(other.operation_ ? other.operation_->clone() : nullptr) {}
  ControllerMethodT(ControllerMethodT &&) noexcept = default;
  ControllerMethodT &operator=(const ControllerMethodT &other) {
    if (this != &other) {
      ControllerMethodT candidate(other);
      *this = std::move(candidate);
    }
    return *this;
  }
  ControllerMethodT &operator=(ControllerMethodT &&) noexcept = default;
  const MethodDescriptor &descriptor() const { return descriptor_; }
  const std::shared_ptr<const SkeletonT<S>> &skeleton() const { return skeleton_; }
  RootOwnership root_owner() const { return root_owner_; }
  void reset() {
    if (!operation_)
      throw std::logic_error("Moved-from controller adapter");
    auto candidate = operation_->clone();
    candidate->reset();
    operation_ = std::move(candidate);
  }
  MethodRun<ControllerStepT<S>> operator()(const ControllerRequest &request) {
    check_controller_request(request);
    if (!operation_)
      throw std::logic_error("Moved-from controller adapter");
    auto candidate = operation_->clone();
    auto result = candidate->update(request);
    check_controller_step(result, *skeleton_, root_owner_);
    MethodDiagnostics diagnostics{
        result.accepted ? "accepted" : "rejected",
        {{"step_duration", "s", "", request.dt},
         {"event_count", "count", "", double(result.frame.events.size())}},
        {}};
    validate_method_diagnostics(diagnostics);
    if (result.accepted)
      operation_ = std::move(candidate);
    return {descriptor_, std::move(result), std::move(diagnostics)};
  }

private:
  MethodDescriptor descriptor_;
  std::shared_ptr<const SkeletonT<S>> skeleton_;
  RootOwnership root_owner_;
  std::unique_ptr<Operation> operation_;
};

/// Player input parameters must be empty; playback settings are fixed at construction.
template <class S>
ControllerMethodT<S> make_player_controller(const SampledMotionT<S> &motion,
                                            const PlaybackOptions &options = {},
                                            const PlaybackStateT<S> &initial = {});
template <class S>
ControllerMethodT<S> make_player_controller(const CompressedMotionT<S> &motion,
                                            const PlaybackOptions &options = {},
                                            const PlaybackStateT<S> &initial = {});
/// Transition predicates define accepted parameter names; inputs remain open.
template <class S>
ControllerMethodT<S> make_state_machine_controller(const StateMachineT<S> &machine,
                                                   const StateMachineStateT<S> &initial = {});
template <class S>
ControllerMethodT<S> make_blend_tree_controller(const BlendTreeT<S> &tree,
                                                const BlendTreeStateT<S> &initial = {});
/// Runtime parameters speed, turn_rate, period, and foot_lift override defaults.
/// Rejected gait steps retain their diagnostic pose and do not advance state.
template <class S>
ControllerMethodT<S> make_gait_controller(const GaitRigT<S> &rig, const GaitPattern &pattern,
                                          const GaitControl &defaults = {});
/// Same adapter with explicit idle and command-response policies.
template <class S>
ControllerMethodT<S> make_gait_controller(const GaitRigT<S> &rig, const GaitPattern &pattern,
                                          const GaitControl &defaults,
                                          const GaitControllerOptions &options);
using ControllerStep = ControllerStepT<double>;
using ControllerMethod = ControllerMethodT<double>;
} // namespace anima
