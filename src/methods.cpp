// SPDX-License-Identifier: MPL-2.0
#include <anima/kinematics.h>
#include <anima/methods.h>
#include <anima/rotations.h>
namespace anima {
void validate_method_diagnostics(const MethodDiagnostics &d) {
  std::set<std::string> names;
  for (const auto &m : d.measurements)
    if (m.name.empty() || m.unit.empty() || !names.insert(m.name).second ||
        (m.value && !std::isfinite(*m.value)))
      throw std::invalid_argument("Invalid method diagnostics");
}
namespace {
const char *outcome(SolverStatus s) {
  switch (s) {
  case SolverStatus::Converged:
    return "converged";
  case SolverStatus::IterationLimit:
    return "iteration_limit";
  case SolverStatus::Stalled:
    return "stalled";
  default:
    return "unresolved";
  }
}
template <class S> std::optional<double> maximum_residual(const std::vector<S> &r) {
  if (r.empty())
    return std::nullopt;
  return double(*std::max_element(r.begin(), r.end()));
}
} // namespace
template <class S>
MethodDiagnostics method_diagnostics(const IKRequestT<S> &, const IKResultT<S> &r) {
  return {
      outcome(r.status),
      {{"iterations", "count", "", double(r.iterations)},
       {"maximum_position_residual", "scene_unit", "world", maximum_residual(r.position_residuals)},
       {"maximum_orientation_residual", "rad", "world", maximum_residual(r.orientation_residuals)}},
      {}};
}
template <class S>
MethodDiagnostics method_diagnostics(const RetargetRequestT<S> &, const RetargetPoseResultT<S> &r) {
  return {
      outcome(r.status),
      {{"translation_adjustment", "scene_unit", "world", double(r.translation_adjustment.norm())},
       {"maximum_position_residual", "scene_unit", "world", maximum_residual(r.position_residuals)},
       {"maximum_orientation_residual", "rad", "world", maximum_residual(r.orientation_residuals)}},
      {}};
}
template <class S>
MethodDiagnostics method_diagnostics(const ContactRefinementRequestT<S> &,
                                     const TemporalResultT<S> &r) {
  return {outcome(r.status),
          {{"iterations", "count", "", double(r.iterations)},
           {"objective_before", "weighted_cost", "", r.before.objective},
           {"objective_after", "weighted_cost", "", r.after.objective}},
          {}};
}
namespace {
template <class S> void targets_valid(const PoseT<S> &p, const std::vector<IKTargetT<S>> &targets) {
  validate(p);
  for (const auto &t : targets) {
    if (t.joint < 0 || t.joint >= int(p.local.size()) || (!t.position && !t.orientation) ||
        (t.position && (!t.position->allFinite() || !std::isfinite(t.position_weight) ||
                        t.position_weight <= 0)) ||
        (t.orientation && (!t.orientation->coeffs().allFinite() ||
                           std::abs(t.orientation->squaredNorm() - 1) > S(1e-4) ||
                           !std::isfinite(t.orientation_weight) || t.orientation_weight <= 0)))
      throw std::invalid_argument("Invalid method target");
  }
}
template <class S> void same_rig(const PoseT<S> &p, const SkeletonT<S> &s) {
  validate(p);
  if (!compatible(*p.skeleton, s))
    throw std::invalid_argument("Method returned a different skeleton");
}
template <class S> void fixed_components(const PoseT<S> &a, const PoseT<S> &b) {
  same_rig(b, *a.skeleton);
  for (size_t i = 0; i < a.local.size(); ++i)
    if (!a.local[i].translation.isApprox(b.local[i].translation, S(1e-6)) ||
        !a.local[i].scale.isApprox(b.local[i].scale, S(1e-6)))
      throw std::invalid_argument("Rotation-only method changed translations or scales");
}
void status_valid(SolverStatus s) {
  if (s != SolverStatus::Converged && s != SolverStatus::Stalled &&
      s != SolverStatus::IterationLimit)
    throw std::invalid_argument("Unknown method termination status");
}
} // namespace
template <class S> std::set<std::string> method_requirements(const IKRequestT<S> &r) {
  targets_valid(r.initial, r.targets);
  if (r.targets.empty() && r.custom_terms.empty())
    throw std::invalid_argument("IK needs targets");
  auto options = r.options;
  ik_parameters().apply(options, ik_parameters().values(options));
  (void)enforce_joint_limits(r.initial, r.options.limits);
  std::set<std::string> out;
  for (const auto &t : r.initial.local)
    if (!t.scale.isApprox(Vec3<S>::Ones(), S(1e-6)))
      out.insert("scaled_transforms");
  if (!r.custom_terms.empty())
    out.insert("custom_terms");
  for (const auto &term : r.custom_terms)
    validate(term);
  if (r.targets.size() > 1)
    out.insert("multiple_targets");
  for (const auto &t : r.targets) {
    if (t.position)
      out.insert("position");
    if (t.orientation)
      out.insert("orientation");
  }
  if (r.options.pole_target)
    out.insert("pole");
  if (!r.options.limits.empty())
    out.insert("limits");
  if (!r.options.active_joints.empty())
    out.insert("active_joints");
  if (!r.options.joint_weights.empty())
    out.insert("joint_weights");
  if (r.options.reference_weight > 0 || !r.options.reference_rotations.empty())
    out.insert("pose_preference");
  if (r.options.soften_ratio != 1 || r.options.twist_angle != 0 || r.options.two_bone_weight != 1)
    out.insert("soft_twist");
  return out;
}
template <class S> void check_method_result(const IKRequestT<S> &r, IKResultT<S> &out) {
  fixed_components(r.initial, out.pose);
  status_valid(out.status);
  if (out.iterations < 0 || !std::isfinite(out.objective))
    throw std::invalid_argument("Invalid solver report");
  auto globals = forward_kinematics(out.pose);
  auto rotations = forward_rotations(out.pose);
  out.position_residuals.clear();
  out.orientation_residuals.clear();
  out.limit_residuals.clear();
  bool reached = true;
  for (const auto &t : r.targets) {
    S position =
        t.position ? (*t.position - globals[t.joint].template block<3, 1>(0, 3)).norm() : S(0);
    S orientation =
        t.orientation
            ? angular_distance(*t.orientation, rotations[t.joint])
            : S(0);
    out.position_residuals.push_back(position);
    out.orientation_residuals.push_back(orientation);
    reached &=
        position <= r.options.position_tolerance && orientation <= r.options.orientation_tolerance;
  }
  out.custom_terms.clear();
  auto active = r.options.active_joints;
  if (active.empty())
    for (int j : r.initial.skeleton->traversal())
      if (!r.initial.skeleton->joints()[j].end_site)
        active.push_back(j);
  for (const auto &term : r.custom_terms) {
    auto report = ik_term_report(term, evaluate_ik_term(term, out.pose, active));
    reached &= report.satisfied;
    out.custom_terms.push_back(report);
  }
  auto limited = enforce_joint_limits(out.pose, r.options.limits);
  for (const auto &l : r.options.limits) {
    S e = angular_distance(out.pose.local[l.joint].rotation, limited.local[l.joint].rotation);
    out.limit_residuals.push_back(e);
    reached &= e <= r.options.orientation_tolerance;
  }
  if (out.status == SolverStatus::Converged && !reached)
    throw std::invalid_argument("Method claimed convergence with unsatisfied targets or limits");
}
template <class S> std::set<std::string> method_requirements(const RetargetRequestT<S> &r) {
  validate(r.source);
  if (!r.target ||
      !inspect_mapping(*r.source.skeleton, *r.target, r.mapping, r.options.chains).valid())
    throw std::invalid_argument("Invalid retarget method mapping");
  targets_valid(rest_pose(r.target), r.targets);
  std::set<std::string> out{"retarget"};
  for (const auto &t : r.source.local)
    if (!t.scale.isApprox(Vec3<S>::Ones(), S(1e-6)))
      out.insert("scaled_transforms");
  for (const auto *rig : {r.source.skeleton.get(), r.target.get()})
    for (const auto &j : rig->joints())
      if (!j.rest.scale.isApprox(Vec3<S>::Ones(), S(1e-6)))
        out.insert("scaled_transforms");
  if (!r.options.chains.empty())
    out.insert("chains");
  if (!r.options.transfer.rotation_chains.empty())
    out.insert("rotation_chains");
  if (!r.targets.empty())
    out.insert("targets");
  if (!r.options.solver.limits.empty() || !r.options.transfer.limits.empty())
    out.insert("limits");
  if (r.options.translation_joint >= 0)
    out.insert("translation_adjustment");
  return out;
}
template <class S>
void check_method_result(const RetargetRequestT<S> &r, RetargetPoseResultT<S> &out) {
  same_rig(out.pose, *r.target);
  status_valid(out.status);
  if (!out.translation_adjustment.allFinite())
    throw std::invalid_argument("Invalid retarget adjustment");
  for (const auto &values :
       {out.position_residuals, out.orientation_residuals, out.limit_residuals})
    for (S v : values)
      if (!std::isfinite(v) || v < 0)
        throw std::invalid_argument("Invalid retarget residual");
}
template <class S>
std::set<std::string> method_requirements(const ContactRefinementRequestT<S> &r) {
  validate(r.motion);
  auto options = r.options;
  temporal_parameters().apply(options, temporal_parameters().values(options));
  if (r.motion.frames() < 3 ||
      (!r.constraints.empty() && r.constraints.size() != r.motion.frames()))
    throw std::invalid_argument("Invalid contact refinement time grid");
  std::set<std::string> out{"temporal"};
  for (const auto &t : r.motion.local)
    if (!t.scale.isApprox(Vec3<S>::Ones(), S(1e-6)))
      out.insert("scaled_transforms");
  if (!r.constraints.empty())
    out.insert("priority_constraints");
  if (r.options.pin_endpoints || !r.options.fixed_frames.empty())
    out.insert("fixed_frames");
  if (!r.options.solver.limits.empty())
    out.insert("limits");
  return out;
}
template <class S>
void check_method_result(const ContactRefinementRequestT<S> &r, TemporalResultT<S> &out) {
  validate(out.motion);
  status_valid(out.status);
  if (out.motion.frames() != r.motion.frames() || out.motion.start != r.motion.start ||
      out.motion.interval != r.motion.interval ||
      !compatible(*out.motion.skeleton, *r.motion.skeleton))
    throw std::invalid_argument("Refinement changed the time grid or skeleton");
  for (size_t f = 0; f < r.motion.frames(); ++f) {
    auto a = sample(r.motion, r.motion.start + f * r.motion.interval),
         b = sample(out.motion, out.motion.start + f * out.motion.interval);
    fixed_components(a, b);
    if ((r.options.pin_endpoints && (f == 0 || f + 1 == r.motion.frames())) ||
        std::find(r.options.fixed_frames.begin(), r.options.fixed_frames.end(), f) !=
            r.options.fixed_frames.end())
      for (size_t j = 0; j < a.local.size(); ++j)
        if (angular_distance(a.local[j].rotation, b.local[j].rotation) > S(1e-5))
          throw std::invalid_argument("Refinement changed a fixed pose");
  }
  if (!std::isfinite(out.before.objective) || !std::isfinite(out.after.objective) ||
      out.iterations < 0)
    throw std::invalid_argument("Invalid refinement report");
}
template <class S> IKMethodAdapterT<S> make_ik_method(IKMethod method) {
  auto c = ik_capabilities(method);
  MethodDescriptor d{c.name, "Native rotation-only inverse kinematics",
                     "",     "See method reference for adaptations",
                     {},     ""};
  switch (method) {
  case IKMethod::DampedLeastSquares:
    d.id = "anima.ik.damped_least_squares";
    break;
  case IKMethod::CCD:
    d.id = "anima.ik.ccd";
    break;
  case IKMethod::FABRIK:
    d.id = "anima.ik.fabrik";
    break;
  case IKMethod::TwoBone:
    d.id = "anima.ik.two_bone";
    break;
  }
  if (c.multiple_targets)
    d.capabilities.insert("multiple_targets");
  if (c.position)
    d.capabilities.insert("position");
  if (c.orientation)
    d.capabilities.insert("orientation");
  if (c.pole)
    d.capabilities.insert("pole");
  if (c.limits)
    d.capabilities.insert("limits");
  if (c.joint_weights)
    d.capabilities.insert("joint_weights");
  if (c.pose_preference)
    d.capabilities.insert("pose_preference");
  if (c.active_joints)
    d.capabilities.insert("active_joints");
  if (method == IKMethod::TwoBone)
    d.capabilities.insert("soft_twist");
  if (method == IKMethod::DampedLeastSquares) {
    d.capabilities.insert("custom_terms");
    d.capabilities.insert("scaled_transforms");
  }
  return {d, [method](const IKRequestT<S> &r) {
            auto o = r.options;
            o.method = method;
            return solve_ik_custom(r.initial, r.targets, r.custom_terms, o);
          }};
}
template <class S> RetargetMethodAdapterT<S> make_retarget_method() {
  return {{"Constrained retargeting",
           "Rest-orientation transfer with endpoint correction",
           "",
           "Native composition",
           {"retarget", "chains", "rotation_chains", "targets", "limits", "translation_adjustment",
            "scaled_transforms"},
           "anima.retarget.constrained"},
          [](const RetargetRequestT<S> &r) {
            return retarget_pose_constrained(r.source, r.target, r.mapping, r.options, r.targets);
          }};
}
template <class S> ContactRefinementAdapterT<S> make_contact_refinement_method() {
  return {{"Temporal contact refinement",
           "Coupled rotation refinement with residual guards",
           "",
           "Native discrete trajectory optimizer",
           {"temporal", "priority_constraints", "fixed_frames", "limits", "scaled_transforms"},
           "anima.contact.temporal"},
          [](const ContactRefinementRequestT<S> &r) {
            return refine_temporal(r.motion, r.constraints, r.options);
          }};
}
#define I(S)                                                                                       \
  template std::set<std::string> method_requirements(const IKRequestT<S> &);                       \
  template std::set<std::string> method_requirements(const RetargetRequestT<S> &);                 \
  template std::set<std::string> method_requirements(const ContactRefinementRequestT<S> &);        \
  template void check_method_result(const IKRequestT<S> &, IKResultT<S> &);                        \
  template void check_method_result(const RetargetRequestT<S> &, RetargetPoseResultT<S> &);        \
  template void check_method_result(const ContactRefinementRequestT<S> &, TemporalResultT<S> &);   \
  template MethodDiagnostics method_diagnostics(const IKRequestT<S> &, const IKResultT<S> &);      \
  template MethodDiagnostics method_diagnostics(const RetargetRequestT<S> &,                       \
                                                const RetargetPoseResultT<S> &);                   \
  template MethodDiagnostics method_diagnostics(const ContactRefinementRequestT<S> &,              \
                                                const TemporalResultT<S> &);                       \
  template IKMethodAdapterT<S> make_ik_method(IKMethod);                                           \
  template RetargetMethodAdapterT<S> make_retarget_method();                                       \
  template ContactRefinementAdapterT<S> make_contact_refinement_method();
I(float) I(double)
#undef I
} // namespace anima
