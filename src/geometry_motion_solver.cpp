// SPDX-License-Identifier: MPL-2.0
#include "whole_body_detail.h"
#include <anima/motion_geometry.h>
#include <limits>
namespace anima {
namespace {
template <class S>
IKTermT<S> separation_term(const SkinPointT<S> &a, const SkinPointT<S> &b, const Vec3<S> &n,
                           S distance, double tolerance) {
  IKTermT<S> term;
  term.name = "mesh clearance";
  term.unit = "metres";
  term.rows = 1;
  term.tolerance = tolerance;
  auto residual = [=](const PoseT<S> &p) {
    return std::max(S(0), distance - n.dot(skin_point(p, a) - skin_point(p, b)));
  };
  term.evaluate = [=](const PoseT<S> &p, const std::vector<int> &rotations) {
    IKTermEvaluationT<S> e;
    e.residual.resize(1);
    e.residual[0] = residual(p);
    e.jacobian = Matrix<S>::Zero(1, 3 * rotations.size());
    if (e.residual[0] > 0)
      e.jacobian = -n.transpose() *
                   (skin_point_jacobian(p, a, rotations) - skin_point_jacobian(p, b, rotations));
    return e;
  };
  term.translation_jacobian = [=](const PoseT<S> &p, const std::vector<int> &translations) {
    Matrix<S> j = Matrix<S>::Zero(1, 3 * translations.size());
    if (residual(p) > 0) {
      PoseVariables v;
      v.translations = translations;
      j = -n.transpose() *
          (whole_body_point_jacobian(p, a, v) - whole_body_point_jacobian(p, b, v));
    }
    return j;
  };
  return term;
}
template <class S>
MeshCollisionReportT<S> frame_query(const CharacterT<S> &c, const PoseT<S> &p,
                                    const MotionGeometryPair &pair, const MeshCollisionOptions &o,
                                    const DeformationGeometryT<S> *deformation) {
  auto a = deformation ? collision_surface(*deformation, p, pair.first)
                       : collision_surface(c, p, pair.first);
  if (pair.self)
    return self_mesh_collisions(a, o);
  auto b = deformation ? collision_surface(*deformation, p, pair.second)
                       : collision_surface(c, p, pair.second);
  return mesh_collisions(a, b, o);
}
template <class S>
IKPriorityT<S> clearance_terms(const CharacterT<S> &c, const PoseT<S> &p,
                               const std::vector<MotionGeometryPair> &pairs,
                               const GeometryMotionOptions &o,
                               const DeformationGeometryT<S> *deformation) {
  struct Request {
    MeshLandmark first, second;
    Vec3<S> normal;
    double severity;
  };
  std::vector<Request> requests;
  auto settings = o.collision.collision;
  const double target =
      settings.clearance + o.safety_margin + 4 * o.temporal.solver.position_tolerance;
  settings.clearance = target;
  for (const auto &pair : pairs) {
    auto r = frame_query(c, p, pair, settings, deformation);
    for (const auto &w : r.penetrations)
      requests.push_back({w.point, w.boundary, w.outward, target + double(w.depth)});
    for (const auto &q : r.pairs) {
      Vec3<S> n = q.first_position - q.second_position;
      if (n.norm() <= S(settings.tolerance)) {
        // Coincident open triangles have no unique side. Use the second face's
        // orientation, choosing the side containing the first face centroid.
        const auto a = deformation ? deform_geometry(*deformation, p, q.first.mesh).positions
                                   : deform_mesh(c.meshes[q.first.mesh], p).positions;
        const auto b = deformation ? deform_geometry(*deformation, p, q.second.mesh).positions
                                   : deform_mesh(c.meshes[q.second.mesh], p).positions;
        const auto fa = c.meshes[q.first.mesh].triangles.row(q.first.triangle);
        const auto fb = c.meshes[q.second.mesh].triangles.row(q.second.triangle);
        Vec3<S> e0 = (b.row(fb[1]) - b.row(fb[0])).transpose();
        Vec3<S> e1 = (b.row(fb[2]) - b.row(fb[0])).transpose();
        n = e0.cross(e1);
        if (n.norm() <= S(1e-12))
          continue;
        Vec3<S> delta = ((a.row(fa[0]) + a.row(fa[1]) + a.row(fa[2])) -
                         (b.row(fb[0]) + b.row(fb[1]) + b.row(fb[2])))
                            .transpose();
        if (n.dot(delta) < 0)
          n = -n;
        // Containment witnesses provide coherent outward directions on closed
        // intersections. Avoid conflicting face-plane guesses at the same patch.
        if (!r.penetrations.empty())
          continue;
      }
      n.normalize();
      requests.push_back({q.first, q.second, n, target - double(q.distance)});
    }
  }
  std::stable_sort(requests.begin(), requests.end(),
                   [](const auto &a, const auto &b) { return a.severity > b.severity; });
  IKPriorityT<S> level;
  for (const auto &q : requests) {
    if (level.custom_terms.size() >= o.max_constraints_per_frame)
      break;
    if (deformation) {
      level.custom_terms.push_back(deformation_separation(*deformation, q.first, q.second, q.normal,
                                                          S(target),
                                                          o.temporal.solver.position_tolerance));
    } else {
      const auto a = bind_landmark(c, p, SurfaceLandmarkT<S>(q.first));
      const auto b = bind_landmark(c, p, SurfaceLandmarkT<S>(q.second));
      level.custom_terms.push_back(
          separation_term(a, b, q.normal, S(target), o.temporal.solver.position_tolerance));
    }
  }
  return level;
}
template <class S> SampledMotionT<S> subdivide(const SampledMotionT<S> &input) {
  auto out = input;
  out.interval *= .5;
  const auto frames = 2 * input.frames() - 1;
  out.local.resize(frames * input.skeleton->size());
  for (auto &e : out.morph_weights)
    e.second.resize(frames, e.second.cols());
  for (std::size_t f = 0; f < frames; ++f) {
    if (f % 2 == 0) {
      std::copy(input.frame(f / 2).begin(), input.frame(f / 2).end(), out.frame(f).begin());
      for (auto &e : out.morph_weights)
        e.second.row(f) = input.morph_weights.at(e.first).row(f / 2);
    } else {
      auto p = sample(input, input.start + f * out.interval);
      std::copy(p.local.begin(), p.local.end(), out.frame(f).begin());
      for (auto &e : out.morph_weights)
        for (int k = 0; k < e.second.cols(); ++k)
          e.second(f, k) = p.morph_weights.at(e.first)[k];
    }
  }
  validate(out);
  return out;
}
template <class S>
FrameConstraintsT<S> constraints(const SampledMotionT<S> &m,
                                 const MotionConstraintScheduleT<S> &schedule) {
  FrameConstraintsT<S> out(m.frames());
  if (schedule)
    for (std::size_t f = 0; f < m.frames(); ++f)
      out[f] = schedule(m.start + f * m.interval);
  return out;
}
template <class S>
bool protected_constraints(const SampledMotionT<S> &baseline, const SampledMotionT<S> &candidate,
                           const FrameConstraintsT<S> &cs, const WholeBodyOptions &o) {
  const auto v = o.variables.value_or(whole_body_variables(*baseline.skeleton));
  const double eps = 64 * std::numeric_limits<S>::epsilon();
  for (std::size_t f = 0; f < baseline.frames(); ++f) {
    auto a = sample(baseline, baseline.start + f * baseline.interval);
    auto b = sample(candidate, candidate.start + f * candidate.interval);
    for (const auto &c : cs[f]) {
      auto x = detail::linearize_whole_body(a, c, v, o),
           y = detail::linearize_whole_body(b, c, v, o);
      for (std::size_t i = 0; i < x.residuals.size(); ++i) {
        double bound = std::max(x.residuals[i], x.tolerances[i]);
        if (y.residuals[i] > bound + eps * std::max(1., bound))
          return false;
      }
    }
  }
  return true;
}
} // namespace
template <class S>
static GeometryMotionResultT<S>
refine_geometry_impl(const CharacterT<S> &c, const SampledMotionT<S> &input,
                     const std::vector<MotionGeometryPair> &pairs,
                     const MotionConstraintScheduleT<S> &schedule, const GeometryMotionOptions &o,
                     const DeformationGeometryT<S> *deformation) {
  if (o.max_iterations < 1 || o.max_refinements < 0 || o.max_refinements > 20 ||
      o.max_frames < input.frames() || !o.max_constraints_per_frame ||
      !std::isfinite(o.safety_margin) || o.safety_margin < 0)
    throw std::invalid_argument("Invalid geometry refinement budget/margin");
  GeometryMotionResultT<S> out;
  const auto query = [&](const SampledMotionT<S> &motion) {
    return deformation ? motion_collisions(*deformation, motion, pairs, o.collision)
                       : motion_collisions(c, motion, pairs, o.collision);
  };
  out.before = query(input);
  auto temporal = o.temporal;
  auto preserve = constraints(input, schedule);
  auto initialized = refine_whole_body(input, preserve, temporal);
  out.motion = std::move(initialized.motion);
  auto baseline = out.motion;
  out.after = query(out.motion);
  while (out.iterations < o.max_iterations && !out.after.clear()) {
    bool interior = false;
    for (const auto &r : out.after.intervals)
      if (r.witness_time) {
        double index = (*r.witness_time - out.motion.start) / out.motion.interval;
        if (std::abs(index - std::round(index)) > 1e-5)
          interior = true;
      }
    if (interior && out.refinements < o.max_refinements &&
        2 * out.motion.frames() - 1 <= o.max_frames) {
      out.motion = subdivide(out.motion);
      baseline = subdivide(baseline);
      for (auto &f : temporal.fixed_frames)
        f *= 2;
      preserve = constraints(out.motion, schedule);
      // New samples receive the same constraints, using the same absolute times.
      auto refined = refine_whole_body(out.motion, preserve, temporal);
      if (protected_constraints(baseline, refined.motion, preserve, temporal.solver))
        out.motion = std::move(refined.motion);
      ++out.refinements;
      out.after = query(out.motion);
      if (out.after.clear())
        break;
      continue;
    }
    auto levels = preserve;
    bool any = false;
    for (std::size_t f = 0; f < out.motion.frames(); ++f) {
      auto p = sample(out.motion, out.motion.start + f * out.motion.interval);
      auto terms = clearance_terms(c, p, pairs, o, deformation);
      if (!terms.custom_terms.empty()) {
        levels[f].push_back(std::move(terms));
        any = true;
      }
    }
    if (!any)
      break;
    auto candidate = refine_whole_body(out.motion, levels, temporal);
    ++out.iterations;
    if (!protected_constraints(baseline, candidate.motion, preserve, temporal.solver))
      break;
    double movement = 0;
    for (std::size_t i = 0; i < out.motion.local.size(); ++i)
      movement += double((out.motion.local[i].translation - candidate.motion.local[i].translation)
                             .squaredNorm()) +
                  std::pow(double(angular_distance(out.motion.local[i].rotation,
                                                   candidate.motion.local[i].rotation)),
                           2);
    out.motion = std::move(candidate.motion);
    out.after = query(out.motion);
    if (movement < 1e-18)
      break;
  }
  out.collision_free = out.after.clear();
  out.derivative_reports = measure_temporal_limits(out.motion, temporal.derivative_limits);
  out.derivative_limits_satisfied =
      std::all_of(out.derivative_reports.begin(), out.derivative_reports.end(),
                  [](const TemporalDerivativeReport &report) { return report.satisfied; });
  out.constraints_satisfied = out.derivative_limits_satisfied;
  const auto v = temporal.solver.variables.value_or(whole_body_variables(*input.skeleton));
  for (std::size_t f = 0; f < out.motion.frames(); ++f) {
    auto p = sample(out.motion, out.motion.start + f * out.motion.interval);
    for (const auto &level : preserve[f])
      out.constraints_satisfied &=
          detail::linearize_whole_body(p, level, v, temporal.solver).report.satisfied;
  }
  out.status = out.collision_free && out.constraints_satisfied
                   ? SolverStatus::Converged
                   : (out.iterations == o.max_iterations ? SolverStatus::IterationLimit
                                                         : SolverStatus::Stalled);
  return out;
}
template <class S>
GeometryMotionResultT<S> refine_geometry_motion(const CharacterT<S> &c, const SampledMotionT<S> &m,
                                                const std::vector<MotionGeometryPair> &pairs,
                                                const MotionConstraintScheduleT<S> &schedule,
                                                const GeometryMotionOptions &o) {
  return refine_geometry_impl(c, m, pairs, schedule, o,
                              static_cast<const DeformationGeometryT<S> *>(nullptr));
}
template <class S>
GeometryMotionResultT<S> refine_geometry_motion(const DeformationGeometryT<S> &d,
                                                const SampledMotionT<S> &m,
                                                const std::vector<MotionGeometryPair> &pairs,
                                                const MotionConstraintScheduleT<S> &schedule,
                                                const GeometryMotionOptions &o) {
  return refine_geometry_impl(d.character(), m, pairs, schedule, o, &d);
}
#define I(S)                                                                                       \
  template GeometryMotionResultT<S> refine_geometry_motion(                                        \
      const CharacterT<S> &, const SampledMotionT<S> &, const std::vector<MotionGeometryPair> &,   \
      const MotionConstraintScheduleT<S> &, const GeometryMotionOptions &);
template GeometryMotionResultT<float>
refine_geometry_motion(const DeformationGeometryT<float> &, const SampledMotionT<float> &,
                       const std::vector<MotionGeometryPair> &,
                       const MotionConstraintScheduleT<float> &, const GeometryMotionOptions &);
template GeometryMotionResultT<double>
refine_geometry_motion(const DeformationGeometryT<double> &, const SampledMotionT<double> &,
                       const std::vector<MotionGeometryPair> &,
                       const MotionConstraintScheduleT<double> &, const GeometryMotionOptions &);
I(float) I(double)
#undef I
} // namespace anima
