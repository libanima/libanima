// SPDX-License-Identifier: MPL-2.0
// See LICENSE in the libanima source distribution.
#pragma once
#include "geometry.h"
#include "ik.h"
#include "surface_points.h"

namespace anima {
template <class S> struct PointTargetT {
  SkinPointT<S> point;
  Vec3<S> position = Vec3<S>::Zero();
  S weight = 1;
};
template <class S> struct PointRelationshipT {
  SkinPointT<S> first, second;
  Vec3<S> displacement = Vec3<S>::Zero(); // Desired second minus first, in world space.
  S weight = 1;
};
template <class S> struct PointSeparationT {
  SkinPointT<S> point;
  GeometryT<S> obstacle;
  S clearance = 0, weight = 1;
};
/// One priority level. Targets within a level share a weighted least-squares
/// objective. Levels are ordered highest first. An optional local rotation
/// reference covers the whole skeleton but acts only on active joints.
template <class S> struct IKPriorityT {
  std::vector<IKTargetT<S>> targets;
  std::vector<Quat<S>> reference_rotations;
  S reference_weight = S(1);
  std::vector<PointTargetT<S>> point_targets;
  std::vector<PointRelationshipT<S>> relationships;
  /// One-sided signed-distance constraints on sampled points, not whole-mesh
  /// collision detection. Satisfied constraints contribute zero Jacobian rows.
  std::vector<PointSeparationT<S>> separations;
  std::vector<IKTermT<S>> custom_terms; // Same residual convention as solve_ik_custom.
};
struct PriorityIKOptions {
  int max_iterations = 80; // Per level, including higher-level restoration steps.
  double damping = .01;
  double position_tolerance = 1e-4, orientation_tolerance = 1e-4;
  double max_step_radians = .2;
  double rank_tolerance = 1e-6;   // Relative to max(1, unprojected Jacobian norm).
  std::vector<int> active_joints; // Empty selects all non-end-site joints.
  std::vector<JointLimit> limits;
};
template <class S> struct IKPriorityReportT {
  std::vector<S> position_residuals, orientation_residuals;
  S reference_residual = 0; // Largest active local rotation error, in radians.
  double objective = 0;
  bool satisfied = false;
  int iterations = 0;
  std::vector<S> point_residuals, relationship_residuals, separation_residuals;
  std::vector<IKTermReport> custom_terms;
};
template <class S> struct PriorityIKResultT {
  PoseT<S> pose;
  std::vector<IKPriorityReportT<S>> levels;
  SolverStatus status = SolverStatus::Converged;
  int iterations = 0;
};
/// SVD null-space hierarchy with nonlinear backtracking and joint-limit
/// projection. Each subsequent stage protects every earlier target residual at
/// its achieved value or the requested tolerance, whichever is larger (plus
/// floating-point roundoff). This is a local solver, not a feasibility proof.
/// Local translations/scales are fixed; finite signed and zero scales are supported.
/// Orientation targets use the product of local rotation channels. Limits may
/// only address active joints. Inputs, including morph weights, are preserved.
/// Based on task-priority IK; the staged residual guard and swing/twist limit
/// projection are libanima choices, not a complete Baerlocher/Boulic reproduction.
template <class S>
PriorityIKResultT<S> solve_ik_prioritized(const PoseT<S> &pose,
                                          const std::vector<IKPriorityT<S>> &levels,
                                          const PriorityIKOptions &options = {});
using IKPriority = IKPriorityT<double>;
using IKPriorityReport = IKPriorityReportT<double>;
using PriorityIKResult = PriorityIKResultT<double>;
} // namespace anima
