// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once
#include "ik.h"
#include <variant>
namespace anima {
template <class S> struct PlaneT {
  Vec3<S> normal = Vec3<S>::UnitY();
  S offset = 0;
};
template <class S> struct SphereT {
  Vec3<S> center = Vec3<S>::Zero();
  S radius = 1;
};
template <class S> struct CapsuleT {
  Vec3<S> first = Vec3<S>::Zero(), second = Vec3<S>::UnitY();
  S radius = 1;
};
template <class S> using GeometryT = std::variant<PlaneT<S>, SphereT<S>, CapsuleT<S>>;
template <class S> struct SurfaceQueryT {
  S distance = 0; // Signed distance; plane permits dot(normal,point)>=offset.
  Vec3<S> point = Vec3<S>::Zero(), normal = Vec3<S>::UnitY();
};
/// Unit plane normal required. Capsule with identical endpoints is a sphere.
/// At an ambiguous sphere center/capsule axis, a deterministic normal is returned.
template <class S>
SurfaceQueryT<S> surface_query(const GeometryT<S> &geometry, const Vec3<S> &point);
struct JointCollider {
  int joint = -1;
  double radius = 0;
};
template <class S> struct PenetrationT {
  std::size_t collider = 0, obstacle = 0;
  int joint = -1;
  S depth = 0;
  Vec3<S> normal = Vec3<S>::UnitY();
};
template <class S>
std::vector<PenetrationT<S>> penetrations(const PoseT<S> &pose,
                                          const std::vector<JointCollider> &colliders,
                                          const std::vector<GeometryT<S>> &obstacles);
struct PenetrationOptions {
  int max_iterations = 12;
  double tolerance = 1e-4;
  IKOptions solver;
};
template <class S> struct PenetrationCorrectionT {
  PoseT<S> pose;
  int iterations = 0;
  SolverStatus status = SolverStatus::IterationLimit;
  std::vector<PenetrationT<S>> remaining;
  std::vector<S> position_residuals, orientation_residuals; // Preserved targets.
};
/// Iteratively generates separation targets for joint-centered spheres. Existing
/// target requests are solved simultaneously. Fixed translations, no mesh/bone
/// collision detection, dynamics, or guarantee of global feasibility.
template <class S>
PenetrationCorrectionT<S> correct_penetrations(const PoseT<S> &pose,
                                               const std::vector<JointCollider> &colliders,
                                               const std::vector<GeometryT<S>> &obstacles,
                                               const std::vector<IKTargetT<S>> &preserve = {},
                                               const PenetrationOptions &options = {});
using Plane = PlaneT<double>;
using Sphere = SphereT<double>;
using Capsule = CapsuleT<double>;
using Geometry = GeometryT<double>;
} // namespace anima
