// SPDX-License-Identifier: MPL-2.0
// See LICENSE in the libanima source distribution.
#pragma once
#include "surface_points.h"
#include <array>
#include <optional>
namespace anima {
template <class S> struct StickHandT {
  int wrist = -1, palm = -1;
  std::array<std::array<int, 4>, 5> digits;
  S scale = 1;
  Mat3<S> local_basis = Mat3<S>::Identity(); // Palm box axes in the palm joint's frame.
  Vec3<S> half_extents() const { return scale * Vec3<S>(S(.045), S(.019), S(.047)); }
  S radius(int digit) const { return scale * S(digit == 0 ? .011 : digit == 4 ? .0095 : .0105); }
};
template <class S> struct StickGeometryT {
  S height = 0, body_radius = 0;
  std::vector<S> bone_radii, joint_radii;
  std::vector<StickHandT<S>> hands;
};
/// Dimensions used by the rounded stick viewer, derived from the rest skeleton.
/// An empty selection uses all joints; a selection uses nearest selected parents.
/// The returned data are editable for custom renderers; modifying them does not
/// change an existing viewer. Articulated palm recognition uses the supplied
/// humanoid or standalone hand's named hierarchy. Imported meshes should use surface selection.
template <class S>
StickGeometryT<S> stick_geometry(const SkeletonT<S> &skeleton,
                                 const std::vector<int> &selection = {});
/// Surface point on a displayed terminal joint sphere, along the incoming bone
/// by default. Explicit direction is world-space in the calibration pose.
/// Requires a leaf/end joint and unit pose scales; zero-length links are errors.
/// A supplied local offset bypasses direction/radius selection as a manual override.
/// Does not model the optional special head display or a rounded palm box.
template <class S>
SkinPointT<S> stick_tip_point(const PoseT<S> &calibration, int tip,
                              const std::optional<Vec3<S>> &world_direction = {},
                              const std::optional<Vec3<S>> &local_override = {});
using StickGeometry = StickGeometryT<double>;
using StickHand = StickHandT<double>;
} // namespace anima
