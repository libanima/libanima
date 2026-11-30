// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "motion_fitting.h"
#include "processing.h"

namespace anima {
enum class QuaternionOrder { WXYZ, XYZW };
enum class RotationSpace { Local, World };
/// Columns follow joints, independent of skeleton storage/traversal order.
/// Source skeleton rest transforms use the same axes and length unit as arrays.
/// interval and unit_scale must be supplied. Identity basis denotes library axes;
/// use up_axis_basis() or an orthogonal matrix for other conventions/reflections.
template <class S> struct JointTrackLayoutT {
  std::vector<std::string> joints;
  double start = 0, interval = 0;
  S unit_scale = 0;                    // Source length unit expressed in metres.
  Mat3<S> basis = Mat3<S>::Identity(); // Source coordinates -> library coordinates.
};
/// Frame-major F x (4J) quaternions, with optional F x (3J) LOCAL translations.
/// Omitted translations and scales use the supplied skeleton's rest values. By default
/// every joint needs a rotation. Explicitly allow reference joints to retain the
/// rest local rotations of joints absent from layout. World rotations mean the
/// product of rotation channels along the hierarchy, as in forward_rotations().
/// Rotations must be unit length within 1e-4 and are normalized for roundoff only.
/// No IK is applied. Basis conversion also converts the skeleton. Unsupported
/// shear from a basis change of a nonuniform scale is rejected. Coordinate
/// conversion uses decompose_trs() and rejects singular transforms.
template <class S>
SampledMotionT<S> motion_from_rotations(std::shared_ptr<const SkeletonT<S>> source_skeleton,
                                        const Matrix<S> &rotations,
                                        const JointTrackLayoutT<S> &layout, QuaternionOrder order,
                                        RotationSpace space,
                                        const Matrix<S> &local_translations = {},
                                        bool allow_reference_joints = false);
/// Also supply F x (3J) LOCAL scale factors in the same joint order. Values must
/// be finite; signed and zero scales are retained. Factors are dimensionless,
/// so unit_scale does not multiply them. Pass an empty translation or scale
/// matrix to retain its rest values. The rotation, layout, and conversion rules
/// above also apply; coordinate conversion rejects singular transforms and shear.
template <class S>
SampledMotionT<S> motion_from_rotations(std::shared_ptr<const SkeletonT<S>> source_skeleton,
                                        const Matrix<S> &rotations,
                                        const JointTrackLayoutT<S> &layout, QuaternionOrder order,
                                        RotationSpace space, const Matrix<S> &local_translations,
                                        const Matrix<S> &local_scales,
                                        bool allow_reference_joints = false);

template <class S> struct JointObservationInputT {
  std::shared_ptr<const SkeletonT<S>> skeleton; // Converted library-space skeleton.
  MotionObservationsT<S> observations;
  std::size_t frames = 0;
  double start = 0, interval = 0;
};
/// WORLD joint origins, F x (3J), with optional F x J confidence in [0,1].
/// No confidence array means every observation is available with weight one.
/// Nonfinite positions are allowed only at explicitly zero-confidence samples.
/// Converts units/axes once, preserves absent samples, and does not infer twist,
/// contacts, joint correspondence, or anatomical limits from point positions.
template <class S>
JointObservationInputT<S>
observations_from_positions(std::shared_ptr<const SkeletonT<S>> source_skeleton,
                            const Matrix<S> &world_positions, const JointTrackLayoutT<S> &layout,
                            const Matrix<S> &confidence = {});
template <class S>
MotionFitResultT<S> fit_motion(const JointObservationInputT<S> &input,
                               const MotionFitOptions &options = {});
/// Initial motion must already use the converted skeleton and the same time grid.
template <class S>
MotionFitResultT<S> fit_motion(const SampledMotionT<S> &initial,
                               const JointObservationInputT<S> &input,
                               const MotionFitOptions &options = {});
using JointTrackLayout = JointTrackLayoutT<double>;
using JointObservationInput = JointObservationInputT<double>;
} // namespace anima
