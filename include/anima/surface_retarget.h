// SPDX-License-Identifier: MPL-2.0
// See LICENSE in the libanima source distribution.
#pragma once
#include "priority_ik.h"
#include "retarget_constraints.h"

namespace anima {
struct MeshLandmark {
  std::size_t mesh = 0;
  int triangle = 0;
  Eigen::Vector3d barycentric = Eigen::Vector3d(1, 0, 0);
};
/// Mesh landmarks are rebound each frame, including animated morph weights.
/// SkinPoint alternatives support procedural characters without triangle meshes.
template <class S> using SurfaceLandmarkT = std::variant<SkinPointT<S>, MeshLandmark>;
template <class S>
SkinPointT<S> bind_landmark(const CharacterT<S> &character, const PoseT<S> &pose,
                            const SurfaceLandmarkT<S> &landmark);
template <class S> struct SurfaceCorrespondenceT {
  SurfaceLandmarkT<S> source, target;
};
struct SurfaceRelationship {
  std::size_t first = 0, second = 0; // Indices into correspondences.
  double scale = 1, weight = 1;      // Explicit source displacement scale, not inferred anatomy.
};
template <class S> struct SurfaceContactT {
  std::size_t correspondence = 0;
  double begin = 0, end = 0, fade_in = 0, fade_out = 0;
  Vec3<S> local_point = Vec3<S>::Zero(); // Object-local contact anchor, in meters.
  ReferenceFrameT<S> reference;
  S weight = 1;
};
template <class S> struct SurfaceObstacleT {
  std::size_t correspondence = 0;
  GeometryT<S> geometry; // World-space plane, sphere, or capsule.
  S clearance = 0, weight = 1;
};
template <class S> struct SurfaceRetargetOptionsT {
  RetargetOptions transfer;
  PriorityIKOptions solver;
  std::vector<SurfaceCorrespondenceT<S>> correspondences;
  std::vector<SurfaceRelationship> relationships;
  std::vector<SurfaceContactT<S>> contacts;
  std::vector<SurfaceObstacleT<S>> obstacles;
  bool preserve_posture = true;
};
template <class S> struct SurfaceContactReportT {
  std::size_t contact = 0;
  double strength = 0;
  Vec3<S> local_position = Vec3<S>::Zero(); // Solved point in moving object frame.
  S requested_error = 0, effective_error = 0;
  S sliding_speed = 0; // Object-relative point speed in m/s, across consecutive active samples.
  bool velocity_valid = false;
};
template <class S> struct SurfaceRetargetFrameT {
  SolverStatus status = SolverStatus::Converged;
  std::vector<IKPriorityReportT<S>> levels;
  int contact_level = -1, relationship_level = -1, posture_level = -1;
  std::vector<SurfaceContactReportT<S>> contacts;
};
template <class S> struct SurfaceRetargetPoseT {
  PoseT<S> baseline, pose;
  MappingReport mapping;
  SurfaceRetargetFrameT<S> report;
};
/// Rest-relative skeletal transfer followed by surface correction. Priorities:
/// (1) contacts and sampled obstacle clearance, (2) source surface displacements
/// rotated by transfer.world_alignment, (3) baseline local-rotation preference.
/// Caller supplies anatomical/mesh correspondences and contact anchors. Contacts
/// with fades use effective goals interpolated from the baseline surface position.
/// Solver adjusts rotations only; transfer defines root position and bone offsets.
/// transfer.limits and solver.limits must address distinct joints; both are enforced
/// during correction. Default active joints exclude roots and end sites.
template <class S>
SurfaceRetargetPoseT<S> retarget_surface_pose(const CharacterT<S> &source, const PoseT<S> &pose,
                                              const CharacterT<S> &target, const SkeletonMap &map,
                                              const SurfaceRetargetOptionsT<S> &options,
                                              double time = 0);
template <class S> struct SurfaceRetargetResultT {
  SampledMotionT<S> baseline, motion;
  MappingReport mapping;
  std::vector<SurfaceRetargetFrameT<S>> reports;
  std::vector<std::string> warnings; // Propagated from skeletal/morph transfer.
};
/// Per-frame correction, with object-relative contact diagnostics. No temporal
/// optimization, dense collision guarantee, automatic shape correspondence, or
/// dynamics. Contact intervals must lie within the motion. Events and mapped morph
/// channels follow the existing skeletal retarget operation.
template <class S>
SurfaceRetargetResultT<S> retarget_surfaces(const CharacterT<S> &source,
                                            const SampledMotionT<S> &motion,
                                            const CharacterT<S> &target, const SkeletonMap &map,
                                            const SurfaceRetargetOptionsT<S> &options);
using SurfaceLandmark = SurfaceLandmarkT<double>;
using SurfaceCorrespondence = SurfaceCorrespondenceT<double>;
using SurfaceContact = SurfaceContactT<double>;
using SurfaceObstacle = SurfaceObstacleT<double>;
using SurfaceRetargetOptions = SurfaceRetargetOptionsT<double>;
using SurfaceRetargetResult = SurfaceRetargetResultT<double>;
} // namespace anima
