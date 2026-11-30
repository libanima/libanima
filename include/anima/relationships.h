// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "landmarks.h"
namespace anima {
template <class S> struct SurfaceDescriptorT {
  Vec3<S> position = Vec3<S>::Zero();
  Mat3<S> axes = Mat3<S>::Identity(); // Columns: normal, tangent, binormal.
};
/// Material points with frames derived from deformed triangle winding and its
/// first edge. Same landmark order/topology maintains correspondence. Degenerate
/// triangles are errors. Uses face normals, not the paper's interpolated normals.
template <class S>
std::vector<SurfaceDescriptorT<S>> surface_descriptors(const CharacterT<S> &environment,
                                                       const PoseT<S> &pose,
                                                       const std::vector<MeshLandmark> &landmarks);
/// Collect a fixed descriptor set from nearest surface points along selected
/// joint trajectories. Empty joints selects non-end joints. Empty spacing (zero)
/// uses 2.5% of the first pose's bounding diagonal. Deduplication is only within
/// the same triangle, to avoid merging opposite sides of thin surfaces.
/// This convenience sampler is not the coverage/geodesic sampler of the paper.
template <class S>
std::vector<MeshLandmark>
sample_relationship_surface(const CharacterT<S> &environment, const PoseT<S> &environment_pose,
                            const SampledMotionT<S> &motion, const std::vector<int> &joints = {},
                            double spacing = 0, int frame_stride = 1);
template <class S> struct RelationshipPointT {
  Matrix<S> offsets; // Descriptor-frame coordinates of this point.
  std::vector<S> weights;
  bool covered = false;
};
template <class S> struct RelationshipEncodingT {
  std::vector<RelationshipPointT<S>> points;
  std::size_t descriptors = 0;
};
/// Encode points with normalized facing * distance-falloff weights. The falloff
/// spans nearest distance to nearest distance + window (metres). Coincident
/// descriptors receive equal weight. Back-facing terms are clamped to zero;
/// a point with no usable descriptors is reported uncovered, not invented.
/// Relative-vector representation follows Al-Asqhar et al. (2013), Eqs. 1-6;
/// coincident/back-face handling and the downstream prioritized IK are choices here.
template <class S>
RelationshipEncodingT<S> encode_relationships(const Matrix<S> &points,
                                              const std::vector<SurfaceDescriptorT<S>> &descriptors,
                                              S window);
/// Reconstruct covered points from corresponding new surface frames. Each
/// uncovered point returns nullopt, allowing an explicit caller fallback.
template <class S>
std::vector<std::optional<Vec3<S>>>
decode_relationships(const RelationshipEncodingT<S> &encoding,
                     const std::vector<SurfaceDescriptorT<S>> &descriptors);
template <class S> struct RelationshipAdaptationT {
  PriorityIKResultT<S> result;
  std::vector<int> uncovered_joints;
  std::vector<IKTargetT<S>> targets;
};
/// Capture selected source joint relationships and solve on a compatible target
/// pose. Empty joints selects non-end joints. Zero window uses one quarter of
/// source joint bounding diagonal. Higher priorities are preserved by the IK
/// hierarchy. Translations/scales remain fixed; a final posture level preserves
/// the target's initial rotations when compatible with the relationship targets.
/// Returns achieved residuals; neither coverage nor convergence proves collision
/// avoidance. For different hierarchies, decode and map targets explicitly.
template <class S>
RelationshipAdaptationT<S>
adapt_relationships(const PoseT<S> &source, const PoseT<S> &target,
                    const std::vector<SurfaceDescriptorT<S>> &old_surface,
                    const std::vector<SurfaceDescriptorT<S>> &new_surface,
                    const std::vector<int> &joints = {}, S window = 0,
                    const PriorityIKOptions &options = {},
                    const std::vector<IKPriorityT<S>> &higher_priorities = {});
using SurfaceDescriptor = SurfaceDescriptorT<double>;
} // namespace anima
