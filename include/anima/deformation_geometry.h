// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "delta_mush.h"
#include "mesh_collision.h"
#include "whole_body.h"
namespace anima {
enum class GeometryDeformation { LinearBlend, DualQuaternion, DirectDeltaMush };
struct DeformationGeometryOptions {
  GeometryDeformation method = GeometryDeformation::LinearBlend;
  /// Empty uses method for every mesh; otherwise one entry per character mesh.
  std::vector<GeometryDeformation> mesh_methods;
  DeltaMushOptions delta_mush;
  /// Zero chooses a scalar-type-dependent central-difference step. Rotations
  /// use radians and translations use the character's length unit.
  double derivative_step = 0;
};
namespace detail {
template <class S> struct DeformationGeometryData;
}
/// Immutable owned geometry/binding snapshot. Reprepare after changing assets
/// or options. Evaluations keep no mutable shared cache and can run concurrently.
template <class S> class DeformationGeometryT {
public:
  DeformationGeometryT() = default;
  const CharacterT<S> &character() const;
  const DeformationGeometryOptions &options() const;
  GeometryDeformation method(std::size_t mesh) const;
  const std::shared_ptr<const detail::DeformationGeometryData<S>> &data() const { return data_; }

private:
  std::shared_ptr<const detail::DeformationGeometryData<S>> data_;
  template <class T>
  friend DeformationGeometryT<T> prepare_deformation_geometry(const CharacterT<T> &,
                                                              const DeformationGeometryOptions &);
};
template <class S>
DeformationGeometryT<S> prepare_deformation_geometry(const CharacterT<S> &,
                                                     const DeformationGeometryOptions & = {});
/// Same positions as the selected public deformer, in world coordinates. DDM
/// reuses its prepared rest shape when possible and prepares changed morph shapes
/// explicitly per evaluation; animated DDM morphs therefore cost preprocessing.
template <class S>
DeformedMeshT<S> deform_geometry(const DeformationGeometryT<S> &, const PoseT<S> &,
                                 std::size_t mesh);
template <class S>
Vec3<S> deformation_point(const DeformationGeometryT<S> &, const PoseT<S> &, const MeshLandmark &);
/// Central differences of the actual deformed barycentric point, using the
/// same postmultiplied rotation/parent-frame translation variables as whole-body IK.
/// Numerical derivatives are local; at a deformation branch discontinuity they
/// are not a differentiability guarantee. Solvers re-evaluate actual residuals.
template <class S>
Matrix<S> deformation_point_jacobian(const DeformationGeometryT<S> &, const PoseT<S> &,
                                     const MeshLandmark &, const PoseVariables &);
template <class S>
IKTermT<S> deformation_target(const DeformationGeometryT<S> &, const MeshLandmark &,
                              const Vec3<S> &target, double tolerance = 1e-4);
/// Desired second point minus first, both evaluated with their selected deformers.
template <class S>
IKTermT<S> deformation_relationship(const DeformationGeometryT<S> &, const MeshLandmark &first,
                                    const MeshLandmark &second, const Vec3<S> &displacement,
                                    double tolerance = 1e-4);
/// n dot (first - second) >= distance. The normal is normalized; distance is
/// measured along that unit normal. Used by the sequence clearance solver.
template <class S>
IKTermT<S> deformation_separation(const DeformationGeometryT<S> &, const MeshLandmark &first,
                                  const MeshLandmark &second, const Vec3<S> &normal, S distance,
                                  double tolerance = 1e-4);
template <class S>
CollisionSurfaceT<S> collision_surface(const DeformationGeometryT<S> &, const PoseT<S> &,
                                       const std::vector<std::size_t> &meshes = {});
/// Conservative displacement radius around the midpoint for each selected vertex
/// over the shortest-arc/linear interpolation of the endpoint poses. LBS supports
/// signed and animated affine scales. DQS/DDM require unit local scales and
/// proper rigid skin matrices. Nullopt denotes
/// a DQS hemisphere or DDM rotation ambiguity, not a collision-free interval.
/// Uses analytic hierarchy/morph bounds and normalization/eigenvector perturbation
/// bounds. Floating-point tolerances apply; this is not an exact-arithmetic proof.
template <class S>
std::optional<double> deformation_displacement_bound(const DeformationGeometryT<S> &,
                                                     const PoseT<S> &begin, const PoseT<S> &end,
                                                     const std::vector<std::size_t> &meshes = {});
using DeformationGeometry = DeformationGeometryT<double>;
using DeformationGeometryf = DeformationGeometryT<float>;
} // namespace anima
