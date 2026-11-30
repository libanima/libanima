// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "character.h"
#include <array>
namespace anima {
/// Full SVD variant (v0) of Le and Lewis, Direct Delta Mush (2019), with
/// independent rotation/translation smoothing and translation blending.
/// Uses implicit smoothing on the uniform, undirected mesh-edge Laplacian.
/// Parameters are dimensionless because the Laplacian is degree normalized.
struct DeltaMushOptions {
  int iterations = 20;
  double rotation_smoothing = 10;
  double translation_smoothing = 1;
  double translation_blend = .9; // [0,1), zero gives the original DDM model.
  /// Empty means one at every vertex. Each entry must be in [0,1]. Zero
  /// smoothing locks that row of the smoother; zero blend retains DDM there.
  Eigen::VectorXd rotation_weights, translation_weights, blend_weights;
  /// Optional additional undirected vertex connections, e.g. coincident seams.
  /// No proximity welding is applied automatically across disconnected parts.
  Eigen::Matrix<int, Eigen::Dynamic, 2> additional_edges;
};
template <class S> struct DeltaMushInfluenceT {
  int joint = 0;
  /// Upper triangle of the symmetric 4x4 Psi matrix in row-major order:
  /// 00,01,02,03,11,12,13,22,23,33. Coordinates are relative to data.origin.
  std::array<S, 10> moment{};
  S translation_weight = 0; // Independently diffused skin weight.
};
template <class S> struct DeltaMushDataT {
  Matrix<S> positions;
  Vec3<S> origin = Vec3<S>::Zero();
  std::size_t joint_count = 0;
  std::vector<std::vector<DeltaMushInfluenceT<S>>> influences;
  std::vector<S> translation_blend;
};
/// Prepare pose-independent moments by sparse implicit solves, one joint and
/// ten channels at a time. Does not form a dense vertex-by-vertex smoother.
/// Rotation moments are kept separately from translation weights to avoid
/// cancellation as the translation blend approaches one. Storage can still grow to eleven scalars
/// per vertex/joint pair on connected meshes. Weights must be nonnegative and normalized. Isolated
/// vertices retain their original weights. Degenerate triangles are rejected, open meshes allowed.
template <class S>
DeltaMushDataT<S>
prepare_delta_mush(const Matrix<S> &positions,
                   const Eigen::Matrix<int, Eigen::Dynamic, 3, Eigen::RowMajor> &triangles,
                   const Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic> &weights,
                   const DeltaMushOptions &options = {});
/// Evaluate the full local Procrustes solution from cached moments. Matrices
/// map original mesh coordinates to output coordinates and must be proper rigid
/// transforms. Scale/shear/reflection require a different deformation method.
/// At rank below two, the best-fit rotation is completed using the strongest
/// influence's rotation; ties choose its smaller palette index. Optional output
/// identifies those vertices. This is a numerical degeneracy policy, not v2/v4.
template <class S>
Matrix<S> delta_mush_skinning(const DeltaMushDataT<S> &data,
                              const std::vector<Mat4<S>> &skin_matrices,
                              std::vector<int> *rank_deficient_vertices = nullptr);
template <class S> struct DeltaMushModelT {
  DeltaMushDataT<S> data;
  SkinnedMeshT<S> mesh;
  std::shared_ptr<const SkeletonT<S>> skeleton;
  std::vector<S> morph_weights;
};
/// Bake the supplied bind pose's mesh-space morph shape into preprocessing.
/// Uses the mesh's existing inverse binds, not a new binding. Skeleton and
/// morph values must remain compatible during evaluation; reprepare after
/// changing topology, weights, inverse binds, or the morphed rest shape.
template <class S>
DeltaMushModelT<S> prepare_delta_mush(const SkinnedMeshT<S> &mesh, const PoseT<S> &bind_pose,
                                      const DeltaMushOptions &options = {});
/// Recomputes triangle normals. Tangents are omitted and must be rebuilt if
/// needed. A runtime change to the prepared morph values is an explicit error.
template <class S>
DeformedMeshT<S> deform_delta_mush(const DeltaMushModelT<S> &model, const PoseT<S> &pose,
                                   std::vector<int> *rank_deficient_vertices = nullptr);
using DeltaMushData = DeltaMushDataT<double>;
using DeltaMushDataf = DeltaMushDataT<float>;
using DeltaMushModel = DeltaMushModelT<double>;
using DeltaMushModelf = DeltaMushModelT<float>;
} // namespace anima
