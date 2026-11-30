// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "character.h"
#include "rbf.h"
namespace anima {
template <class S> struct PoseSpaceModelT {
  SkinnedMeshT<S> mesh;
  std::shared_ptr<const SkeletonT<S>> skeleton;
  std::vector<int> drivers, frames;
  RBFModel interpolation;
  Eigen::MatrixXd corrections; // Samples x (3 * vertices), in per-vertex joint frames.
  SkinningMethod skinning = SkinningMethod::LinearBlend;
};
/// Continuous, sign-invariant six-dimensional representation of each selected
/// local joint rotation. Translations and scale do not drive the deformation.
template <class S>
Eigen::VectorXd pose_parameters(const PoseT<S> &pose, const std::vector<int> &drivers);
/// Default displacement frame: dominant skin influence, or mesh_node when
/// unskinned (-1 denotes the world frame). Ties choose the first palette entry.
template <class S>
std::vector<int> corrective_frames(const SkinnedMeshT<S> &mesh, const SkeletonT<S> &skeleton);
/// Fit Gaussian RBF corrections from world-space sculpted vertices at example
/// poses. Empty frames infers dominant influences; explicit frames override it.
/// Width is measured in the concatenated six-dimensional rotation coordinates;
/// optional parameter scales stretch this metric. Requires distinct driver poses.
/// Uses one shared driver space and width, unlike the per-vertex, layered spaces
/// in Lewis et al. (2000). Zero-valued rest examples can anchor the neutral pose.
template <class S>
PoseSpaceModelT<S> fit_pose_space(const SkinnedMeshT<S> &mesh, const std::vector<PoseT<S>> &poses,
                                  const std::vector<Matrix<S>> &sculpts,
                                  const std::vector<int> &drivers, double width = 1,
                                  const Eigen::VectorXd &parameter_scales = {},
                                  const std::vector<int> &frames = {},
                                  SkinningMethod method = SkinningMethod::LinearBlend);
template <class S>
Matrix<S> pose_space_displacements(const PoseSpaceModelT<S> &model, const PoseT<S> &pose);
/// Skin the original mesh and add interpolated, transformed corrections.
/// Rebuilds surface normals and, when UVs are present, the texture tangent frame.
template <class S>
DeformedMeshT<S> deform_pose_space(const PoseSpaceModelT<S> &model, const PoseT<S> &pose);
using PoseSpaceModel = PoseSpaceModelT<double>;
} // namespace anima
