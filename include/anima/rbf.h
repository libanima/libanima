// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "motion.h"

namespace anima {
enum class RBFKernel { Gaussian, Cubic };
enum class RBFPolynomial { None, Constant, Affine };
struct RBFOptions {
  RBFKernel kernel = RBFKernel::Gaussian;
  RBFPolynomial polynomial = RBFPolynomial::Affine;
  double width = 1, regularization = 0, rank_tolerance = 1e-12;
  /// Positive scale for each parameter. Empty uses each sample range, or one
  /// for a constant coordinate. Width is in these normalized coordinates.
  Eigen::VectorXd scales;
};
struct RBFModel {
  Eigen::MatrixXd centers, cardinal;
  Eigen::VectorXd origin, scales;
  RBFOptions options;
  double reciprocal_condition = 0, sample_residual = 0;
};
/// Fit cardinal radial bases to rows of an N x D sample matrix. An optional
/// polynomial tail enforces constant/affine reproduction and P^T a = 0.
/// Rejects duplicates, missing polynomial rank, and numerically singular fits.
/// Gaussian without a polynomial decays to zero away from the samples.
RBFModel fit_rbf(const Eigen::MatrixXd &parameters, const RBFOptions &options = {});
/// Signed weights, not clamped convex blending. No hull projection. Regularized
/// fits need not reproduce samples exactly; sample_residual reports that error.
Eigen::VectorXd rbf_weights(const RBFModel &model, const Eigen::VectorXd &parameter);
Eigen::VectorXd interpolate_rbf(const RBFModel &model, const Eigen::MatrixXd &values,
                                const Eigen::VectorXd &parameter);
/// Signed affine pose interpolation in a fixed reference rotation chart.
/// Rotations use q_ref exp(sum_i w_i log(q_ref^-1 q_i)); reference defaults to
/// the first sample. Require a constant/affine polynomial, common morph channels,
/// and rotations strictly below pi from the chosen reference. Extrapolated
/// scales must remain positive. This is not the complete Rose et al. system.
template <class S>
PoseT<S> interpolate_pose(const RBFModel &model, const std::vector<PoseT<S>> &poses,
                          const Eigen::VectorXd &parameter, std::size_t reference = 0);
/// Sample pre-aligned clips at a common time, then interpolate_pose. Timing and
/// contacts are deliberately separate operations; clips must share their range.
template <class S>
PoseT<S> interpolate_motion(const RBFModel &model, const std::vector<SampledMotionT<S>> &motions,
                            const Eigen::VectorXd &parameter, double time,
                            std::size_t reference = 0);
} // namespace anima
