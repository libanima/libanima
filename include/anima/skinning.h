// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once
#include "types.h"
namespace anima {
/// CPU reference implementation. Positions are N x 3, weights are N x J,
/// and skin_matrices[j] maps mesh positions into the desired output space.
/// For glTF world output: skin_matrices[j] = global_pose[j] * inverse_bind[j].
/// Each weight row must be nonnegative and sum to one. No silent normalization.
template <class S>
Eigen::Matrix<S, Eigen::Dynamic, 3>
linear_blend_skinning(const Eigen::Matrix<S, Eigen::Dynamic, 3> &positions,
                      const Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic> &weights,
                      const std::vector<Mat4<S>> &skin_matrices);
/// Rigid transforms only; rejects scale, reflection, and shear.
template <class S>
Eigen::Matrix<S, Eigen::Dynamic, 3>
dual_quaternion_skinning(const Eigen::Matrix<S, Eigen::Dynamic, 3> &positions,
                         const Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic> &weights,
                         const std::vector<Mat4<S>> &skin_matrices);
template <class S>
Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic>
normalize_weights(const Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic> &weights);
template <class S> struct PrunedWeightsT {
  Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic> weights;
  /// Fraction of the original row mass removed before renormalization.
  Eigen::Matrix<S, Eigen::Dynamic, 1> removed_mass;
};
/// Normalize nonnegative input, retain at most max_influences weights >= minimum_weight,
/// and renormalize. Ties prefer the smaller joint index. If the threshold removes
/// every influence, retain the strongest one. Zero-mass rows are errors.
template <class S>
PrunedWeightsT<S> prune_weights(const Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic> &weights,
                                std::size_t max_influences = 4, S minimum_weight = S(0));
} // namespace anima
