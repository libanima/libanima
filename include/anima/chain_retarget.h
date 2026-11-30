// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "retarget.h"
namespace anima {
struct ChainRotationState {
  std::vector<double> twist_angles; // Unwrapped radians; one entry per supplied chain.
  void reset() { twist_angles.clear(); }
};
/// Reference arc-length coordinates. Zero-length segments use uniform coordinates.
/// Nodes may have intermediate helper ancestors; each next node must descend from the last.
template <class S>
std::vector<double> chain_parameters(const PoseT<S> &reference, const std::vector<int> &chain);
/// Build consecutive chains from endpoint choices, with automatic parameterization.
template <class S>
RotationChain make_rotation_chain(const PoseT<S> &source_reference, int source_root, int source_tip,
                                  const PoseT<S> &target_reference, int target_root, int target_tip,
                                  ChainRotationMode mode = ChainRotationMode::Full);
/// Full mode interpolates aligned source channel-orientation deltas along each chain.
/// Orientations are products of local quaternion channels (forward_rotations),
/// independent of scale/reflection and hierarchy-induced shear in full affine FK.
/// Twist mode keeps root/terminal world rotations from base and distributes only
/// root-relative source twist over a straight target reference chain. Intermediate
/// world rotations follow the base root swing; terminal orientation stays intact.
/// Translations/scales and joints outside the specified chains retain their local
/// transforms. Chains have disjoint target nodes and compatible reference rigs.
/// Finite signed/zero scales are allowed; geometric twist axes must remain defined.
/// Explicit parameters control the distribution.
/// Optional state unwraps twist across sequential poses with < pi change per step;
/// reset state when changing clips, chain settings, or traversal order. A single
/// pose uses the principal twist. A 180-degree swing with undefined twist throws.
/// This rotation transfer does not enforce endpoint positions or joint limits.
template <class S>
PoseT<S>
transfer_chain_rotations(const PoseT<S> &source, const PoseT<S> &source_reference,
                         const PoseT<S> &base, const PoseT<S> &target_reference,
                         const std::vector<RotationChain> &chains,
                         const Eigen::Quaterniond &world_alignment = Eigen::Quaterniond::Identity(),
                         ChainRotationState *state = nullptr);
} // namespace anima
