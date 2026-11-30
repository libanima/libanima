// SPDX-License-Identifier: MPL-2.0
// See LICENSE in the libanima source distribution.
#pragma once
#include "kinematics.h"
#include "motion.h"
#include <array>
#include <functional>

namespace anima {
/// Periodic latent channel: phase in cycles, frequency in cycles/second.
/// Embedding is amplitude * [sin(2*pi*phase), cos(2*pi*phase)].
/// Offset is the scalar latent signal's mean, not part of the gating embedding.
template <class S> struct PhaseChannelT {
  S phase = 0, amplitude = 0, frequency = 0, offset = 0;
};
template <class S> Eigen::Matrix<S, 2, 1> phase_embedding(const PhaseChannelT<S> &channel);
template <class S> S phase_signal(const PhaseChannelT<S> &channel, double seconds);
template <class S> PhaseChannelT<S> advance_phase(const PhaseChannelT<S> &channel, double seconds);
/// Circular interpolation follows the shortest arc, or the forward cycle when requested.
template <class S>
PhaseChannelT<S> interpolate_phase(const PhaseChannelT<S> &a, const PhaseChannelT<S> &b, S weight,
                                   bool forward_cycle = false);

/// World-space planar root with linear velocity in metres/second.
template <class S> struct PhaseRootT {
  TransformT<S> transform;
  Vec3<S> velocity = Vec3<S>::Zero();
};
/// World transforms and velocities in the model's explicit bone order.
template <class S> struct PhaseFrameT {
  PhaseRootT<S> root;
  std::vector<TransformT<S>> bones;
  std::vector<Vec3<S>> velocities;
};
/// PhaseBetweener LaFAN1 DeepPhases contract: 30 Hz, 22 bones, five contacts,
/// five latent channels, 61 samples over [-1,+1] seconds, keys every five samples.
/// Input 784 floats; output 757 floats. Normalization is embedded in the released ONNX.
/// Bone order: Hips, LeftUpLeg, LeftLeg, LeftFoot, LeftToe, RightUpLeg,
/// RightLeg, RightFoot, RightToe, Spine, Spine1, Spine2, LeftShoulder,
/// LeftArm, LeftForeArm, LeftHand, Neck, Head, RightShoulder, RightArm,
/// RightForeArm, RightHand. Contact order: Hips, LeftHand, RightHand, LeftFoot, RightFoot.
template <class S> struct PhaseInbetweenStateT {
  double time = 0;
  PhaseFrameT<S> frame;
  std::array<PhaseRootT<S>, 61> trajectory;
  std::array<std::array<S, 5>, 61> contacts{};
  std::array<std::array<PhaseChannelT<S>, 5>, 61> phases{};
};
template <class S> struct PhaseTargetT {
  double time = 0;
  PhaseFrameT<S> frame;
};
struct PhaseInbetweenOptions {
  double trajectory_control = .5, trajectory_correction = 1, phase_stability = .5;
  bool preserve_bone_lengths = true; // Reconstruct interior poses with skeleton rest offsets.
  double boundary_blend = .1;        // Fraction of interval at each boundary, in [0,.5].
};
template <class S> using PhasePredictorT = std::function<std::vector<S>(const std::vector<S> &)>;
/// Encode a prepared state without advancing it. The target pose/time condition is explicit.
template <class S>
std::vector<S> phase_inbetween_features(const PhaseInbetweenStateT<S> &state,
                                        const PhaseTargetT<S> &target);
/// Decode a single raw model prediction. Updates contact/phase history, but does not advance root
/// history or run inference. Progress is the normalized elapsed transition time in [0,1].
template <class S>
PhaseInbetweenStateT<S> decode_phase_inbetween(const PhaseInbetweenStateT<S> &state,
                                               const PhaseTargetT<S> &target,
                                               const std::vector<S> &prediction, S progress,
                                               const PhaseInbetweenOptions &options = {});
/// Advance root history, condition future keys on a supplied planar trajectory,
/// run the predictor, and update contacts and latent phases autoregressively.
/// The guide contains pivot and six future keys at 1/6-second spacing.
/// The current and target poses are never substituted for model output inside the interval.
template <class S>
PhaseInbetweenStateT<S> step_phase_inbetween(const PhaseInbetweenStateT<S> &state,
                                             const PhaseTargetT<S> &target, double begin,
                                             const std::array<PhaseRootT<S>, 7> &guide,
                                             const PhasePredictorT<S> &predictor,
                                             const PhaseInbetweenOptions &options = {});
/// Convert a model frame to a local pose using explicit name mapping. Unmapped joints
/// retain rest transforms. Optionally keep rest bone lengths (orientations from prediction).
template <class S>
PoseT<S> phase_pose(const PhaseFrameT<S> &frame, std::shared_ptr<const SkeletonT<S>> skeleton,
                    bool preserve_lengths = false);
template <class S> using PhaseGuideT = std::function<std::array<PhaseRootT<S>, 7>(double)>;
template <class S> struct PhaseInbetweenResultT {
  SampledMotionT<S> motion;
  PhaseInbetweenStateT<S> state; // Raw recurrent state, separate from displayed boundary blending.
};
/// Generate a full interval using the trained predictor. Duration must be a positive
/// multiple of 1/30 s. Output includes both exact supplied endpoint poses. Boundary
/// blending affects only the returned motion; interior states come from the network.
/// Foot locks and ground constraints can be applied with the contact/temporal solvers.
template <class S>
PhaseInbetweenResultT<S>
inbetween_phases(const PhaseInbetweenStateT<S> &initial, const PhaseTargetT<S> &target,
                 std::shared_ptr<const SkeletonT<S>> skeleton, const PhaseGuideT<S> &guide,
                 const PhasePredictorT<S> &predictor, const PhaseInbetweenOptions &options = {});
const std::array<std::string, 22> &phase_bone_names();
using PhaseChannel = PhaseChannelT<double>;
using PhaseRoot = PhaseRootT<double>;
using PhaseFrame = PhaseFrameT<double>;
using PhaseTarget = PhaseTargetT<double>;
using PhaseInbetweenState = PhaseInbetweenStateT<double>;
using PhasePredictor = PhasePredictorT<double>;
} // namespace anima
