// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "limb_setup.h"
#include "motion.h"
#include <limits>

namespace anima {
enum class QuadrupedGait { Walk, Trot, Gallop };
enum class BipedGait { Walk, Run };
/// Touchdown offsets in cycles; duty factors are stance fractions in (0,1).
/// Arrays follow the caller's selected foot order. Values remain editable.
struct GaitPattern {
  std::vector<double> touchdown, duty_factor;
};
/// Order: front right, front left, hind right, hind left. Gallop is a
/// stylized left-lead transverse pattern, not a species-specific motion model.
GaitPattern quadruped_gait(QuadrupedGait gait);
/// Order: right, left. Walk has overlapping support; run has flight intervals.
GaitPattern biped_gait(BipedGait gait);
struct GaitOptions {
  double period = 1;      // Seconds per complete stride, not per footstep.
  double speed = .45;     // Forward metres/second; stride distance = speed * period.
  double foot_lift = .10; // World distance above each calibrated ankle height.
  double phase = 0;       // Initial cycle offset.
  double body_bounce = 0; // Optional nonnegative kinematic root excursion in metres.
};
template <class S> struct GaitRigT {
  PoseT<S> calibration;
  int root = 0;
  Vec3<S> forward = Vec3<S>::UnitZ(), up = Vec3<S>::UnitY();
  std::vector<LimbSetupT<S>> limbs;
};
/// Captures stance positions, foot orientations, and bend planes from a bent
/// calibration pose. Select foot order explicitly; ancestry determines chains.
/// Unresolved bends require a supplied limb hint. Forward/up are world directions.
template <class S>
GaitRigT<S> setup_gait(const PoseT<S> &calibration, const std::vector<int> &feet,
                       const std::vector<LimbSetupHintsT<S>> &hints = {}, int root = 0,
                       const Vec3<S> &forward = Vec3<S>::UnitZ(),
                       const Vec3<S> &up = Vec3<S>::UnitY());
template <class S> struct GaitSampleT {
  PoseT<S> pose;
  std::vector<Vec3<S>> foot_targets;
  std::vector<double> phases;
  std::vector<bool> stance;
  std::vector<S> residuals;
  bool reached = true; // IK tolerance only; does not establish dynamic balance.
};
/// Stateless straight-line gait. Fixed world anchors during stance, smooth
/// forward swing between them, and two-bone IK. Timing changes describe a new
/// motion; use retime() for an existing clip or blend between generated clips.
/// Negative time is rejected. Unreachable targets return reached=false and residuals.
template <class S>
GaitSampleT<S> sample_gait(const GaitRigT<S> &rig, const GaitPattern &pattern, double time,
                           const GaitOptions &options = {});
/// Bake poses and exact stance event intervals. Throws for unreachable targets
/// rather than exporting a clip with unreported foot-placement errors.
template <class S>
SampledMotionT<S> generate_gait(const GaitRigT<S> &rig, const GaitPattern &pattern, double duration,
                                double fps = 60, const GaitOptions &options = {});
/// Centroidal rigid-body state and unilateral foot supports, in world metres, kg, and seconds.
struct BalanceState {
  Eigen::Vector3d center = Eigen::Vector3d::Zero(), velocity = Eigen::Vector3d::Zero(),
                  angular_momentum = Eigen::Vector3d::Zero();
  Eigen::Quaterniond orientation = Eigen::Quaterniond::Identity();
};
struct BalanceSupport {
  Eigen::Vector3d position = Eigen::Vector3d::Zero(), normal = Eigen::Vector3d::UnitY();
};
struct BalanceOptions {
  double mass = 70, friction = .7, normal_force_limit = std::numeric_limits<double>::infinity();
  double position_gain = 36, velocity_gain = 12, rotation_gain = 16, angular_gain = 8;
  int force_iterations = 160, substeps = 4;
  double gravity = 9.81;
};
struct BalanceStep {
  std::vector<Eigen::Vector3d> forces;
  std::vector<std::size_t> support_indices; // Input supports, or gait limbs in a baked step.
  Eigen::Vector3d resultant = Eigen::Vector3d::Zero(), torque = Eigen::Vector3d::Zero();
  double force_error = 0, torque_error = 0;
};
/// Integrates only gravity and solved contact forces. Limits apply per support.
BalanceStep step_balance(BalanceState &, const std::vector<BalanceSupport> &,
                         const Eigen::Vector3d &target_center,
                         const Eigen::Vector3d &target_velocity, const Eigen::Vector3d &gravity,
                         double inertia, double dt, const BalanceOptions & = {});
template <class S> struct BalancedGaitT {
  SampledMotionT<S> motion;
  std::vector<BalanceState> states;
  // Time-averaged stance forces and torque per substep. support_indices refers to rig limbs.
  std::vector<BalanceStep> steps;
  double max_foot_error = 0, max_center_error = 0;
};
/// Generates stance and swing automatically from the gait pattern. Contact forces
/// accelerate the body in a periodic centroidal solution. IK reconstructs articulated poses.
/// A force cap that cannot support the mass raises a domain error.
template <class S>
BalancedGaitT<S> generate_balanced_gait(const GaitRigT<S> &, const GaitPattern &, double duration,
                                        double fps = 60, const GaitOptions & = {},
                                        const BalanceOptions & = {});
using GaitRig = GaitRigT<double>;
using GaitSample = GaitSampleT<double>;
} // namespace anima
