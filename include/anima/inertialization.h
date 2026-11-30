// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once
#include "types.h"
namespace anima {
/// Local translations/scales and parent-frame angular velocities, per second.
template <class S> struct PoseVelocityT {
  std::vector<Vec3<S>> translation, rotation, scale;
  std::map<int, std::vector<S>> morph;
};
template <class S> PoseVelocityT<S> zero_velocity(const PoseT<S> &pose);
/// Backward finite difference, using shortest interframe quaternion differences.
template <class S>
PoseVelocityT<S> pose_velocity(const PoseT<S> &previous, const PoseT<S> &current, double interval);
struct InertializationOptions {
  bool limit_overshoot = false;
};
template <class S> struct InertialTransitionT {
  PoseT<S> layout;
  std::vector<Vec3<S>> translation, rotation, scale;
  PoseVelocityT<S> velocity;
  std::map<int, std::vector<S>> morph;
  double duration = 0;
  std::optional<PoseVelocityT<S>> channel_duration;
  std::size_t clamped_velocity_channels = 0, shortened_channels = 0;
};
/// Finite-duration quintic offset decay, inspired by Bollo (GDC 2018). This
/// variant fixes duration and zero initial offset acceleration; it does not use
/// the presentation's per-channel overshoot limiting. Rotation offsets use SO(3)
/// Jacobians to match the supplied initial parent-frame angular velocity.
template <class S>
InertialTransitionT<S>
begin_inertialization(const PoseT<S> &source, const PoseVelocityT<S> &source_velocity,
                      const PoseT<S> &target, const PoseVelocityT<S> &target_velocity,
                      double duration);
/// Limit each local scalar offset monotonically to zero. Toward-target velocities
/// are preserved by shortening channel duration when necessary. Away-from-target
/// velocities (including nonzero velocity at zero offset) are clamped to zero and
/// counted in the returned state. This trades velocity continuity for an offset
/// bound in those incompatible cases. Rotation bounds apply to log components,
/// not world joint speed; a changing destination can still introduce extrema.
template <class S>
InertialTransitionT<S>
begin_inertialization(const PoseT<S> &source, const PoseVelocityT<S> &source_velocity,
                      const PoseT<S> &target, const PoseVelocityT<S> &target_velocity,
                      double duration, const InertializationOptions &options);
/// Evaluate against the moving destination pose at elapsed seconds. Elapsed >=
/// duration returns destination unchanged. Explicit time makes replay/stateless
/// seeking possible; a new transition can capture the previous output/velocity.
template <class S>
PoseT<S> inertialize(const InertialTransitionT<S> &transition, const PoseT<S> &destination,
                     double elapsed);
using PoseVelocity = PoseVelocityT<double>;
using InertialTransition = InertialTransitionT<double>;
} // namespace anima
