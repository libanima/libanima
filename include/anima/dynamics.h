// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "kinematics.h"
#include "mesh_collision.h"
#include <array>

namespace anima {
/// Compliant distance constraints on particles in metres, kilograms, and seconds.
/// A zero compliance enforces the rest length to solver tolerance.
struct DynamicsLink {
  std::size_t first = 0, second = 0;
  double length = 0, compliance = 0;
};
struct DynamicsModel {
  Matrix<double> rest_positions;
  std::vector<double> masses, radii;
  std::vector<DynamicsLink> links;
  Eigen::Matrix<int, Eigen::Dynamic, 3, Eigen::RowMajor> cloth_triangles;
};
struct DynamicsState {
  Matrix<double> positions, velocities;
  double time = 0;
};
struct DynamicsPin {
  std::size_t particle = 0;
  Eigen::Vector3d target = Eigen::Vector3d::Zero(); // Position at the end of this update.
};
struct DynamicsPlane {
  Eigen::Vector3d normal = Eigen::Vector3d::UnitY();
  double offset = 0; // Initial plane n dot x = offset; normal must have unit length.
  Eigen::Vector3d velocity = Eigen::Vector3d::Zero();
};
struct DynamicsCapsule {
  Eigen::Vector3d first = Eigen::Vector3d::Zero(), second = Eigen::Vector3d::Zero();
  double radius = .1;
  Eigen::Vector3d velocity = Eigen::Vector3d::Zero(); // Translation during this update.
};
struct DynamicsMesh {
  CollisionSurfaceT<double> surface;
  Eigen::Vector3d offset = Eigen::Vector3d::Zero(), velocity = Eigen::Vector3d::Zero();
};
struct DynamicsOptions {
  int substeps = 4, iterations = 12;
  Eigen::Vector3d gravity{0, -9.81, 0};
  double drag = 0, friction = .5;
  std::vector<DynamicsPlane> planes;
  std::vector<DynamicsCapsule> capsules;
  bool self_collision = true; // Uses cloth topology, thickness, and inverse masses.
  std::size_t max_self_collision_pairs = 1000000; // Broad-phase overlaps per solver iteration.
  std::vector<DynamicsMesh> meshes; // Two-sided open surfaces or solid closed obstacles.
};
struct DynamicsStep {
  double max_link_error = 0, max_penetration = 0, kinetic_energy = 0;
  double max_self_penetration = 0;
  std::size_t self_contact_projections = 0;
};
DynamicsState rest_dynamics(const DynamicsModel &);
/// Integrate gravity and optional per-particle forces (newtons). Project distance
/// constraints with the XPBD multiplier update of Macklin et al. (2016).
/// Pins move from their initial position to the supplied target over dt.
/// Contact and friction use particle radii and the supplied moving supports.
/// Residuals describe the final substep, including pinned/support conflicts.
DynamicsStep step_dynamics(const DynamicsModel &, DynamicsState &, double dt,
                           const DynamicsOptions &options = {},
                           const std::vector<DynamicsPin> &pins = {},
                           const Matrix<double> &forces = {});

struct ClothDynamicsOptions {
  double surface_density = .25, radius = .002, stretch_compliance = 1e-7, bend_compliance = .001;
};
/// Distribute triangle area to vertex masses. Edge lengths resist stretch. An
/// opposing-vertex distance across each manifold interior edge resists folding.
/// Positions and velocities can be passed directly to a mesh or a custom deformer.
DynamicsModel
make_cloth_dynamics(const Matrix<double> &vertices,
                    const Eigen::Matrix<int, Eigen::Dynamic, 3, Eigen::RowMajor> &triangles,
                    const ClothDynamicsOptions &options = {});

struct ArticulatedDynamicsOptions {
  double total_mass = 70, radius_fraction = .1, link_compliance = 0;
  std::vector<double> joint_masses; // Optional joint-body masses in kilograms.
};
template <class S> struct ArticulatedDynamicsT {
  DynamicsModel model;
  PoseT<S> reference;
  // The first N particles are the skeletal joints. Each joint has three
  // additional material points to retain twist as the body rotates.
  std::vector<std::array<std::size_t, 3>> frame_particles;
};
/// Build articulated bodies with ball joints from the supplied pose. Body shape
/// uses distances among frame points and their child anchors. Mass distribution
/// defaults to estimated segment length. Applications may supply measured masses.
template <class S>
ArticulatedDynamicsT<S> make_articulated_dynamics(const PoseT<S> &,
                                                  const ArticulatedDynamicsOptions &options = {});
/// Fit proper joint rotations to the simulated frames. The pose retains the
/// calibrated local bone offsets, scale channels, and source morph weights.
template <class S> PoseT<S> dynamics_pose(const ArticulatedDynamicsT<S> &, const DynamicsState &);
struct DynamicsBakeOptions {
  ArticulatedDynamicsOptions bodies;
  DynamicsOptions solver;
  std::vector<int> driven_joints; // Source world positions and orientations.
  bool inherit_initial_velocity = true;
};
template <class S> struct DynamicsBakeT {
  SampledMotionT<S> motion;
  std::vector<DynamicsStep> steps;
};
/// Simulate the source rig on its own sample clock. Selected joints follow the
/// source targets; free bodies respond to forces, joint geometry, and contacts.
/// The first pose sets body dimensions. Output retains the source event times
/// and morph tracks. Reports identify finite-iteration constraint residuals.
template <class S>
DynamicsBakeT<S> bake_dynamics(const SampledMotionT<S> &, const DynamicsBakeOptions &options = {});
using ArticulatedDynamics = ArticulatedDynamicsT<double>;
} // namespace anima
