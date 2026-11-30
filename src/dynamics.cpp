// SPDX-License-Identifier: MPL-2.0
#include "capsule_ray.h"
#include "cloth_contacts.h"
#include <Eigen/SVD>
#include <algorithm>
#include <anima/dynamics.h>
#include <anima/motion.h>
#include <cmath>
#include <map>
#include <set>
namespace anima {
namespace {
using V = Eigen::Vector3d;
using Indices = std::pair<std::size_t, std::size_t>;
bool nonnegative(double x) {
  return std::isfinite(x) && x >= 0;
}
void check_model(const DynamicsModel &m) {
  const auto n = m.masses.size();
  if (!n || m.radii.size() != n || m.rest_positions.rows() != Eigen::Index(n) ||
      m.rest_positions.cols() != 3 || !m.rest_positions.allFinite())
    throw std::invalid_argument("Invalid dynamics particles");
  for (std::size_t i = 0; i < n; ++i)
    if (!(m.masses[i] > 0) || !std::isfinite(1 / m.masses[i]) || !std::isfinite(m.masses[i]) ||
        !nonnegative(m.radii[i]))
      throw std::invalid_argument("Invalid particle mass or radius");
  for (Eigen::Index f = 0; f < m.cloth_triangles.rows(); ++f) {
    auto row = m.cloth_triangles.row(f);
    if (row.minCoeff() < 0 || size_t(row.maxCoeff()) >= n || row[0] == row[1] || row[1] == row[2] ||
        row[0] == row[2])
      throw std::invalid_argument("Invalid cloth triangle");
  }
  for (const auto &edge : m.links)
    if (edge.first >= n || edge.second >= n || edge.first == edge.second ||
        !nonnegative(edge.length) || !nonnegative(edge.compliance))
      throw std::invalid_argument("Invalid dynamics link");
}
void check_state(const DynamicsModel &m, const DynamicsState &s) {
  if (s.positions.rows() != m.rest_positions.rows() || s.positions.cols() != 3 ||
      s.velocities.rows() != m.rest_positions.rows() || s.velocities.cols() != 3 ||
      !s.positions.allFinite() || !s.velocities.allFinite() || !std::isfinite(s.time))
    throw std::invalid_argument("Invalid dynamics state");
}
void link(DynamicsModel &m, std::size_t i, std::size_t j, double compliance) {
  const double length = (m.rest_positions.row(i) - m.rest_positions.row(j)).stableNorm();
  if (!std::isfinite(length))
    throw std::overflow_error("Nonfinite rest length");
  m.links.push_back({i, j, length, compliance});
}
struct ParticleContact {
  double depth;
  V normal, velocity;
};
template <class F>
void contact_points(const V &position, const V &previous, double radius, double time,
                    const DynamicsOptions &o, F &&visit) {
  for (const auto &p : o.planes)
    visit(ParticleContact{p.offset + p.normal.dot(time * p.velocity - position) + radius, p.normal,
                          p.velocity});
  for (const auto &capsule : o.capsules) {
    const V a = capsule.first + time * capsule.velocity, axis = capsule.second - capsule.first;
    const double length = axis.stableNorm();
    const V unit = length > 0 ? V(axis / length) : V::Zero();
    const V center = a + std::clamp((position - a).dot(unit), 0., length) * unit;
    const V away = position - center;
    const double distance = away.stableNorm();
    V normal;
    if (distance > 0)
      normal = away / distance;
    else {
      normal = previous - center;
      normal -= unit * unit.dot(normal);
      if (normal.stableNorm() > 1e-12)
        normal.normalize();
      else
        normal = length > 0 ? V(unit.unitOrthogonal()) : V::UnitY();
    }
    visit(ParticleContact{radius + capsule.radius - distance, normal, capsule.velocity});
  }
  for (const auto &mesh : o.meshes) {
    const V origin = mesh.offset + time * mesh.velocity;
    const V local = position - origin;
    const auto near = mesh_distance(mesh.surface, local);
    if (!near)
      continue;
    const bool inside = near->location == MeshPointLocation::Inside;
    const double depth = radius + (inside ? near->distance : -near->distance);
    if (depth <= 0)
      continue;
    V n = near->normal;
    if (near->distance > 0)
      n = (inside ? -1. : 1.) * (local - near->point) / near->distance;
    else if (n.dot(previous - position) < 0)
      n = -n;
    visit(ParticleContact{depth, n, mesh.velocity});
  }
}
} // namespace
DynamicsState rest_dynamics(const DynamicsModel &m) {
  check_model(m);
  return {m.rest_positions, Matrix<double>::Zero(m.rest_positions.rows(), 3), 0};
}
DynamicsStep step_dynamics(const DynamicsModel &m, DynamicsState &state, double dt,
                           const DynamicsOptions &o, const std::vector<DynamicsPin> &pins,
                           const Matrix<double> &forces) {
  check_model(m);
  check_state(m, state);
  if (!(dt > 0) || !std::isfinite(dt) || !std::isfinite(state.time + dt) ||
      state.time + dt <= state.time || o.substeps < 1 || o.iterations < 1 ||
      !o.gravity.allFinite() || !nonnegative(o.drag) || !nonnegative(o.friction) ||
      (forces.size() &&
       (forces.rows() != state.positions.rows() || forces.cols() != 3 || !forces.allFinite())))
    throw std::invalid_argument("Invalid dynamics step");
  const double h = dt / o.substeps;
  if (!(h * h > 0) || !std::isfinite(h * h))
    throw std::invalid_argument("Unrepresentable dynamics substep");
  for (const auto &p : o.planes)
    if (!p.normal.allFinite() || std::abs(p.normal.norm() - 1) > 1e-8 || !p.velocity.allFinite() ||
        !std::isfinite(p.offset))
      throw std::invalid_argument("Invalid support plane");
  for (const auto &c : o.capsules)
    if (!c.first.allFinite() || !c.second.allFinite() || !(c.second - c.first).allFinite() ||
        !c.velocity.allFinite() || !nonnegative(c.radius))
      throw std::invalid_argument("Invalid capsule");
  for (const auto &mesh : o.meshes)
    if (!mesh.offset.allFinite() || !mesh.velocity.allFinite() ||
        mesh.surface.topology().triangles == mesh.surface.topology().degenerate_triangles)
      throw std::invalid_argument("Invalid dynamics mesh support");
  const auto n = m.masses.size();
  std::vector<double> weight(n);
  for (std::size_t i = 0; i < n; ++i)
    weight[i] = 1 / m.masses[i];
  for (const auto &pin : pins) {
    if (pin.particle >= n || !pin.target.allFinite() || weight[pin.particle] == 0)
      throw std::invalid_argument("Invalid or duplicate dynamics pin");
    weight[pin.particle] = 0;
  }
  auto next = state;
  DynamicsStep result;
  detail::ClothContacts self(m, o);
  std::vector<double> multipliers(m.links.size());
  const double decay = std::exp(-h * o.drag);
  for (int sub = 0; sub < o.substeps; ++sub) {
    const Matrix<double> previous = next.positions;
    for (std::size_t j = 0; j < n; ++j) {
      if (weight[j] == 0)
        continue;
      next.velocities.row(j) *= decay;
      next.velocities.row(j) += h * o.gravity.transpose();
      if (forces.size())
        next.velocities.row(j) += h * weight[j] * forces.row(j);
      next.positions.row(j) += h * next.velocities.row(j);
    }
    const double fraction = double(sub + 1) / o.substeps, elapsed = (sub + 1) * h;
    for (const auto &p : pins)
      next.positions.row(p.particle) =
          (1 - fraction) * state.positions.row(p.particle) + fraction * p.target.transpose();
    // Constrain the predicted sweep as well as contact at the final position.
    // The tangent plane at first impact is supporting for a convex capsule.
    for (std::size_t j = 0; j < n; ++j)
      if (weight[j] != 0) {
        const V old = previous.row(j);
        for (const auto &c : o.capsules) {
          const V step = next.positions.row(j).transpose() - old - h * c.velocity;
          const double distance = step.stableNorm(), radius = m.radii[j] + c.radius;
          if (!(distance > 0 && radius > 0))
            continue;
          const V direction = step / distance;
          const auto hit = detail::capsule_ray(c.first + (elapsed - h) * c.velocity,
                                               c.second + (elapsed - h) * c.velocity, radius, old,
                                               direction, distance, true);
          if (hit) {
            const V remaining = (distance - hit->distance) * direction;
            const double removed = std::max(0., -remaining.dot(hit->normal));
            const V tangent = remaining + removed * hit->normal;
            next.positions.row(j) += (removed * hit->normal).transpose();
            if (tangent.stableNorm() > 0)
              next.positions.row(j) -=
                  (std::min(1., o.friction * removed / tangent.stableNorm()) * tangent).transpose();
          }
        }
      }
    std::fill(multipliers.begin(), multipliers.end(), 0.);
    for (int iteration = 0; iteration < o.iterations; ++iteration) {
      for (std::size_t k = 0; k < m.links.size(); ++k) {
        const auto &e = m.links[k];
        const double movable = weight[e.first] + weight[e.second];
        if (movable == 0)
          continue;
        V delta = next.positions.row(e.second) - next.positions.row(e.first);
        const double length = delta.stableNorm();
        if (length > 0)
          delta /= length;
        else if (e.length > 0) {
          delta = m.rest_positions.row(e.second) - m.rest_positions.row(e.first);
          if (delta.norm() == 0)
            delta = V::UnitX();
          else
            delta.normalize();
        } else
          continue;
        const double softness = e.compliance / (h * h);
        if (!std::isfinite(softness))
          throw std::overflow_error("Unrepresentable link compliance");
        const double d_lambda =
            (-(length - e.length) - softness * multipliers[k]) / (movable + softness);
        multipliers[k] += d_lambda;
        next.positions.row(e.first) -= weight[e.first] * d_lambda * delta.transpose();
        next.positions.row(e.second) += weight[e.second] * d_lambda * delta.transpose();
      }
      self.project(previous, next.positions, weight, result);
      for (std::size_t j = 0; j < n; ++j)
        if (weight[j] != 0) {
          const V old = previous.row(j);
          for (const auto &mesh : o.meshes) {
            const V from = old - mesh.offset - (elapsed - h) * mesh.velocity;
            const V travel = next.positions.row(j).transpose() - old - h * mesh.velocity;
            const double distance = travel.stableNorm();
            if (!(distance > 0))
              continue;
            const V direction = travel / distance;
            auto hit = sphere_cast(mesh.surface, from, direction, distance, m.radii[j]);
            if (hit) {
              const V remaining = (distance - hit->distance) * direction;
              const double inward = std::max(0., -remaining.dot(hit->normal));
              const V tangent = remaining + inward * hit->normal;
              next.positions.row(j) += (inward * hit->normal).transpose();
              const double length = tangent.stableNorm();
              if (length > 0)
                next.positions.row(j) -=
                    (std::min(1., o.friction * inward / length) * tangent).transpose();
            }
          }
          contact_points(next.positions.row(j), old, m.radii[j], elapsed, o,
                         [&](const ParticleContact &c) {
                           if (c.depth <= 0)
                             return;
                           next.positions.row(j) += (c.depth * c.normal).transpose();
                           V slip = next.positions.row(j).transpose() - old - h * c.velocity;
                           slip -= c.normal * c.normal.dot(slip);
                           const double distance = slip.stableNorm();
                           if (distance > 0)
                             next.positions.row(j) -=
                                 (std::min(1., o.friction * c.depth / distance) * slip).transpose();
                         });
        }
    }
    next.velocities = (next.positions - previous) / h;
    if (!next.positions.allFinite() || !next.velocities.allFinite())
      throw std::overflow_error("Dynamics step overflow");
  }
  next.time = state.time + dt;
  self.measure(next.positions, result);
  for (const auto &e : m.links)
    result.max_link_error = std::max(
        result.max_link_error,
        std::abs((next.positions.row(e.first) - next.positions.row(e.second)).stableNorm() -
                 e.length));
  for (std::size_t j = 0; j < n; ++j) {
    result.kinetic_energy += .5 * m.masses[j] * next.velocities.row(j).squaredNorm();
    contact_points(next.positions.row(j), state.positions.row(j), m.radii[j], dt, o,
                   [&](const ParticleContact &c) {
                     if (!std::isfinite(c.depth))
                       throw std::overflow_error("Nonfinite contact distance");
                     result.max_penetration = std::max(result.max_penetration, c.depth);
                   });
  }
  if (!std::isfinite(result.kinetic_energy) || !std::isfinite(result.max_link_error))
    throw std::overflow_error("Nonfinite dynamics diagnostics");
  state = std::move(next);
  return result;
}
DynamicsModel make_cloth_dynamics(const Matrix<double> &v,
                                  const Eigen::Matrix<int, Eigen::Dynamic, 3, Eigen::RowMajor> &tri,
                                  const ClothDynamicsOptions &o) {
  if (v.cols() != 3 || !v.rows() || !v.allFinite() || !tri.rows() || !(o.surface_density > 0) ||
      !std::isfinite(o.surface_density) || !nonnegative(o.radius) ||
      !nonnegative(o.stretch_compliance) || !nonnegative(o.bend_compliance))
    throw std::invalid_argument("Invalid cloth input");
  DynamicsModel m;
  m.rest_positions = v;
  m.cloth_triangles = tri;
  m.masses.resize(v.rows());
  m.radii.assign(v.rows(), o.radius);
  std::map<Indices, std::vector<int>> neighbors;
  std::set<std::array<int, 3>> faces;
  for (Eigen::Index f = 0; f < tri.rows(); ++f) {
    std::array<int, 3> ids{tri(f, 0), tri(f, 1), tri(f, 2)};
    auto sorted = ids;
    std::sort(sorted.begin(), sorted.end());
    if (sorted[0] < 0 || sorted[2] >= v.rows() || sorted[0] == sorted[1] ||
        sorted[1] == sorted[2] || !faces.insert(sorted).second)
      throw std::invalid_argument("Invalid cloth face");
    const V ab = v.row(ids[1]) - v.row(ids[0]), ac = v.row(ids[2]) - v.row(ids[0]);
    const double mass = ab.cross(ac).stableNorm() * o.surface_density / 6;
    if (!(mass > 0) || !std::isfinite(mass))
      throw std::invalid_argument("Degenerate cloth face");
    for (int k = 0; k < 3; ++k) {
      m.masses[ids[k]] += mass;
      neighbors[std::minmax(ids[k], ids[(k + 1) % 3])].push_back(ids[(k + 2) % 3]);
    }
  }
  for (const auto &edge : neighbors) {
    link(m, edge.first.first, edge.first.second, o.stretch_compliance);
    if (edge.second.size() > 2)
      throw std::invalid_argument("Cloth requires manifold edges");
    if (edge.second.size() == 2)
      link(m, edge.second[0], edge.second[1], o.bend_compliance);
  }
  check_model(m);
  return m;
}
template <class S>
ArticulatedDynamicsT<S> make_articulated_dynamics(const PoseT<S> &pose,
                                                  const ArticulatedDynamicsOptions &o) {
  validate(pose);
  const auto origins = joint_positions(pose);
  const auto orientations = forward_rotations(pose);
  const auto n = origins.size();
  if (!(o.total_mass > 0) || !std::isfinite(o.total_mass) || !(o.radius_fraction > 0) ||
      !std::isfinite(o.radius_fraction) || !nonnegative(o.link_compliance) ||
      (!o.joint_masses.empty() && o.joint_masses.size() != n) ||
      n > std::size_t(std::numeric_limits<Eigen::Index>::max()) / 4)
    throw std::invalid_argument("Invalid articulated body setup");
  ArticulatedDynamicsT<S> rig;
  rig.reference = pose;
  rig.frame_particles.resize(n);
  auto &m = rig.model;
  m.rest_positions.resize(4 * n, 3);
  m.masses.resize(4 * n);
  m.radii.resize(4 * n);
  std::vector<double> lengths(n), incoming(n);
  double longest = 0;
  for (std::size_t i = 0; i < n; ++i) {
    const int parent = pose.skeleton->joints()[i].parent;
    if (parent >= 0) {
      incoming[i] = (origins[i] - origins[parent]).template cast<double>().stableNorm();
      longest = std::max(longest, incoming[i]);
      lengths[parent] = std::max(lengths[parent], incoming[i]);
    }
  }
  for (std::size_t i = 0; i < n; ++i)
    lengths[i] = std::max({lengths[i], incoming[i] * .25, longest * .025, .001});
  double total_length = 0;
  for (double length : lengths)
    total_length += length;
  for (std::size_t i = 0; i < n; ++i) {
    const double radius = lengths[i] * o.radius_fraction;
    const double mass =
        o.joint_masses.empty() ? o.total_mass * (lengths[i] / total_length) : o.joint_masses[i];
    const V origin = origins[i].template cast<double>();
    m.rest_positions.row(i) = origin;
    m.masses[i] = .4 * mass;
    m.radii[i] = radius;
    for (int axis = 0; axis < 3; ++axis) {
      const auto k = n + 3 * i + axis;
      rig.frame_particles[i][axis] = k;
      m.rest_positions.row(k) =
          origin + orientations[i].template cast<double>() * (radius * V::Unit(axis));
      m.masses[k] = .2 * mass;
      m.radii[k] = 0;
    }
  }
  for (std::size_t i = 0; i < n; ++i) {
    const auto &frame = rig.frame_particles[i];
    for (int k = 0; k < 3; ++k) {
      link(m, i, frame[k], o.link_compliance);
      for (int other = 0; other < k; ++other)
        link(m, frame[other], frame[k], o.link_compliance);
    }
    const int parent = pose.skeleton->joints()[i].parent;
    if (parent >= 0) {
      link(m, parent, i, o.link_compliance);
      for (auto k : rig.frame_particles[parent])
        link(m, k, i, o.link_compliance);
    }
  }
  check_model(m);
  return rig;
}
template <class S>
PoseT<S> dynamics_pose(const ArticulatedDynamicsT<S> &rig, const DynamicsState &s) {
  validate(rig.reference);
  check_model(rig.model);
  check_state(rig.model, s);
  auto pose = rig.reference;
  const auto n = pose.skeleton->size();
  if (rig.frame_particles.size() != n || s.positions.rows() < Eigen::Index(n))
    throw std::invalid_argument("Invalid articulated frame mapping");
  std::vector<Quat<S>> orientations(n);
  for (int j : pose.skeleton->traversal()) {
    Eigen::Matrix3d frame;
    for (int k = 0; k < 3; ++k) {
      const auto marker = rig.frame_particles[j][k];
      if (marker >= std::size_t(s.positions.rows()))
        throw std::out_of_range("Invalid material point");
      frame.col(k) = s.positions.row(marker) - s.positions.row(j);
    }
    const Eigen::JacobiSVD<Eigen::Matrix3d> fit(frame, Eigen::ComputeFullU | Eigen::ComputeFullV);
    if (!fit.singularValues().allFinite() ||
        fit.singularValues()[1] <= 1e-12 * fit.singularValues()[0])
      throw std::domain_error("Collapsed body frame cannot determine a rotation");
    Eigen::Matrix3d u = fit.matrixU();
    if (u.determinant() * fit.matrixV().determinant() < 0)
      u.col(2) *= -1;
    orientations[j] = Quat<S>((u * fit.matrixV().transpose()).template cast<S>()).normalized();
    const int parent = pose.skeleton->joints()[j].parent;
    pose.local[j].rotation =
        parent < 0 ? orientations[j]
                   : (orientations[parent].conjugate() * orientations[j]).normalized();
    if (parent < 0)
      pose.local[j].translation = s.positions.row(j).template cast<S>().transpose();
  }
  validate(pose);
  return pose;
}
template <class S>
DynamicsBakeT<S> bake_dynamics(const SampledMotionT<S> &input, const DynamicsBakeOptions &o) {
  validate(input);
  const auto rig = make_articulated_dynamics(sample(input, input.start), o.bodies);
  const auto n = input.skeleton->size();
  auto state = rest_dynamics(rig.model);
  auto points = [&](const PoseT<S> &pose) {
    Matrix<double> x(4 * n, 3);
    const auto rotations = forward_rotations(pose);
    const auto origins = joint_positions(pose);
    for (std::size_t i = 0; i < n; ++i) {
      const V origin = origins[i].template cast<double>();
      x.row(i) = origin;
      for (int axis = 0; axis < 3; ++axis)
        x.row(rig.frame_particles[i][axis]) =
            origin + rotations[i].template cast<double>() * (rig.model.radii[i] * V::Unit(axis));
    }
    return x;
  };
  std::set<int> unique;
  for (auto j : o.driven_joints)
    if (j < 0 || std::size_t(j) >= n || !unique.insert(j).second)
      throw std::invalid_argument("Invalid or duplicate driven joint");
  if (o.inherit_initial_velocity && input.frames() > 1)
    state.velocities =
        (points(sample(input, input.start + input.interval)) - state.positions) / input.interval;
  DynamicsBakeT<S> result;
  result.motion = input;
  for (std::size_t f = 1; f < input.frames(); ++f) {
    auto options = o.solver;
    const double elapsed = double(f - 1) * input.interval;
    for (auto &mesh : options.meshes)
      mesh.offset += elapsed * mesh.velocity;
    for (auto &p : options.planes)
      p.offset += elapsed * p.normal.dot(p.velocity);
    for (auto &c : options.capsules) {
      c.first += elapsed * c.velocity;
      c.second += elapsed * c.velocity;
    }
    std::vector<DynamicsPin> pins;
    if (!unique.empty()) {
      const auto x = points(sample(input, input.start + double(f) * input.interval));
      for (auto j : unique) {
        pins.push_back({std::size_t(j), x.row(j)});
        for (auto k : rig.frame_particles[j])
          pins.push_back({k, x.row(k)});
      }
    }
    result.steps.push_back(step_dynamics(rig.model, state, input.interval, options, pins));
    auto pose = dynamics_pose(rig, state);
    // A driven child may be translated relative to its simulated parent.
    // Reconstruct its local transform from the requested world pose so FK in
    // the baked clip and the external kinematic target agree.
    if (!unique.empty()) {
      const auto source = sample(input, input.start + double(f) * input.interval);
      const auto want = joint_positions(source);
      const auto want_r = forward_rotations(source);
      std::vector<Mat4<S>> globals(n, Mat4<S>::Identity());
      std::vector<Quat<S>> rotations(n, Quat<S>::Identity());
      for (auto j : input.skeleton->traversal()) {
        auto &local = pose.local[j];
        const auto parent = input.skeleton->joints()[j].parent;
        if (unique.count(j)) {
          local.scale = source.local[j].scale;
          if (parent < 0) {
            local.translation = want[j];
            local.rotation = want_r[j];
          } else {
            const auto linear = globals[parent].template block<3, 3>(0, 0);
            const Vec3<S> delta = want[j] - globals[parent].template block<3, 1>(0, 3);
            const auto inverse = linear.fullPivLu();
            if (!inverse.isInvertible())
              throw std::domain_error("Driven joint has singular parent world frame");
            local.translation = inverse.solve(delta);
            local.rotation = (rotations[parent].conjugate() * want_r[j]).normalized();
          }
        }
        if (parent < 0) {
          globals[j] = local.matrix();
          rotations[j] = local.rotation;
        } else {
          globals[j] = globals[parent] * local.matrix();
          rotations[j] = (rotations[parent] * local.rotation).normalized();
        }
      }
    }
    std::copy(pose.local.begin(), pose.local.end(), result.motion.frame(f).begin());
  }
  validate(result.motion);
  return result;
}
template DynamicsBakeT<float> bake_dynamics(const SampledMotionT<float> &,
                                            const DynamicsBakeOptions &);
template DynamicsBakeT<double> bake_dynamics(const SampledMotionT<double> &,
                                             const DynamicsBakeOptions &);
#define INSTANTIATE(S)                                                                             \
  template ArticulatedDynamicsT<S> make_articulated_dynamics(const PoseT<S> &,                     \
                                                             const ArticulatedDynamicsOptions &);  \
  template PoseT<S> dynamics_pose(const ArticulatedDynamicsT<S> &, const DynamicsState &);
INSTANTIATE(float)
INSTANTIATE(double)
#undef INSTANTIATE
} // namespace anima
