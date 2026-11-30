// SPDX-License-Identifier: MPL-2.0
#pragma once
#include <anima/footskate.h>
#include <anima/kinematics.h>
#include <anima/whole_body.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <string>

namespace examples {
namespace ground_support_detail {
inline void check_feet(const anima::Skeleton &skeleton,
                       const std::vector<anima::FootLimb> &feet) {
  if (feet.empty())
    throw std::invalid_argument("Ground support needs identified foot limbs");
  std::set<int> used;
  for (const auto &foot : feet) {
    if (!foot.heel.allFinite() || !foot.toe.allFinite() ||
        (foot.toe - foot.heel).norm() < 1e-6)
      throw std::invalid_argument("Invalid foot sole points");
    for (int k = 0; k < 3; ++k) {
      int joint = foot.chain[k];
      if (joint < 0 || joint >= int(skeleton.size()) || !used.insert(joint).second ||
          skeleton.joints()[joint].end_site ||
          (k && skeleton.joints()[joint].parent != foot.chain[k - 1]))
        throw std::invalid_argument("Foot limbs must be disjoint consecutive chains");
    }
  }
  for (const auto &foot : feet)
    for (int p = skeleton.joints()[foot.chain[0]].parent; p >= 0;
         p = skeleton.joints()[p].parent)
      if (used.count(p))
        throw std::invalid_argument("Nested foot limbs are unsupported");
}
inline void check_plant(const anima::FootPlant &plant, std::size_t count) {
  if (plant.limb >= count || !std::isfinite(plant.begin) || !std::isfinite(plant.end) ||
      plant.end < plant.begin || (!plant.heel && !plant.toe) ||
      (plant.heel && !plant.heel->allFinite()) || (plant.toe && !plant.toe->allFinite()) ||
      (plant.orientation && (!plant.orientation->coeffs().allFinite() ||
                             std::abs(plant.orientation->norm() - 1) > 1e-6)))
    throw std::invalid_argument("Invalid foot plant");
}
inline Eigen::Matrix3d sole_basis(Eigen::Vector3d direction, Eigen::Vector3d up) {
  if (direction.norm() < 1e-6 || up.norm() < 1e-6)
    throw std::invalid_argument("Degenerate flat sole frame");
  direction.normalize();
  up.normalize();
  if (std::abs(direction.dot(up)) > 1e-6)
    throw std::invalid_argument("Flat sole points must lie in the supplied support plane");
  up -= direction * direction.dot(up);
  up.normalize();
  Eigen::Matrix3d basis;
  basis.col(0) = direction;
  basis.col(1) = up;
  basis.col(2) = direction.cross(up);
  return basis;
}
} // namespace ground_support_detail

// The caller explicitly chooses rigid flat soles. Two anchors alone leave roll
// unconstrained; this also aligns the reference sole normal with world up.
// Explicit plant orientations are retained. This does not infer contact intervals.
inline void orient_flat_footplants(const anima::Pose &reference,
                                  const std::vector<anima::FootLimb> &feet,
                                  std::vector<anima::FootPlant> &plants,
                                  const Eigen::Vector3d &up = Eigen::Vector3d::UnitY()) {
  anima::validate(reference);
  ground_support_detail::check_feet(*reference.skeleton, feet);
  if (!up.allFinite() || up.norm() < 1e-6)
    throw std::invalid_argument("Invalid flat sole up direction");
  for (const auto &local : reference.local)
    if (!local.scale.isApprox(Eigen::Vector3d::Ones(), 1e-6))
      throw std::invalid_argument("Flat sole orientation needs unit reference scales");
  const auto rotations = anima::forward_rotations(reference);
  // Validate and prepare on a copy so a rejected request cannot partly edit plants.
  auto oriented = plants;
  for (auto &plant : oriented) {
    ground_support_detail::check_plant(plant, feet.size());
    if (plant.orientation)
      continue;
    if (!plant.heel || !plant.toe)
      throw std::invalid_argument("Flat sole orientation needs both heel and toe anchors");
    const auto &foot = feet[plant.limb];
    const auto local = ground_support_detail::sole_basis(
        foot.toe - foot.heel, rotations[foot.chain[2]].conjugate() * up);
    const auto world = ground_support_detail::sole_basis(*plant.toe - *plant.heel, up);
    if (std::abs((*plant.toe - *plant.heel).norm() - (foot.toe - foot.heel).norm()) > 1e-5)
      throw std::invalid_argument("Flat sole anchor spacing differs from local sole points");
    plant.orientation = Eigen::Quaterniond(world * local.transpose()).normalized();
  }
  plants = std::move(oriented);
}

// A rigid sole also needs its articulated toe joints in the calibration pose.
// Restore those rotations during stance and blend only within the neighboring
// transition windows. Ankle/leg/body channels and all translations stay intact.
inline anima::SampledMotion rigid_sole_motion(const anima::SampledMotion &motion,
                                             const anima::Pose &reference,
                                             const std::vector<anima::FootLimb> &feet,
                                             const std::vector<anima::FootPlant> &plants,
                                             double blend_duration) {
  anima::validate(motion);
  anima::validate(reference);
  ground_support_detail::check_feet(*motion.skeleton, feet);
  if (!anima::compatible(*motion.skeleton, *reference.skeleton) ||
      !std::isfinite(blend_duration) || blend_duration < 0)
    throw std::invalid_argument("Invalid rigid sole reference or blend duration");
  std::vector<std::vector<int>> descendants(feet.size());
  for (std::size_t k = 0; k < feet.size(); ++k)
    for (std::size_t j = 0; j < motion.skeleton->size(); ++j) {
      int parent = motion.skeleton->joints()[j].parent;
      while (parent >= 0 && parent != feet[k].chain[2])
        parent = motion.skeleton->joints()[parent].parent;
      if (parent == feet[k].chain[2])
        descendants[k].push_back(int(j));
    }
  for (const auto &plant : plants) {
    ground_support_detail::check_plant(plant, feet.size());
    if (plant.begin < motion.start || plant.end > motion.end())
      throw std::invalid_argument("Rigid sole plant is outside the motion");
  }
  auto result = motion;
  for (std::size_t f = 0; f < motion.frames(); ++f) {
    const double time = motion.start + f*motion.interval;
    for (std::size_t k = 0; k < feet.size(); ++k) {
      double weight = 0;
      for (const auto &plant : plants) {
        if (plant.limb != k)
          continue;
        const double distance = std::max({plant.begin-time, time-plant.end, 0.});
        const double u = distance <= 1e-10 ? 1. :
                         blend_duration > 0 ? std::clamp(1-distance/blend_duration, 0., 1.) : 0.;
        weight = std::max(weight, u*u*(3-2*u));
      }
      if (weight > 0)
        for (int joint : descendants[k])
          result.frame(f)[joint].rotation = weight == 1 ? reference.local[joint].rotation :
              motion.frame(f)[joint].rotation.slerp(weight, reference.local[joint].rotation).normalized();
    }
  }
  return result;
}

struct FootSurfaceClearanceOptions {
  double ground_height = 0, tolerance = 1e-4, min_foot_weight = .5;
  int max_passes = 8, max_constraints_per_pass = 16;
  // Variables come from the nonplanted limbs; translations and translation bounds
  // are unsupported. Supplied limits on locked joints must already be satisfied.
  anima::WholeBodyOptions solver;
};
struct FootSurfaceFrameReport {
  std::size_t frame = 0, constraints = 0, unresolved_vertices = 0;
  int passes = 0, limb_lifts = 0;
  double minimum_height_before = std::numeric_limits<double>::infinity();
  double minimum_height = std::numeric_limits<double>::infinity();
  double maximum_plant_position_error = 0, maximum_plant_orientation_error = 0;
  double maximum_limit_error = 0;
  anima::SolverStatus solver_status = anima::SolverStatus::Converged;
  bool satisfied = true;
  std::string message;
};
struct FootSurfaceClearance {
  anima::SampledMotion motion;
  std::vector<FootSurfaceFrameReport> frames;
  bool satisfied = true;
};

namespace ground_support_detail {
struct SurfaceVertex {
  std::size_t mesh = 0;
  Eigen::Index vertex = 0;
  std::vector<std::size_t> feet;
};
// Bind a vertex directly, including vertices not referenced by a triangle, so
// the final scan and the optimization see the same imported position arrays.
inline anima::SkinPoint bind_vertex(const anima::SkinnedMesh &mesh, const anima::Pose &pose,
                                    Eigen::Index vertex) {
  Eigen::Vector3d position = mesh.positions.row(vertex).transpose();
  const auto at = pose.morph_weights.find(mesh.mesh_node);
  const auto &weights = at == pose.morph_weights.end() ? mesh.morph_defaults : at->second;
  if (weights.size() != mesh.morph_targets.size())
    throw std::invalid_argument("Surface point morph count mismatch");
  for (std::size_t k = 0; k < weights.size(); ++k)
    if (mesh.morph_targets[k].positions.size())
      position += weights[k] * mesh.morph_targets[k].positions.row(vertex).transpose();
  anima::SkinPoint point;
  if (mesh.joint_nodes.empty())
    point.influences.push_back({mesh.mesh_node, position, 1});
  else
    for (std::size_t k = 0; k < mesh.joint_nodes.size(); ++k)
      if (mesh.weights(vertex, k) > 0)
        point.influences.push_back(
            {mesh.joint_nodes[k],
             mesh.inverse_bind[k].block<3, 3>(0, 0) * position +
                 mesh.inverse_bind[k].block<3, 1>(0, 3), mesh.weights(vertex, k)});
  anima::validate(point, *pose.skeleton);
  return point;
}
struct SurfaceScan {
  double minimum = std::numeric_limits<double>::infinity();
  std::size_t unresolved = 0;
  std::vector<std::pair<double, std::size_t>> candidates; // Depth and vertex inventory index.
};
inline SurfaceScan scan(const anima::Character &character, const anima::Pose &pose,
                        const std::vector<SurfaceVertex> &vertices,
                        const std::vector<int> &active_plants,
                        const FootSurfaceClearanceOptions &options) {
  std::vector<anima::Matrix<double>> deformed;
  for (const auto &mesh : character.meshes)
    deformed.push_back(anima::deform_mesh(mesh, pose).positions);
  SurfaceScan result;
  for (std::size_t i = 0; i < vertices.size(); ++i) {
    const auto &v = vertices[i];
    const double y = deformed[v.mesh](v.vertex, 1);
    result.minimum = std::min(result.minimum, y);
    const double depth = options.ground_height - y;
    if (depth <= options.tolerance)
      continue;
    ++result.unresolved;
    bool movable = false, planted = false;
    for (std::size_t foot : v.feet) {
      movable |= active_plants[foot] < 0;
      planted |= active_plants[foot] >= 0;
    }
    if (movable && !planted)
      result.candidates.emplace_back(depth, i);
  }
  std::sort(result.candidates.begin(), result.candidates.end(), [](const auto &a, const auto &b) {
    return a.first != b.first ? a.first > b.first : a.second < b.second;
  });
  return result;
}
inline void plant_errors(const anima::Pose &pose, const std::vector<anima::FootLimb> &feet,
                          const std::vector<anima::FootPlant> &plants,
                          const std::vector<int> &active, FootSurfaceFrameReport &report) {
  report.maximum_plant_position_error = report.maximum_plant_orientation_error = 0;
  const auto world = anima::forward_kinematics(pose);
  const auto rotations = anima::forward_rotations(pose);
  for (std::size_t i = 0; i < feet.size(); ++i)
    if (active[i] >= 0) {
      const auto &plant = plants[active[i]];
      const int ankle = feet[i].chain[2];
      for (const auto &pair : {std::make_pair(plant.heel, feet[i].heel),
                               std::make_pair(plant.toe, feet[i].toe)})
        if (pair.first) {
          const Eigen::Vector3d point = world[ankle].block<3, 3>(0, 0) * pair.second +
                                        world[ankle].block<3, 1>(0, 3);
          report.maximum_plant_position_error =
              std::max(report.maximum_plant_position_error, (point - *pair.first).norm());
        }
      if (plant.orientation)
        report.maximum_plant_orientation_error = std::max(
            report.maximum_plant_orientation_error,
            rotations[ankle].angularDistance(*plant.orientation));
    }
}
inline double limit_error(const anima::Pose &pose, const std::vector<anima::JointLimit> &limits) {
  const auto projected = anima::enforce_joint_limits(pose, limits);
  double error = 0;
  for (const auto &limit : limits)
    error = std::max(error, pose.local[limit.joint].rotation.angularDistance(
                               projected.local[limit.joint].rotation));
  return error;
}
} // namespace ground_support_detail

// Per-sample LBS/morph surface clearance after foot planting. Only nonplanted
// hip/knee/ankle rotations may change. Root, upper body, planted limbs, toes,
// translations, scales, morphs, and metadata retain their input values.
// Unit-scale swing limbs first use a vertical ankle lift with a retained knee
// pole and ankle orientation, avoiding arbitrary bend choices in adjacent poses.
// Deepest-first constraint batches bound fallback work; every scan covers every
// mesh vertex. Unsupported or unresolved penetrations remain reported failures.
// This does not establish clearance between samples or change contact intervals.
inline FootSurfaceClearance clear_unplanted_foot_surface(
    const anima::Character &character, const anima::SampledMotion &motion,
    const std::vector<anima::FootLimb> &feet, const std::vector<anima::FootPlant> &plants,
    const FootSurfaceClearanceOptions &options = {}) {
  using namespace anima;
  using namespace ground_support_detail;
  validate(character);
  validate(motion);
  if (!compatible(*character.skeleton, *motion.skeleton) || character.meshes.empty())
    throw std::invalid_argument("Ground support requires compatible character meshes and motion");
  check_feet(*motion.skeleton, feet);
  if (!std::isfinite(options.ground_height) || !std::isfinite(options.tolerance) ||
      options.tolerance <= 0 || !std::isfinite(options.min_foot_weight) ||
      options.min_foot_weight <= 0 || options.min_foot_weight > 1 || options.max_passes < 0 ||
      options.max_constraints_per_pass < 1 || options.solver.variables ||
      !options.solver.translation_bounds.empty() ||
      !std::isfinite(options.solver.orientation_tolerance) || options.solver.orientation_tolerance <= 0)
    throw std::invalid_argument("Invalid foot surface clearance options");
  std::vector<std::vector<int>> active(motion.frames(), std::vector<int>(feet.size(), -1));
  for (std::size_t i = 0; i < plants.size(); ++i) {
    check_plant(plants[i], feet.size());
    if (plants[i].begin < motion.start - 1e-10 || plants[i].end > motion.end() + 1e-10)
      throw std::invalid_argument("Foot plant lies outside the motion");
    bool sampled = false;
    for (std::size_t f = 0; f < motion.frames(); ++f) {
      const double time = motion.start + f * motion.interval;
      if (time < plants[i].begin - 1e-10 || time > plants[i].end + 1e-10)
        continue;
      auto &at = active[f][plants[i].limb];
      if (at >= 0)
        throw std::invalid_argument("Overlapping sampled foot plants");
      at = int(i);
      sampled = true;
    }
    if (!sampled)
      throw std::invalid_argument("Foot plant contains no stored sample");
  }
  std::vector<SurfaceVertex> vertices;
  for (std::size_t m = 0; m < character.meshes.size(); ++m) {
    const auto &mesh = character.meshes[m];
    for (Eigen::Index v = 0; v < mesh.positions.rows(); ++v) {
      SurfaceVertex item{m, v, {}};
      for (std::size_t foot = 0; foot < feet.size(); ++foot) {
        auto below = [&](int joint) {
          while (joint >= 0 && joint != feet[foot].chain[2])
            joint = motion.skeleton->joints()[joint].parent;
          return joint >= 0;
        };
        double weight = mesh.joint_nodes.empty() ? double(below(mesh.mesh_node)) : 0;
        for (std::size_t j = 0; j < mesh.joint_nodes.size(); ++j)
          if (below(mesh.joint_nodes[j]))
            weight += mesh.weights(v, j);
        if (weight >= options.min_foot_weight)
          item.feet.push_back(foot);
      }
      vertices.push_back(std::move(item));
    }
  }
  FootSurfaceClearance result;
  result.motion = motion;
  for (std::size_t f = 0; f < motion.frames(); ++f) {
    auto initial = sample(motion, motion.start + f * motion.interval);
    initial.local.assign(motion.frame(f).begin(), motion.frame(f).end());
    for (const auto &track : motion.morph_weights)
      for (Eigen::Index k = 0; k < track.second.cols(); ++k)
        initial.morph_weights[track.first][k] = track.second(f, k);
    Pose current = initial, best = initial;
    FootSurfaceFrameReport report;
    report.frame = f;
    auto current_scan = scan(character, current, vertices, active[f], options);
    auto best_scan = current_scan;
    report.minimum_height_before = current_scan.minimum;
    WholeBodyOptions solver = options.solver;
    solver.position_tolerance = std::min(solver.position_tolerance, options.tolerance);
    solver.variables = PoseVariables{};
    for (std::size_t foot = 0; foot < feet.size(); ++foot)
      if (active[f][foot] < 0)
        for (int joint : feet[foot].chain)
          if (motion.skeleton->joints()[joint].parent >= 0)
            solver.variables->rotations.push_back(joint);
    std::set<int> allowed(solver.variables->rotations.begin(), solver.variables->rotations.end());
    const auto limited = enforce_joint_limits(initial, solver.limits);
    bool locked_limit = false;
    for (const auto &limit : solver.limits)
      if (!allowed.count(limit.joint) && initial.local[limit.joint].rotation.angularDistance(
                                             limited.local[limit.joint].rotation) >
                                            solver.orientation_tolerance)
        locked_limit = true;
    solver.limits.erase(std::remove_if(solver.limits.begin(), solver.limits.end(),
                                      [&](const auto &limit) { return !allowed.count(limit.joint); }),
                         solver.limits.end());
    IKPriority preserve, clearance, posture;
    for (std::size_t foot = 0; foot < feet.size(); ++foot)
      if (active[f][foot] >= 0) {
        const auto &plant = plants[active[f][foot]];
        const int ankle = feet[foot].chain[2];
        if (plant.heel)
          preserve.point_targets.push_back({joint_point<double>(ankle, feet[foot].heel), *plant.heel, 1});
        if (plant.toe)
          preserve.point_targets.push_back({joint_point<double>(ankle, feet[foot].toe), *plant.toe, 1});
        if (plant.orientation)
          preserve.targets.push_back({ankle, {}, plant.orientation});
      }
    for (const auto &local : initial.local)
      posture.reference_rotations.push_back(local.rotation);
    plant_errors(initial, feet, plants, active[f], report);
    if (locked_limit)
      report.message = "A locked joint violates a supplied limit";
    else if (report.maximum_plant_position_error > options.tolerance ||
             report.maximum_plant_orientation_error > solver.orientation_tolerance)
      report.message = "Input planted anchors or orientations are unresolved";
    std::set<std::size_t> constrained;
    if (report.message.empty())
      for (int pass = 0; pass < options.max_passes && current_scan.unresolved; ++pass) {
        bool lifted = false;
        bool unit_scales = true;
        for (const auto &local : current.local)
          unit_scales &= local.scale.isApprox(Eigen::Vector3d::Ones(), 1e-6);
        if (unit_scales)
          for (std::size_t foot = 0; foot < feet.size(); ++foot) {
            if (active[f][foot] >= 0)
              continue;
            double depth = 0;
            for (const auto &candidate : current_scan.candidates) {
              const auto &members = vertices[candidate.second].feet;
              if (std::find(members.begin(), members.end(), foot) != members.end())
                depth = std::max(depth, candidate.first);
            }
            if (depth <= options.tolerance)
              continue;
            const auto &chain = feet[foot].chain;
            const auto positions = joint_positions(current);
            const auto rotations = forward_rotations(current);
            IKOptions lift;
            lift.method = IKMethod::TwoBone;
            lift.chain.assign(chain.begin(), chain.end());
            const auto previous = f ? sample(result.motion, motion.start+(f-1)*motion.interval) : initial;
            const auto old_positions = joint_positions(previous);
            lift.pole_target = positions[chain[0]]+old_positions[chain[1]]-old_positions[chain[0]];
            lift.position_tolerance = std::min(options.tolerance, 1e-6);
            lift.orientation_tolerance = solver.orientation_tolerance;
            for (const auto &limit : solver.limits)
              if (std::find(chain.begin(), chain.end(), limit.joint) != chain.end())
                lift.limits.push_back(limit);
            IKTarget target;
            target.joint = chain[2];
            target.position = positions[chain[2]] +
                              Eigen::Vector3d(0, depth+options.tolerance*.1, 0);
            target.orientation = rotations[chain[2]];
            const auto solved = solve_ik(current, std::vector<IKTarget>{target}, lift);
            if (solved.status != SolverStatus::Converged)
              continue;
            const auto next = scan(character, solved.pose, vertices, active[f], options);
            if (next.minimum <= current_scan.minimum && next.unresolved >= current_scan.unresolved)
              continue;
            current = solved.pose;
            current_scan = next;
            if (next.minimum > best_scan.minimum || !next.unresolved ||
                (next.minimum == best_scan.minimum && next.unresolved < best_scan.unresolved)) {
              best = current;
              best_scan = next;
            }
            ++report.limb_lifts;
            lifted = true;
          }
        if (lifted) {
          ++report.passes;
          report.solver_status = SolverStatus::Converged;
          continue;
        }
        int added = 0;
        for (const auto &candidate : current_scan.candidates)
          if (!constrained.count(candidate.second)) {
            const auto &vertex = vertices[candidate.second];
            clearance.separations.push_back(
                {bind_vertex(character.meshes[vertex.mesh], initial, vertex.vertex),
                 Plane{Eigen::Vector3d::UnitY(), options.ground_height}, 0, 1});
            constrained.insert(candidate.second);
            if (++added == options.max_constraints_per_pass)
              break;
          }
        if (clearance.separations.empty() || allowed.empty())
          break;
        std::vector<IKPriority> levels;
        if (!preserve.targets.empty() || !preserve.point_targets.empty())
          levels.push_back(preserve);
        levels.push_back(clearance);
        levels.push_back(posture);
        const auto solved = solve_whole_body(current, levels, solver);
        ++report.passes;
        report.solver_status = solved.status;
        bool retained = true;
        for (std::size_t j = 0; j < initial.local.size(); ++j)
          retained &= solved.pose.local[j].translation == initial.local[j].translation &&
                      solved.pose.local[j].scale == initial.local[j].scale &&
                      (allowed.count(int(j)) || solved.pose.local[j].rotation.coeffs() ==
                                                    initial.local[j].rotation.coeffs());
        FootSurfaceFrameReport candidate_report;
        plant_errors(solved.pose, feet, plants, active[f], candidate_report);
        if (!retained || candidate_report.maximum_plant_position_error > options.tolerance ||
            candidate_report.maximum_plant_orientation_error > solver.orientation_tolerance) {
          report.message = "Clearance update did not preserve locked channels or planted constraints";
          break;
        }
        const auto next = scan(character, solved.pose, vertices, active[f], options);
        const bool improving = next.minimum > best_scan.minimum ||
                               (next.minimum == best_scan.minimum && next.unresolved < best_scan.unresolved);
        if (improving || !next.unresolved) {
          best = solved.pose;
          best_scan = next;
        }
        const bool unchanged = next.minimum == current_scan.minimum &&
                               next.unresolved == current_scan.unresolved;
        current = solved.pose;
        current_scan = next;
        if (unchanged && !added)
          break;
      }
    // Acceptance always uses the full final surface, never the selected constraint batch.
    const auto final_scan = scan(character, best, vertices, active[f], options);
    report.minimum_height = final_scan.minimum;
    report.unresolved_vertices = final_scan.unresolved;
    report.constraints = constrained.size();
    plant_errors(best, feet, plants, active[f], report);
    report.maximum_limit_error = limit_error(best, options.solver.limits);
    report.satisfied = report.message.empty() && !report.unresolved_vertices &&
                       report.maximum_plant_position_error <= options.tolerance &&
                       report.maximum_plant_orientation_error <= solver.orientation_tolerance &&
                       report.maximum_limit_error <= solver.orientation_tolerance;
    if (!report.satisfied && report.message.empty())
      report.message = report.maximum_limit_error > solver.orientation_tolerance
                           ? "Supplied joint limits remain unresolved"
                           : "Foot surface clearance remains unresolved within the allowed variables and budget";
    if (!report.satisfied && report.passes == 0)
      report.solver_status = SolverStatus::Stalled;
    std::copy(best.local.begin(), best.local.end(), result.motion.local.begin() + f * motion.skeleton->size());
    result.satisfied &= report.satisfied;
    result.frames.push_back(std::move(report));
  }
  validate(result.motion);
  return result;
}
} // namespace examples
