// SPDX-License-Identifier: MPL-2.0
#include <anima/kinematics.h>
#include <anima/terrain.h>
#include <cmath>
namespace anima {
namespace {
using Polygon = std::vector<Eigen::Vector3d>;
void clip_plane(Polygon &p, int axis, double limit, double sign) {
  if (p.empty())
    return;
  Polygon next;
  auto previous = p.back();
  double a = sign * (previous[axis] - limit);
  for (const auto &current : p) {
    const double b = sign * (current[axis] - limit);
    if ((a >= 0) != (b >= 0))
      next.push_back(previous + (a / (a - b)) * (current - previous));
    if (b >= 0)
      next.push_back(current);
    previous = current;
    a = b;
  }
  p.swap(next);
}
template <class S>
double footprint_height(const CollisionSurfaceT<S> &terrain, const Vec3<S> &origin,
                        const Vec3<S> &heading, const Vec3<S> &normal, const Vec3<S> &up,
                        double length, double width, const TerrainFootOptions &o, double height) {
  const Eigen::Vector3d h = heading.template cast<double>(), n = normal.template cast<double>(),
                        vertical = up.template cast<double>(), lateral = h.cross(n),
                        base = origin.template cast<double>();
  const auto &faces = terrain.triangles();
  const auto &positions = terrain.positions();
  for (Eigen::Index f = 0; f < faces.rows(); ++f) {
    Polygon polygon;
    for (int k = 0; k < 3; ++k) {
      const Eigen::Vector3d v =
          positions.row(faces(f, k)).transpose().template cast<double>() - base;
      const double z = n.dot(v) / n.dot(vertical);
      const Eigen::Vector3d planar = v - z * vertical;
      polygon.emplace_back(h.dot(planar), lateral.dot(planar), z);
    }
    if ((polygon[1] - polygon[0]).cross(polygon[2] - polygon[0]).squaredNorm() == 0)
      continue;
    clip_plane(polygon, 0, -length * .5, 1);
    clip_plane(polygon, 0, length * .5, -1);
    clip_plane(polygon, 1, -width, 1);
    clip_plane(polygon, 1, width, -1);
    clip_plane(polygon, 2, -o.ray_below, 1);
    clip_plane(polygon, 2, o.ray_above, -1);
    for (const auto &v : polygon)
      height = std::max(height, v.z());
  }
  return height;
}
} // namespace
template <class S>
TerrainPlantsT<S>
terrain_footplants(const SampledMotionT<S> &motion, const std::vector<FootLimbT<S>> &limbs,
                   const ContactTrackT<S> &contacts, const CollisionSurfaceT<S> &terrain,
                   const TerrainFootOptions &o) {
  if (!o.up.allFinite() || std::abs(o.up.norm() - 1) > 1e-6 || !std::isfinite(o.ray_above) ||
      o.ray_above < 0 || !std::isfinite(o.ray_below) || o.ray_below < 0 ||
      !std::isfinite(o.ray_above + o.ray_below) || o.ray_above + o.ray_below <= 0 ||
      !std::isfinite(o.clearance) || o.clearance < 0 || !std::isfinite(o.max_slope) ||
      o.max_slope < 0 || o.max_slope >= std::acos(-1.) / 2 ||
      !std::isfinite(o.sole_half_width_ratio) || o.sole_half_width_ratio < 0 ||
      (!o.sole_half_widths.empty() && o.sole_half_widths.size() != limbs.size()) ||
      std::any_of(
          o.sole_half_widths.begin(), o.sole_half_widths.end(),
          [](double w) { return !std::isfinite(w) || w < 0; }) ||
      (!o.local_up.empty() && o.local_up.size() != limbs.size()))
    throw std::invalid_argument("Invalid terrain-foot options");
  const Vec3<S> up = o.up.cast<S>();
  auto observed = footplants(motion, limbs, contacts);
  const bool rigid = std::all_of(motion.local.begin(), motion.local.end(), [](const auto &t) {
    return t.scale.isApprox(Vec3<S>::Ones(), S(1e-6));
  });
  auto rest = forward_kinematics(rest_pose(motion.skeleton));
  std::vector<Vec3<S>> sole_up;
  for (std::size_t l = 0; l < limbs.size(); ++l) {
    Vec3<S> local =
        o.local_up.empty()
            ? Vec3<S>(rest[limbs[l].chain[2]].template block<3, 3>(0, 0).transpose() * up)
            : Vec3<S>(o.local_up[l].cast<S>());
    const Vec3<S> axis = (limbs[l].toe - limbs[l].heel).normalized();
    local -= axis * local.dot(axis);
    if (!local.allFinite() || local.norm() < S(1e-6))
      throw std::invalid_argument("Sole normal must be independent of the heel-to-toe axis");
    sole_up.push_back(local.normalized());
  }
  TerrainPlantsT<S> out;
  auto hit = [&](const Vec3<S> &p) {
    auto result =
        raycast(terrain, Vec3<S>(p + S(o.ray_above) * up), Vec3<S>(-up), o.ray_above + o.ray_below);
    if (result && result->normal.dot(up) < 0)
      result->normal = -result->normal;
    return result;
  };
  for (std::size_t i = 0; i < observed.size(); ++i) {
    auto plant = observed[i];
    TerrainPlantReportT<S> report;
    report.contact = i;
    auto finish = [&] {
      out.complete &= report.status == TerrainPlantStatus::Placed;
      out.reports.push_back(report);
    };
    auto center = hit(Vec3<S>((*plant.heel + *plant.toe) * S(.5)));
    if (!center) {
      finish();
      continue;
    }
    const auto n = center->normal;
    report.normal = n;
    if (n.dot(up) < std::cos(o.max_slope)) {
      report.status = TerrainPlantStatus::TooSteep;
      finish();
      continue;
    }
    Vec3<S> heading = *plant.toe - *plant.heel;
    heading -= n * n.dot(heading);
    if (heading.norm() < S(1e-6)) {
      report.status = TerrainPlantStatus::DegenerateHeading;
      finish();
      continue;
    }
    heading.normalize();
    const auto &limb = limbs[plant.limb];
    const S length = (*plant.toe - *plant.heel).norm();
    Mat3<S> world, local;
    world.col(0) = heading;
    world.col(1) = n;
    world.col(2) = heading.cross(n);
    local.col(0) = (limb.toe - limb.heel).normalized();
    local.col(1) = sole_up[plant.limb];
    local.col(2) = local.col(0).cross(local.col(1));
    // A quaternion target describes the rotation channels, not the normal of an
    // anisotropically scaled sole. Keep the affine heel/toe constraints and let
    // the numerical solver preserve the untargeted roll near the input pose.
    if (rigid)
      plant.orientation = Quat<S>(Mat3<S>(world * local.transpose())).normalized();
    else
      plant.orientation.reset();
    plant.heel = center->point - S(.5) * length * heading;
    plant.toe = center->point + S(.5) * length * heading;
    auto h = hit(*plant.heel), t = hit(*plant.toe);
    if (!h || !t) {
      finish();
      continue;
    }
    if (h->normal.dot(up) < std::cos(o.max_slope) || t->normal.dot(up) < std::cos(o.max_slope)) {
      report.status = TerrainPlantStatus::TooSteep;
      finish();
      continue;
    }
    const S endpoint_height =
        std::max((h->point - *plant.heel).dot(up), (t->point - *plant.toe).dot(up));
    const double width = o.sole_half_widths.empty() ? double(length) * o.sole_half_width_ratio
                                                    : o.sole_half_widths[plant.limb];
    const S height = width > 0 ? S(footprint_height(terrain, center->point, heading, n, up, length,
                                                    width, o, endpoint_height))
                               : endpoint_height;
    report.footprint_lift = height - endpoint_height;
    const S shift = height + S(o.clearance);
    *plant.heel += shift * up;
    *plant.toe += shift * up;
    report.heel_gap = (*plant.heel - h->point).dot(up);
    report.toe_gap = (*plant.toe - t->point).dot(up);
    report.status = TerrainPlantStatus::Placed;
    out.plants.push_back(plant);
    finish();
  }
  return out;
}
template <class S>
MovingTerrainResultT<S>
plant_on_moving_terrain(const SampledMotionT<S> &motion, const std::vector<FootLimbT<S>> &limbs,
                        const ContactTrackT<S> &contacts, const CollisionSurfaceT<S> &surface,
                        const ReferenceFrameT<S> &support, const TerrainFootOptions &placement,
                        const FootskateOptions &correction) {
  validate(motion);
  validate(support);
  std::vector<TransformT<S>> frames;
  frames.reserve(motion.frames());
  auto relative = motion;
  auto change_frame = [&](SampledMotionT<S> &out, std::size_t f, const TransformT<S> &basis) {
    auto locals = out.frame(f);
    for (std::size_t j = 0; j < motion.skeleton->size(); ++j) {
      if (motion.skeleton->joints()[j].parent >= 0)
        continue;
      auto &root = locals[j];
      root.translation = basis.translation + basis.rotation * root.translation;
      root.rotation = (basis.rotation * root.rotation).normalized();
    }
  };
  for (std::size_t f = 0; f < motion.frames(); ++f) {
    frames.push_back(sample(support, motion.start + double(f) * motion.interval));
    change_frame(relative, f, inverse_rigid(frames.back()));
  }
  MovingTerrainResultT<S> result;
  result.placements = terrain_footplants(relative, limbs, contacts, surface, placement);
  result.correction = cleanup_footskate(relative, limbs, result.placements.plants, correction);
  for (std::size_t f = 0; f < motion.frames(); ++f)
    change_frame(result.correction.motion, f, frames[f]);
  for (auto &report : result.correction.reports)
    report.root_shift = frames.at(report.frame).rotation * report.root_shift;
  return result;
}
#define I(S)                                                                                       \
  template TerrainPlantsT<S> terrain_footplants(                                                   \
      const SampledMotionT<S> &, const std::vector<FootLimbT<S>> &, const ContactTrackT<S> &,      \
      const CollisionSurfaceT<S> &, const TerrainFootOptions &);                                   \
  template MovingTerrainResultT<S> plant_on_moving_terrain(                                        \
      const SampledMotionT<S> &, const std::vector<FootLimbT<S>> &, const ContactTrackT<S> &,      \
      const CollisionSurfaceT<S> &, const ReferenceFrameT<S> &, const TerrainFootOptions &,        \
      const FootskateOptions &);
I(float)
I(double)
#undef I
} // namespace anima
