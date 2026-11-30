// SPDX-License-Identifier: MPL-2.0
#include <Eigen/LU>
#include <algorithm>
#include <anima/aim_chain.h>
#include <anima/kinematics.h>
#include <anima/rotations.h>
#include <cmath>
#include <limits>
#include <numeric>
#include <set>
namespace anima {
namespace {
template <class S> Vec3<S> position(const Mat4<S> &m) {
  return m.template block<3, 1>(0, 3);
}
} // namespace
template <class S>
AimChainResultT<S> aim_chain(const PoseT<S> &input, const Vec3<S> &target,
                             const AimChainOptions &o) {
  validate(input);
  if (o.joints.empty() || !target.allFinite() || !o.local_forward.allFinite() ||
      o.local_forward.norm() < 1e-8 || !o.local_origin.allFinite() || !std::isfinite(o.weight) ||
      o.weight < 0 || o.weight > 1 || !std::isfinite(o.angular_tolerance) ||
      o.angular_tolerance <= 0 || !std::isfinite(o.up_weight) || o.up_weight < 0 || o.up_weight > 1)
    throw std::invalid_argument("Invalid aim-chain options");
  if (o.world_up && (!o.world_up->allFinite() || o.world_up->norm() < 1e-8 ||
                     !o.local_up.allFinite() || o.local_up.norm() < 1e-8))
    throw std::invalid_argument("Invalid aim up vectors");
  std::set<int> used;
  for (std::size_t k = 0; k < o.joints.size(); ++k) {
    int j = o.joints[k];
    if (j < 0 || j >= int(input.local.size()) || !used.insert(j).second)
      throw std::invalid_argument("Invalid aim-chain joints");
    if (k) {
      int p = input.skeleton->joints()[j].parent;
      while (p >= 0 && p != o.joints[k - 1])
        p = input.skeleton->joints()[p].parent;
      if (p < 0)
        throw std::invalid_argument("Aim chain must follow ancestors");
    }
  }
  auto weights = o.weights.empty() ? std::vector<double>(o.joints.size(), 1) : o.weights;
  auto bounds =
      o.max_angles.empty() ? std::vector<double>(o.joints.size(), std::acos(-1.)) : o.max_angles;
  if (weights.size() != o.joints.size() || bounds.size() != o.joints.size())
    throw std::invalid_argument("Aim weights/bounds size mismatch");
  for (std::size_t k = 0; k < weights.size(); ++k)
    if (!std::isfinite(weights[k]) || weights[k] < 0 || !std::isfinite(bounds[k]) ||
        bounds[k] < 0 || bounds[k] > std::acos(-1.))
      throw std::invalid_argument("Invalid aim weight or correction bound");
  const double maximum = *std::max_element(weights.begin(), weights.end());
  if (maximum <= 0)
    throw std::invalid_argument("Aim chain needs a positive weight");
  for (auto &weight : weights)
    weight /= maximum;
  std::vector<double> remaining(weights.size() + 1, 0);
  for (std::size_t k = weights.size(); k-- > 0;)
    remaining[k] = weights[k] + remaining[k + 1];
  AimChainResultT<S> result;
  auto base = enforce_joint_limits(input, o.limits);
  auto pose = base;
  const int tip = o.joints.back();
  const Vec3<S> local_forward = o.local_forward.normalized().cast<S>(),
                local_origin = o.local_origin.cast<S>();
  for (std::size_t k = 0; k < o.joints.size() && o.weight > 0; ++k) {
    if (weights[k] == 0)
      continue;
    double share = weights[k] / remaining[k];
    auto g = forward_kinematics(pose);
    int j = o.joints[k];
    const int parent = pose.skeleton->joints()[j].parent;
    Mat3<S> parent_inverse = Mat3<S>::Identity();
    if (parent >= 0) {
      const Mat3<S> linear = g[parent].template block<3, 3>(0, 0);
      Eigen::FullPivLU<Mat3<S>> lu(linear);
      if (!lu.isInvertible()) {
        result.skipped_joints.push_back(j);
        continue;
      }
      parent_inverse = lu.inverse();
    }
    const Mat3<S> tip_linear = g[tip].template block<3, 3>(0, 0);
    Vec3<S> pivot = parent_inverse * position(g[j]),
            origin = parent_inverse * (position(g[tip]) + tip_linear * local_origin),
            forward = parent_inverse * tip_linear * local_forward;
    if (forward.norm() < S(1e-8)) {
      result.skipped_joints.push_back(j);
      continue;
    }
    forward.normalize();
    const Vec3<S> local_target = parent_inverse * target;
    Vec3<S> delta = local_target - pivot, offset = origin - pivot;
    S radius = delta.norm(), along = offset.dot(forward),
      discriminant = along * along + radius * radius - offset.squaredNorm();
    if (radius < S(1e-8) ||
        discriminant < -S(64) * std::numeric_limits<S>::epsilon() *
                           std::max({S(1e-12), radius * radius, offset.squaredNorm()})) {
      result.skipped_joints.push_back(j);
      continue;
    }
    S distance = -along + std::sqrt(std::max(S(0), discriminant));
    if (distance < S(0)) {
      result.skipped_joints.push_back(j);
      continue;
    }
    Vec3<S> point = offset + distance * forward;
    if (point.norm() < S(1e-8)) {
      result.skipped_joints.push_back(j);
      continue;
    }
    Quat<S> correction = Quat<S>::FromTwoVectors(point, delta);
    if (k + 1 == o.joints.size() && o.world_up && o.up_weight > 0) {
      Vec3<S> axis = delta / radius,
              up = correction * (parent_inverse * tip_linear * o.local_up.cast<S>()),
              desired = parent_inverse * o.world_up->cast<S>();
      up -= axis * up.dot(axis);
      desired -= axis * desired.dot(axis);
      if (up.norm() > S(1e-8) && desired.norm() > S(1e-8)) {
        up.normalize();
        desired.normalize();
        S angle = std::atan2(axis.dot(up.cross(desired)), up.dot(desired));
        correction = Quat<S>(Eigen::AngleAxis<S>(S(o.up_weight) * angle, axis)) * correction;
      }
    }
    Vec3<S> log = rotation_log(correction);
    S angle = log.norm();
    if (angle > 0)
      log *= S(std::min(double(angle) * share, bounds[k])) / angle;
    pose.local[j].rotation = normalized<S>(rotation_exp(log) * pose.local[j].rotation);
    pose = enforce_joint_limits(pose, o.limits);
  }
  if (o.weight < 1)
    for (int j : o.joints)
      pose.local[j].rotation = slerp(base.local[j].rotation, pose.local[j].rotation, S(o.weight));
  result.pose = enforce_joint_limits(pose, o.limits);
  auto g = forward_kinematics(result.pose);
  const Mat3<S> linear = g[tip].template block<3, 3>(0, 0);
  result.origin = position(g[tip]) + linear * local_origin;
  result.direction = linear * local_forward;
  if (result.direction.norm() < S(1e-8)) {
    result.angular_error = S(std::acos(-1.));
    result.skipped_joints.push_back(tip);
    return result;
  }
  result.direction.normalize();
  Vec3<S> direction = target - result.origin;
  result.coincident = direction.norm() < S(1e-8);
  if (result.coincident)
    result.angular_error = S(0);
  else
    result.angular_error = std::atan2(result.direction.cross(direction.normalized()).norm(),
                                      result.direction.dot(direction.normalized()));
  result.reached = !result.coincident && result.angular_error <= S(o.angular_tolerance);
  return result;
}
#define I(S)                                                                                       \
  template AimChainResultT<S> aim_chain(const PoseT<S> &, const Vec3<S> &, const AimChainOptions &);
I(float) I(double)
#undef I
} // namespace anima
