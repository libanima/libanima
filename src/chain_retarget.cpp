// SPDX-License-Identifier: MPL-2.0
#include <algorithm>
#include <anima/chain_retarget.h>
#include <anima/kinematics.h>
#include <anima/rotations.h>
#include <cmath>
#include <limits>
#include <set>
namespace anima {
namespace {
template <class S> void check_chain(const PoseT<S> &p, const std::vector<int> &chain) {
  if (chain.size() < 2)
    throw std::invalid_argument("A rotation chain needs at least two joints");
  std::set<int> seen;
  for (std::size_t k = 0; k < chain.size(); ++k) {
    int j = chain[k];
    if (j < 0 || j >= int(p.local.size()) || !seen.insert(j).second)
      throw std::invalid_argument("Invalid rotation chain index");
    if (k) {
      int parent = p.skeleton->joints()[j].parent;
      while (parent >= 0 && parent != chain[k - 1])
        parent = p.skeleton->joints()[parent].parent;
      if (parent < 0)
        throw std::invalid_argument("Rotation chain must follow ancestors");
    }
  }
}
void parameter_check(const std::vector<double> &p, std::size_t n) {
  if (p.size() != n || p.front() != 0 || p.back() != 1)
    throw std::invalid_argument("Chain parameters must run from 0 to 1");
  for (std::size_t k = 0; k < n; ++k)
    if (!std::isfinite(p[k]) || (k && p[k] <= p[k - 1]))
      throw std::invalid_argument("Chain parameters must increase strictly");
}
template <class S> Vec3<S> position(const Mat4<S> &m) {
  return m.template block<3, 1>(0, 3);
}
} // namespace
template <class S>
std::vector<double> chain_parameters(const PoseT<S> &p, const std::vector<int> &chain) {
  validate(p);
  check_chain(p, chain);
  auto g = forward_kinematics(p);
  std::vector<double> out(chain.size(), 0);
  bool zero = false;
  for (std::size_t k = 1; k < chain.size(); ++k) {
    double length = (position(g[chain[k]]) - position(g[chain[k - 1]])).norm();
    zero = zero || length < 1e-8;
    out[k] = out[k - 1] + length;
  }
  if (zero || out.back() < 1e-8)
    for (std::size_t k = 0; k < chain.size(); ++k)
      out[k] = double(k) / (chain.size() - 1);
  else {
    double length = out.back();
    for (auto &v : out)
      v /= length;
  }
  return out;
}
template <class S>
RotationChain make_rotation_chain(const PoseT<S> &s, int a, int b, const PoseT<S> &t, int c, int d,
                                  ChainRotationMode mode) {
  validate(s);
  validate(t);
  auto path = [](const auto &rig, int root, int tip) {
    if (root < 0 || tip < 0 || root >= int(rig.size()) || tip >= int(rig.size()))
      throw std::invalid_argument("Invalid chain endpoints");
    std::vector<int> out;
    for (int j = tip; j >= 0; j = rig.joints()[j].parent) {
      out.push_back(j);
      if (j == root)
        break;
    }
    if (out.back() != root || out.size() < 2)
      throw std::invalid_argument("Chain tip must descend from root");
    std::reverse(out.begin(), out.end());
    return out;
  };
  RotationChain out;
  out.source = path(*s.skeleton, a, b);
  out.target = path(*t.skeleton, c, d);
  out.mode = mode;
  return out;
}
template <class S>
PoseT<S> transfer_chain_rotations(const PoseT<S> &source, const PoseT<S> &source_reference,
                                  const PoseT<S> &base, const PoseT<S> &target_reference,
                                  const std::vector<RotationChain> &chains,
                                  const Eigen::Quaterniond &alignment, ChainRotationState *state) {
  validate(source);
  validate(source_reference);
  validate(base);
  validate(target_reference);
  if (!compatible(*source.skeleton, *source_reference.skeleton) ||
      !compatible(*base.skeleton, *target_reference.skeleton))
    throw std::invalid_argument("Chain reference rig mismatch");
  if (!alignment.coeffs().allFinite() || std::abs(alignment.squaredNorm() - 1) > 1e-6)
    throw std::invalid_argument("Invalid chain alignment");
  const auto sr = forward_kinematics(source_reference), tr = forward_kinematics(target_reference);
  const auto sq = forward_rotations(source), srq = forward_rotations(source_reference),
             tq = forward_rotations(base), trq = forward_rotations(target_reference);
  std::vector<Quat<S>> desired(base.local.size());
  std::vector<bool> assigned(base.local.size(), false);
  std::vector<double> angles = state ? state->twist_angles : std::vector<double>{};
  if (angles.empty())
    angles.assign(chains.size(), std::numeric_limits<double>::quiet_NaN());
  if (angles.size() != chains.size())
    throw std::invalid_argument("Reset chain state after changing chains");
  const Quat<S> a = alignment.cast<S>();
  for (std::size_t index = 0; index < chains.size(); ++index) {
    const auto &c = chains[index];
    check_chain(source, c.source);
    check_chain(base, c.target);
    auto u = c.source_parameters.empty() ? chain_parameters(source_reference, c.source)
                                         : c.source_parameters;
    auto v = c.target_parameters.empty() ? chain_parameters(target_reference, c.target)
                                         : c.target_parameters;
    parameter_check(u, c.source.size());
    parameter_check(v, c.target.size());
    if (c.mode != ChainRotationMode::Full && c.mode != ChainRotationMode::Twist)
      throw std::invalid_argument("Unknown chain rotation mode");
    for (int j : c.target)
      if (assigned[j])
        throw std::invalid_argument("Target rotation chains must be disjoint");
      else
        assigned[j] = true;
    if (c.mode == ChainRotationMode::Full) {
      std::vector<Quat<S>> delta;
      for (int j : c.source)
        delta.push_back(
            normalized<S>(a * sq[j] * srq[j].conjugate() * a.conjugate()));
      for (std::size_t k = 0; k < c.target.size(); ++k) {
        auto high = std::upper_bound(u.begin(), u.end(), v[k]);
        std::size_t b = std::min(std::size_t(high - u.begin()), u.size() - 1), lo = b ? b - 1 : 0;
        S alpha = lo == b ? S(0) : S((v[k] - u[lo]) / (u[b] - u[lo]));
        desired[c.target[k]] =
            normalized<S>(slerp(delta[lo], delta[b], alpha) * trq[c.target[k]]);
      }
    } else {
      int root = c.source.front(), tip = c.source.back(), target_root = c.target.front(),
          target_tip = c.target.back();
      Vec3<S> source_axis =
          c.source_axis
              ? Vec3<S>(c.source_axis->cast<S>())
              : Vec3<S>(srq[root].conjugate() * (position(sr[tip]) - position(sr[root])));
      if (!source_axis.allFinite() || source_axis.norm() < S(1e-8))
        throw std::invalid_argument("Specify a nonzero source twist axis");
      source_axis.normalize();
      Quat<S> relative =
          normalized<S>(sq[root].conjugate() * sq[tip] *
                        (srq[root].conjugate() * srq[tip]).conjugate());
      if (relative.w() < 0)
        relative.coeffs() *= S(-1);
      double projected = double(relative.vec().dot(source_axis));
      if (std::hypot(double(relative.w()), projected) < 1e-7)
        throw std::invalid_argument("Twist is undefined for this 180-degree swing");
      double theta = 2 * std::atan2(projected, double(relative.w()));
      if (std::isfinite(angles[index]))
        theta = angles[index] + std::remainder(theta - angles[index], 2 * std::acos(-1.));
      angles[index] = theta;
      Vec3<S> direction = position(tr[target_tip]) - position(tr[target_root]);
      S length = direction.norm();
      if (length < S(1e-8))
        throw std::invalid_argument("Target twist chain has no geometric axis");
      direction /= length;
      for (int j : c.target)
        if ((position(tr[j]) - position(tr[target_root])).cross(direction).norm() >
            S(1e-5) * length)
          throw std::invalid_argument(
              "Twist redistribution needs a straight target reference chain");
      Quat<S> root_delta =
          normalized<S>(tq[target_root] * trq[target_root].conjugate());
      for (std::size_t k = 0; k < c.target.size(); ++k) {
        int j = c.target[k];
        Quat<S> reference = trq[j];
        Vec3<S> axis = reference.conjugate() * direction;
        desired[j] = normalized<S>(root_delta * reference *
                                   Quat<S>(Eigen::AngleAxis<S>(S(theta * v[k]), axis)));
      }
      desired[target_root] = tq[target_root];
      desired[target_tip] = tq[target_tip];
    }
  }
  auto out = base;
  std::vector<Quat<S>> world(base.local.size());
  for (int j : base.skeleton->traversal()) {
    int parent = base.skeleton->joints()[j].parent;
    Quat<S> rotation_parent = parent < 0 ? Quat<S>::Identity() : world[parent];
    if (assigned[j])
      out.local[j].rotation = normalized<S>(rotation_parent.conjugate() * desired[j]);
    world[j] = normalized<S>(rotation_parent * out.local[j].rotation);
  }
  validate(out);
  if (state)
    state->twist_angles = std::move(angles);
  return out;
}
#define I(S)                                                                                       \
  template RotationChain make_rotation_chain(const PoseT<S> &, int, int, const PoseT<S> &, int,    \
                                             int, ChainRotationMode);                              \
  template std::vector<double> chain_parameters(const PoseT<S> &, const std::vector<int> &);       \
  template PoseT<S> transfer_chain_rotations(const PoseT<S> &, const PoseT<S> &, const PoseT<S> &, \
                                             const PoseT<S> &, const std::vector<RotationChain> &, \
                                             const Eigen::Quaterniond &, ChainRotationState *);
I(float) I(double)
#undef I
} // namespace anima
