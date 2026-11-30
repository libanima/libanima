// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include "rotation_derivatives.h"
#include <anima/inertialization.h>
#include <cmath>
namespace anima {
namespace {
template <class S> void same_layout(const PoseT<S> &a, const PoseT<S> &b) {
  validate(a);
  validate(b);
  if (!compatible(*a.skeleton, *b.skeleton) || a.morph_weights.size() != b.morph_weights.size())
    throw std::invalid_argument("Inertial pose layouts differ");
  for (const auto &x : a.morph_weights) {
    auto it = b.morph_weights.find(x.first);
    if (it == b.morph_weights.end() || it->second.size() != x.second.size())
      throw std::invalid_argument("Inertial morph layouts differ");
  }
}
template <class S> void velocity_check(const PoseVelocityT<S> &v, const PoseT<S> &p) {
  if (v.translation.size() != p.local.size() || v.rotation.size() != p.local.size() ||
      v.scale.size() != p.local.size() || v.morph.size() != p.morph_weights.size())
    throw std::invalid_argument("Pose velocity layout mismatch");
  for (size_t j = 0; j < p.local.size(); ++j)
    if (!v.translation[j].allFinite() || !v.rotation[j].allFinite() || !v.scale[j].allFinite())
      throw std::invalid_argument("Nonfinite pose velocity");
  for (const auto &x : p.morph_weights) {
    auto it = v.morph.find(x.first);
    if (it == v.morph.end() || it->second.size() != x.second.size())
      throw std::invalid_argument("Morph velocity layout mismatch");
    for (S w : it->second)
      if (!std::isfinite(w))
        throw std::invalid_argument("Nonfinite morph velocity");
  }
}
} // namespace
template <class S> PoseVelocityT<S> zero_velocity(const PoseT<S> &p) {
  validate(p);
  PoseVelocityT<S> v;
  v.translation.assign(p.local.size(), Vec3<S>::Zero());
  v.rotation = v.scale = v.translation;
  for (const auto &x : p.morph_weights)
    v.morph[x.first].assign(x.second.size(), 0);
  return v;
}
template <class S> PoseVelocityT<S> pose_velocity(const PoseT<S> &a, const PoseT<S> &b, double dt) {
  same_layout(a, b);
  if (!std::isfinite(dt) || dt <= 0)
    throw std::invalid_argument("Invalid velocity interval");
  auto v = zero_velocity(a);
  for (size_t j = 0; j < a.local.size(); ++j) {
    v.translation[j] = (b.local[j].translation - a.local[j].translation) / S(dt);
    v.rotation[j] = rotation_log<S>(b.local[j].rotation * a.local[j].rotation.conjugate()) / S(dt);
    v.scale[j] = (b.local[j].scale - a.local[j].scale) / S(dt);
  }
  for (auto &x : v.morph)
    for (size_t k = 0; k < x.second.size(); ++k)
      x.second[k] = (b.morph_weights.at(x.first)[k] - a.morph_weights.at(x.first)[k]) / S(dt);
  velocity_check(v, b);
  return v;
}
template <class S>
InertialTransitionT<S> begin_inertialization(const PoseT<S> &a, const PoseVelocityT<S> &av,
                                             const PoseT<S> &b, const PoseVelocityT<S> &bv,
                                             double duration,
                                             const InertializationOptions &options) {
  same_layout(a, b);
  velocity_check(av, a);
  velocity_check(bv, b);
  if (!std::isfinite(duration) || duration <= 0 || !std::isfinite(S(duration)) || S(duration) <= 0)
    throw std::invalid_argument("Invalid inertial duration");
  InertialTransitionT<S> out;
  out.layout = b;
  out.duration = duration;
  out.translation.resize(a.local.size());
  out.rotation.resize(a.local.size());
  out.scale.resize(a.local.size());
  out.velocity = zero_velocity(a);
  for (size_t j = 0; j < a.local.size(); ++j) {
    out.translation[j] = a.local[j].translation - b.local[j].translation;
    out.scale[j] = a.local[j].scale - b.local[j].scale;
    Quat<S> delta = normalized<S>(a.local[j].rotation * b.local[j].rotation.conjugate());
    out.rotation[j] = rotation_log(delta);
    out.velocity.translation[j] = av.translation[j] - bv.translation[j];
    out.velocity.scale[j] = av.scale[j] - bv.scale[j];
    out.velocity.rotation[j] =
        detail::left_jacobian_inverse(out.rotation[j]) * (av.rotation[j] - delta * bv.rotation[j]);
  }
  for (const auto &x : a.morph_weights) {
    auto &value = out.morph[x.first];
    value.resize(x.second.size());
    for (size_t k = 0; k < value.size(); ++k) {
      value[k] = x.second[k] - b.morph_weights.at(x.first)[k];
      out.velocity.morph[x.first][k] = av.morph.at(x.first)[k] - bv.morph.at(x.first)[k];
    }
  }
  velocity_check(out.velocity, b);
  for (size_t j = 0; j < out.translation.size(); ++j)
    if (!out.translation[j].allFinite() || !out.scale[j].allFinite())
      throw std::overflow_error("Inertial offset overflow");
  for (const auto &x : out.morph)
    for (S value : x.second)
      if (!std::isfinite(value))
        throw std::overflow_error("Inertial morph offset overflow");
  if (options.limit_overshoot) {
    out.channel_duration = zero_velocity(a);
    auto limit = [&](S x, S &v, S &d) {
      d = S(duration);
      if (v != 0 && (x == 0 || std::signbit(x) == std::signbit(v))) {
        v = 0;
        ++out.clamped_velocity_channels;
      } else if (v != 0) {
        // The quintic derivative is nonpositive for normalized slope in [-2.5,0].
        const double bound = 2.5 * (std::abs(double(x)) / std::abs(double(v)));
        if (bound < duration) {
          d = S(std::max(bound, double(std::numeric_limits<S>::min())));
          ++out.shortened_channels;
        }
      }
    };
    for (size_t j = 0; j < a.local.size(); ++j)
      for (int k = 0; k < 3; ++k) {
        limit(out.translation[j][k], out.velocity.translation[j][k],
              out.channel_duration->translation[j][k]);
        limit(out.rotation[j][k], out.velocity.rotation[j][k],
              out.channel_duration->rotation[j][k]);
        limit(out.scale[j][k], out.velocity.scale[j][k], out.channel_duration->scale[j][k]);
      }
    for (const auto &x : out.morph)
      for (size_t k = 0; k < x.second.size(); ++k)
        limit(x.second[k], out.velocity.morph[x.first][k], out.channel_duration->morph[x.first][k]);
  }
  return out;
}
template <class S>
InertialTransitionT<S> begin_inertialization(const PoseT<S> &a, const PoseVelocityT<S> &av,
                                             const PoseT<S> &b, const PoseVelocityT<S> &bv,
                                             double duration) {
  return begin_inertialization(a, av, b, bv, duration, InertializationOptions{});
}
template <class S>
PoseT<S> inertialize(const InertialTransitionT<S> &state, const PoseT<S> &target, double elapsed) {
  same_layout(state.layout, target);
  velocity_check(state.velocity, target);
  if (!std::isfinite(elapsed) || elapsed < 0 || !std::isfinite(state.duration) ||
      state.duration <= 0 || state.translation.size() != target.local.size() ||
      state.rotation.size() != target.local.size() || state.scale.size() != target.local.size() ||
      state.morph.size() != target.morph_weights.size())
    throw std::invalid_argument("Invalid inertial transition state/time");
  for (size_t j = 0; j < target.local.size(); ++j)
    if (!state.translation[j].allFinite() || !state.rotation[j].allFinite() ||
        !state.scale[j].allFinite())
      throw std::invalid_argument("Nonfinite inertial offset");
  for (const auto &x : target.morph_weights) {
    auto it = state.morph.find(x.first);
    if (it == state.morph.end() || it->second.size() != x.second.size())
      throw std::invalid_argument("Inertial morph layout mismatch");
    for (S w : it->second)
      if (!std::isfinite(w))
        throw std::invalid_argument("Nonfinite inertial morph offset");
  }
  if (state.channel_duration) {
    velocity_check(*state.channel_duration, target);
    auto valid = [&](S d) {
      return d > 0 && double(d) <= state.duration * (1 + 2 * std::numeric_limits<S>::epsilon());
    };
    for (size_t j = 0; j < target.local.size(); ++j)
      for (int k = 0; k < 3; ++k)
        if (!valid(state.channel_duration->translation[j][k]) ||
            !valid(state.channel_duration->rotation[j][k]) ||
            !valid(state.channel_duration->scale[j][k]))
          throw std::invalid_argument("Invalid inertial channel duration");
    for (const auto &x : state.channel_duration->morph)
      for (S d : x.second)
        if (!valid(d))
          throw std::invalid_argument("Invalid morph channel duration");
  }
  if (elapsed >= state.duration)
    return target;
  auto decay = [&](S x, S v, S duration) {
    if (elapsed >= double(duration))
      return S(0);
    S u = S(elapsed / double(duration)), u2 = u * u, u3 = u2 * u;
    S h = 1 - u3 * (10 + u * (-15 + 6 * u));
    S g = duration * (u - u3 * (6 + u * (-8 + 3 * u)));
    return h * x + g * v;
  };
  auto out = target;
  for (size_t j = 0; j < out.local.size(); ++j) {
    Vec3<S> r;
    for (int k = 0; k < 3; ++k) {
      out.local[j].translation[k] += decay(
          state.translation[j][k], state.velocity.translation[j][k],
          state.channel_duration ? state.channel_duration->translation[j][k] : S(state.duration));
      out.local[j].scale[k] +=
          decay(state.scale[j][k], state.velocity.scale[j][k],
                state.channel_duration ? state.channel_duration->scale[j][k] : S(state.duration));
      r[k] = decay(state.rotation[j][k], state.velocity.rotation[j][k],
                   state.channel_duration ? state.channel_duration->rotation[j][k]
                                          : S(state.duration));
    }
    out.local[j].rotation = normalized<S>(rotation_exp(r) * out.local[j].rotation);
  }
  for (auto &x : out.morph_weights)
    for (size_t k = 0; k < x.second.size(); ++k)
      x.second[k] += decay(state.morph.at(x.first)[k], state.velocity.morph.at(x.first)[k],
                           state.channel_duration ? state.channel_duration->morph.at(x.first)[k]
                                                  : S(state.duration));
  validate(out);
  return out;
}
#define I(S)                                                                                       \
  template PoseVelocityT<S> zero_velocity(const PoseT<S> &);                                       \
  template PoseVelocityT<S> pose_velocity(const PoseT<S> &, const PoseT<S> &, double);             \
  template InertialTransitionT<S> begin_inertialization(                                           \
      const PoseT<S> &, const PoseVelocityT<S> &, const PoseT<S> &, const PoseVelocityT<S> &,      \
      double);                                                                                     \
  template InertialTransitionT<S> begin_inertialization(                                           \
      const PoseT<S> &, const PoseVelocityT<S> &, const PoseT<S> &, const PoseVelocityT<S> &,      \
      double, const InertializationOptions &);                                                     \
  template PoseT<S> inertialize(const InertialTransitionT<S> &, const PoseT<S> &, double);
I(float) I(double)
#undef I
} // namespace anima
