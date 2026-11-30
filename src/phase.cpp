// SPDX-License-Identifier: MPL-2.0
// See LICENSE in the libanima source distribution.
#include <algorithm>
#include <anima/phase.h>
#include <anima/rotations.h>
#include <cmath>
namespace anima {
namespace {
constexpr double tau = 6.2831853071795864769;
template <class S> S wrap(S x) {
  return x - std::floor(x);
}
template <class S> void check_channel(const PhaseChannelT<S> &c) {
  if (!std::isfinite(c.phase) || !std::isfinite(c.amplitude) || !std::isfinite(c.frequency) ||
      !std::isfinite(c.offset) || c.amplitude < 0 || c.frequency < 0)
    throw std::invalid_argument("Invalid phase channel");
}
template <class S> void check_transform(const TransformT<S> &t) {
  if (!t.translation.allFinite() || !t.rotation.coeffs().allFinite() ||
      std::abs(t.rotation.norm() - S(1)) > S(1e-4) || !t.scale.isApprox(Vec3<S>::Ones(), S(1e-6)))
    throw std::invalid_argument("Phase transforms must be finite rigid transforms");
}
template <class S> void check_root(const PhaseRootT<S> &r) {
  check_transform(r.transform);
  if (!r.velocity.allFinite() || std::abs(r.transform.translation.y()) > S(1e-5) ||
      (r.transform.rotation * Vec3<S>::UnitY() - Vec3<S>::UnitY()).norm() > S(1e-4))
    throw std::invalid_argument("Phase root must be planar with +Y up");
}
template <class S> void check_frame(const PhaseFrameT<S> &f) {
  check_root(f.root);
  if (f.bones.size() != 22 || f.velocities.size() != 22)
    throw std::invalid_argument("Phase model requires 22 bones");
  for (std::size_t i = 0; i < 22; ++i) {
    check_transform(f.bones[i]);
    if (!f.velocities[i].allFinite())
      throw std::invalid_argument("Invalid bone velocity");
  }
}
template <class S> void check(const PhaseInbetweenStateT<S> &s, const PhaseTargetT<S> &t) {
  if (!std::isfinite(s.time) || !std::isfinite(t.time) || t.time < s.time)
    throw std::invalid_argument("Phase target must be in the future");
  check_frame(s.frame);
  check_frame(t.frame);
  for (int i = 0; i < 61; ++i) {
    check_root(s.trajectory[i]);
    for (int c = 0; c < 5; ++c) {
      check_channel(s.phases[i][c]);
      if (!std::isfinite(s.contacts[i][c]) || s.contacts[i][c] < 0 || s.contacts[i][c] > 1)
        throw std::invalid_argument("Invalid contact probability");
    }
  }
}
void check_options(const PhaseInbetweenOptions &o) {
  for (double v :
       {o.trajectory_control, o.trajectory_correction, o.phase_stability, o.boundary_blend})
    if (!std::isfinite(v) || v < 0 || v > 1)
      throw std::invalid_argument("Invalid phase blending weight");
  if (o.boundary_blend > .5)
    throw std::invalid_argument("Boundary blend exceeds half the transition");
}
template <class S> TransformT<S> blend(const TransformT<S> &a, const TransformT<S> &b, S w) {
  TransformT<S> r;
  r.translation = (1 - w) * a.translation + w * b.translation;
  r.rotation = normalized<S>(a.rotation.slerp(w, b.rotation));
  return r;
}
template <class S> PhaseRootT<S> blend(const PhaseRootT<S> &a, const PhaseRootT<S> &b, S w) {
  return {blend(a.transform, b.transform, w), (1 - w) * a.velocity + w * b.velocity};
}
template <class S> Quat<S> look(Vec3<S> forward, Vec3<S> up, const Quat<S> &fallback) {
  if (forward.norm() < S(1e-8))
    return fallback;
  forward.normalize();
  Vec3<S> right = up.cross(forward);
  if (right.norm() < S(1e-8))
    return fallback;
  right.normalize();
  up = forward.cross(right);
  Mat3<S> m;
  m.col(0) = right;
  m.col(1) = up;
  m.col(2) = forward;
  return normalized<S>(Quat<S>(m));
}
template <class S> Vec3<S> dir_blend(Vec3<S> a, Vec3<S> b, S w) {
  if (a.norm() < S(1e-8) || b.norm() < S(1e-8))
    return w < S(.5) ? a : b;
  a.normalize();
  b.normalize();
  return Quat<S>::Identity().slerp(w, Quat<S>::FromTwoVectors(a, b)) * a;
}
} // namespace
template <class S> Eigen::Matrix<S, 2, 1> phase_embedding(const PhaseChannelT<S> &c) {
  check_channel(c);
  const S a = S(tau) * wrap(c.phase);
  return c.amplitude * Eigen::Matrix<S, 2, 1>(std::sin(a), std::cos(a));
}
template <class S> S phase_signal(const PhaseChannelT<S> &c, double seconds) {
  const auto advanced = advance_phase(c, seconds);
  return phase_embedding(advanced).x() + c.offset;
}
template <class S> PhaseChannelT<S> advance_phase(const PhaseChannelT<S> &c, double seconds) {
  check_channel(c);
  if (!std::isfinite(seconds))
    throw std::invalid_argument("Invalid phase time");
  auto r = c;
  const double v = double(c.phase) + double(c.frequency) * seconds;
  if (!std::isfinite(v))
    throw std::invalid_argument("Phase time overflow");
  r.phase = S(v - std::floor(v));
  return r;
}
template <class S>
PhaseChannelT<S> interpolate_phase(const PhaseChannelT<S> &a, const PhaseChannelT<S> &b, S w,
                                   bool forward) {
  check_channel(a);
  check_channel(b);
  if (!std::isfinite(w) || w < 0 || w > 1)
    throw std::invalid_argument("Invalid phase interpolation weight");
  S d = wrap(b.phase - a.phase);
  if (!forward && d > S(.5))
    d -= 1;
  return {wrap(a.phase + w * d), (1 - w) * a.amplitude + w * b.amplitude,
          (1 - w) * a.frequency + w * b.frequency, (1 - w) * a.offset + w * b.offset};
}
const std::array<std::string, 22> &phase_bone_names() {
  static const std::array<std::string, 22> names{
      "Hips",          "LeftUpLeg", "LeftLeg",      "LeftFoot", "LeftToe", "RightUpLeg",
      "RightLeg",      "RightFoot", "RightToe",     "Spine",    "Spine1",  "Spine2",
      "LeftShoulder",  "LeftArm",   "LeftForeArm",  "LeftHand", "Neck",    "Head",
      "RightShoulder", "RightArm",  "RightForeArm", "RightHand"};
  return names;
}
template <class S>
std::vector<S> phase_inbetween_features(const PhaseInbetweenStateT<S> &s,
                                        const PhaseTargetT<S> &target) {
  check(s, target);
  std::vector<S> x;
  x.reserve(784);
  auto v3 = [&](const Vec3<S> &v) {
    for (int i = 0; i < 3; ++i)
      x.push_back(v[i]);
  };
  auto xz = [&](const Vec3<S> &v) {
    x.push_back(v.x());
    x.push_back(v.z());
  };
  const auto &tr = target.frame.root.transform;
  const auto &r = s.frame.root.transform;
  for (int k = 0; k < 13; ++k) {
    const auto &t = s.trajectory[k * 5];
    xz(tr.rotation.conjugate() * (t.transform.translation - tr.translation));
    xz(tr.rotation.conjugate() * t.transform.rotation * Vec3<S>::UnitZ());
    xz(tr.rotation.conjugate() * t.velocity);
    x.push_back(S(target.time - s.time - (k - 6) / 6.));
  }
  for (const auto *f : {&s.frame, &target.frame})
    for (int j = 0; j < 22; ++j) {
      v3(r.rotation.conjugate() * (f->bones[j].translation - r.translation));
      v3(r.rotation.conjugate() * f->bones[j].rotation * Vec3<S>::UnitZ());
      v3(r.rotation.conjugate() * f->bones[j].rotation * Vec3<S>::UnitY());
      v3(r.rotation.conjugate() * f->velocities[j]);
    }
  for (int k = 0; k <= 6; ++k)
    for (S c : s.contacts[k * 5])
      x.push_back(c);
  for (int k = 0; k < 13; ++k)
    for (const auto &p : s.phases[k * 5]) {
      const auto e = phase_embedding(p);
      x.push_back(e.x());
      x.push_back(e.y());
    }
  if (!std::all_of(x.begin(), x.end(), [](S v) { return std::isfinite(v); }))
    throw std::invalid_argument("Phase feature overflow");
  return x;
}
template <class S>
PhaseInbetweenStateT<S>
decode_phase_inbetween(const PhaseInbetweenStateT<S> &s, const PhaseTargetT<S> &target,
                       const std::vector<S> &y, S progress, const PhaseInbetweenOptions &o) {
  check(s, target);
  check_options(o);
  if (y.size() != 757 || !std::all_of(y.begin(), y.end(), [](S v) { return std::isfinite(v); }) ||
      !std::isfinite(progress) || progress < 0 || progress > 1)
    throw std::invalid_argument("Invalid phase prediction or transition progress");
  auto out = s;
  std::size_t n = 0;
  auto v3 = [&]() {
    Vec3<S> v(y[n], y[n + 1], y[n + 2]);
    n += 3;
    return v;
  };
  auto xz = [&]() {
    Vec3<S> v(y[n], 0, y[n + 1]);
    n += 2;
    return v;
  };
  auto root = [&](const TransformT<S> &ref) {
    PhaseRootT<S> r;
    r.transform.translation = ref.translation + ref.rotation * xz();
    const Vec3<S> d = ref.rotation * xz();
    r.transform.rotation = look<S>(d, Vec3<S>::UnitY(), ref.rotation);
    r.velocity = ref.rotation * xz();
    return r;
  };
  const auto forward = root(s.frame.root.transform), backward = root(target.frame.root.transform);
  const S w = progress * progress;
  out.frame.root = blend(forward, backward, w);
  out.trajectory[30] = out.frame.root;
  std::array<PhaseRootT<S>, 6> future;
  for (auto &r : future)
    r = root(out.frame.root.transform);
  for (int k = 0; k < 6; ++k) {
    const auto r = root(target.frame.root.transform);
    out.trajectory[35 + k * 5] =
        blend(s.trajectory[35 + k * 5], blend(future[k], r, w), S(o.trajectory_correction));
  }
  std::array<Vec3<S>, 22> position, forward_direction, up_direction, velocity;
  for (int j = 0; j < 22; ++j) {
    const auto &r = out.frame.root.transform;
    position[j] = r.translation + r.rotation * v3();
    forward_direction[j] = r.rotation * v3();
    up_direction[j] = r.rotation * v3();
    velocity[j] = r.rotation * v3();
  }
  for (int j = 0; j < 22; ++j) {
    const auto &r = target.frame.root.transform;
    const Vec3<S> p = target.frame.bones[j].translation + r.rotation * v3();
    const Vec3<S> f = r.rotation * v3(), u = r.rotation * v3(), v = r.rotation * v3();
    out.frame.velocities[j] = (1 - w) * velocity[j] + w * v;
    out.frame.bones[j].translation =
        S(.5) * (s.frame.bones[j].translation + out.frame.velocities[j] / S(30) +
                 (1 - w) * position[j] + w * p);
    out.frame.bones[j].rotation =
        look<S>(dir_blend(forward_direction[j], f, w), dir_blend(up_direction[j], u, w),
                s.frame.bones[j].rotation);
  }
  // Contact/phase history shifts after feature encoding, as in the released controller.
  for (int i = 0; i < 30; ++i) {
    out.contacts[i] = s.contacts[i + 1];
    out.phases[i] = s.phases[i + 1];
  }
  for (int c = 0; c < 5; ++c) {
    const S p = std::clamp(y[n++], S(0), S(1));
    out.contacts[30][c] = p < S(.5) ? S(4) * p * p * p : S(1) - S(4) * (1 - p) * (1 - p) * (1 - p);
  }
  for (int k = 6; k < 13; ++k)
    for (int c = 0; c < 5; ++c) {
      const S px = y[n], py = y[n + 1], amp = std::abs(y[n + 2]), freq = std::abs(y[n + 3]);
      n += 4;
      auto predicted = s.phases[k * 5][c];
      predicted.amplitude = amp;
      predicted.frequency = freq;
      auto advanced = advance_phase(predicted, 1. / 30.);
      if (std::hypot(px, py) > S(1e-8))
        predicted.phase = wrap(S(std::atan2(px, py) / tau));
      else
        predicted.phase = advanced.phase;
      out.phases[k * 5][c] = interpolate_phase(advanced, predicted, S(o.phase_stability));
    }
  for (int i = 31; i < 60; ++i)
    if (i % 5) {
      const int lo = (i / 5) * 5, hi = lo + 5;
      const S a = S(i - lo) / 5;
      out.trajectory[i] = blend(out.trajectory[lo], out.trajectory[hi], a);
      for (int c = 0; c < 5; ++c)
        out.phases[i][c] = interpolate_phase(out.phases[lo][c], out.phases[hi][c], a, true);
    }
  check(out, target);
  return out;
}
template <class S>
PhaseInbetweenStateT<S>
step_phase_inbetween(const PhaseInbetweenStateT<S> &s, const PhaseTargetT<S> &target, double begin,
                     const std::array<PhaseRootT<S>, 7> &guide, const PhasePredictorT<S> &predictor,
                     const PhaseInbetweenOptions &o) {
  check(s, target);
  check_options(o);
  if (!predictor || !std::isfinite(begin) || begin > s.time ||
      target.time - s.time < 1. / 30. - 1e-8)
    throw std::invalid_argument("Invalid phase transition interval or predictor");
  auto prepared = s;
  for (int i = 0; i < 60; ++i)
    prepared.trajectory[i] = s.trajectory[i + 1];
  for (int k = 0; k < 7; ++k) {
    check_root(guide[k]);
    prepared.trajectory[30 + k * 5] =
        blend(prepared.trajectory[30 + k * 5], guide[k], S(o.trajectory_control));
  }
  // Prediction is conditioned at the next simulation time, matching Feed/Control.
  prepared.time = std::min(target.time, s.time + 1. / 30.);
  const auto features = phase_inbetween_features(prepared, target);
  auto result = decode_phase_inbetween(
      prepared, target, predictor(features),
      S(std::clamp((s.time + 1. / 30. - begin) / (target.time - begin), 0., 1.)), o);
  result.time = s.time + 1. / 30.;
  return result;
}
template <class S>
PoseT<S> phase_pose(const PhaseFrameT<S> &f, std::shared_ptr<const SkeletonT<S>> skeleton,
                    bool lengths) {
  check_frame(f);
  if (!skeleton)
    throw std::invalid_argument("Missing phase skeleton");
  auto p = rest_pose(skeleton);
  std::vector<int> mapping(skeleton->size(), -1);
  for (int i = 0; i < 22; ++i) {
    int j = skeleton->find_joint(phase_bone_names()[i]);
    if (j < 0)
      throw std::invalid_argument("Phase skeleton lacks a model bone");
    mapping[j] = i;
  }
  std::vector<TransformT<S>> world(skeleton->size());
  for (int j : skeleton->traversal()) {
    const int parent = skeleton->joints()[j].parent;
    const auto &t = p.local[j];
    TransformT<S> base = t;
    if (parent >= 0) {
      base.translation = world[parent].translation + world[parent].rotation * t.translation;
      base.rotation = world[parent].rotation * t.rotation;
    }
    if (mapping[j] >= 0) {
      base = f.bones[mapping[j]];
      if (lengths && parent >= 0)
        base.translation = world[parent].translation + world[parent].rotation * t.translation;
    }
    world[j] = base;
    p.local[j] = base;
    if (parent >= 0) {
      p.local[j].translation =
          world[parent].rotation.conjugate() * (base.translation - world[parent].translation);
      p.local[j].rotation = normalized<S>(world[parent].rotation.conjugate() * base.rotation);
    }
  }
  validate(p);
  return p;
}
template <class S>
PhaseInbetweenResultT<S>
inbetween_phases(const PhaseInbetweenStateT<S> &initial, const PhaseTargetT<S> &target,
                 std::shared_ptr<const SkeletonT<S>> skeleton, const PhaseGuideT<S> &guide,
                 const PhasePredictorT<S> &predictor, const PhaseInbetweenOptions &o) {
  check(initial, target);
  check_options(o);
  const double duration = target.time - initial.time, samples = duration * 30;
  if (!guide || !predictor || samples < 1 || samples > 1000000 ||
      std::abs(samples - std::round(samples)) > 1e-6)
    throw std::invalid_argument(
        "Phase interval must contain a positive integral number of 30 Hz steps");
  auto first = phase_pose(initial.frame, skeleton), last = phase_pose(target.frame, skeleton);
  PhaseInbetweenResultT<S> out;
  out.state = initial;
  out.motion.skeleton = skeleton;
  out.motion.start = initial.time;
  out.motion.interval = 1. / 30.;
  out.motion.local = first.local;
  const int count = int(std::llround(samples));
  for (int i = 1; i <= count; ++i) {
    out.state = step_phase_inbetween(out.state, target, initial.time, guide(initial.time + i / 30.),
                                     predictor, o);
    auto frame = out.state.frame;
    const double progress = double(i) / count;
    if (o.boundary_blend > 0) {
      const bool entering = progress < o.boundary_blend;
      const double weight =
          entering ? progress / o.boundary_blend
                   : std::clamp((progress - (1 - o.boundary_blend)) / o.boundary_blend, 0., 1.);
      if (entering || weight > 0)
        for (int j = 0; j < 22; ++j)
          frame.bones[j] = entering ? blend(initial.frame.bones[j], frame.bones[j], S(weight))
                                    : blend(frame.bones[j], target.frame.bones[j], S(weight));
    }
    auto pose = i == count ? last : phase_pose(frame, skeleton, o.preserve_bone_lengths);
    out.motion.local.insert(out.motion.local.end(), pose.local.begin(), pose.local.end());
  }
  validate(out.motion);
  return out;
}
#define INSTANTIATE(S)                                                                             \
  template Eigen::Matrix<S, 2, 1> phase_embedding(const PhaseChannelT<S> &);                       \
  template S phase_signal(const PhaseChannelT<S> &, double);                                       \
  template PhaseChannelT<S> advance_phase(const PhaseChannelT<S> &, double);                       \
  template PhaseChannelT<S> interpolate_phase(const PhaseChannelT<S> &, const PhaseChannelT<S> &,  \
                                              S, bool);                                            \
  template std::vector<S> phase_inbetween_features(const PhaseInbetweenStateT<S> &,                \
                                                   const PhaseTargetT<S> &);                       \
  template PhaseInbetweenStateT<S> decode_phase_inbetween(                                         \
      const PhaseInbetweenStateT<S> &, const PhaseTargetT<S> &, const std::vector<S> &, S,         \
      const PhaseInbetweenOptions &);                                                              \
  template PhaseInbetweenStateT<S> step_phase_inbetween(                                           \
      const PhaseInbetweenStateT<S> &, const PhaseTargetT<S> &, double,                            \
      const std::array<PhaseRootT<S>, 7> &, const PhasePredictorT<S> &,                            \
      const PhaseInbetweenOptions &);                                                              \
  template PhaseInbetweenResultT<S> inbetween_phases(                                              \
      const PhaseInbetweenStateT<S> &, const PhaseTargetT<S> &,                                    \
      std::shared_ptr<const SkeletonT<S>>, const PhaseGuideT<S> &, const PhasePredictorT<S> &,     \
      const PhaseInbetweenOptions &);                                                              \
  template PoseT<S> phase_pose(const PhaseFrameT<S> &, std::shared_ptr<const SkeletonT<S>>, bool);
INSTANTIATE(float)
INSTANTIATE(double)
#undef INSTANTIATE
} // namespace anima
