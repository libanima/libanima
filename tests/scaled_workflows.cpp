// SPDX-License-Identifier: MPL-2.0
#include <anima/anima.h>
#include <anima/prepared_runtime.h>
#include <iostream>
using namespace anima;
void check(bool b, const char *m) {
  if (!b)
    throw std::runtime_error(m);
}
template <class S> void run(int kind) {
  std::vector<JointT<S>> js(4);
  for (int j = 0; j < 4; ++j) {
    js[j].name = "j" + std::to_string(j);
    js[j].parent = j ? j - 1 : -1;
    if (j)
      js[j].rest.translation = Vec3<S>(S(.3), S(.2), 0);
  }
  SampledMotionT<S> m;
  m.skeleton = std::make_shared<const SkeletonT<S>>(js);
  m.interval = .1;
  m.start = 2;
  for (int f = 0; f < 8; ++f) {
    auto p = rest_pose(m.skeleton);
    p.local[0].translation.z() = S(.03 * f);
    p.local[0].rotation = rotation_exp<S>(Vec3<S>(0, S(.03 * f), 0));
    for (int j = 0; j < 4; ++j)
      p.local[j].scale = Vec3<S>(S(kind == 1 ? -1.2 : 1.2), S(.8 + .02 * f), S(kind == 2 ? 0 : .9));
    m.local.insert(m.local.end(), p.local.begin(), p.local.end());
  }
  m.events = {{"held", 2.1, 2.5}};
  m.morph_weights[0] = Matrix<S>::Constant(8, 1, S(.3));
  FeatureOptions features;
  features.joints = {1, 3};
  features.orientations = true;
  MotionAssetT<S> asset;
  asset.id = "affine";
  asset.motion = m;
  auto db = build_database<S>({asset}, features);
  auto query = motion_features(asset, 2.2, features);
  check(query.allFinite(), "affine features");
  MotionMatchingStateT<S> match;
  MotionMatchingOptions mo;
  mo.min_remaining = 0;
  auto matched = update_motion_matching(db, query, match, 0., mo);
  check(bool(matched.frame), "affine matching");
  auto velocities = angular_velocities(m, 3);
  for (auto v : velocities)
    check((v - Vec3<S>(0, S(.3), 0)).norm() < S(1e-4), "rotation-channel angular velocity");
  PlaybackOptions o;
  o.extract_root = true;
  o.loop = false;
  RuntimeInstanceT<S> prepared(prepare_player(m, o));
  PlaybackStateT<S> state;
  for (double dt : {0., .15, .12, .2}) {
    auto frame = update_player(m, state, dt, o);
    auto fast = prepared.update({}, dt);
    auto restored = place_pose(frame.pose, state.accumulated_root);
    auto expected = sample(m, m.start + state.clock);
    for (int j = 0; j < 4; ++j) {
      check(restored.local[j].matrix().isApprox(expected.local[j].matrix(), S(1e-4)),
            "root extraction/recomposition");
      check(fast.pose.local[j].matrix().isApprox(frame.pose.local[j].matrix(), S(1e-4)),
            "prepared affine playback");
    }
  }
  auto pose = sample(m, 2.2);
  const auto repeated = repeat(m, 2, RepeatRoot::Accumulate);
  for (std::size_t f = 0; f < repeated.frames(); ++f)
    for (int j = 0; j < 4; ++j)
      check(repeated.frame(f)[j].scale == m.frame(f % m.frames())[j].scale,
            "Root accumulation changed scale");
  RootWarpT<S> warp;
  warp.begin = m.start;
  warp.end = m.start + (m.frames() - 1) * m.interval;
  warp.target.translation = Vec3<S>(2, 0, 1);
  warp.target.rotation = rotation_exp<S>(Vec3<S>(0, S(.4), 0));
  const auto warped = sample_root_warp(m, warp.end, warp);
  check(warped.local[0].translation.isApprox(warp.target.translation, S(1e-4)) &&
            angular_distance(warped.local[0].rotation, warp.target.rotation) < S(1e-4),
        "Scaled root did not reach warp target");
  for (int j = 0; j < 4; ++j)
    check(warped.local[j].scale == m.frame(m.frames() - 1)[j].scale, "Warp changed source scale");
  auto g = forward_kinematics(pose);
  Vec3<S> target =
      g[1].template block<3, 1>(0, 3) + g[0].template block<3, 3>(0, 0) * Vec3<S>(S(.7), S(.4), 0);
  auto aimed = aim(pose, 1, target, Vec3<S>(1, 0, 0));
  auto ag = forward_kinematics(aimed);
  Vec3<S> axis = ag[1].template block<3, 3>(0, 0) * Vec3<S>(1, 0, 0),
          ray = target - ag[1].template block<3, 1>(0, 3);
  check(axis.normalized().dot(ray.normalized()) > S(.9999), "affine aim direction");
  AimChainOptions ac;
  ac.joints = {0, 1, 3};
  ac.local_origin = {.03, .04, .02};
  auto chain = aim_chain(pose, Vec3<S>(2, 3, 4), ac);
  if (kind != 2)
    check(chain.reached, "affine offset aim chain");
  else
    check(!chain.skipped_joints.empty(), "singular aim chain not reported");
  for (int j = 0; j < 4; ++j)
    check(chain.pose.local[j].scale == pose.local[j].scale, "aim changed scales");
  auto packed = compress_motion(m);
  RuntimeInstanceT<S> compressed(prepare_player(packed, o));
  check(compressed.update({}, .15).pose.local[0].scale.allFinite(), "compressed affine playback");
  SpliceOptionsT<S> sp;
  sp.mask = std::vector<S>(4, S(.5));
  sp.preserve_joints = {3};
  sp.preserve_orientations = true;
  sp.action_joints = {3};
  sp.action_orientations = true;
  auto result = splice_motion(m, m, sp);
  for (size_t i = 0; i < m.local.size(); ++i) {
    check(result.motion.local[i].matrix().isApprox(m.local[i].matrix(), S(1e-5)),
          "self splice changed affine pose");
    check(result.motion.local[i].scale == m.local[i].scale, "splice changed scale");
  }
  MotionGraphOptions go;
  go.window = 3;
  go.stride = 2;
  go.max_rms = 1e-4;
  go.same_clip_separation = 20;
  TransformT<S> placement;
  placement.translation = Vec3<S>(2, 0, -1);
  placement.rotation = rotation_exp<S>(Vec3<S>(0, S(.6), 0));
  auto moved = transform_motion(m, placement);
  auto graph = build_motion_graph(std::vector<SampledMotionT<S>>{m, moved}, go);
  bool linked = false;
  for (const auto &e : graph.edges)
    if (e.transition) {
      linked = true;
      check(e.rms < S(1e-4), "affine registration");
    }
  check(linked, "affine graph has no transition");
}
int main() {
  try {
    for (int kind = 0; kind < 3; ++kind) {
      run<float>(kind);
      run<double>(kind);
    }
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
  std::cout << "Affine workflow checks passed\n";
}
