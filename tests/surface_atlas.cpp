// SPDX-License-Identifier: MPL-2.0
#include <anima/anima.h>
#include <iostream>
using namespace anima;
int checks = 0;
void check(bool ok, const char *message) {
  ++checks;
  if (!ok)
    throw std::runtime_error(message);
}
template <class F> void rejects(F f) {
  bool failed = false;
  try {
    f();
  } catch (const std::exception &) {
    failed = true;
  }
  check(failed, "Invalid atlas input accepted");
}
template <class S> CharacterT<S> box(S length, S radius, bool subdivide = false) {
  std::vector<JointT<S>> joints(2);
  joints[0].name = "root";
  joints[1].name = "tip";
  joints[1].parent = 0;
  joints[1].rest.translation = {0, length, 0};
  CharacterT<S> c;
  c.skeleton = std::make_shared<const SkeletonT<S>>(joints);
  SkinnedMeshT<S> m;
  m.mesh_node = 0;
  m.positions.resize(8, 3);
  m.positions << -radius, 0, -radius, radius, 0, -radius, radius, length, -radius, -radius, length,
      -radius, -radius, 0, radius, radius, 0, radius, radius, length, radius, -radius, length,
      radius;
  m.triangles.resize(12, 3);
  m.triangles << 0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 4, 7, 0, 7, 3, 1, 2, 6, 1, 6, 5, 0, 1, 5, 0,
      5, 4, 3, 7, 6, 3, 6, 2;
  if (subdivide) {
    auto old = m.triangles;
    m.positions.conservativeResize(20, 3);
    m.triangles.resize(36, 3);
    for (int f = 0; f < 12; ++f) {
      m.positions.row(8 + f) =
          (m.positions.row(old(f, 0)) + m.positions.row(old(f, 1)) + m.positions.row(old(f, 2))) /
          3;
      for (int k = 0; k < 3; ++k)
        m.triangles.row(f * 3 + k) << old(f, k), old(f, (k + 1) % 3), 8 + f;
    }
  }
  m.joint_nodes = {0};
  m.inverse_bind = {Mat4<S>::Identity()};
  m.weights = Matrix<S>::Ones(m.positions.rows(), 1);
  c.meshes = {m};
  validate(c);
  return c;
}
template <class S> void run() {
  using V = Vec3<S>;
  S eps = S(3e-5);
  auto a = box<S>(1, S(.1)), b = box<S>(S(1.7), S(.2), true);
  auto map = map_by_name(*a.skeleton, *b.skeleton);
  auto r = build_surface_atlas(a, b, map);
  check(r.matched == 24 && r.unresolved == 0, "Analytic box atlas coverage");
  auto ap = rest_pose(a.skeleton), bp = rest_pose(b.skeleton);
  for (const auto &sample : r.samples) {
    const auto &pair = r.correspondences.at(sample.correspondence);
    V x = skin_point(ap, bind_landmark(a, ap, pair.source));
    V y = skin_point(bp, bind_landmark(b, bp, pair.target));
    V expected(x.x() * 2, x.y() * S(1.7), x.z() * 2);
    check((y - expected).norm() < eps, "Different topology/proportions mapped incorrectly");
    check(std::abs(std::max(std::abs(x.x()), std::abs(x.z())) - S(.1)) < eps,
          "Ray missed analytic surface");
    check(sample.source_hits.size() == 1 && sample.target_hits.size() == 1, "Seam not merged");
    check((sample.source_hits[0].position - x).norm() < eps,
          "Barycentric binding changed position");
  }
  // Rigid covariance and an independently placed target need explicit frame alignment.
  auto posedA = ap, posedB = bp;
  posedA.local[0].rotation = Quat<S>(Eigen::AngleAxis<S>(S(.41), V(1, 2, 3).normalized()));
  posedA.local[0].translation = V(2, -1, 3);
  posedB.local[0].rotation = Quat<S>(Eigen::AngleAxis<S>(S(-.6), V(3, 1, 2).normalized()));
  posedB.local[0].translation = V(-1, 2, -2);
  SurfaceAtlasOptionsT<S> opt;
  opt.world_alignment =
      (posedB.local[0].rotation * posedA.local[0].rotation.conjugate()).template cast<double>();
  auto moved = build_surface_atlas(a, posedA, b, posedB, map, opt);
  check(moved.matched == 24, "Rigid coordinate change lost coverage");
  for (std::size_t i = 0; i < r.samples.size(); ++i) {
    V x = r.samples[i].source_hits[0].position, y = r.samples[i].target_hits[0].position;
    check((moved.samples[i].source_hits[0].position -
           (posedA.local[0].translation + posedA.local[0].rotation * x))
                  .norm() < eps,
          "Source frame covariance");
    check((moved.samples[i].target_hits[0].position -
           (posedB.local[0].translation + posedB.local[0].rotation * y))
                  .norm() < eps,
          "Target frame covariance");
  }
  // The same material point must follow new morph weights as well as pose.
  MorphTargetT<S> morph;
  morph.positions = Matrix<S>::Zero(a.meshes[0].positions.rows(), 3);
  morph.positions.col(0).setConstant(S(.01));
  a.meshes[0].morph_targets = {morph};
  a.meshes[0].morph_defaults = {S(1)};
  auto mr = build_surface_atlas(a, b, map);
  check(mr.matched == 24, "Morphed calibration not sampled");
  ap.morph_weights = {{0, {S(.5)}}};
  const auto &lm = mr.correspondences[0].source;
  V x = skin_point(ap, bind_landmark(a, ap, lm));
  check((x - mr.samples[0].source_hits[0].position - V(S(-.005), 0, 0)).norm() < eps,
        "Stored point did not rebind morphs");
  a = box<S>(1, S(.1));
  ap = rest_pose(a.skeleton);
  // Overlapping layers are not silently disambiguated, even when coincident.
  auto layered = b;
  layered.meshes.push_back(layered.meshes[0]);
  auto ambiguous = build_surface_atlas(a, layered, map);
  check(ambiguous.unresolved == 24 && ambiguous.correspondences.empty(), "Layer ambiguity hidden");
  check(ambiguous.samples[0].target_status == AtlasStatus::MultipleSurfaces,
        "Wrong ambiguity diagnostic");
  opt = {};
  opt.target_layer = AtlasLayer::OutermostOutward;
  check(build_surface_atlas(a, layered, map, opt).unresolved == 24,
        "Coincident shells remain ambiguous");
  auto shells = layered;
  shells.meshes[1].positions.col(0) *= S(1.3);
  shells.meshes[1].positions.col(2) *= S(1.3);
  const auto outer = build_surface_atlas(a, shells, map, opt);
  opt.target_layer = AtlasLayer::InnermostOutward;
  const auto inner = build_surface_atlas(a, shells, map, opt);
  check(inner.matched == 24 && outer.matched == 24, "Distinct outward shells are selectable");
  for (std::size_t i = 0; i < outer.samples.size(); ++i)
    check(inner.samples[i].selected_target == 0 && outer.samples[i].selected_target == 1,
          "Shell selection order");
  opt = {};
  opt.target_meshes = {1};
  check(build_surface_atlas(a, layered, map, opt).matched == 24, "Mesh override failed");
  opt = {};
  opt.overrides = {{{1, 0, 0}, r.correspondences[0]}, {{1, 0, 1}, {}}};
  auto manual = build_surface_atlas(a, layered, map, opt);
  check(manual.supplied == 1 && manual.skipped == 1 && manual.unresolved == 22,
        "Per-sample override counts");
  check(manual.correspondences.size() == 1 && manual.samples[0].status == AtlasStatus::Supplied,
        "Supplied pair lost");
  // Opposite bone directions need a caller-selected roll convention.
  bp.local[0].rotation = Quat<S>(Eigen::AngleAxis<S>(S(std::acos(-1.)), V::UnitZ()));
  opt = {};
  auto opposite = build_surface_atlas(a, ap, b, bp, map, opt);
  check(opposite.unresolved == 24 && opposite.samples[0].status == AtlasStatus::AmbiguousFrame,
        "Antiparallel ambiguity hidden");
  AtlasFrameHint hint;
  hint.target_bone = 1;
  hint.target_radial = Eigen::Vector3d::UnitX();
  opt.frames = {hint};
  check(build_surface_atlas(a, ap, b, bp, map, opt).matched == 24,
        "Manual roll did not resolve frame");
  bp = rest_pose(b.skeleton);
  opt = {};
  auto reversed = b;
  for (int f = 0; f < reversed.meshes[0].triangles.rows(); ++f)
    std::swap(reversed.meshes[0].triangles(f, 1), reversed.meshes[0].triangles(f, 2));
  auto rr = build_surface_atlas(a, reversed, map);
  check(rr.unresolved == 24 && rr.samples[0].target_status == AtlasStatus::OutsideSurface,
        "Reversed normals accepted");
  auto empty = b;
  empty.meshes.clear();
  check(build_surface_atlas(a, empty, map).unresolved == 24, "Missing mesh accepted");
  auto unmapped = map;
  unmapped.target_to_source[1] = -1;
  check(build_surface_atlas(a, b, unmapped).samples[0].status == AtlasStatus::Unmapped,
        "Unmapped bone diagnostic");
  auto zero = ap;
  zero.local[1].translation.setZero();
  check(build_surface_atlas(a, zero, b, bp, map).samples[0].status == AtlasStatus::ZeroLength,
        "Zero segment diagnostic");
  opt.max_radius_ratio = .001;
  check(build_surface_atlas(a, b, map, opt).unresolved == 24, "Ray distance guard");
  opt = {};
  opt.radial_samples = 64;
  opt.stations = {.1, .3, .5, .7, .9};
  check(build_surface_atlas(a, b, map, opt).matched == 320, "Dense layout coverage");
  // Irrelevant overlapping geometry has a distinct skin region and must be ignored.
  auto withOther = b;
  auto js = b.skeleton->joints();
  JointT<S> unrelated;
  unrelated.name = "other";
  unrelated.parent = 0;
  unrelated.rest.translation = V(2, 0, 0);
  js.push_back(unrelated);
  withOther.skeleton = std::make_shared<const SkeletonT<S>>(js);
  auto extra = b.meshes[0];
  extra.joint_nodes = {2};
  extra.inverse_bind = {forward_kinematics(rest_pose(withOther.skeleton))[2].inverse()};
  withOther.meshes.push_back(extra);
  auto extended = map;
  extended.target_to_source.push_back(-1);
  opt = {};
  opt.target_bones = {1};
  check(build_surface_atlas(a, withOther, extended, opt).matched == 24,
        "Skin-region filter ignored");
  opt.min_influence = 0;
  check(build_surface_atlas(a, withOther, extended, opt).unresolved == 24,
        "Explicit zero weight threshold ignored");
  // The region gate must interpolate weights at the hit, not choose a vertex
  // or only the strongest joint. Eligibility decreases linearly along this box.
  auto graded = withOther;
  graded.meshes.resize(1);
  auto &gm = graded.meshes[0];
  gm.joint_nodes = {0, 2};
  gm.inverse_bind = {Mat4<S>::Identity(), extra.inverse_bind[0]};
  gm.weights.resize(gm.positions.rows(), 2);
  for (int i = 0; i < gm.positions.rows(); ++i) {
    S fraction = std::clamp(gm.positions(i, 1) / S(1.7), S(0), S(1));
    gm.weights.row(i) << 1 - fraction, fraction;
  }
  opt.min_influence = .5;
  auto gradedResult = build_surface_atlas(a, graded, extended, opt);
  check(gradedResult.matched == 16 && gradedResult.unresolved == 8,
        "Interpolated skin influence threshold");
  for (const auto &s : gradedResult.samples)
    check((s.status == AtlasStatus::Matched) == (s.key.station < 2),
          "Skin-region gate selected the wrong longitudinal samples");
  // A nonconsecutive map is reported, not silently interpreted as a matching edge.
  auto topology = extended;
  topology.target_to_source[0] = 1;
  topology.target_to_source[1] = 0;
  opt = {};
  opt.target_bones = {1};
  check(build_surface_atlas(a, withOther, topology, opt).samples[0].status ==
            AtlasStatus::TopologyMismatch,
        "Topology mismatch ignored");
  // Degenerate geometry must preserve the requested sample identities.
  auto degenerate = b;
  degenerate.meshes[0].triangles.row(0) << 0, 0, 0;
  auto partial = build_surface_atlas(a, degenerate, map);
  check(partial.matched + partial.unresolved == 24,
        "Degenerate triangle handling lost sample identities");
  opt = {};
  opt.max_samples = 2;
  rejects([&] { build_surface_atlas(a, b, map, opt); });
  opt = {};
  opt.max_candidates = 1;
  rejects([&] { build_surface_atlas(a, layered, map, opt); });
  opt = {};
  opt.stations = {.5, .4};
  rejects([&] { build_surface_atlas(a, b, map, opt); });
  opt = {};
  opt.stations = {0};
  rejects([&] { build_surface_atlas(a, b, map, opt); });
  opt = {};
  opt.radial_samples = 0;
  rejects([&] { build_surface_atlas(a, b, map, opt); });
  opt = {};
  opt.target_meshes = {9};
  rejects([&] { build_surface_atlas(a, b, map, opt); });
  opt = {};
  opt.target_bones = {0};
  rejects([&] { build_surface_atlas(a, b, map, opt); });
  opt = {};
  opt.min_influence = 2;
  rejects([&] { build_surface_atlas(a, b, map, opt); });
  opt = {};
  opt.world_alignment.coeffs().setZero();
  rejects([&] { build_surface_atlas(a, b, map, opt); });
  opt = {};
  opt.overrides = {{{1, 3, 0}, {}}};
  rejects([&] { build_surface_atlas(a, b, map, opt); });
  opt = {};
  opt.overrides = {{{1, 0, 0}, r.correspondences[0]}, {{1, 0, 0}, {}}};
  rejects([&] { build_surface_atlas(a, b, map, opt); });
  opt = {};
  hint.source_radial = Eigen::Vector3d::Zero();
  opt.frames = {hint};
  rejects([&] { build_surface_atlas(a, b, map, opt); });
  opt = {};
  auto scaled = ap;
  scaled.local[0].scale *= 2;
  const auto scaled_atlas = build_surface_atlas(a, scaled, b, bp, map, opt);
  check(scaled_atlas.matched == r.matched && scaled_atlas.unresolved == 0,
        "Scaled calibration changed atlas coverage");
  for (std::size_t i = 0; i < r.samples.size(); ++i) {
    check((scaled_atlas.samples[i].source_hits[0].position -
           S(2) * r.samples[i].source_hits[0].position)
                  .norm() < eps,
          "Scaled atlas source position");
    check((scaled_atlas.samples[i].target_hits[0].position - r.samples[i].target_hits[0].position)
                  .norm() < eps,
          "Scaled atlas target correspondence");
  }
  auto badmap = map;
  badmap.target_to_source.pop_back();
  rejects([&] { build_surface_atlas(a, b, badmap); });
}
int main() {
  try {
    run<double>();
    run<float>();
    std::cout << checks << " atlas checks passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
