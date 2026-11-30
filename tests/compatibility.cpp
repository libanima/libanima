// SPDX-License-Identifier: MPL-2.0
#include <anima/anima.h>
#include <iostream>
#ifdef ANIMA_TEST_IO
#include <anima/io.h>
#endif

namespace {
void require(bool value, const char *message) {
  if (!value)
    throw std::runtime_error(message);
}
template <class F> void rejects(F f) {
  bool rejected = false;
  try {
    f();
  } catch (const std::exception &) {
    rejected = true;
  }
  require(rejected, "Expected unsupported or malformed input to reject");
}
// These assignments intentionally preserve signatures used before the depth
// extensions. Overload additions must not remove the existing entry points.
template <class S> void source_compatibility() {
  using M = anima::SampledMotionT<S>;
  using P = anima::PoseT<S>;
  using C = anima::CompressedMotionT<S>;
  C (*compress)(const M &, const anima::CompressionOptions &) = &anima::compress_motion<S>;
  void (*sample)(const C &, double, P &, anima::Boundary) = &anima::sample<S>;
  anima::CompressionOptions options{1e-4, 1e-3, 1e-4, 1e-4};
  anima::MotionMatchingOptions matching{0, 8, .1, .2, .1, .1};
  anima::GeometryMotionResultT<S> iterations{{},   {},   {}, anima::SolverStatus::Converged,
                                             true, true, 1};
  anima::GeometryMotionResultT<S> both_counters{{},   {},   {}, anima::SolverStatus::Converged,
                                                true, true, 1,  2};
  require(iterations.iterations == 1 && iterations.refinements == 0 &&
              both_counters.iterations == 1 && both_counters.refinements == 2 &&
              both_counters.derivative_limits_satisfied && both_counters.derivative_reports.empty(),
          "Existing geometry result initializers must preserve both iteration counters");
  std::vector<anima::JointT<S>> joints(1);
  joints[0].name = "root";
  M motion;
  motion.skeleton = std::make_shared<const anima::SkeletonT<S>>(joints);
  motion.local = anima::rest_pose(motion.skeleton).local;
  auto encoded = compress(motion, options);
  P pose;
  sample(encoded, 0, pose, anima::Boundary::Clamp);
  require(pose.local.size() == 1 && matching.candidates == 8, "Existing call behavior changed");
}
#ifdef ANIMA_TEST_IO
void file_compatibility(const std::filesystem::path &fixtures) {
  auto sampled_bundle = anima::read_bundle(fixtures / "sampled-v1.anima");
  auto asset = anima::bundle_motion(sampled_bundle);
  auto rewritten = anima::motion_bundle(asset);
  require(rewritten.metadata == sampled_bundle.metadata, "Sampled metadata changed");
  require(rewritten.arrays.size() == sampled_bundle.arrays.size(), "Sampled array count changed");
  for (const auto &entry : sampled_bundle.arrays) {
    const auto &actual = rewritten.arrays.at(entry.first), &expected = entry.second;
    require(actual.type == expected.type && actual.shape == expected.shape &&
                actual.bytes == expected.bytes,
            "Sampled numerical values changed");
  }
  auto packed_bundle = anima::read_bundle(fixtures / "compressed-v1.anima");
  auto packed = anima::bundle_compressed_motion(packed_bundle);
  auto repacked = anima::compressed_motion_bundle(packed);
  require(repacked.metadata == packed_bundle.metadata, "Packed descriptors changed");
  require(repacked.arrays.at("packed").bytes == packed_bundle.arrays.at("packed").bytes,
          "Packed payload changed");
  for (int i = 0; i <= 20; ++i)
    require(anima::sample(packed, packed.start() + packed.duration() * i / 20.).local.size() ==
                packed.skeleton()->size(),
            "Old packed fixture cannot be sampled");
  auto bad = packed_bundle;
  bad.metadata["version"] = 999;
  rejects([&] { anima::bundle_compressed_motion(bad); });
  auto old_profile = anima::read_json(fixtures / "retarget-profile-v1.json");
  const auto old_copy = old_profile;
  auto migrated = anima::migrate_retarget_profile(old_profile);
  require(old_profile == old_copy, "Migration mutated its source");
  require(migrated.at("version") == 4 && migrated.at("rotation_chains").empty(),
          "Legacy profile not migrated");
  auto preserved = migrated;
  preserved.erase("rotation_chains");
  preserved.erase("scale_mode");
  preserved["cleanup"].erase("method");
  preserved["cleanup"].erase("temporal");
  preserved["version"] = 1;
  require(preserved == old_profile, "Migration lost or normalized existing fields");
  require(anima::migrate_retarget_profile(migrated) == migrated, "Migration is not idempotent");
  auto before = anima::decode_retarget_profile(old_profile);
  auto after = anima::decode_retarget_profile(migrated);
  require(before.map.target_to_source == after.map.target_to_source, "Migration changed mapping");
  for (auto version : {anima::Json(0), anima::Json(5), anima::Json(1.5), anima::Json("1")}) {
    auto invalid = old_profile;
    invalid["version"] = version;
    rejects([&] { anima::migrate_retarget_profile(invalid); });
  }
  auto conflict = old_profile;
  conflict["rotation_chains"] = {"application data"};
  rejects([&] { anima::migrate_retarget_profile(conflict); });
}
#endif
} // namespace
int main(int argc, char **argv) {
  try {
    static_assert(anima::version().major == ANIMA_VERSION_MAJOR);
    static_assert(anima::version().minor == ANIMA_VERSION_MINOR);
    source_compatibility<float>();
    source_compatibility<double>();
#ifdef ANIMA_TEST_IO
    require(argc == 2, "Expected compatibility fixture directory");
    file_compatibility(argv[1]);
#else
    (void)argc;
    (void)argv;
#endif
    std::cout << "Public source compatibility and retained file checks passed, "
              << anima::version_string() << '\n';
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
