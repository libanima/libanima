// SPDX-License-Identifier: MPL-2.0
// This original comparison driver calls a separately supplied ozz-animation.
// Its implementation and MIT notice remain in that independent checkout.
#include <algorithm>
#include <anima/bvh.h>
#include <anima/compression.h>
#include <anima/kinematics.h>
#include <anima/prepared_runtime.h>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <ozz/animation/offline/animation_builder.h>
#include <ozz/animation/offline/animation_optimizer.h>
#include <ozz/animation/offline/raw_animation.h>
#include <ozz/animation/offline/raw_skeleton.h>
#include <ozz/animation/offline/skeleton_builder.h>
#include <ozz/animation/runtime/animation.h>
#include <ozz/animation/runtime/local_to_model_job.h>
#include <ozz/animation/runtime/sampling_job.h>
#include <ozz/animation/runtime/skeleton.h>
#include <ozz/base/maths/simd_math.h>
#include <ozz/base/maths/soa_transform.h>

namespace {
using Clock = std::chrono::steady_clock;
using Motion = anima::SampledMotionT<float>;
using Pose = anima::PoseT<float>;
using Packed = anima::CompressedMotionT<float>;
using Matrix = anima::Mat4<float>;
using Prepared = anima::PreparedRuntimeT<float>;
constexpr std::size_t query_count = 601, measured_passes = 5;
volatile double checksum = 0;
void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}
ozz::math::Transform convert(const anima::TransformT<float> &input) {
  ozz::math::Transform result;
  result.translation = {input.translation.x(), input.translation.y(), input.translation.z()};
  result.rotation = {input.rotation.x(), input.rotation.y(), input.rotation.z(),
                     input.rotation.w()};
  result.scale = {input.scale.x(), input.scale.y(), input.scale.z()};
  return result;
}
struct OzzData {
  ozz::unique_ptr<ozz::animation::Skeleton> skeleton;
  ozz::unique_ptr<ozz::animation::Animation> animation;
  std::vector<int> source_joint;
  std::size_t raw_keys = 0, optimized_keys = 0;
};
std::size_t key_count(const ozz::animation::offline::RawAnimation &animation) {
  std::size_t count = 0;
  for (const auto &track : animation.tracks)
    count += track.translations.size() + track.rotations.size() + track.scales.size();
  return count;
}
OzzData prepare_ozz(const Motion &source) {
  using RawSkeleton = ozz::animation::offline::RawSkeleton;
  OzzData result;
  RawSkeleton raw_skeleton;
  const auto &joints = source.skeleton->joints();
  std::function<RawSkeleton::Joint(int)> make_joint = [&](int index) {
    RawSkeleton::Joint joint;
    joint.name = joints[index].name.c_str();
    joint.transform = convert(joints[index].rest);
    for (std::size_t child = 0; child < joints.size(); ++child)
      if (joints[child].parent == index)
        joint.children.push_back(make_joint(int(child)));
    return joint;
  };
  for (std::size_t j = 0; j < joints.size(); ++j)
    if (joints[j].parent < 0)
      raw_skeleton.roots.push_back(make_joint(int(j)));
  result.skeleton = ozz::animation::offline::SkeletonBuilder{}(raw_skeleton);
  require(bool(result.skeleton), "ozz skeleton builder rejected source hierarchy");
  require(result.skeleton->num_joints() == int(joints.size()), "ozz skeleton changed joint count");
  for (const char *name : result.skeleton->joint_names()) {
    int joint = source.skeleton->find_joint(name);
    require(joint >= 0, "ozz joint order cannot be mapped to source");
    result.source_joint.push_back(joint);
  }
  for (std::size_t j = 0; j < result.source_joint.size(); ++j) {
    const int parent = result.skeleton->joint_parents()[j];
    require(joints[result.source_joint[j]].parent ==
                (parent < 0 ? -1 : result.source_joint[parent]),
            "ozz skeleton changed parent correspondence");
  }
  ozz::animation::offline::RawAnimation raw;
  raw.name = "common float BVH samples";
  raw.duration = float(source.duration());
  raw.tracks.resize(joints.size());
  for (std::size_t j = 0; j < result.source_joint.size(); ++j)
    for (std::size_t frame = 0; frame < source.frames(); ++frame) {
      const float time = float(frame * source.interval);
      const auto value = convert(source.frame(frame)[result.source_joint[j]]);
      raw.tracks[j].translations.push_back({time, value.translation});
      raw.tracks[j].rotations.push_back({time, value.rotation});
      raw.tracks[j].scales.push_back({time, value.scale});
    }
  require(raw.Validate(), "Common source does not form a valid ozz RawAnimation");
  result.raw_keys = key_count(raw);
  ozz::animation::offline::AnimationOptimizer optimizer;
  // Author defaults: 1 mm whole-hierarchy tolerance, 10 cm virtual joint distance.
  ozz::animation::offline::RawAnimation optimized;
  require(optimizer(raw, *result.skeleton, &optimized), "ozz optimizer rejected common input");
  result.optimized_keys = key_count(optimized);
  ozz::animation::offline::AnimationBuilder builder;
  builder.iframe_interval = 10.f; // Official importer default, stated explicitly.
  result.animation = builder(optimized);
  require(bool(result.animation), "ozz animation builder failed");
  return result;
}
float lane(ozz::math::SimdFloat4 value, int index) {
  float values[4];
  ozz::math::StorePtrU(value, values);
  return values[index];
}
struct OzzInstance {
  ozz::animation::SamplingJob::Context cache;
  std::vector<ozz::math::SoaTransform> local;
  std::vector<ozz::math::Float4x4> world;
  explicit OzzInstance(const OzzData &data)
      : cache(data.skeleton->num_joints()), local(data.skeleton->num_soa_joints()),
        world(data.skeleton->num_joints()) {}
  void update(const OzzData &data, float ratio, bool fk) {
    ozz::animation::SamplingJob sampling;
    sampling.animation = data.animation.get();
    sampling.context = &cache;
    sampling.ratio = ratio;
    sampling.output = ozz::make_span(local);
    require(sampling.Run(), "ozz sampling job failed");
    if (fk) {
      ozz::animation::LocalToModelJob job;
      job.skeleton = data.skeleton.get();
      job.input = ozz::make_span(local);
      job.output = ozz::make_span(world);
      require(job.Run(), "ozz local-to-model job failed");
    }
  }
  Pose pose(const OzzData &data, const Motion &source) const {
    Pose result = anima::rest_pose(source.skeleton);
    for (std::size_t j = 0; j < data.source_joint.size(); ++j) {
      const auto &soa = local[j / 4];
      const int component = int(j % 4);
      auto &value = result.local[data.source_joint[j]];
      value.translation = {lane(soa.translation.x, component), lane(soa.translation.y, component),
                           lane(soa.translation.z, component)};
      value.rotation = {lane(soa.rotation.w, component), lane(soa.rotation.x, component),
                        lane(soa.rotation.y, component), lane(soa.rotation.z, component)};
      value.scale = {lane(soa.scale.x, component), lane(soa.scale.y, component),
                     lane(soa.scale.z, component)};
    }
    return result;
  }
  std::vector<Matrix> matrices(const OzzData &data) const {
    std::vector<Matrix> result(data.source_joint.size());
    for (std::size_t j = 0; j < data.source_joint.size(); ++j)
      for (int c = 0; c < 4; ++c)
        ozz::math::StorePtrU(world[j].cols[c], result[data.source_joint[j]].col(c).data());
    return result;
  }
};
struct NativeInstance {
  Pose local;
  std::vector<Matrix> world;
  explicit NativeInstance(const Motion &source)
      : local(anima::rest_pose(source.skeleton)), world(source.skeleton->size()) {}
  template <class Clip> void update(const Clip &clip, double time, bool fk) {
    anima::sample(clip, time, local);
    if (fk)
      anima::forward_kinematics(
          *local.skeleton,
          anima::Span<const anima::TransformT<float>>(local.local.data(), local.local.size()),
          world);
  }
};
struct PreparedInstance {
  anima::RuntimeInstanceT<float> player;
  std::vector<Matrix> world;
  double previous_time = 0;
  explicit PreparedInstance(const Prepared &prepared)
      : player(prepared), world(prepared.skeleton()->size()) {}
  const Pose &update(double time, bool seek, bool fk) {
    if (seek) {
      player.reset();
      previous_time = 0;
    }
    const auto &frame = player.update({}, time - previous_time);
    previous_time = time;
    if (fk)
      anima::forward_kinematics(*frame.pose.skeleton,
                                anima::Span<const anima::TransformT<float>>(
                                    frame.pose.local.data(), frame.pose.local.size()),
                                world);
    return frame.pose;
  }
};
struct Error {
  double translation = 0, rotation = 0, joint = 0, squared_joint = 0;
  std::size_t joint_count = 0;
  void observe(const Pose &reference, const Pose &actual, const std::vector<Matrix> &expected_world,
               const std::vector<Matrix> &actual_world) {
    require(actual.local.size() == reference.local.size(), "Output joint count differs");
    for (std::size_t j = 0; j < reference.local.size(); ++j) {
      const auto &a = reference.local[j], &b = actual.local[j];
      require(b.translation.allFinite() && b.rotation.coeffs().allFinite() && b.scale.allFinite() &&
                  actual_world[j].allFinite(),
              "Nonfinite runtime output");
      translation = std::max(translation, double((a.translation - b.translation).norm()));
      const auto qa = a.rotation.cast<double>().normalized();
      const auto qb = b.rotation.cast<double>().normalized();
      const double chord =
          std::min((qa.coeffs() - qb.coeffs()).norm(), (qa.coeffs() + qb.coeffs()).norm());
      rotation = std::max(rotation, 4 * std::asin(std::clamp(chord * .5, 0., 1.)));
      const double distance =
          (expected_world[j].block<3, 1>(0, 3) - actual_world[j].block<3, 1>(0, 3)).norm();
      joint = std::max(joint, distance);
      squared_joint += distance * distance;
      ++joint_count;
    }
  }
};
std::vector<float> times(bool seek) {
  std::vector<float> ratios;
  for (std::size_t i = 0; i < query_count; ++i) {
    const std::size_t index = seek ? (i * 137) % query_count : i;
    ratios.push_back(float(index) / float(query_count - 1));
  }
  return ratios;
}
double seconds(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}
struct Timing {
  double minimum = 0, median = 0, maximum = 0;
};
Timing summarize(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  return {values.front(), values[values.size() / 2], values.back()};
}
template <class Clip>
Timing native_timing(const Motion &source, const Clip &clip, const std::vector<float> &ratios,
                     std::size_t count, bool fk) {
  std::vector<double> measured;
  for (std::size_t pass = 0; pass <= measured_passes; ++pass) {
    std::vector<NativeInstance> instances;
    for (std::size_t i = 0; i < count; ++i)
      instances.emplace_back(source);
    const auto start = Clock::now();
    for (float ratio : ratios)
      for (auto &instance : instances)
        instance.update(clip, source.start + double(ratio * float(source.duration())), fk);
    const double elapsed = seconds(start);
    for (const auto &instance : instances)
      checksum += fk ? instance.world.back()(0, 3) : instance.local.local.back().rotation.w();
    if (pass)
      measured.push_back(elapsed / double(ratios.size() * count) * 1e6);
  }
  return summarize(measured);
}
Timing ozz_timing(const OzzData &data, const std::vector<float> &ratios, std::size_t count,
                  bool fk) {
  std::vector<double> measured;
  for (std::size_t pass = 0; pass <= measured_passes; ++pass) {
    std::vector<std::unique_ptr<OzzInstance>> instances;
    for (std::size_t i = 0; i < count; ++i)
      instances.emplace_back(std::make_unique<OzzInstance>(data));
    const auto start = Clock::now();
    for (float ratio : ratios)
      for (auto &instance : instances)
        instance->update(data, ratio, fk);
    const double elapsed = seconds(start);
    for (const auto &instance : instances)
      checksum +=
          fk ? lane(instance->world.back().cols[3], 0) : lane(instance->local.back().rotation.w, 0);
    if (pass)
      measured.push_back(elapsed / double(ratios.size() * count) * 1e6);
  }
  return summarize(measured);
}
Timing prepared_timing(const Motion &source, const Prepared &prepared,
                       const std::vector<float> &ratios, std::size_t count, bool seek, bool fk) {
  std::vector<double> measured;
  for (std::size_t pass = 0; pass <= measured_passes; ++pass) {
    std::vector<PreparedInstance> instances;
    for (std::size_t i = 0; i < count; ++i)
      instances.emplace_back(prepared);
    const auto start = Clock::now();
    for (float ratio : ratios)
      for (auto &instance : instances)
        instance.update(double(ratio * float(source.duration())), seek, fk);
    const double elapsed = seconds(start);
    for (const auto &instance : instances)
      checksum += fk ? instance.world.back()(0, 3)
                     : instance.player.output().pose.local.back().rotation.w();
    if (pass)
      measured.push_back(elapsed / double(ratios.size() * count) * 1e6);
  }
  return summarize(measured);
}
void row(std::ofstream &output, const char *variant, bool seek, bool fk, std::size_t count,
         Timing t) {
  output << variant << ',' << (seek ? "seek" : "forward") << ',' << (fk ? "sample+FK" : "sample")
         << ',' << count << ',' << query_count << ',' << measured_passes << ',' << t.minimum << ','
         << t.median << ',' << t.maximum << '\n';
}
} // namespace
int main(int argc, char **argv) {
  try {
    const bool validation_only = argc > 3 && std::string(argv[argc - 1]) == "--validate-only";
    if (validation_only)
      --argc;
    if (argc < 3 || argc > 5)
      throw std::invalid_argument(
          "Usage: runtime_sampling INPUT_BVH OUTPUT [UNIT_SCALE] [UP_AXIS] [--validate-only]");
    anima::BvhOptions input;
    if (argc >= 4)
      input.unit_scale = std::stod(argv[3]);
    if (argc >= 5)
      input.basis = anima::up_axis_basis(argv[4]);
    const Motion source = anima::load_bvh<float>(argv[1], input);
    require(source.frames() > 1 && source.duration() > 0,
            "Benchmark needs positive-duration motion");
    const std::filesystem::path output = argv[2];
    std::filesystem::create_directories(output);
    auto start = Clock::now();
    const auto packed = anima::compress_motion(source);
    const double packed_seconds = seconds(start);
    anima::CompressionQualityOptions quality_options;
    quality_options.joint_tolerance = .001;
    start = Clock::now();
    const auto quality = anima::compress_motion_quality(source, quality_options);
    const double quality_seconds = seconds(start);
    start = Clock::now();
    const auto ozz = prepare_ozz(source);
    const double ozz_seconds = seconds(start);
    anima::PlaybackOptions playback;
    playback.loop = false;
    start = Clock::now();
    const Prepared prepared[] = {anima::prepare_player(source, playback),
                                 anima::prepare_player(packed, playback),
                                 anima::prepare_player(quality.motion, playback)};
    const double prepared_seconds = seconds(start);
    std::ofstream settings(output / "settings.txt"), quality_csv(output / "quality.csv"),
        timing(output / "timing.csv");
    require(settings && quality_csv && timing, "Cannot create benchmark outputs");
    settings
        << std::setprecision(17) << "ozz_revision=" << OZZ_REVISION
        << "\nbuild_type=" << BENCHMARK_BUILD_TYPE << "\ninput=" << argv[1]
        << "\nunit_scale=" << input.unit_scale << "\nup_axis=" << (argc >= 5 ? argv[4] : "y")
        << "\nsource_scalar=float\njoints=" << source.skeleton->size()
        << "\nframes=" << source.frames() << "\nsource_interval=" << source.interval
        << "\nsource_duration=" << source.duration()
        << "\nozz_optimizer_tolerance=0.001\nozz_optimizer_distance=0.1\nozz_iframe_interval=10"
        << "\nanima_position_tolerance=0.0001\nanima_angular_tolerance=0.001\nanima_scale_"
           "tolerance=0.0001"
        << "\nanima_quality_joint_tolerance=0.001\nanima_quality_subdivisions=8"
        << "\nquality_grid_max_joint_error=" << quality.report.final.max_joint_error
        << "\nquality_restored_tracks=" << quality.report.restored_tracks
        << "\npacked_preparation_seconds=" << packed_seconds
        << "\nquality_preparation_seconds=" << quality_seconds
        << "\nozz_preparation_seconds=" << ozz_seconds << "\nozz_raw_keys=" << ozz.raw_keys
        << "\nozz_optimized_keys=" << ozz.optimized_keys
        << "\nthree_prepared_players_seconds=" << prepared_seconds
        << "\nprepared_seek=reset_then_advance_from_start\nprepared_loop=false"
        << "\nvalidation_only=" << validation_only << '\n';
    Error errors[7];
    NativeInstance direct(source), compressed(source), character_quality(source);
    OzzInstance reference(ozz);
    for (bool seek : {false, true}) {
      PreparedInstance prepared_instances[] = {PreparedInstance(prepared[0]),
                                               PreparedInstance(prepared[1]),
                                               PreparedInstance(prepared[2])};
      for (float ratio : times(seek)) {
        const double time = source.start + double(ratio * float(source.duration()));
        direct.update(source, time, true);
        compressed.update(packed, time, true);
        character_quality.update(quality.motion, time, true);
        reference.update(ozz, ratio, true);
        errors[0].observe(direct.local, direct.local, direct.world, direct.world);
        errors[1].observe(direct.local, compressed.local, direct.world, compressed.world);
        errors[2].observe(direct.local, character_quality.local, direct.world,
                          character_quality.world);
        const auto ozz_pose = reference.pose(ozz, source);
        const auto ozz_world = reference.matrices(ozz);
        errors[3].observe(direct.local, ozz_pose, direct.world, ozz_world);
        for (int i = 0; i < 3; ++i) {
          const auto &pose = prepared_instances[i].update(time - source.start, seek, true);
          errors[4 + i].observe(direct.local, pose, direct.world, prepared_instances[i].world);
          const Pose *expected[] = {&direct.local, &compressed.local, &character_quality.local};
          for (std::size_t j = 0; j < pose.local.size(); ++j)
            require((pose.local[j].matrix() - expected[i]->local[j].matrix()).norm() < 2e-5f,
                    "Prepared player differs from corresponding direct sampling output");
        }
        const auto decoded_world = anima::forward_kinematics(ozz_pose);
        for (std::size_t j = 0; j < decoded_world.size(); ++j)
          require((decoded_world[j] - ozz_world[j]).cwiseAbs().maxCoeff() <
                      2e-5f * std::max(1.f, ozz_world[j].cwiseAbs().maxCoeff()),
                  "Independent ozz pose conversion and model matrices disagree");
      }
    }
    quality_csv
        << "variant,max_local_translation_error,max_local_rotation_rad,max_joint_position_error,"
           "rms_joint_position_error,reported_clip_bytes,byte_definition,queried_poses\n"
        << std::setprecision(17);
    const char *names[] = {"anima_sampled",
                           "anima_packed",
                           "anima_quality_packed",
                           "ozz_optimized",
                           "anima_prepared_sampled",
                           "anima_prepared_packed",
                           "anima_prepared_quality_packed"};
    const std::size_t bytes[] = {packed.statistics().source_value_bytes,
                                 packed.statistics().encoded_value_bytes +
                                     packed.statistics().descriptor_bytes,
                                 quality.motion.statistics().encoded_value_bytes +
                                     quality.motion.statistics().descriptor_bytes,
                                 ozz.animation->size(),
                                 prepared[0].memory_statistics().shared_bytes,
                                 prepared[1].memory_statistics().shared_bytes,
                                 prepared[2].memory_statistics().shared_bytes};
    for (int i = 0; i < 7; ++i)
      quality_csv << names[i] << ',' << errors[i].translation << ',' << errors[i].rotation << ','
                  << errors[i].joint << ','
                  << std::sqrt(errors[i].squared_joint / errors[i].joint_count) << ',' << bytes[i]
                  << ','
                  << (i >= 4   ? "prepared_shared_payload"
                      : i == 0 ? "TRS_value_bytes"
                      : i == 3 ? "ozz_animation_size_estimate"
                               : "encoded_values_plus_descriptors")
                  << ',' << query_count * 2 << '\n';
    timing << "variant,trace,operation,instances,queries,passes,min_us_per_pose,median_us_per_pose,"
              "max_us_per_pose\n"
           << std::setprecision(17);
    for (bool seek : {false, true}) {
      if (validation_only)
        break;
      const auto ratios = times(seek);
      for (bool fk : {false, true})
        for (std::size_t count : {std::size_t(1), std::size_t(32)}) {
          row(timing, names[0], seek, fk, count, native_timing(source, source, ratios, count, fk));
          row(timing, names[1], seek, fk, count, native_timing(source, packed, ratios, count, fk));
          row(timing, names[2], seek, fk, count,
              native_timing(source, quality.motion, ratios, count, fk));
          row(timing, names[3], seek, fk, count, ozz_timing(ozz, ratios, count, fk));
          for (int i = 0; i < 3; ++i)
            row(timing, names[4 + i], seek, fk, count,
                prepared_timing(source, prepared[i], ratios, count, seek, fk));
        }
    }
    settings.close();
    quality_csv.close();
    timing.close();
    require(settings && quality_csv && timing, "Failed writing benchmark output");
    std::cout << source.skeleton->size() << " joints, " << source.frames() << " frames; "
              << (validation_only ? 0 : 56) << " timing rows, " << query_count * 2
              << " checked poses per variant; checksum=" << checksum << '\n';
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
