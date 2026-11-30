// SPDX-License-Identifier: MPL-2.0
#include "binding_scene.h"
#include "procedural.h"
#include <anima/compression.h>
#include <anima/skin_binding.h>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
using namespace anima;
namespace {
void row(std::ostream &out, const char *name, const QualityCompressedMotion &result) {
  Pose pose;
  sample(result.motion, result.motion.start(), pose);
  constexpr int count = 4000;
  double checksum = 0;
  const auto begin = std::chrono::steady_clock::now();
  for (int i = 0; i < count; ++i) {
    double time = result.motion.start() + result.motion.duration() * double(i % 997) / 996;
    sample(result.motion, time, pose);
    checksum += pose.local.back().rotation.w();
  }
  const double microseconds =
      std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - begin).count() /
      count;
  const auto &s = result.motion.statistics();
  const auto &r = result.report;
  out << name << ',' << s.source_value_bytes << ',' << s.encoded_value_bytes + s.descriptor_bytes
      << ',' << r.initial.max_joint_error << ',' << r.final.max_joint_error << ','
      << r.initial.max_surface_error << ',' << r.final.max_surface_error << ',' << r.restored_tracks
      << ',' << r.validation_samples << ',' << r.validation_passes << ',' << microseconds << '\n';
  if (!r.passed || !std::isfinite(checksum))
    throw std::runtime_error("Invalid quality compression result");
}
} // namespace
int main(int argc, char **argv) {
  try {
    std::ofstream file;
    if (argc == 3 && std::string(argv[1]) == "--output")
      file.open(argv[2]);
    else if (argc != 1)
      throw std::invalid_argument("Use --output report.csv or no arguments");
    if (argc == 3 && !file)
      throw std::runtime_error("Cannot open output report");
    std::ostream &out = argc == 3 ? file : std::cout;
    out << std::setprecision(9)
        << "case,source_value_bytes,packed_values_and_descriptors,joint_before_m,joint_after_m,"
           "surface_before_m,surface_after_m,restored_tracks,checked_times,validation_passes,"
           "sample_us\n";
    auto humanoid = examples::locomotion("humanoid", .4, 12, 30).motion;
    CompressionQualityOptions quality;
    quality.joints = {
        humanoid.skeleton->find_joint("LeftHand"), humanoid.skeleton->find_joint("RightHand"),
        humanoid.skeleton->find_joint("LeftToe"), humanoid.skeleton->find_joint("RightToe")};
    quality.joint_tolerance = 1e-5;
    row(out, "hands_and_feet", compress_motion_quality(humanoid, quality));
    auto character = examples::binding_scene(15, 12);
    character.meshes[0] = bind_skin(character.meshes[0], rest_pose(character.skeleton));
    auto motion = examples::binding_motion(character.skeleton);
    quality = {};
    quality.check_joints = false;
    quality.surface_tolerance = 1e-5;
    quality.surfaces = {{0, {}, SkinningMethod::LinearBlend}};
    row(out, "linear_skin_surface", compress_motion_quality(character, motion, quality));
    quality.surfaces[0].method = SkinningMethod::DualQuaternion;
    row(out, "dual_quaternion_surface", compress_motion_quality(character, motion, quality));
    std::cerr << "Errors cover the declared source/intermediate validation grid, not a continuous "
                 "bound.\n"
              << "Sampling timing uses 4000 calls with a reused pose on this machine; byte counts "
                 "exclude shared skeletons and allocator overhead.\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
