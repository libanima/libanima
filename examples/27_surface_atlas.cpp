// SPDX-License-Identifier: MPL-2.0
#include "method_view.h"
#include "procedural.h"
#include "rigged_capsules.h"
#include <iostream>
int main(int argc, char **argv) {
  using namespace anima;
  try {
    auto fixture = examples::locomotion("humanoid", 0, 2, 30);
    auto source = examples::rigged_capsules(fixture.motion.skeleton);
    auto joints = source.skeleton->joints();
    for (auto &j : joints) {
      if (j.name.find("Elbow") != std::string::npos || j.name.find("Wrist") != std::string::npos)
        j.rest.translation *= 1.15;
    }
    auto target = examples::rigged_capsules(std::make_shared<const Skeleton>(joints), 1.4, 32);
    auto mapping = map_by_name(*source.skeleton, *target.skeleton);
    SurfaceAtlasOptions options;
    auto atlas = build_surface_atlas(source, target, mapping, options);
    std::cout << atlas.matched << " body pairs; " << atlas.unresolved << " unresolved samples\n";
    if (atlas.matched < 200)
      throw std::runtime_error("Insufficient body atlas coverage");
    // More densely sample the articulated hand without requiring surface vectors.
    auto hf = examples::locomotion("humanoid-hands", 0, 1, 30);
    auto handSource = examples::rigged_capsules(hf.motion.skeleton);
    auto hj = hf.motion.skeleton->joints();
    for (auto &j : hj)
      if (j.name.find("Index") != std::string::npos || j.name.find("Middle") != std::string::npos)
        j.rest.translation *= 1.08;
    auto handTarget = examples::rigged_capsules(std::make_shared<const Skeleton>(hj), 1.05, 32);
    SurfaceAtlasOptions handOptions;
    handOptions.target_bones =
        subtree(*handTarget.skeleton, handTarget.skeleton->find_joint("LeftWrist"));
    handOptions.target_bones.erase(handOptions.target_bones.begin());
    handOptions.stations = {.15, .325, .5, .675, .85};
    handOptions.radial_samples = 12;
    auto hands =
        build_surface_atlas(handSource, handTarget,
                            map_by_name(*handSource.skeleton, *handTarget.skeleton), handOptions);
    std::cout << hands.matched << " hand pairs; " << hands.unresolved << " unresolved samples\n";
    for (const auto *result : {&atlas, &hands}) {
      std::map<std::string, int> reasons;
      for (const auto &sample : result->samples)
        if (sample.correspondence < 0)
          ++reasons[atlas_status_name(sample.status)];
      for (const auto &entry : reasons)
        std::cout << entry.first << ": " << entry.second << '\n';
    }
    if (hands.matched < 200)
      throw std::runtime_error("Insufficient hand atlas coverage");
    // Directly reusable as the surface-retargeting correspondence list. Keep the
    // caller's contact and relationship choices explicit; sampling alone creates no goals.
    SurfaceRetargetOptions transfer;
    transfer.correspondences = atlas.correspondences;
    auto retargeted = retarget_surfaces(source, fixture.motion, target, mapping, transfer).motion;
    double binding_error = 0;
    const auto calibration = rest_pose(source.skeleton);
    for (const auto &s : atlas.samples)
      if (s.status == AtlasStatus::Matched) {
        const auto &p = atlas.correspondences[s.correspondence].source;
        binding_error = std::max(binding_error,
                                 (skin_point(calibration, bind_landmark(source, calibration, p)) -
                                  s.source_hits[0].position)
                                     .norm());
      }
    std::cout << "Maximum material-point binding error: " << binding_error << " m\n";
    if (binding_error > 1e-10)
      throw std::runtime_error("Atlas binding mismatch");
    if (argc > 1) {
#ifdef ANIMA_CLASSICAL_VIEWER
      // Material markers follow the same stored barycentric points as retargeting.
      // Select one ring per long bone so the display remains readable.
      auto add_markers = [&](Character &c, bool targetSide) {
        auto cp = rest_pose(c.skeleton);
        for (const auto &s : atlas.samples)
          if (s.status == AtlasStatus::Matched && s.key.station == 1 && s.key.angle % 2 == 0) {
            const auto &pair = atlas.correspondences[s.correspondence];
            const auto &lm = targetSide ? pair.target : pair.source;
            auto point = bind_landmark(c, cp, lm);
            Vec3<double> center = skin_point(cp, point);
            auto marker = examples::box({.014, .014, .014}).meshes[0];
            marker.positions.rowwise() += (center - Vec3<double>(0, .007, 0)).transpose();
            marker.mesh_node = point.influences[0].joint;
            marker.joint_nodes = {marker.mesh_node};
            marker.inverse_bind = {forward_kinematics(cp)[marker.mesh_node].inverse()};
            marker.weights = Matrix<double>::Ones(marker.positions.rows(), 1);
            marker.material.base_color = {.12, .30, .48, 1};
            c.meshes.push_back(std::move(marker));
          }
      };
      // Rebuild the two views with markers only for this procedural rigid-skin fixture.
      for (auto &m : target.meshes)
        m.material.base_color = {.48, .64, .76, 1};
      Viewer marked;
      add_markers(source, false);
      add_markers(target, true);
      marked.add_character(source, fixture.motion, "Source surface");
      marked.add_character(target, retargeted, "Target surface");
      marked.set_mesh_visible(true);
      marked.set_skeleton_visible(false);
      method_view(marked, argc, argv, .5);
#else
      throw std::invalid_argument("Build with ANIMA_BUILD_VIEWER for preview");
#endif
    }
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
