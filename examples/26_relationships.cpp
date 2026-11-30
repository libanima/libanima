// SPDX-License-Identifier: MPL-2.0
#include "method_view.h"
#include "procedural.h"
#include <iostream>
int main(int argc, char **argv) {
  using namespace anima;
  try {
    auto source = examples::locomotion("humanoid", 0, 2, 30).motion;
    const int wrist = source.skeleton->find_joint("LeftWrist");
    const int shoulder = source.skeleton->find_joint("LeftShoulder"),
              elbow = source.skeleton->find_joint("LeftElbow");
    // A static arm pose isolates environment adaptation from gait synthesis.
    auto calibration = sample(source, 0);
    for (size_t f = 0; f < source.frames(); ++f)
      for (int j : subtree(*source.skeleton, shoulder))
        source.frame(f)[j] = calibration.local[j];
    auto environment = examples::box({.18, .25, .22});
    auto old_pose = rest_pose(environment.skeleton);
    old_pose.local[0].translation =
        joint_positions(calibration)[size_t(wrist)] + Eigen::Vector3d(.12, 0, 0);
    auto new_pose = old_pose;
    new_pose.local[0].translation += Eigen::Vector3d(0, .06, .04);
    auto landmarks = sample_relationship_surface(environment, old_pose, source, {wrist});
    auto old_surface = surface_descriptors(environment, old_pose, landmarks);
    auto new_surface = surface_descriptors(environment, new_pose, landmarks);
    PriorityIKOptions options;
    options.active_joints = {shoulder, elbow};
    auto adapted = source;
    double error = 0;
    size_t uncovered = 0;
    for (size_t f = 0; f < source.frames(); ++f) {
      auto pose = sample(source, f * source.interval);
      auto result = adapt_relationships(pose, pose, old_surface, new_surface, {wrist}, 0., options);
      uncovered += result.uncovered_joints.size();
      std::copy(result.result.pose.local.begin(), result.result.pose.local.end(),
                adapted.frame(f).begin());
      for (const auto &t : result.targets)
        error = std::max(
            error, (joint_positions(result.result.pose)[size_t(t.joint)] - *t.position).norm());
    }
    // Check the rendered capsules against this axis-aligned demonstration box.
    // This local check does not implement general mesh collision detection.
    auto display = stick_geometry(*source.skeleton);
    const Eigen::Vector3d lo = environment.meshes[0].positions.colwise().minCoeff().transpose()
                             + new_pose.local[0].translation;
    const Eigen::Vector3d hi = environment.meshes[0].positions.colwise().maxCoeff().transpose()
                             + new_pose.local[0].translation;
    double clearance = std::numeric_limits<double>::infinity();
    auto distance = [&](const Eigen::Vector3d &p) {
      return (lo-p).cwiseMax(Eigen::Vector3d::Zero()).cwiseMax(p-hi).norm();
    };
    for (size_t f=0; f<adapted.frames(); ++f) {
      const auto p = joint_positions(sample(adapted, f*adapted.interval));
      for (size_t j=0; j<p.size(); ++j) {
        clearance = std::min(clearance, distance(p[j])-display.joint_radii[j]);
        int parent=source.skeleton->joints()[j].parent;
        if (parent < 0) continue;
        double a=0,b=1;
        for(int iteration=0;iteration<50;++iteration) {
          double u=(2*a+b)/3,v=(a+2*b)/3;
          if(distance((1-u)*p[parent]+u*p[j]) < distance((1-v)*p[parent]+v*p[j])) b=v;
          else a=u;
        }
        double u=(a+b)*.5;
        clearance=std::min(clearance,distance((1-u)*p[parent]+u*p[j])-display.bone_radii[j]);
      }
    }
    std::cout << "Capsule-box clearance: " << clearance << " m\n";
    if (clearance < 0) throw std::runtime_error("Demonstration character intersects the box");
    std::cout << landmarks.size() << " surface descriptor(s); uncovered joints: " << uncovered
              << "; maximum target error: " << error << " m\n";
    if (uncovered || error > .002)
      return 1;
    if (argc > 1) {
#ifdef ANIMA_CLASSICAL_VIEWER
      Viewer viewer;
      viewer.add_motion(adapted, "Adapted hand relationship");
      viewer.add_object(environment, "Moved surface", new_pose.local[0]);
      method_view(viewer, argc, argv);
#else
      throw std::invalid_argument("Build with ANIMA_BUILD_VIEWER for preview");
#endif
    }
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
