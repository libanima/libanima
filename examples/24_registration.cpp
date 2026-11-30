// SPDX-License-Identifier: MPL-2.0
#include "method_view.h"
#include "procedural.h"
#include <iostream>
int main(int argc, char **argv) {
  using namespace anima;
  try {
    auto fixture = examples::locomotion("humanoid", .25, 2, 30);
    auto reference = fixture.motion;
    auto source = retime(reference, .8);
    Transform placement;
    placement.rotation = rotation_exp<double>({0, .6, 0});
    placement.translation = {1.2, 0, .3};
    for (size_t f = 0; f < source.frames(); ++f) {
      auto &root = source.frame(f)[0];
      root.translation = placement.rotation * root.translation + placement.translation;
      root.rotation = placement.rotation * root.rotation;
    }
    // Compare the timing and local planar frames before blending.
    auto registration = register_motion(source, reference);
    auto aligned = apply_registration(source, registration, 30);
    auto result = blend(reference, aligned, .5, EventPolicy::First);
    // Intersections of observed contact intervals become explicit planting requests.
    ContactDetectionOptions detection;
    // These are ankle centers. Estimate their support height from the lower ankle
    // in the initial calibration pose, rather than treating a joint as a sole.
    const auto calibration = joint_positions(sample(reference, reference.start));
    detection.ground_height = calibration[fixture.feet.front()].y();
    for (int ankle : fixture.feet)
      detection.ground_height = std::min(detection.ground_height, calibration[ankle].y());
    auto a = detect_contacts(source, fixture.feet, detection);
    auto b = detect_contacts(reference, fixture.feet, detection);
    auto plants = registration_contacts(a, b, registration, .5);
    if (plants.targets.empty())
      throw std::runtime_error("No matched foot plants");
    auto correction = correct_contacts(result, plants);
    double residual = 0;
    for (const auto &report : correction.reports)
      for (double error : report.position_residuals)
        residual = std::max(residual, error);
    if (residual > 1e-4)
      throw std::runtime_error("Registered planting residual");
    result = correction.motion;
    std::cout << "Correspondence cells: " << registration.correspondence.path.size()
              << "; planting requests: " << plants.targets.size() << '\n';
    if (aligned.frames() != reference.frames())
      return 1;
    if (argc > 1) {
#ifdef ANIMA_CLASSICAL_VIEWER
      Viewer viewer;
      viewer.add_motion(reference, "Reference");
      viewer.add_motion(aligned, "Time and space aligned");
      viewer.add_motion(result, "Blend with planting");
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
