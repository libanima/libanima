// SPDX-License-Identifier: MPL-2.0
// See LICENSE in the libanima source distribution.
#include "procedural.h"
#ifdef ANIMA_SETUP_VIEWER
#include <anima/viewer.h>
#endif
#include <iostream>
int main(int argc, char **argv) {
  using namespace anima;
  try {
    const auto fixture = examples::hand();
    const auto &motion = fixture.motion;
    const double time = .65;
    const auto pose = sample(motion, time);
    const int wrist = motion.skeleton->find_joint("Wrist");
    HandLandmarkHintsT<double> hints;
    hints.stick_tips = true;
    const auto hand = setup_hand_landmarks(pose, wrist, hints);
    if (!hand.palm.point)
      throw std::runtime_error("Palm unresolved");
    Character character;
    character.skeleton = motion.skeleton;
    ReferenceFrame reference;
    reference.transforms[0] = joint_frame(pose, wrist);
    for (const auto &[name, tip] : hand.tips) {
      if (!tip.point)
        throw std::runtime_error("Fingertip unresolved");
      const auto contact = capture_surface_contact(character, pose, SurfaceLandmark{*tip.point}, 0,
                                                   time, motion.start, motion.end(), reference);
      const auto frame = sample(reference, time);
      const auto world = point_to_world(frame.matrix(), contact.local_point);
      if ((world - skin_point(pose, *tip.point)).norm() > 1e-10)
        throw std::runtime_error("Captured landmark moved");
      // Each finger also supplies a three-joint IK chain, using its calibration bend.
      const auto limb = setup_limb(pose, tip.joint);
      std::cout << name << ": captured tip; "
                << (limb.pole ? "bend resolved" : "supply a bend pole") << '\n';
    }
    // Select an imported or procedural mesh surface from a world-space query.
    const auto prop = examples::box({.3, .2, .4});
    const auto hit =
        closest_surface_landmark(prop, rest_pose(prop.skeleton), Eigen::Vector3d(0, .1, .3));
    if (!hit)
      throw std::runtime_error("Surface selection missed");
    std::cout << "Selected mesh " << hit->landmark.mesh << ", triangle " << hit->landmark.triangle
              << "; barycentric weights " << hit->landmark.barycentric.transpose() << '\n';
    if (argc > 1) {
#ifdef ANIMA_SETUP_VIEWER
      Viewer viewer;
      const auto layer = viewer.add_motion(motion, "Captured fingertip landmarks");
      viewer.set_color(layer, {.30f, .46f, .64f});
      viewer.set_time(time);
      viewer.set_playing(false);
      std::vector<ViewerTarget> targets;
      for (const auto &[name, tip] : hand.tips) {
        ViewerTarget t;
        t.target.joint = tip.joint;
        t.target.position = skin_point(pose, *tip.point);
        t.begin = motion.start;
        t.end = motion.end();
        targets.push_back(t);
      }
      viewer.set_targets(layer, targets);
      viewer.fit_camera();
      auto camera = viewer.camera();
      camera.distance *= .65f;
      camera.pitch = .55f;
      viewer.set_camera(camera);
      ViewerOptions options;
      options.width = 1100;
      options.height = 760;
      options.show_controls = false;
      options.show_labels = false;
      options.throw_on_render_error = true;
      if (argc == 3 && std::string(argv[1]) == "--capture") {
        options.visible = false;
        options.frame_limit = 2;
        options.capture = argv[2];
      } else if (argc != 2 || std::string(argv[1]) != "--view")
        throw std::invalid_argument("Use --view or --capture file.ppm");
      viewer.launch(options);
#else
      throw std::invalid_argument("Build the viewer for --view or --capture");
#endif
    }
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
