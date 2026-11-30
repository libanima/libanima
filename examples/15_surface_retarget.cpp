// SPDX-License-Identifier: MPL-2.0
// See LICENSE in the libanima source distribution.
#include "procedural.h"
#ifdef ANIMA_SURFACE_VIEWER
#include <anima/viewer.h>
#endif
#include <iomanip>
#include <iostream>

int main(int argc, char **argv) {
  using namespace anima;
  try {
    auto fixture = examples::locomotion("humanoid", 0, 2, 30);
    auto motion = fixture.motion;
    motion.events.clear();
    const auto skeleton = motion.skeleton;
    const int chest = skeleton->find_joint("Chest"),
              shoulder = skeleton->find_joint("LeftShoulder"),
              elbow = skeleton->find_joint("LeftElbow"), wrist = skeleton->find_joint("LeftWrist"),
              hand = skeleton->find_joint("LeftHand");
    auto initial = sample(motion, 0);
    initial.local[shoulder].rotation = rotation_exp<double>(Eigen::Vector3d(0, 0, -.55));
    initial.local[elbow].rotation = rotation_exp<double>(Eigen::Vector3d(0, 0, 1.05));
    initial.local[wrist].rotation = rotation_exp<double>(Eigen::Vector3d(0, 0, -.5));
    const auto geometry = stick_geometry(*skeleton);
    const double source_radius = geometry.joint_radii[hand];
    const auto palm = stick_tip_point(initial, hand);
    const Eigen::Vector3d anchor = skin_point(initial, palm);
    const Plane boundary{-Eigen::Vector3d::UnitX(), -anchor.x()};
    PriorityIKOptions ik;
    ik.active_joints = {shoulder, elbow, wrist};
    ik.max_iterations = 120;
    JointLimit wrist_limit;
    wrist_limit.joint = wrist;
    wrist_limit.axis = bone_axis(*skeleton, wrist);
    wrist_limit.max_swing = .9;
    wrist_limit.min_twist = -.3;
    wrist_limit.max_twist = .3;
    ik.limits = {wrist_limit};
    for (std::size_t f = 0; f < motion.frames(); ++f) {
      auto pose = initial;
      pose.local[chest].rotation = rotation_exp<double>(
          Eigen::Vector3d(0, 0, .045 * std::sin(f * motion.interval * 3.141592653589793)));
      IKPriority touch, prior;
      touch.point_targets.push_back({palm, anchor, 1});
      touch.separations.push_back({joint_point<double>(hand), boundary, source_radius, 1});
      for (const auto &t : pose.local)
        prior.reference_rotations.push_back(t.rotation);
      auto corrected = solve_ik_prioritized(pose, std::vector<IKPriority>{touch, prior}, ik);
      if (corrected.levels[0].point_residuals[0] > 1.01e-4)
        throw std::runtime_error("Source contact not reached");
      std::copy(corrected.pose.local.begin(), corrected.pose.local.end(), motion.frame(f).begin());
    }
    Character source, target;
    source.skeleton = skeleton;
    auto joints = skeleton->joints();
    for (const std::string side : {"Left", "Right"}) {
      joints[skeleton->find_joint(side + "Elbow")].rest.translation *= 1.18;
      joints[skeleton->find_joint(side + "Wrist")].rest.translation *= 1.18;
      joints[skeleton->find_joint(side + "Hand")].rest.translation *= 1.12;
    }
    target.skeleton = std::make_shared<const Skeleton>(joints);
    const double target_radius = stick_geometry(*target.skeleton).joint_radii[hand];
    const auto larger_palm = stick_tip_point(rest_pose(target.skeleton), hand);
    SurfaceRetargetOptions options;
    options.solver = ik;
    options.correspondences = {{palm, larger_palm},
                               {joint_point<double>(hand), joint_point<double>(hand)}};
    options.obstacles = {{1, boundary, target_radius, 1}};
    const auto contact = capture_surface_contact(source, initial, SurfaceLandmark{palm}, 0,
                                                 motion.start, motion.start, motion.end());
    options.contacts = {contact};
    auto result = retarget_surfaces(source, motion, target,
                                    map_by_name(*skeleton, *target.skeleton), options);
    double before = 0, after = 0, slide = 0, step = 0, root = 0, foot_error = 0, penetration = 0;
    std::vector<Eigen::Vector3d> previous;
    for (std::size_t f = 0; f < motion.frames(); ++f) {
      const double time = motion.start + f * motion.interval;
      before = std::max(before,
                        (skin_point(sample(result.baseline, time), larger_palm) - anchor).norm());
      const auto &report = result.reports[f].contacts.at(0);
      after = std::max(after, report.requested_error);
      slide = std::max(slide, report.sliding_speed);
      root = std::max(
          root, (result.motion.frame(f)[0].matrix() - result.baseline.frame(f)[0].matrix()).norm());
      const auto positions = joint_positions(sample(result.motion, time));
      penetration = std::max(penetration, target_radius - (anchor.x() - positions[hand].x()));
      const auto source_positions = joint_positions(sample(motion, time));
      for (int foot : fixture.feet)
        foot_error = std::max(foot_error, (positions[foot] - source_positions[foot]).norm());
      if (!previous.empty())
        for (std::size_t j = 0; j < positions.size(); ++j)
          step = std::max(step, (positions[j] - previous[j]).norm());
      previous = positions;
    }
    std::cout << std::setprecision(8) << motion.frames() << " frames; baseline contact error "
              << before << " m; corrected contact error " << after << " m; object-relative speed "
              << slide << " m/s; max joint step " << step << " m; root change " << root
              << "; foot change " << foot_error << " m; hand penetration " << penetration << " m\n";
    if (after > 1.01e-4 || slide > .0061 || step > .02 || root != 0 || foot_error > 1e-10 ||
        penetration > 1.01e-4)
      throw std::runtime_error("Surface example exceeded contact/continuity checks");
    if (argc > 1) {
      const std::string mode = argv[1];
      if (mode == "--export" && argc == 3) {
        save_bvh(argv[2], result.motion);
      } else {
#ifdef ANIMA_SURFACE_VIEWER
        ViewerOptions view;
        view.width = 1440;
        view.height = 800;
        view.title = "libanima | Surface contact retargeting";
        double time = .5;
        if (mode == "--capture" && (argc == 3 || argc == 4)) {
          view.visible = false;
          view.frame_limit = 2;
          view.capture = argv[2];
          if (argc == 4)
            time = std::stod(argv[3]);
        } else if (mode == "--sequence" && (argc == 3 || argc == 4)) {
          view.visible = false;
          view.frame_limit = int(motion.frames());
          view.fixed_step = motion.interval;
          view.sequence = argv[2];
          view.show_controls = false;
          time = 0;
        } else if (mode != "--view" || argc != 2) {
          throw std::invalid_argument(
              "Use --view, --capture file [time], --sequence dir [yaw], or --export file");
        }
        if (!std::isfinite(time) || time < 0 || time > motion.end())
          throw std::invalid_argument("Capture time outside motion");
        Viewer viewer;
        viewer.set_overlay(true);
        const std::array<SampledMotion, 3> layers{motion, result.baseline, result.motion};
        const std::array<std::string, 3> names{"Source contact", "Longer arms: skeletal transfer",
                                               "Surface contact correction"};
        for (int k = 0; k < 3; ++k) {
          const double x = (k - 1) * 1.8;
          auto m = layers[k];
          for (std::size_t f = 0; f < m.frames(); ++f)
            m.frame(f)[0].translation.x() += x;
          viewer.add_motion(m, names[k]);
          viewer.set_color(k, k == 2 ? Eigen::Vector3f(.26f, .43f, .63f)
                                     : Eigen::Vector3f(.49f, .53f, .59f));
          Transform placement;
          placement.translation = {anchor.x() + x + .14, 0, anchor.z()};
          viewer.add_object(examples::box({.28, anchor.y() + .23, .28}), "Contact object",
                            placement);
        }
        viewer.fit_camera();
        auto camera = viewer.camera();
        camera.center = {.15f, .9f, 0};
        camera.distance = 6.5f;
        camera.yaw = .15f;
        camera.pitch = .14f;
        if (mode == "--sequence" && argc == 4)
          camera.yaw = std::stof(argv[3]);
        viewer.set_camera(camera);
        viewer.set_time(time);
        viewer.set_playing(mode == "--view" || mode == "--sequence");
        view.throw_on_render_error = true;
        viewer.launch(view);
#else
        throw std::invalid_argument("Build the viewer to display this example");
#endif
      }
    }
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
