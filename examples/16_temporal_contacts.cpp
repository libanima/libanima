// SPDX-License-Identifier: MPL-2.0
// See LICENSE in the libanima source distribution.
#include "procedural.h"
#ifdef ANIMA_TEMPORAL_VIEWER
#include <anima/viewer.h>
#endif
#include <iomanip>
#include <iostream>

int main(int argc, char **argv) {
  using namespace anima;
  try {
    auto fixture = examples::locomotion("humanoid", 0, 8, 30);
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
      const double time = f * motion.interval;
      pose.local[chest].rotation =
          rotation_exp<double>(Eigen::Vector3d(0, .025 * std::sin(time * 1.5707963267948966),
                                               .045 * std::sin(time * 3.141592653589793)));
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
    // Add a small alternating shoulder twist around the shoulder-to-contact axis.
    // The contact initializer repairs any displacement caused by the palm offset.
    for (std::size_t f = 1; f + 1 < motion.frames(); ++f) {
      auto pose = sample(motion, motion.start + f * motion.interval);
      const auto world = forward_kinematics(pose);
      const Eigen::Vector3d axis_world =
          (anchor - world[shoulder].template block<3, 1>(0, 3)).normalized();
      const int parent = skeleton->joints()[shoulder].parent;
      const Eigen::Vector3d axis =
          world[parent].template block<3, 3>(0, 0).transpose() * axis_world;
      const double amplitude =
          .018 + .017 * (.5 - .5 * std::cos(f * motion.interval * 1.5707963267948966));
      motion.frame(f)[shoulder].rotation =
          rotation_exp<double>(axis * (f % 2 ? amplitude : -amplitude)) *
          pose.local[shoulder].rotation;
    }
    Character character;
    character.skeleton = skeleton;
    SurfaceContactSchedule schedule;
    schedule.landmarks = {palm, joint_point<double>(hand)};
    const auto contact = capture_surface_contact(character, initial, SurfaceLandmark{palm}, 0,
                                                 motion.start, motion.start, motion.end());
    schedule.contacts = {contact};
    schedule.obstacles = {{1, boundary, source_radius, 1}};
    TemporalOptions options;
    options.solver = ik;
    options.acceleration_weight = .001;
    options.max_iterations = 30;
    auto result = refine_surface_contacts(character, motion, schedule, options);
    double contact_error = 0, slide = 0, step = 0, penetration = 0;
    std::vector<Eigen::Vector3d> previous;
    for (std::size_t f = 0; f < motion.frames(); ++f) {
      const auto &report = result.contacts[f].at(0);
      contact_error = std::max(contact_error, report.requested_error);
      slide = std::max(slide, report.sliding_speed);
      const auto positions = joint_positions(sample(result.motion, f * motion.interval));
      penetration = std::max(penetration, source_radius - (anchor.x() - positions[hand].x()));
      if (!previous.empty())
        for (std::size_t j = 0; j < positions.size(); ++j)
          step = std::max(step, (positions[j] - previous[j]).norm());
      previous = positions;
      for (std::size_t j = 0; j < skeleton->size(); ++j) {
        if (std::find(ik.active_joints.begin(), ik.active_joints.end(), int(j)) ==
                ik.active_joints.end() &&
            (result.motion.frame(f)[j].rotation.coeffs() - motion.frame(f)[j].rotation.coeffs())
                    .norm() != 0)
          throw std::runtime_error("Temporal example changed an inactive rotation");
        if ((result.motion.frame(f)[j].translation - motion.frame(f)[j].translation).norm() != 0)
          throw std::runtime_error("Temporal example changed a translation");
      }
    }
    std::cout << std::setprecision(8) << motion.frames() << " frames; angular acceleration "
              << result.before.angular_acceleration_rms << " -> "
              << result.after.angular_acceleration_rms << " rad/s^2; contact error "
              << contact_error << " m; contact speed " << slide << " m/s; max joint step " << step
              << " m; penetration " << penetration << " m\n";
    if (contact_error > 1.02e-4 || penetration > 1.02e-4 || step > .02 ||
        result.after.angular_acceleration_rms >= .5 * result.before.angular_acceleration_rms)
      throw std::runtime_error("Temporal example exceeded continuity/contact checks");
    if (argc > 1) {
      const std::string mode = argv[1];
      if (mode == "--export" && argc == 3) {
        save_bvh(argv[2], result.motion);
      } else {
#ifdef ANIMA_TEMPORAL_VIEWER
        ViewerOptions view;
        view.width = 1440;
        view.height = 800;
        view.title = "libanima | Temporal contact refinement";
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
        viewer.set_environment(viewer_style(ViewerStyle::Studio));
        viewer.set_overlay(true);
        const std::array<SampledMotion, 2> layers{result.initialized, result.motion};
        const std::array<std::string, 2> names{"Independent frame contacts", "Temporal refinement"};
        for (int k = 0; k < 2; ++k) {
          const double x = (k - .5) * 1.8;
          auto m = layers[k];
          for (std::size_t f = 0; f < m.frames(); ++f)
            m.frame(f)[0].translation.x() += x;
          viewer.add_motion(m, names[k]);
          viewer.set_color(k, k == 1 ? Eigen::Vector3f(.30f, .46f, .64f)
                                     : Eigen::Vector3f(.48f, .55f, .62f));
          Transform placement;
          placement.translation = {anchor.x() + x + .14, 0, anchor.z()};
          viewer.add_object(examples::box({.28, anchor.y() + .23, .28}), "Contact object",
                            placement);
        }
        viewer.add_plane(200, 200);
        viewer.fit_camera();
        auto camera = viewer.camera();
        camera.center = {.15f, .9f, 0};
        camera.distance = 5.0f;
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
