// SPDX-License-Identifier: MPL-2.0
#include "workflow_common.h"
#include <anima/io.h>
using namespace anima;
double ease(double t) {
  t = std::clamp(t, 0., 1.);
  return t * t * (3 - 2 * t);
}
int main(int argc, char **argv) {
  try {
    workflows::Args args(argc, argv);
    constexpr double duration = 10, attach_time = 2, release_time = 7;
    constexpr int fps = 30, frames = int(duration * fps) + 1;
    auto fixture = examples::locomotion("humanoid", 0, duration, fps);
    auto idle = workflows::standing(fixture);
    auto output = workflows::recording(idle.skeleton);
    auto initial = joint_positions(idle);
    std::vector<int> wrists, shoulders, elbows;
    for (auto side : {std::string("Left"), std::string("Right")}) {
      wrists.push_back(idle.skeleton->find_joint(side + "Wrist"));
      shoulders.push_back(idle.skeleton->find_joint(side + "Shoulder"));
      elbows.push_back(idle.skeleton->find_joint(side + "Elbow"));
    }
    std::vector<SkinPoint> hand_points;
    std::vector<double> hand_reach;
    auto rest = rest_pose(idle.skeleton);
    auto rest_positions = joint_positions(rest);
    for (int side = 0; side < 2; ++side) {
      int hand = idle.skeleton->find_joint(side ? "RightHand" : "LeftHand");
      hand_points.push_back(stick_tip_point(rest, hand));
      hand_reach.push_back(
          (skin_point(rest, hand_points.back()) - rest_positions[wrists[side]]).norm());
    }
    Transform object;
    object.translation = {-.12, 1., .32};
    std::optional<PropAttachment> attachment;
    std::vector<Transform> placements;
    double max_contact = 0, max_surface_contact = 0, max_joint_step = 0;
    std::vector<Eigen::Vector3d> previous_positions;
    int attached = 0, released = 0;
    const Quat<double> grip(Eigen::AngleAxisd(std::acos(-1.), Eigen::Vector3d::UnitY()));
    auto timeline = fixture.motion;
    timeline.events = {{"attach", attach_time, attach_time},
                       {"release", release_time, release_time}};
    PlaybackState playback;
    PlaybackOptions options;
    options.loop = false;
    // Authored contact layout: the hand tip touches each side of a 0.40 m box.
    for (int f = 0; f < frames; ++f) {
      double time = double(f) / fps;
      // Match the authored sample time instead of accumulating a rounded 1/fps;
      // attachment events and grip poses then share the same exact boundary.
      auto event_frame = update_player(timeline, playback, time - playback.clock, options);
      auto pose = idle;
      Transform goal = object;
      double carry = ease((time - attach_time) / (release_time - attach_time));
      goal.translation = {-.12 + .24 * carry, 1. + .08 * std::sin(std::acos(-1.) * carry), .32};
      double reach = ease(time / attach_time) * (1 - ease((time - release_time) / 2.5));
      for (int side = 0; side < 2; ++side) {
        Eigen::Vector3d target =
            goal.translation + Eigen::Vector3d((side ? -1 : 1) * (.2 + hand_reach[side]), .09, 0);
        IKTarget t;
        t.joint = wrists[side];
        t.position = (1 - reach) * initial[wrists[side]] + reach * target;
        // Raise the approach above the table edge before moving inward.
        t.position->y() += .16 * std::sin(std::acos(-1.) * reach);
        auto initial_rotation =
            Quat<double>(forward_kinematics(idle)[wrists[side]].topLeftCorner<3, 3>());
        t.orientation = slerp(initial_rotation, grip, reach);
        IKOptions o;
        o.method = IKMethod::TwoBone;
        o.chain = {shoulders[side], elbows[side], wrists[side]};
        o.pole_target = Eigen::Vector3d(side ? -.65 : .65, .9, .05);
        o.position_tolerance = 1e-5;
        pose = solve_ik(pose, {t}, o).pose;
      }
      bool release = false;
      for (const auto &event : event_frame.events) {
        if (event.name == "release")
          release = true;
        if (event.name != "attach")
          continue;
        attachment = capture_prop_attachment(pose, wrists[0], object);
        ++attached;
      }
      if (attachment)
        object = prop_placement(pose, *attachment);
      if (release) {
        attachment.reset();
        ++released;
      }
      if (time >= attach_time && time <= release_time) {
        auto points = joint_positions(pose);
        for (int side = 0; side < 2; ++side) {
          Eigen::Vector3d contact =
              object.translation +
              Eigen::Vector3d((side ? -1 : 1) * (.2 + hand_reach[side]), .09, 0);
          max_contact = std::max(max_contact, (points[wrists[side]] - contact).norm());
          Eigen::Vector3d surface = object.translation + Eigen::Vector3d(side ? -.2 : .2, .09, 0);
          max_surface_contact =
              std::max(max_surface_contact, (skin_point(pose, hand_points[side]) - surface).norm());
        }
      }
      for (int foot : fixture.feet)
        workflows::require((joint_positions(pose)[foot] - initial[foot]).norm() < 1e-10,
                           "Support moved");
      auto positions = joint_positions(pose);
      if (!previous_positions.empty())
        for (std::size_t j = 0; j < positions.size(); ++j)
          max_joint_step = std::max(max_joint_step, (positions[j] - previous_positions[j]).norm());
      previous_positions = positions;
      workflows::append(output, pose);
      placements.push_back(object);
    }
    // The timeline retains the exact action boundaries for replay/export.
    output.events = timeline.events;
    workflows::require(attached == 1 && released == 1 && max_contact < 1e-4 &&
                           max_surface_contact < 1e-4 && max_joint_step < .08,
                       "Contact/attachment workflow failed");
    workflows::require(
        (placements[int(release_time * fps)].translation - placements.back().translation).norm() <
            1e-10,
        "Released object moved");
    std::filesystem::create_directories(args.output);
    save_motion(args.output / "carry.anima", MotionAsset{"carry", output});
    write_json(args.output / "contacts.json",
               {{"maximum_wrist_contact_error", max_contact},
                {"maximum_surface_contact_error", max_surface_contact},
                {"maximum_joint_step", max_joint_step},
                {"attach_time", attach_time},
                {"release_time", release_time}});
    std::cout << "Two-hand contact residual " << max_contact << " m; release placement retained\n";
#ifdef ANIMA_WORKFLOW_VIEWER
    if (args.visual()) {
      Viewer v;
      v.add_motion(output, "Reach, carry, and place");
      auto prop =
          v.add_object(examples::box({.4, .18, .22}, {.62, .68, .73, 1}), "Box", placements[0]);
      Transform top;
      top.translation = {0, .94, .32};
      v.add_object(examples::box({1.05, .06, .32}), "Table top", top);
      for (double x : {-.47, .47}) {
        Transform leg;
        leg.translation = {x, 0, .32};
        v.add_object(examples::box({.07, .94, .07}), "Table leg", leg);
      }
      workflows::style(v);
      v.look_at({1.7f, 1.65f, 2.7f}, {0, .95f, .18f});
      v.on_frame = [&](Viewer &viewer, double) {
        double x = std::clamp(viewer.time() * fps, 0., double(frames - 1));
        auto a = std::size_t(x), b = std::min(a + 1, placements.size() - 1);
        Transform t;
        t.translation =
            placements[a].translation * (1 - (x - a)) + placements[b].translation * (x - a);
        t.rotation = slerp(placements[a].rotation, placements[b].rotation, x - a);
        viewer.set_object_placement(prop, t);
      };
      workflows::show(v, args, 4.5);
    }
#endif
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
