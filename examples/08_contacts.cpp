// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include <anima/anima.h>
#ifdef ANIMA_CONTACT_VIEWER
#include <anima/viewer.h>
#endif
#include <cmath>
#include <iostream>
int main(int argc, char **argv) {
  try {
    if (argc < 2)
      throw std::invalid_argument(
          "Usage: anima_contacts reach.bvh [--scaled] [--view | --capture output.ppm time]");
    bool scaled = false;
    std::vector<std::string> display;
    for (int k = 2; k < argc; ++k)
      if (std::string(argv[k]) == "--scaled")
        scaled = true;
      else
        display.push_back(argv[k]);
    const auto source = anima::load_bvh(argv[1]);
    auto joints = source.skeleton->joints();
    for (auto &j : joints)
      j.rest.translation *= 1.1;
    const int shoulder = source.skeleton->find_joint("LeftShoulder"),
              elbow = source.skeleton->find_joint("LeftElbow"),
              wrist = source.skeleton->find_joint("LeftWrist");
    if (shoulder < 0 || elbow < 0 || wrist < 0)
      throw std::invalid_argument("Example requires supplied reach skeleton");
    joints[elbow].rest.translation *= 1.12;
    joints[wrist].rest.translation *= .88;
    std::shared_ptr<const anima::Skeleton> target = std::make_shared<const anima::Skeleton>(joints);
    auto map = anima::map_by_name(*source.skeleton, *target);
    anima::ConstrainedRetargetOptions settings;
    settings.transfer.source_root = settings.transfer.target_root = target->find_joint("Hips");
    settings.transfer.root_scale = 1.1;
    settings.chains = {{"left arm", {shoulder, elbow, wrist}, {shoulder, elbow, wrist}}};
    settings.solver.max_iterations = 180;
    settings.solver.damping = .01;
    settings.solver.active_joints = {shoulder, elbow, wrist};
    auto base = anima::retarget(source, target, map, settings.transfer).motion;
    auto retargeted = anima::retarget_constrained(source, target, map, settings);
    for (const auto &r : retargeted.reports)
      if (r.status != anima::SolverStatus::Converged)
        throw std::runtime_error("Retarget chain target did not converge");
    if (scaled)
      for (auto *motion : {&base, &retargeted.motion})
        for (std::size_t f = 0; f < motion->frames(); ++f)
          for (std::size_t j = 0; j < target->size(); ++j)
            if (target->joints()[j].parent < 0)
              motion->frame(f)[j].scale = {1.15, 1., .85};
    const int left_foot = target->find_joint("LeftAnkle"),
              right_foot = target->find_joint("RightAnkle");
    auto schedule =
        anima::contact_schedule(anima::detect_contacts(retargeted.motion, {left_foot, right_foot}));
    if (schedule.attachments.size() != 2)
      throw std::runtime_error("Expected two standing foot contacts");
    const double duration = source.duration();
    auto middle = anima::sample(retargeted.motion, source.start + .3 * duration);
    const auto captured = anima::capture_target(middle, wrist);
    const auto anchor = *captured.position;
    anima::ReferenceFrame reference;
    reference.transforms[0].translation = anchor;
    auto hand = anima::capture_attachment(middle, wrist, source.start + .3 * duration,
                                          source.start + .125 * duration,
                                          source.start + .875 * duration, reference);
    hand.begin = source.start + .3 * duration;
    hand.end = source.start + .7 * duration;
    hand.fade_in = hand.fade_out = .175 * duration;
    hand.transition = anima::ContactTransition::PreserveContact;
    // Author the object's motion after capturing the current relative hand offset.
    hand.reference.times = {source.start, source.end()};
    hand.reference.transforms.resize(2);
    hand.reference.transforms[0].translation = anchor + Eigen::Vector3d(0, -.025, 0);
    hand.reference.transforms[1].translation = anchor + Eigen::Vector3d(0, .025, .04);
    schedule.attachments.push_back(hand);
    auto solver = settings.solver;
    for (const auto &name :
         {"LeftHip", "LeftKnee", "LeftAnkle", "RightHip", "RightKnee", "RightAnkle"})
      solver.active_joints.push_back(target->find_joint(name));
    auto corrected = anima::correct_contacts(retargeted.motion, schedule, solver);
    double foot_error = 0, hand_error = 0, max_bone_error = 0, max_step = 0;
    for (const auto &r : corrected.reports)
      if (r.status != anima::SolverStatus::Converged)
        throw std::runtime_error("Attachment target did not converge");
    for (const auto &d : corrected.diagnostics)
      if (d.attachment < 2)
        foot_error = std::max(foot_error, d.position_error);
      else if (d.strength == 1)
        hand_error = std::max(hand_error, d.position_error);
    std::vector<anima::Mat4<double>> previous;
    for (size_t f = 0; f < corrected.motion.frames(); ++f) {
      auto pose =
          anima::sample(corrected.motion, corrected.motion.start + f * corrected.motion.interval);
      auto g = anima::forward_kinematics(pose);
      for (size_t j = 0; j < target->size(); ++j) {
        max_bone_error = std::max(
            max_bone_error, (pose.local[j].translation - base.frame(f)[j].translation).norm());
        if (!previous.empty())
          max_step =
              std::max(max_step, (g[j].block<3, 1>(0, 3) - previous[j].block<3, 1>(0, 3)).norm());
      }
      previous = g;
    }
    if (foot_error > 1.01e-4 || hand_error > 1.01e-4 || max_bone_error > 1e-10)
      throw std::runtime_error("Example contact or bone preservation check failed");
    std::cout << source.frames() << " frames; max planted-foot error " << foot_error
              << " m; fully active hand error " << hand_error << " m; bone translation change "
              << max_bone_error << " m; max joint step " << max_step << " m\n";
    if (!display.empty()) {
#ifdef ANIMA_CONTACT_VIEWER
      anima::ViewerOptions options;
      options.title = "libanima | Retargeting and attachments";
      double time = source.start + .55 * duration;
      const auto &mode = display[0];
      if (mode == "--capture" && display.size() == 3) {
        options.visible = false;
        options.frame_limit = 2;
        options.capture = display[1];
        size_t used = 0;
        time = std::stod(display[2], &used);
        if (used != display[2].size() || !std::isfinite(time) || time < source.start ||
            time > source.end())
          throw std::invalid_argument("Invalid capture time");
      } else if (mode != "--view" || display.size() != 1)
        throw std::invalid_argument("Unknown contact viewer option");
      anima::Viewer viewer;
      viewer.add_motion(base, "Rotation transfer");
      viewer.add_motion(corrected.motion, "Proportions + moving hand + planted feet");
      viewer.set_color(0, Eigen::Vector3f(.48f, .51f, .55f));
      viewer.set_color(1, Eigen::Vector3f(.30f, .46f, .64f));
      viewer.set_time(time);
      viewer.set_playing(options.visible);
      viewer.launch(options);
#else
      throw std::invalid_argument("Build viewer for --view or --capture");
#endif
    }
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
