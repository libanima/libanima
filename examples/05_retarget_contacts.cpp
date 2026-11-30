// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include <anima/anima.h>
#ifdef ANIMA_WORKFLOW_VIEWER
#include <anima/viewer.h>
#endif
#include <iostream>
int main(int argc, char **argv) {
  try {
    if (argc < 2) {
      std::cerr << "Usage: anima_workflow reach.bvh [--view | --capture output.ppm]\n";
      return 1;
    }
    const auto source = anima::load_bvh(argv[1]);
    auto joints = source.skeleton->joints();
    for (auto &joint : joints)
      joint.rest.translation *= 1.1;
    std::shared_ptr<const anima::Skeleton> target = std::make_shared<const anima::Skeleton>(joints);
    const auto map = anima::map_by_name(*source.skeleton, *target);
    anima::RetargetOptions retarget_options;
    retarget_options.root_scale = 1.1;
    retarget_options.source_root = source.skeleton->find_joint("Hips");
    retarget_options.target_root = target->find_joint("Hips");
    const auto transferred = anima::retarget(source, target, map, retarget_options);
    const auto contacts = anima::detect_contacts(
        transferred.motion, {target->find_joint("LeftAnkle"), target->find_joint("RightAnkle")});
    const auto faster = anima::retime(transferred.motion, 1.2);
    const auto planting = anima::contact_constraints(contacts);
    const auto faster_contacts = anima::retime(planting, 1.2);
    const auto bent =
        anima::offset_joint(faster, target->find_joint("LeftKnee"), Eigen::Vector3d::Zero().eval(),
                            anima::Quat<double>(Eigen::AngleAxisd(.3, Eigen::Vector3d::UnitX())));
    const auto blended = anima::blend(faster, bent, .5, anima::EventPolicy::First);
    anima::IKOptions solver;
    solver.max_iterations = 160;
    solver.damping = .01;
    solver.active_joints = {target->find_joint("LeftHip"), target->find_joint("LeftKnee"),
                            target->find_joint("RightHip"), target->find_joint("RightKnee")};
    const auto corrected = anima::correct_contacts(blended, faster_contacts, solver);
    double maximum = 0;
    size_t unconverged = 0;
    for (const auto &report : corrected.reports) {
      unconverged += report.status != anima::SolverStatus::Converged;
      for (double residual : report.position_residuals)
        maximum = std::max(maximum, residual);
    }
    std::cout << "Retargeted " << source.frames() << " frames; " << contacts.contacts.size()
              << " contact intervals; " << corrected.reports.size() << " corrected frames\n";
    std::cout << "Maximum contact residual: " << maximum
              << " m; unconverged frames: " << unconverged << '\n';
#ifdef ANIMA_WORKFLOW_VIEWER
    if (argc > 2) {
      anima::ViewerOptions options;
      std::string argument = argv[2];
      if (argument == "--capture" && argc == 4) {
        options.visible = false;
        options.frame_limit = 2;
        options.capture = argv[3];
      } else if (argument != "--view" || argc != 3)
        throw std::invalid_argument("Unknown workflow viewer option");
      anima::Viewer viewer;
      viewer.add_motion(blended, "Retargeted + retimed + blended");
      viewer.add_motion(corrected.motion, "Contacts corrected");
      viewer.set_time(.6);
      viewer.set_playing(options.visible);
      viewer.launch(options);
    }
#else
    if (argc > 2)
      throw std::invalid_argument("Build with ANIMA_BUILD_VIEWER=ON to display the workflow");
#endif
    return unconverged ? 2 : 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
