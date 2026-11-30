// SPDX-License-Identifier: MPL-2.0
#include "method_view.h"
#include "procedural.h"
#include <anima/retarget_setup.h>
#include <iostream>
#ifdef ANIMA_WORKFLOW_IO
#include <anima/io.h>
#endif
#ifdef ANIMA_CLASSICAL_VIEWER
#include <imgui.h>
#endif
int main(int argc, char **argv) {
  using namespace anima;
  try {
    const auto fixture = examples::locomotion("humanoid", .45, 3, 30);
    const auto &source = fixture.motion;
    auto joints = source.skeleton->joints();
    for (auto &j : joints) {
      j.name = "avatar:" + j.name;
      j.rest.translation *= 1.12;
    }
    for (const auto &side : {std::string("Left"), std::string("Right")}) {
      int j = source.skeleton->find_joint(side + "Shoulder");
      joints[j].rest.rotation =
          Eigen::AngleAxisd(side == "Left" ? -.35 : .35, Eigen::Vector3d::UnitZ());
    }
    auto target = std::make_shared<const Skeleton>(joints);
    const auto suggestions = suggest_mapping(*source.skeleton, *target);
    RetargetOptions transfer;
    transfer.source_root = suggestions.source_root;
    transfer.target_root = suggestions.target_root;
    transfer.root_scale = 1.12; // Fixture's known proportion change.
    transfer.scale_mode = RetargetScaleMode::RelativeLocal; // Default: preserve local scale ratios.
    // Use TargetRest to retain target scales. Foot cleanup below needs unit output scales.
    auto profile = make_retarget_profile(source.skeleton, target, suggestions.map, transfer);
    const auto calibration =
        calibrate_reference(profile.source_reference, profile.target_reference, profile.map);
    profile.source_reference = calibration.source;
    profile.feet = setup_foot_landmarks(profile.target_reference,
                                        std::vector<int>{target->find_joint("avatar:LeftAnkle"),
                                                         target->find_joint("avatar:RightAnkle")})
                       .limbs();
    profile.cleanup.ground_height = 0;
    ContactTrack contacts;
    contacts.skeleton = source.skeleton;
    contacts.start = source.start;
    contacts.end = source.end();
    // The original procedural generator supplies stance events; no contact classifier is needed.
    for (const auto &event : source.events) {
      Contact contact;
      contact.joint =
          source.skeleton->find_joint(event.name.find("Left") == 0 ? "LeftAnkle" : "RightAnkle");
      contact.begin = event.begin;
      contact.end = event.end;
      contacts.contacts.push_back(contact);
    }
    const auto result = preview_retarget(source, profile, &contacts);
    double error = 0;
    std::size_t bad = 0;
    for (const auto &frame : result.reports) {
      bad += !frame.satisfied;
      for (double e : frame.heel_error)
        error = std::max(error, e);
      for (double e : frame.toe_error)
        error = std::max(error, e);
    }
    std::cout << "Mapped joints: "
              << std::count_if(profile.map.target_to_source.begin(),
                               profile.map.target_to_source.end(), [](int j) { return j >= 0; })
              << "\nCalibrated joints: " << calibration.adjusted.size()
              << "\nFrames: " << result.motion.frames() << "; plants: " << result.plants.size()
              << "; unresolved frames: " << bad << "\nMaximum sole error: " << error << " m\n";
    if (!result.satisfied)
      throw std::runtime_error("Inspect unresolved contact preview before applying");
    if (argc == 3 && std::string(argv[1]) == "--profile") {
#ifdef ANIMA_WORKFLOW_IO
      save_retarget_profile(argv[2], profile);
      auto loaded = load_retarget_profile(argv[2]);
      auto replay = preview_retarget(source, loaded, &contacts);
      for (std::size_t k = 0; k < replay.motion.local.size(); ++k)
        if (!replay.motion.local[k].matrix().isApprox(result.motion.local[k].matrix(), 1e-10))
          throw std::runtime_error("Profile replay changed motion");
      std::cout << "Profile saved and replayed\n";
#else
      throw std::invalid_argument("Enable ANIMA_BUILD_IO to save profiles");
#endif
    } else if (argc > 1) {
#ifdef ANIMA_CLASSICAL_VIEWER
      Viewer viewer;
      viewer.add_motion(source, "Source");
      viewer.add_motion(result.motion, "Calibrated target");
      viewer.set_contacts(0, contacts);
      viewer.set_mapping_profile(0, 1, profile);
      viewer.set_mesh_visible(false);
      viewer.set_skeleton_visible(true);
      if (argc == 3 && std::string(argv[1]) == "--interface") {
        viewer.set_playing(false);
        viewer.set_time(.7);
        viewer.set_reference_preview(true);
        viewer.fit_camera();
        viewer.set_color(0, {.48f, .55f, .62f});
        viewer.set_color(1, {.30f, .46f, .64f});
        viewer.on_controls = [](Viewer &) {
          ImGui::GetStateStorage()->SetInt(ImGui::GetID("Character retargeting"), 1);
        };
        ViewerOptions o;
        o.visible = false;
        o.width = 1500;
        o.height = 1000;
        o.frame_limit = 3;
        o.capture = argv[2];
        o.throw_on_render_error = true;
        viewer.launch(o);
      } else
        method_view(viewer, argc, argv, .7);
#else
      throw std::invalid_argument(
          "Enable ANIMA_BUILD_VIEWER for --view, --capture, --sequence, or --interface");
#endif
    }
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
