// SPDX-License-Identifier: MPL-2.0
#include "locomotion_demo.h"
using namespace anima;
int main(int argc, char **argv) {
  try {
    workflows::Args args(argc, argv);
    locomotion_demo::Controller controller;
    auto out = workflows::recording(controller.rig.motion.skeleton);
    std::filesystem::create_directories(args.output);
    std::ofstream timeline(args.output / "locomotion-inputs.csv");
    timeline << "time,mode,turn,action,jump\n";
    double lowest = 1e9, jump_clearance = 0, maximum_step = 0, lateral_clearance = 1e9,
           planted_surface_gap = 0, jump_support_gap = 0;
    Eigen::Vector3d previous_root = Eigen::Vector3d::Zero();
    for (int frame = 0; frame <= 960; ++frame) {
      const double t = frame / 30.;
      auto input = locomotion_demo::showcase_input(t);
      auto pose = controller.step(frame ? 1. / 30 : 0, input);
      workflows::append(out, pose);
      auto positions = joint_positions(pose);
      for (std::size_t leg = 0; leg < controller.rig.feet.size(); ++leg) {
        const double bottom = examples::stick_foot_bottom(pose, controller.rig.feet[leg]);
        lowest = std::min(lowest, bottom);
        if (controller.planted[leg])
          planted_surface_gap = std::max(planted_surface_gap, std::abs(bottom));
        if (controller.jump_time >= 0 &&
            (controller.jump_time <= .55 || controller.jump_time >= 1.25))
          jump_support_gap = std::max(jump_support_gap, std::abs(bottom));
      }
      if (t > 23.05 && t < 23.75)
        jump_clearance = std::max(
            jump_clearance, std::min(examples::stick_foot_bottom(pose, controller.rig.feet[0]),
                                     examples::stick_foot_bottom(pose, controller.rig.feet[1])));
      if (frame)
        maximum_step = std::max(maximum_step, (positions[0] - previous_root).norm());
      if (t >= 11.5 && t < 17.5) {
        Eigen::Vector3d separation =
            controller.placement.rotation.conjugate() *
            (positions[controller.rig.feet[1]] - positions[controller.rig.feet[0]]);
        lateral_clearance = std::min(lateral_clearance, separation.x());
      }
      previous_root = positions[0];
      timeline << t << ',' << locomotion_demo::name(input.mode) << ',' << input.turn << ','
               << input.action << ',' << input.jump << '\n';
    }
    validate(out);
    workflows::require(lowest >= -1e-4, "Foot surface penetrates the floor");
    workflows::require(planted_surface_gap <= 1e-4, "Planted foot surface does not meet floor");
    workflows::require(jump_support_gap <= 1e-4,
                       "Jump crouch, takeoff, or recovery foot surface left floor");
    workflows::require(lateral_clearance > .04, "Sidestep feet cross or lose lateral clearance");
    workflows::require(jump_clearance > .4, "Jump does not leave the ground");
    workflows::require(maximum_step < .1, "Discontinuous root movement");
    workflows::require(controller.max_anchor_error < 1e-4, "Planted foot correction failed");
    const double anchor_error = controller.max_anchor_error;
    controller.reset();
    double replay_error = 0;
    for (int frame = 0; frame <= 960; ++frame) {
      auto pose =
          controller.step(frame ? 1. / 30 : 0, locomotion_demo::showcase_input(frame / 30.));
      for (std::size_t j = 0; j < pose.local.size(); ++j)
        replay_error =
            std::max(replay_error, (pose.local[j].matrix() - out.frame(frame)[j].matrix()).norm());
    }
    workflows::require(replay_error < 1e-10, "Reset/replay differs");
    std::cout << out.frames() << " frames, " << out.end()
              << " seconds; six locomotion modes and jump\n"
              << "Minimum foot surface height " << lowest << " m; jump clearance " << jump_clearance
              << " m; maximum root step " << maximum_step << " m; planted ankle error "
              << anchor_error << " m; planted surface gap " << planted_surface_gap
              << " m; jump support gap " << jump_support_gap << " m; sidestep ankle separation "
              << lateral_clearance << " m; reset/replay error " << replay_error << '\n';
#ifdef ANIMA_WORKFLOW_VIEWER
    if (args.visual()) {
      Viewer v;
      v.add_motion(out, "Locomotion controller");
      workflows::style(v);
      v.set_plane_size(0, 200, 200);
      v.set_root_trails_visible(false);
      auto environment = v.environment();
      environment.grid = true;
      environment.grid_spacing = .5f;
      environment.grid_color = {.72f, .76f, .82f};
      v.set_environment(environment);
      v.look_at({2.8f, 1.8f, 2.2f}, {0, .9f, 0});
      v.set_follow_target({0, -1, {0, .85f, 0}});
      v.set_follow(true);
      if (!args.capture.empty()) {
        ViewerCapture capture;
        capture.width = 1280;
        capture.height = 720;
        capture.begin = 7.5;
        v.capture_image(args.capture, capture);
      }
      if (!args.sequence.empty()) {
        ViewerCapture capture;
        capture.width = 1280;
        capture.height = 720;
        capture.fps = 30;
        capture.begin = 0;
        capture.end = out.end();
        v.capture_sequence(args.sequence, capture);
      }
      if (args.view || !args.interface.empty()) {
        controller.reset();
        v.motion(0) = workflows::recording(out.skeleton);
        workflows::append(v.motion(0), controller.step(0, {}));
        locomotion_demo::Input input;
        float turn = 0, action = 0;
        bool paused = false, request_jump = false;
        v.on_controls = [&](Viewer &) {
          ImGui::SetNextWindowPos({370, 12}, ImGuiCond_FirstUseEver);
          ImGui::SetNextWindowSize({390, 285}, ImGuiCond_FirstUseEver);
          ImGui::Begin("Locomotion controller");
          ImGui::TextWrapped("Choose a gait, or use W/S to walk forward/backward, A/D to sidestep, "
                             "Shift to run, arrows to turn, and Space to jump.");
          ImGui::PushItemWidth(185);
          ImGui::Combo("Movement", &input.mode,
                       "Idle\0Walk\0Run\0Sidestep left\0Sidestep right\0Walk backward\0");
          ImGui::SliderFloat("Turn rate", &turn, -.8f, .8f);
          ImGui::SliderFloat("Arm gesture", &action, 0, 1);
          ImGui::PopItemWidth();
          if (ImGui::Button("Jump"))
            request_jump = true;
          ImGui::SameLine();
          ImGui::Checkbox("Pause", &paused);
          if (ImGui::Button("Reset"))
            controller.reset();
          ImGui::TextUnformatted(controller.jump_time >= 0 ? "Jumping"
                                                           : locomotion_demo::name(input.mode));
          ImGui::End();
        };
        v.on_frame = [&](Viewer &viewer, double dt) {
          auto active = input;
          active.turn = turn;
          active.action = action;
          active.jump = request_jump;
          if (!ImGui::GetIO().WantCaptureKeyboard) {
            if (ImGui::IsKeyDown(ImGuiKey_W))
              active.mode = ImGui::GetIO().KeyShift ? locomotion_demo::Run : locomotion_demo::Walk;
            if (ImGui::IsKeyDown(ImGuiKey_S))
              active.mode = locomotion_demo::Back;
            if (ImGui::IsKeyDown(ImGuiKey_A))
              active.mode = locomotion_demo::Left;
            if (ImGui::IsKeyDown(ImGuiKey_D))
              active.mode = locomotion_demo::Right;
            if (ImGui::IsKeyDown(ImGuiKey_LeftArrow))
              active.turn = .5;
            if (ImGui::IsKeyDown(ImGuiKey_RightArrow))
              active.turn = -.5;
            if (ImGui::IsKeyDown(ImGuiKey_Space))
              active.jump = true;
          }
          viewer.motion(0).local = controller.step(paused ? 0 : std::min(dt, .1), active).local;
          request_jump = false;
        };
        ViewerOptions options;
        options.title = "libanima | Interactive locomotion";
        options.show_labels = false;
        if (!args.interface.empty()) {
          options.visible = false;
          options.frame_limit = 8;
          options.fixed_step = 1. / 60;
          options.capture = args.interface;
          options.throw_on_render_error = true;
        }
        v.launch(options);
      }
    }
#endif
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
