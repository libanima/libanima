// SPDX-License-Identifier: MPL-2.0
#include "workflow_common.h"
#include <fstream>
using namespace anima;
int main(int argc, char **argv) {
  try {
    workflows::Args args(argc, argv);
    auto fixture = examples::locomotion("quadruped", 0, 1, 30);
    auto rig = setup_gait(sample(fixture.motion, 0), fixture.feet);
    ProceduralGaitController controller(rig, quadruped_gait(QuadrupedGait::Trot),
                                        GaitControllerOptions{});
    auto motion = workflows::recording(fixture.motion.skeleton);
    std::filesystem::create_directories(args.output);
    std::ofstream csv(args.output / "commands.csv");
    csv << "time,speed,turn_rate,period,foot_lift,phase,max_ik_residual\n";
    double maximum = 0, drift = 0;
    GaitControllerFrame previous;
    for (int f = 0; f <= 360; ++f) {
      double t = f / 30.;
      GaitControl input;
      input.speed = t < 1 ? 0 : t < 4 ? .35 : t < 6 ? 0 : t < 8 ? -.2 : t < 10 ? 0 : .3;
      input.turn_rate = t >= 10 ? .2 : 0;
      input.period = .9;
      input.foot_lift = .10;
      auto frame = controller.update(input, f ? 1. / 30 : 0);
      workflows::require(frame.accepted, "Procedural command exceeds reach");
      workflows::append(motion, frame.pose);
      double residual = *std::max_element(frame.residuals.begin(), frame.residuals.end());
      maximum = std::max(maximum, residual);
      for (std::size_t i = 0; i < fixture.feet.size(); ++i)
        if (f && frame.stance[i] && previous.stance[i])
          drift = std::max(drift, (frame.foot_targets[i] - previous.foot_targets[i]).norm());
      csv << t << ',' << input.speed << ',' << input.turn_rate << ',' << input.period << ','
          << input.foot_lift << ',' << controller.phase() << ',' << residual << '\n';
      previous = frame;
    }
    workflows::require(drift < 1e-8, "Controller stance anchors moved");
    save_bvh(args.output / "controller.bvh", motion);
    std::cout << "12 seconds of starting, stopping, reverse travel, and turning; stance drift "
              << drift << " m; IK residual " << maximum << " m\n";
#ifdef ANIMA_WORKFLOW_VIEWER
    if (args.visual()) {
      Viewer v;
      v.add_motion(motion, "Procedural controller");
      workflows::style(v);
      auto e = v.environment();
      e.grid = true;
      e.grid_spacing = .5f;
      e.grid_color = {.72f, .76f, .82f};
      v.set_environment(e);
      v.set_plane_size(0, 200, 200);
      v.set_root_trails_visible(false);
      v.set_color(0, {.30f, .46f, .64f});
      v.look_at({2.5f, 1.55f, 2.5f}, {0, .65f, 0});
      v.set_follow_target({0, -1, {0, .65f, 0}});
      v.set_follow(true);
      ViewerCapture capture;
      capture.width = 1280;
      capture.height = 720;
      capture.fps = 30;
      capture.begin = 3.;
      if (!args.capture.empty())
        v.capture_image(args.capture, capture);
      if (!args.sequence.empty()) {
        capture.begin = 0;
        capture.end = motion.end();
        v.capture_sequence(args.sequence, capture);
      }
      if (args.view || !args.interface.empty()) {
        controller.reset();
        GaitControl input;
        input.speed = 0;
        v.motion(0) = workflows::recording(motion.skeleton);
        workflows::append(v.motion(0), controller.update(input, 0).pose);
        float speed = 0, turn = 0, period = 1, lift = .10f;
        bool paused = false, accepted = true;
        int gait = 1;
        v.on_controls = [&](Viewer &) {
          ImGui::SetNextWindowPos({370, 12}, ImGuiCond_FirstUseEver);
          ImGui::SetNextWindowSize({390, 275}, ImGuiCond_FirstUseEver);
          ImGui::Begin("Procedural controller");
          ImGui::SliderFloat("Speed (m/s)", &speed, -.45f, .65f);
          ImGui::SliderFloat("Turn (rad/s)", &turn, -.6f, .6f);
          ImGui::SliderFloat("Stride period (s)", &period, .6f, 1.2f);
          ImGui::SliderFloat("Foot lift (m)", &lift, .04f, .15f);
          if (ImGui::Combo("Gait", &gait, "Walk\0Trot\0Gallop\0"))
            controller.transition_gait(quadruped_gait(QuadrupedGait(gait)));
          if (controller.transitioning())
            ImGui::TextUnformatted("Footfall schedule changing");
          ImGui::Checkbox("Pause", &paused);
          ImGui::SameLine();
          if (ImGui::Button("Reset")) {
            controller.reset();
            gait = 1;
          }
          ImGui::Text("Phase %.2f", controller.phase());
          ImGui::TextWrapped(
              accepted
                  ? "Speed and turn changes ease in. Zero speed and turn settle to planted idle."
                  : "Target exceeds reach. Reduce speed, turn rate, period, or "
                    "lift; the last accepted pose is retained.");
          ImGui::End();
        };
        v.on_frame = [&](Viewer &viewer, double dt) {
          input.speed = speed;
          input.turn_rate = turn;
          input.period = period;
          input.foot_lift = lift;
          auto next = controller.update(input, paused ? 0 : std::min(dt, .1));
          accepted = next.accepted;
          if (accepted)
            viewer.motion(0).local = next.pose.local;
        };
        ViewerOptions options;
        options.title = "libanima | Procedural controller";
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
