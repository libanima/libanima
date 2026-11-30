// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "workflow_common.h"
#include <fstream>
namespace gait_demo {
// Command-line and viewer plumbing shared by the two small gait examples.
inline int run(const anima::GaitRig &rig, anima::GaitPattern pattern,
               anima::GaitOptions timing, bool quadruped, int argc, char **argv) {
  using namespace anima;
  double duration = 8, playback = 1;
  std::string gait = quadruped ? "gallop" : "run";
  std::filesystem::path output, capture, sequence, interface;
  bool view = false, balanced = false;
  for (int i = 1; i < argc; ++i) {
    std::string key = argv[i];
    if (key == "--balanced") {
      balanced = true;
      continue;
    }
    if (key == "--view") { view = true; continue; }
    if (key == "--help") {
      std::cout << "--gait " << (quadruped ? "walk|trot|gallop" : "walk|run")
                << " --period seconds --speed metres_per_second --lift metres --duration seconds"
                   " --balanced --playback rate --output directory --view --capture image.png "
                   "--sequence directory\n";
      return 0;
    }
    if (++i == argc) throw std::invalid_argument("Missing value for " + key);
    std::string value = argv[i];
    if (key == "--gait") gait = value;
    else if (key == "--period") timing.period = std::stod(value);
    else if (key == "--speed") timing.speed = std::stod(value);
    else if (key == "--lift") timing.foot_lift = std::stod(value);
    else if (key == "--duration") duration = std::stod(value);
    else if (key == "--playback") playback = std::stod(value);
    else if (key == "--output") output = value;
    else if (key == "--capture") capture = value;
    else if (key == "--sequence") sequence = value;
    else if (key == "--interface") interface = value;
    else throw std::invalid_argument("Unknown option " + key);
  }
  if (!std::isfinite(playback) || playback <= 0)
    throw std::invalid_argument("Playback rate must be positive");
#ifndef ANIMA_WORKFLOW_VIEWER
  if (view || !capture.empty() || !sequence.empty() || !interface.empty())
    throw std::invalid_argument("Enable ANIMA_BUILD_VIEWER for display or capture");
#endif
  if (quadruped) {
    if (gait == "walk") pattern = quadruped_gait(QuadrupedGait::Walk);
    else if (gait == "trot") pattern = quadruped_gait(QuadrupedGait::Trot);
    else if (gait != "gallop") throw std::invalid_argument("Choose walk, trot, or gallop");
  } else {
    if (gait == "walk") pattern = biped_gait(BipedGait::Walk);
    else if (gait != "run") throw std::invalid_argument("Choose walk or run");
  }
  auto generate = [&](const GaitPattern &p) {
    if (!balanced) return generate_gait(rig, p, duration, 30, timing);
    auto result = generate_balanced_gait(rig, p, duration, 30, timing);
    if (result.max_foot_error > .001 || result.max_center_error > .001)
      throw std::runtime_error("This cadence and stride exceed the rig's placement tolerance (1 mm)");
    return std::move(result.motion);
  };
  auto motion = generate(pattern);
  if (playback != 1) motion = retime(motion, playback);
  std::cout << gait << ": " << motion.frames() << " frames; " << motion.end()
            << " s; stride " << timing.period / playback << " s; travel "
            << timing.speed * timing.period << " m/stride\n";
  if (!output.empty()) {
    std::filesystem::create_directories(output);
    std::ofstream events(output / "stance.csv"); events << "foot,begin,end\n";
    for (const auto &e : motion.events) events << e.name << ',' << e.begin << ',' << e.end << '\n';
    // BVH has no event channel; retain those intervals in the adjacent CSV.
    auto skeletal = motion; skeletal.events.clear();
    save_bvh(output / "motion.bvh", skeletal);
  }
#ifdef ANIMA_WORKFLOW_VIEWER
  if (view || !capture.empty() || !sequence.empty() || !interface.empty()) {
    Viewer v; v.add_motion(motion, gait); workflows::style(v);
    auto environment = v.environment(); environment.grid = true;
    environment.grid_spacing = .5f; environment.grid_color = {.72f, .76f, .82f};
    v.set_environment(environment); v.set_root_trails_visible(false); v.set_plane_size(0, 200, 200);
    v.set_color(0, {.30f, .46f, .64f});
    v.look_at({2.5f, 1.55f, 2.5f}, {0, .65f, .05f});
    v.set_follow_target({0, -1, {0, .65f, 0}}); v.set_follow(true);
    ViewerCapture c; c.width = 1280; c.height = 720; c.fps = 30;
    if (!capture.empty()) { c.begin = timing.period * .68 / playback; v.capture_image(capture, c); }
    if (!sequence.empty()) { c.begin = 0; c.end = motion.end(); v.capture_sequence(sequence, c); }
    if (view || !interface.empty()) {
      int choice = gait == "walk" ? 0 : gait == "trot" ? 1 : quadruped ? 2 : 1;
      float period = float(timing.period), speed = float(timing.speed), lift = float(timing.foot_lift);
      std::string error;
      v.on_controls = [&](Viewer &viewer) {
        ImGui::SetNextWindowPos({370, 12}, ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowSize({380, 260}, ImGuiCond_FirstUseEver);
        ImGui::Begin("Creature gait");
        ImGui::Combo("Gait", &choice, quadruped ? "Walk\0Trot\0Gallop\0" : "Walk\0Run\0");
        ImGui::Checkbox("Contact-force balance", &balanced);
        ImGui::SliderFloat("Stride period (s)", &period, .45f, 1.4f);
        ImGui::SliderFloat("Travel speed (m/s)", &speed, 0, 1.2f);
        ImGui::SliderFloat("Foot lift (m)", &lift, .02f, .20f);
        ImGui::Text("Travel per stride: %.2f m", period * speed);
        ImGui::TextWrapped("Apply creates a new clip and restarts playback. Long strides can exceed leg reach.");
        if (ImGui::Button("Apply and restart")) {
          try {
            timing.period = period; timing.speed = speed; timing.foot_lift = lift;
            auto p = quadruped ? quadruped_gait(QuadrupedGait(choice)) : biped_gait(BipedGait(choice));
            auto next = generate(p);
            viewer.motion(0) = playback == 1 ? next : retime(next, playback);
            viewer.notify_motion_changed(0); viewer.set_time(0); error.clear();
          } catch (const std::exception &e) { error = e.what(); }
        }
        if (!error.empty()) ImGui::TextWrapped("%s", error.c_str());
        ImGui::End();
      };
      v.set_playing(true); ViewerOptions o; o.title = "libanima | Creature gait and timing";
      o.show_labels = false;
      if (!interface.empty()) { o.visible = false; o.frame_limit = 8; o.fixed_step = 1./60;
        o.capture = interface; o.throw_on_render_error = true; }
      v.launch(o);
    }
  }
#endif
  return 0;
}
} // namespace gait_demo
