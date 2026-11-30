// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "procedural.h"
#include <filesystem>
#include <iostream>
#ifdef ANIMA_WORKFLOW_VIEWER
#include <anima/viewer.h>
#include <imgui.h>
#endif
namespace workflows {
struct Args {
  bool view = false;
  std::filesystem::path capture, sequence, interface, output = "workflow-output", source, target,
                                                      inputs, setup, profile, textures;
  std::string rig = "quadruped", up = "y", contacts = "auto", material = "imported";
  bool prepare_target = true, flat_soles = true;
  bool cycle_travel = false;
  bool source_support = false;
  bool running_posture = false;
  double contact_speed = .12, contact_height = .04;
  std::optional<double> surface_tolerance;
  std::optional<double> contact_fps;
  double units = 1;
  Args(int argc, char **argv) {
    for (int i = 1; i < argc; ++i) {
      std::string k = argv[i];
      if (k == "--view") {
        view = true;
        continue;
      }
      if (i + 1 == argc)
        throw std::invalid_argument("Missing value for " + k);
      std::string v = argv[++i];
      if (k == "--interface")
        interface = v;
      else if (k == "--capture")
        capture = v;
      else if (k == "--sequence")
        sequence = v;
      else if (k == "--output")
        output = v;
      else if (k == "--source")
        source = v;
      else if (k == "--target")
        target = v;
      else if (k == "--textures")
        textures = v;
      else if (k == "--setup")
        setup = v;
      else if (k == "--profile")
        profile = v;
      else if (k == "--contacts")
        contacts = v;
      else if (k == "--contact-speed")
        contact_speed = std::stod(v);
      else if (k == "--contact-height")
        contact_height = std::stod(v);
      else if (k == "--surface-tolerance")
        surface_tolerance = std::stod(v);
      else if (k == "--contact-fps")
        contact_fps = std::stod(v);
      else if (k == "--cycle-travel") {
        if (v != "on" && v != "off")
          throw std::invalid_argument("Choose --cycle-travel on or off");
        cycle_travel = v == "on";
      }
      else if (k == "--source-support") {
        if (v != "on" && v != "off")
          throw std::invalid_argument("Choose --source-support on or off");
        source_support = v == "on";
      }
      else if (k == "--running-posture") {
        if (v != "on" && v != "off")
          throw std::invalid_argument("Choose --running-posture on or off");
        running_posture = v == "on";
      }
      else if (k == "--material")
        material = v;
      else if (k == "--flat-soles") {
        if (v != "on" && v != "off")
          throw std::invalid_argument("Choose --flat-soles on or off");
        flat_soles = v == "on";
      }
      else if (k == "--prepare-target") {
        if (v != "on" && v != "off")
          throw std::invalid_argument("Choose --prepare-target on or off");
        prepare_target = v == "on";
      }
      else if (k == "--input-dir")
        inputs = v;
      else if (k == "--rig")
        rig = v;
      else if (k == "--up")
        up = v;
      else if (k == "--units")
        units = std::stod(v);
      else
        throw std::invalid_argument("Unknown option " + k);
    }
    if (!setup.empty() && !profile.empty())
      throw std::invalid_argument("Choose --setup or --profile, not both");
    if (contacts != "auto" && contacts != "none")
      throw std::invalid_argument("Choose --contacts auto or none");
    if (!std::isfinite(contact_speed) || contact_speed < 0 ||
        !std::isfinite(contact_height) || contact_height <= 0)
      throw std::invalid_argument("Contact speed must be nonnegative and contact height positive");
    if (surface_tolerance && (!std::isfinite(*surface_tolerance) || *surface_tolerance <= 0))
      throw std::invalid_argument("Surface tolerance must be positive");
    if (contact_fps && (!std::isfinite(*contact_fps) || *contact_fps <= 0 || *contact_fps > 480))
      throw std::invalid_argument("Contact sampling rate must be positive and at most 480 Hz");
    if (cycle_travel && contacts == "none")
      throw std::invalid_argument("Cycle travel requires foot setup through --contacts auto");
    if (source_support && contacts == "none")
      throw std::invalid_argument("Source support requires foot setup through --contacts auto");
    if (material != "imported" && material != "textured")
      throw std::invalid_argument("Choose --material imported or textured");
    if (up != "y" && up != "z")
      throw std::invalid_argument("Choose --up y or --up z");
    if (!std::isfinite(units) || units <= 0)
      throw std::invalid_argument("Units must be positive");
#ifndef ANIMA_WORKFLOW_VIEWER
    if (view || !capture.empty() || !sequence.empty() || !interface.empty())
      throw std::invalid_argument("Enable the viewer build");
#endif
  }
  anima::BvhOptions bvh_options() const {
    anima::BvhOptions b;
    b.unit_scale = units;
    if (up == "z")
      b.basis = Eigen::AngleAxisd(-std::acos(-1.) / 2, Eigen::Vector3d::UnitX()).toRotationMatrix();
    return b;
  }
  bool visual() const {
    return view || !capture.empty() || !sequence.empty() || !interface.empty();
  }
};
inline void require(bool b, const char *message) {
  if (!b)
    throw std::runtime_error(message);
}
inline anima::SampledMotion recording(std::shared_ptr<const anima::Skeleton> skeleton,
                                      double fps = 30) {
  anima::SampledMotion out;
  out.skeleton = std::move(skeleton);
  out.interval = 1 / fps;
  return out;
}
inline void append(anima::SampledMotion &out, const anima::Pose &pose) {
  out.local.insert(out.local.end(), pose.local.begin(), pose.local.end());
}
inline anima::Pose standing(const examples::ProceduralMotion &fixture) {
  auto p = anima::rest_pose(fixture.motion.skeleton);
  for (const auto &side : {std::string("Left"), std::string("Right")}) {
    int s = p.skeleton->find_joint(side + "Shoulder");
    if (s >= 0)
      p.local[s].rotation = anima::Quat<double>(
          Eigen::AngleAxisd(side == "Left" ? -1.3 : 1.3, Eigen::Vector3d::UnitZ()));
  }
  return examples::ground_stick_pose(std::move(p), fixture.feet);
}
#ifdef ANIMA_WORKFLOW_VIEWER
inline void style(anima::Viewer &v) {
  auto e = anima::viewer_style(anima::ViewerStyle::Studio);
  e.grid = true;
  e.shadow_mode = anima::ViewerShadowMode::ShadowMap;
  e.shadow_samples = 12;
  v.set_environment(e);
  // Keep the presentation floor's edges outside the camera frustum.
  v.add_plane(200, 200);
  v.set_playing(false);
  for (std::size_t i = 0; i < v.layer_count(); ++i)
    v.set_color(i, i % 2 ? Eigen::Vector3f(.48f, .55f, .62f) : Eigen::Vector3f(.30f, .46f, .64f));
}
inline void show(anima::Viewer &v, const Args &args, double time = 1.) {
  v.set_time(time);
  anima::ViewerCapture c;
  c.width = 1280;
  c.height = 720;
  c.fps = 15;
  c.begin = time;
  if (!args.capture.empty()) {
    std::filesystem::create_directories(
        args.capture.parent_path().empty() ? "." : args.capture.parent_path());
    v.capture_image(args.capture, c);
  }
  if (!args.sequence.empty()) {
    c.width = 960;
    c.height = 600;
    c.begin = v.motion(0).start;
    c.end = v.motion(0).end();
    v.capture_sequence(args.sequence, c);
  }
  if (args.view || !args.interface.empty()) {
    v.set_playing(true);
    anima::ViewerOptions o;
    o.title = "libanima | Complete animation workflow";
    o.samples = 8;
    if (!args.interface.empty()) {
      o.visible = false;
      o.frame_limit = 8;
      o.fixed_step = 1. / 60;
      o.capture = args.interface;
      o.throw_on_render_error = true;
    }
    v.launch(o);
  }
}
#endif
} // namespace workflows
