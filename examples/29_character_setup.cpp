// SPDX-License-Identifier: MPL-2.0
#include "procedural.h"
#include "rigged_capsules.h"
#include <anima/character_setup.h>
#include <iostream>
#ifdef ANIMA_SETUP_GLTF
#include <anima/gltf.h>
#endif
#ifdef ANIMA_SETUP_FBX
#include <anima/fbx.h>
#endif
#ifdef ANIMA_SETUP_VIEWER
#include <anima/viewer.h>
#endif
using namespace anima;

// An original procedural character with a centimetre-to-metre helper scale,
// similar to the rest hierarchy encountered in some imported files.
Character scaled_fixture() {
  auto c = examples::rigged_capsules(examples::locomotion("humanoid", 0, 1, 10).motion.skeleton);
  c.name = "Scaled procedural character";
  const auto before = forward_kinematics(rest_pose(c.skeleton));
  auto joints = c.skeleton->joints();
  for (auto &joint : joints)
    if (joint.parent < 0)
      joint.rest.scale.setConstant(.01);
    else
      joint.rest.translation *= 100;
  c.skeleton = std::make_shared<const Skeleton>(joints);
  const auto after = forward_kinematics(rest_pose(c.skeleton));
  for (auto &mesh : c.meshes)
    for (std::size_t k = 0; k < mesh.joint_nodes.size(); ++k) {
      const int j = mesh.joint_nodes[k];
      mesh.inverse_bind[k] = after[j].inverse() * before[j] * mesh.inverse_bind[k];
    }
  validate(c);
  return c;
}
Character read_character(const std::filesystem::path &path) {
#ifdef ANIMA_SETUP_GLTF
  if (path.extension() == ".gltf" || path.extension() == ".glb")
    return load_gltf(path);
#endif
#ifdef ANIMA_SETUP_FBX
  if (path.extension() == ".fbx")
    return load_fbx(path);
#endif
  throw std::invalid_argument("Enable the matching glTF/FBX adapter for the supplied file");
}
int main(int argc, char **argv) {
  try {
    std::filesystem::path input, capture;
    bool view = false;
    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      if (a == "--input" && i + 1 < argc)
        input = argv[++i];
      else if (a == "--capture" && i + 1 < argc)
        capture = argv[++i];
      else if (a == "--view")
        view = true;
      else
        throw std::invalid_argument(
            "Usage: anima_character_setup [--input character.glb|character.fbx] "
            "[--view | --capture image.png]");
    }
    const auto imported = input.empty() ? scaled_fixture() : read_character(input);
    const auto inspection = inspect_character(imported);
    std::cout << inspection.joints << " joints; " << inspection.scaled_joints.size()
              << " nonunit local scales\n";
    for (const auto &issue : inspection.issues) {
      const char *level = issue.severity == CharacterIssueSeverity::Error     ? "error"
                          : issue.severity == CharacterIssueSeverity::Warning ? "warning"
                                                                              : "info";
      std::cout << level << ": " << issue.message << '\n';
    }
    if (!inspection.can_prepare_target)
      return 1;
    const auto result = prepare_retarget_target(imported);
    std::cout << "Rest joint preservation: " << result.max_joint_position_error
              << " m\nRest surface preservation: " << result.max_vertex_position_error
              << " m\nNormal change: " << result.max_normal_error
              << "\nOriginal clips retained separately: " << result.original_clips.size()
              << "\nPrepared character has unit joint scales: "
              << inspect_character(result.character).rigid_rest << '\n';
    if (view || !capture.empty()) {
#ifdef ANIMA_SETUP_VIEWER
      Viewer viewer;
      // Display rest poses explicitly; original clips still use the original rig.
      auto add_rest = [&](const Character &c, const std::string &label) {
        SampledMotion rest;
        rest.skeleton = c.skeleton;
        rest.local = rest_pose(c.skeleton).local;
        rest.interval = 1. / 30;
        viewer.add_character(c, rest, label);
      };
      add_rest(imported, "Imported rest");
      add_rest(result.character, "Prepared rest");
      viewer.set_mesh_visible(true);
      viewer.set_skeleton_visible(imported.meshes.empty());
      auto environment = viewer_style(ViewerStyle::Studio);
      environment.grid = false;
      viewer.set_environment(environment);
      viewer.set_playing(false);
      viewer.fit_camera();
      auto camera = viewer.camera();
      camera.yaw = .3f;
      camera.pitch = .12f;
      viewer.set_camera(camera);
      if (!capture.empty()) {
        ViewerCapture options;
        options.width = 1400;
        options.height = 850;
        viewer.capture_image(capture, options);
      } else {
        ViewerOptions options;
        options.title = "libanima | Character preparation";
        options.throw_on_render_error = true;
        viewer.launch(options);
      }
#else
      throw std::invalid_argument("Enable ANIMA_BUILD_VIEWER for rendering");
#endif
    }
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
