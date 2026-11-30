#include <anima/gpu_skinning.h>
// SPDX-License-Identifier: MPL-2.0
#include "../examples/procedural.h"
#include <anima/clip_edit.h>
#include <anima/dataset.h>
#include <anima/io.h>
#include <anima/viewer.h>
#include <fstream>
#include <imgui.h>
#include <iostream>
using namespace anima;
int checks = 0;
void check(bool b, const char *s) {
  ++checks;
  if (!b)
    throw std::runtime_error(s);
}
template <class F> void rejects(F f) {
  bool b = false;
  try {
    f();
  } catch (const std::exception &) {
    b = true;
  }
  check(b, "Invalid scene input accepted");
}
int main(int argc, char **argv) {
  try {
    if (argc != 2 && !(argc == 3 && std::string(argv[2]) == "--render"))
      return 1;
    std::filesystem::path out = argv[1];
    std::filesystem::create_directories(out);
    Viewer v;
    {
      Viewer empty, reopened;
      empty.save_session(out / "empty.session");
      reopened.load_session(out / "empty.session");
      check(reopened.layer_count() == 0 && reopened.object_count() == 0,
            "Empty session round trip");
      const auto legacy = out / "older.AnimaSession";
      empty.add_plane(3, 7);
      empty.save_session(out / "older.scene");
      std::filesystem::copy_file(out / "older.scene", legacy,
                                 std::filesystem::copy_options::overwrite_existing);
      reopened.load_session(legacy);
      check(reopened.object_count() == 1, "Previously written mixed-case loose session reopens");
      reopened.save_session(legacy);
      reopened.load_session(legacy);
      check(reopened.object_count() == 1, "Legacy mixed-case session migrates on save");
      empty.save_session(out / "floor.AniMaSession");
      std::ifstream file(out / "floor.AniMaSession", std::ios::binary);
      check(file.get() == 'P' && file.get() == 'K',
            "Portable session selected by mixed-case suffix");
      reopened.load_session(out / "floor.AniMaSession");
      check(reopened.layer_count() == 0 && reopened.object_count() == 1 && reopened.object(0).plane,
            "Object-only session round trip");
      const auto occupied = out / "unrelated.animasession";
      {
        std::ofstream other(occupied);
        other << "user file";
      }
      rejects([&] { empty.save_session(occupied); });
      std::ifstream retained(occupied);
      std::string content;
      std::getline(retained, content);
      check(content == "user file", "Portable save preserved an unrelated file");
    }
    auto m = examples::locomotion("humanoid", .2, 2, 30).motion;
    v.add_motion(m);
    {
      MotionAsset edited{"take:23", m, {}, {{"performer", "sample"}}};
      edited.motion.events.push_back({"between samples", .21, .219});
      save_motion(out / "source.anima", edited);
      Viewer save, reopened;
      auto layer = save.import_motion(out / "source.anima");
      save.save_session(out / "save-source.animasession");
      reopened.load_session(out / "save-source.animasession");
      reopened.save_motion_layer(layer, out / "working.bvh", true);
      AssetLoadOptions load;
      load.bvh_companion = true;
      const auto check_asset = load_asset(out / "working.bvh", load).motion;
      check(check_asset.id == edited.id && check_asset.metadata == edited.metadata &&
                check_asset.motion.events.back().begin == .21 &&
                check_asset.motion.events.back().end == .219,
            "Edited BVH companion retains imported identity, metadata, and off-grid events after "
            "session reload");
      reopened.save_motion_layer(layer, out / "working.anima");
      check(load_motion(out / "working.anima").id == edited.id,
            "Native layer export retains source identity");
    }
    {
      Viewer brush;
      Character c;
      c.skeleton = m.skeleton;
      SkinnedMesh part;
      part.mesh_node = 0;
      part.positions.resize(3, 3);
      part.positions << -1, 0, 0, 1, 0, 0, 0, 1, 0;
      part.triangles.resize(1, 3);
      part.triangles << 0, 1, 2;
      part.joint_nodes = {0, 1};
      const auto bind = forward_kinematics(rest_pose(c.skeleton));
      part.inverse_bind = {bind[0].inverse(), bind[1].inverse()};
      part.weights.resize(3, 2);
      part.weights << 1, 0, 1, 0, 1, 0;
      c.meshes = {part};
      brush.add_character(c);
      ViewerRay ray{{0, .2, 2}, {0, 0, -1}};
      check(brush.paint_weights(0, ray, 1, 2., .8, 1.) &&
                brush.layer_character(0)->meshes[0].weights(2, 1) > 0,
            "Viewport weight paint");
      const double edited = brush.layer_character(0)->meshes[0].weights(2, 1);
      brush.undo();
      check(brush.layer_character(0)->meshes[0].weights(2, 1) == 0, "Undo brush");
      brush.redo();
      check(brush.layer_character(0)->meshes[0].weights(2, 1) == edited, "Redo brush");
      brush.save_session(out / "brush.animasession");
      Viewer reopened;
      reopened.load_session(out / "brush.animasession");
      check(std::abs(reopened.layer_character(0)->meshes[0].weights(2, 1) - edited) < 1e-6,
            "Painted weights survive session exchange");
      brush.save_session(out / "paint-transfer.animasession");
      const auto loose = out / "from-portable.scene";
      {
        Viewer extracted;
        extracted.load_session(out / "paint-transfer.animasession");
        extracted.save_session(loose);
      }
      Viewer independent;
      independent.load_session(loose);
      const auto saved_as = out / "other-dir" / "independent.scene";
      independent.save_session(saved_as);
      const auto copy = read_json(saved_as).at("layers")[0].at("asset").get<std::string>();
      check(std::filesystem::path(copy).is_relative() &&
                std::filesystem::is_regular_file(saved_as.parent_path() / copy),
            "A loose session saved elsewhere owns its generated mesh");
      Viewer relocated;
      relocated.load_session(saved_as);
      check(std::abs(relocated.layer_character(0)->meshes[0].weights(2, 1) - edited) < 1e-6,
            "Extracted geometry survives closing its viewer and saving a loose session elsewhere");
    }
    {
      const auto dir = out / "authored-session";
      std::filesystem::create_directories(dir);
      const auto stem = dir / "view.json";
      const auto pair = dir / "capture.bvh";
      MotionAsset marked{"take", m, {}, {}};
      ContactTrack track;
      track.skeleton = m.skeleton;
      track.start = .5;
      track.end = 1.5;
      track.contacts.push_back({1, .75, 1.25, Eigen::Vector3d(0, 1, 0), {}});
      marked.contacts = track;
      save_bvh_exchange(pair, marked);
      Viewer edit;
      const auto layer = edit.import_motion(pair);
      edit.retime_layer(layer, 2.);
      edit.save_motion_layer(layer, pair);
      const auto readback = load_asset(pair).motion;
      check(readback.contacts && readback.contacts->detection_valid &&
                readback.contacts->contacts.at(0).begin == .375 &&
                readback.contacts->contacts.at(0).end == .625,
            "Default viewer BVH edit preserved its contacts");
      const auto windows = motion_windows(marked, m.frames(), m.frames(), false);
      check(windows.size() == 1 && windows[0].contacts && windows[0].contacts->start == .5 &&
                windows[0].contacts->end == 1.5,
            "Window retained partial observation coverage");
      rejects([&] { save_bvh(pair, m); });
      AssetLoadOptions projection;
      projection.prefer_bvh_companion = false;
      Viewer flat;
      const auto flat_layer = flat.import_motion(pair, projection);
      flat.retime_layer(flat_layer, 2.);
      rejects([&] { flat.save_motion_layer(flat_layer, pair); });
      flat.save_session(dir / "projection.animasession");
      Viewer flat_copy;
      flat_copy.load_session(dir / "projection.animasession");
      rejects([&] { flat_copy.save_motion_layer(flat_layer, pair); });
      check(load_asset(pair).motion.contacts->contacts.at(0).begin == .375,
            "Failed writes preserved the pair");
      Viewer authored;
      const auto index = authored.add_motion(m);
      auto keys = to_clip(m);
      auto &ch = keys.channels.at(0);
      ch.times = {keys.start, keys.start + 1, keys.start + 1.01};
      ch.values.conservativeResize(3, Eigen::NoChange);
      ch.values(2, 0) = .1;
      authored.set_clip(index, keys);
      authored.retime_layer(index, 2);
      authored.save_session(stem);
      const auto row = read_json(stem).at("layers").at(0);
      const auto chan = row.at("keys").at("channels").at(0);
      check(chan.at("times").size() == 3 &&
                std::abs(chan.at("times")[2].get<double>() - .505) < 1e-12 &&
                chan.at("values")[2][0] == .1,
            "Retime kept the independently authored key");
      auto camera = authored.camera();
      camera.yaw += .2f;
      authored.set_camera(camera);
      authored.save_session(stem);
      authored.save_session(stem);
      auto resource = [](const Json &session) {
        return std::filesystem::path(session.at("layers").at(0).at("motion").get<std::string>())
            .parent_path();
      };
      write_json(dir / "notes.json", Json{{"note", "keep"}});
      rejects([&] { authored.save_session(dir / "notes.json"); });
      check(read_json(dir / "notes.json").at("note") == "keep",
            "Session saves protect unrelated documents");
      auto saved = read_json(stem);
      const auto first = resource(saved);
      check(first == std::filesystem::path(row.at("motion").get<std::string>()).parent_path(),
            "Camera edits reused the same resource directory");
      std::ofstream(dir / "sketch.txt") << "{ unfinished draft";
      write_json(dir / "other.scene", saved);
      authored.retime_layer(index, 1.2);
      authored.save_session(stem);
      const auto second = resource(read_json(stem));
      check(second != first, "A motion change produced new resources");
      Viewer::prune_session_assets(stem);
      check(std::filesystem::is_directory(dir / first),
            "Another manifest retained its original resources");
      Viewer prior;
      prior.load_session(dir / "other.scene");
      write_json(dir / "other.scene", read_json(stem));
      check(Viewer::prune_session_assets(stem) >= 1 && !std::filesystem::exists(dir / first) &&
                std::filesystem::is_directory(dir / second),
            "Only unreferenced session resources were pruned");
      Viewer reopened;
      reopened.load_session(stem);
      check(reopened.motion(0).frames() == authored.motion(0).frames(),
            "Reused session reopens after pruning");
    }
    auto f = v.add_plane(3, 4);
    check(v.object(f).plane, "Missing plane flag");
    auto mesh =
        deform_mesh(v.object(f).character.meshes[0], rest_pose(v.object(f).character.skeleton));
    check(mesh.normals.row(0).isApprox(Eigen::RowVector3d(0, 1, 0)), "Plane normal");
    v.set_plane_size(f, 5, 7);
    check(v.object(f).placement.scale.isApprox(Eigen::Vector3d(5, 1, 7)), "Floor resize");
    rejects([&] { v.set_plane_size(f, 0, 4); });
    check(v.object(f).placement.scale.x() == 5, "Resize not atomic");
    Transform place;
    place.translation = {1, .2, -.7};
    place.rotation = rotation_exp<double>(Eigen::Vector3d(0, .4, 0));
    v.set_scene_transform(place);
    v.set_time(.5);
    ViewerFollow follow{0, -1, {0, .85f, 0}};
    v.set_follow_target(follow);
    v.set_follow(true);
    const auto root = joint_positions(sample(m, .5))[m.skeleton->traversal().front()];
    const Eigen::Vector3f center =
        (place.translation + place.rotation * Eigen::Vector3d(root.x(), .85, root.z()))
            .cast<float>();
    check(v.camera_target().isApprox(center, 1e-5f), "Follow target scene coordinates");
    auto eye = v.camera_position();
    v.set_follow(false);
    check(v.camera_position().isApprox(eye, 1e-5f), "Static camera jumped");
    v.set_follow(true);
    v.look_at({1, 2, 4}, {0, 1, 0});
    check(!v.following() && v.camera_target().isApprox(Eigen::Vector3f(0, 1, 0)),
          "Explicit camera disables follow and retains requested target");
    check(v.camera_position().isApprox(Eigen::Vector3f(1, 2, 4), 1e-5f),
          "Explicit camera position");
    auto environment = viewer_style(ViewerStyle::Studio);
    environment.grid_spacing = .25f;
    environment.shadow_samples = 8;
    environment.shadow_mode = ViewerShadowMode::ShadowMap;
    environment.shadow_resolution = 1024;
    environment.shadow_bias = .0003f;
    v.set_environment(environment);
    auto bad = environment;
    bad.shadow_samples = 0;
    rejects([&] { v.set_environment(bad); });
    bad = environment;
    bad.shadow_resolution = 0;
    rejects([&] { v.set_environment(bad); });
    bad = environment;
    bad.shadow_bias = -1;
    rejects([&] { v.set_environment(bad); });
    bad = environment;
    bad.shadow_mode = ViewerShadowMode(99);
    rejects([&] { v.set_environment(bad); });
    follow.joint = 999;
    rejects([&] { v.set_follow_target(follow); });
    place.scale = {2, 2, 2};
    rejects([&] { v.set_scene_transform(place); });
    v.save_session(out / "scene.json");
    Viewer loaded;
    loaded.load_session(out / "scene.json");
    check(loaded.object_count() == 1 && loaded.object(0).plane, "Session plane");
    check(loaded.object(0).placement.scale.isApprox(Eigen::Vector3d(5, 1, 7)),
          "Session plane dimensions");
    check(loaded.environment().shadow_samples == 8 && loaded.environment().grid_spacing == .25f,
          "Session environment");
    check(loaded.environment().shadow_mode == ViewerShadowMode::ShadowMap &&
              loaded.environment().shadow_resolution == 1024 &&
              loaded.environment().shadow_bias == .0003f,
          "Shadow-map session settings");
    check(loaded.scene_transform().matrix().isApprox(v.scene_transform().matrix()),
          "Session scene placement");
    check(loaded.camera_position().isApprox(v.camera_position(), 1e-5f), "Session camera");
    SkinnedMesh palette;
    palette.joint_nodes.resize(9);
    palette.weights = Eigen::MatrixXd::Constant(1, 9, 1. / 9);
    check(!gpu_palette_fits(palette, {128, 8, true}), "Ninth influence must select CPU fallback");
    palette.weights(0, 8) = 0;
    check(gpu_palette_fits(palette, {128, 8, true}) && !gpu_palette_fits(palette, {8, 8, true}),
          "Automatic GPU palette capabilities");
    v.set_deformation(0, SkinningMethod::LinearBlend, SkinningBackend::Automatic);
    v.save_session(out / "portable.animasession");
    std::filesystem::create_directories(out / "relocated");
    const auto relocated = out / "relocated" / "renamed.animasession";
    std::filesystem::copy_file(out / "portable.animasession", relocated,
                               std::filesystem::copy_options::overwrite_existing);
    Viewer portable;
    portable.load_session(relocated);
    check(portable.object_count() == v.object_count() &&
              portable.camera_position().isApprox(v.camera_position()),
          "Relocated single-file session lost scene state");
    auto document = read_json(out / "scene.json");
    check(document["objects"][0]["asset"] == "", "Plane requires no external mesh asset");
    document["environment"]["shadow_samples"] = 0;
    write_json(out / "bad-scene.json", document);
    rejects([&] { loaded.load_session(out / "bad-scene.json"); });
    check(loaded.environment().shadow_samples == 8, "Failed load not atomic");
    {
      Viewer inspect;
      inspect.add_motion(m);
      inspect.set_time(.2);
      inspect.set_color(0, {1, 0, 0});
      const auto red = inspect.render_layer(0, 100, 80, 1);
      inspect.set_color(0, {0, 0, 1});
      const auto blue = inspect.render_layer(0, 100, 80, 1);
      check(red.rgba != blue.rgba && red.rgba.size() == 100 * 80 * 4 && inspect.time() == .2,
            "Headless material preview retains the chosen stick color and playhead");
      const auto plain = inspect.render_scene(96, 72, 1);
      inspect.add_plane(10, 10);
      const auto floor = inspect.render_scene(96, 72, 1);
      check(plain.rgba != floor.rgba, "Visible placed floor appears in the ray-rendered scene");
    }
    if (argc == 3) {
      Viewer render;
      render.add_motion(m);
      render.add_plane(12, 12);
      render.set_camera({{0, .85f, .2f}, .65f, .24f, 3.7f});
      render.set_time(.9);
      render.set_playing(false);
      ViewerCapture capture;
      capture.width = 960;
      capture.height = 600;
      capture.begin = .5;
      capture.end = .6;
      capture.fps = 30;
      // Regression: a larger still followed by a smaller sequence on macOS
      // previously read temporary retina dimensions for the opening frames.
      auto still = capture;
      still.width = 1280;
      still.height = 720;
      render.capture_image(out / "before-sequence.png", still);
      std::vector<double> times;
      render.on_frame = [&](Viewer &current, double dt) {
        check(std::abs(dt - 1. / 30) < 1e-10, "Capture callback interval");
        times.push_back(current.time());
      };
      check(render.capture_sequence(out / "frames", capture) == 3, "Capture frame count");
      for (const auto &name : {"frame-000000.png", "frame-000001.png", "frame-000002.png"}) {
        std::ifstream png(out / "frames" / name, std::ios::binary);
        unsigned char header[24] = {};
        png.read(reinterpret_cast<char *>(header), sizeof(header));
        auto dimension = [&](int offset) {
          return (unsigned(header[offset]) << 24) | (unsigned(header[offset + 1]) << 16) |
                 (unsigned(header[offset + 2]) << 8) | unsigned(header[offset + 3]);
        };
        check(png.gcount() == 24 && dimension(16) == unsigned(capture.width) &&
                  dimension(20) == unsigned(capture.height),
              "Opening sequence frames must use the requested drawable size");
      }
      check(times.size() == 3 && std::abs(times[0] - .5) < 1e-10 &&
                std::abs(times[2] - (.5 + 2. / 30)) < 1e-10,
            "Capture frame timing");
      check(render.time() == .9, "Sequence did not restore playback time");
      rejects([&] { render.capture_sequence(out / "frames", capture); });
      render.on_frame = {};
      render.capture_image(out / "pose.ppm", capture);
      check(render.time() == .9, "Image did not restore playback time");
      auto e = render.environment();
      e.shadows = false;
      render.set_environment(e);
      render.capture_image(out / "no-shadow.png", capture);
      e.shadows = true;
      render.set_environment(e);
      render.capture_image(out / "shadow.png", capture);
      render.show_material_preview();
      ViewerOptions preview;
      preview.frame_limit = 3;
      preview.visible = false;
      preview.capture = out / "material-preview.png";
      preview.throw_on_render_error = true;
      render.launch(preview);
      // Open each new panel in a separate capture for native layout inspection.
      for (const char *panel : {"Scene and background", "Camera", "Rendering", "Scene objects",
                                "Session, images, and video"}) {
        render.on_controls = [panel](Viewer &) {
          ImGui::GetStateStorage()->SetInt(ImGui::GetID(panel), 1);
        };
        ViewerOptions options;
        options.width = 1500;
        options.height = 1100;
        options.visible = false;
        options.frame_limit = 3;
        options.throw_on_render_error = true;
        options.capture = out / (std::string(panel) + ".png");
        render.launch(options);
      }
    }
    std::cout << checks << " scene, camera, floor, and session checks passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
