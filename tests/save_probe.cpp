// SPDX-License-Identifier: MPL-2.0
#include "../src/viewer_internal.h"
#include <anima/export_group.h>
#include <anima/io.h>
#include <anima/mapping_io.h>
#include <anima/processing.h>
#include <chrono>
#include <iostream>
#include <thread>

using namespace anima;
namespace fs = std::filesystem;
namespace {
SampledMotion take(int variation) {
  Joint root;
  root.name = "root";
  Joint tip;
  tip.name = "tip";
  tip.parent = 0;
  tip.rest.translation.y() = .5;
  SampledMotion m;
  m.skeleton = std::make_shared<const Skeleton>(std::vector<Joint>{root, tip});
  m.interval = 1. / 30;
  for (int i = 0; i < 8; ++i) {
    auto p = rest_pose(m.skeleton);
    p.local[0].translation.x() = i * .02 + variation * .2;
    m.local.insert(m.local.end(), p.local.begin(), p.local.end());
  }
  m.events = {{"grip", .05, .05}, {"hold", .02, .08}};
  return m;
}
void image_file(const fs::path &file, int variation) {
  std::vector<unsigned char> pixels(96 * 80 * 3);
  for (std::size_t i = 0; i < pixels.size(); ++i)
    pixels[i] = static_cast<unsigned char>(i * 7 + i / 288 + variation * 19);
  write_viewer_image(file, 96, 80, pixels);
}
} // namespace
int main(int argc, char **argv) try {
  if (argc < 4)
    return 2;
  const std::string mode = argv[1];
  const fs::path path = argv[2];
  const int v = std::stoi(argv[3]);
  if (mode == "map" || mode == "read-map") {
    TimeMap map;
    for (int i = 0; i < 20; ++i) {
      map.output_times.push_back(i);
      map.source_times.push_back(i * (v + 1));
    }
    if (mode == "map")
      save_time_map(path, map);
    else {
      const auto read = load_time_map(path);
      if (read.output_times != map.output_times || read.source_times != map.source_times)
        return 3;
    }
  } else if (mode == "rigid" || mode == "read-rigid") {
    Transform t;
    t.translation << 1.25, -3.5, v + .25;
    if (mode == "rigid")
      save_rigid_transform(path, t);
    else if (load_rigid_transform<double>(path).matrix() != t.matrix())
      return 3;
  } else if (mode == "image") {
    image_file(path, v);
  } else if (mode == "frames" || mode == "new-frames") {
    detail::FrameRecording recording(path, mode == "new-frames");
    for (int i = 0; i < 4; ++i) {
      image_file(recording.directory() / ("frame-00000" + std::to_string(i) + ".png"), v + i);
      recording.record(i, i / 30., 1. / 30);
    }
    recording.commit();
  } else if (mode == "encode" && argc == 6) {
    encode_video(argv[4], path, 30., argv[5]);
  } else if (mode == "crash-group" || mode == "publish-group" || mode == "pause-group") {
    detail::ScratchDirectory stage(path);
    std::vector<std::pair<fs::path, fs::path>> files;
    for (const char *name : {"first", "new", "last"}) {
      const auto source = stage.path() / name;
      detail::write_file(source, "new", 3);
      files.emplace_back(source, path / name);
    }
    detail::publish_files(files, path / ".libanima-workflow-lock", {}, [&](std::size_t n) {
      if (mode == "pause-group" && n == 1) {
        detail::write_file(path.parent_path() / "writer-paused", "1", 1);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (!fs::exists(path.parent_path() / "resume-writer")) {
          if (std::chrono::steady_clock::now() > deadline)
            throw std::runtime_error("Writer resume timeout");
          std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
      }
      if (mode == "crash-group" && n == std::size_t(v))
        std::_Exit(77);
    });
  } else if (mode == "publish-snapshot") {
    snapshot_export_group(path, ExportGroup::Workflow, {"first", "last"},
                          path.parent_path() / "external-snapshot");
  } else if (mode == "snapshot-group") {
    const auto data = read_export_group(path, ExportGroup::Workflow, {"first", "last"});
    const auto expected = v ? std::string("new") : std::string("old");
    for (const auto &file : data)
      if (std::string(file.begin(), file.end()) != expected)
        return 3;
  } else if (mode == "rollback") {
    // The first rename succeeds. The missing second parent forces rollback
    // during publication, after preflight and after the old first file was replaced.
    detail::ScratchDirectory stage(path);
    const auto first = stage.path() / "first", second = stage.path() / "second";
    detail::write_file(first, "new", 3);
    detail::write_file(second, "data", 4);
    detail::publish_files({{first, path / "first"}, {second, path / "absent" / "second"}},
                          path / "group-lock");
  } else if (mode == "cut-write" || mode == "cut-read") {
    fs::create_directories(path);
    auto m = take(0);
    const auto prefix = crop(m, 0, 3);
    if (mode == "cut-write") {
      auto pair = split(m, 2);
      MotionAsset asset;
      asset.motion = concatenate<double>({prefix, pair.first});
      save_motion(path / "prefix.anima", asset);
      asset.motion = pair.second;
      save_motion(path / "right.anima", asset);
    } else {
      auto restored = concatenate<double>({load_motion<>(path / "prefix.anima").motion,
                                           load_motion<>(path / "right.anima").motion});
      const auto expected = concatenate<double>({prefix, m});
      if (restored.frames() != expected.frames() ||
          restored.events.size() != expected.events.size())
        return 3;
      for (std::size_t i = 0; i < expected.events.size(); ++i) {
        const auto &x = expected.events[i], &y = restored.events[i];
        if (x.name != y.name || x.begin != y.begin || x.end != y.end)
          return 3;
      }
      for (std::size_t i = 0; i < expected.local.size(); ++i)
        if (expected.local[i].matrix() != restored.local[i].matrix())
          return 3;
    }
  } else {
    Viewer viewer;
    viewer.add_motion(take(v));
    if (mode == "session") {
      viewer.set_time(v / 30.);
      viewer.save_session(path);
    } else if (mode == "read-session") {
      viewer.load_session(path);
      if (std::abs(viewer.time() - v / 30.) > 1e-12)
        return 3;
    } else {
      ViewerCapture cap;
      cap.width = 640;
      cap.height = 360;
      cap.samples = 0;
      cap.fps = 30;
      cap.end = 4. / 30;
      if (mode == "reuse") {
        int calls = 0;
        viewer.set_time(2. / 30);
        viewer.set_playing(false);
        viewer.on_frame = [&](Viewer &, double) {
          if (++calls == 3)
            throw std::runtime_error("test interruption after two frames");
        };
        try {
          viewer.capture_sequence(path, cap);
          return 3;
        } catch (const std::runtime_error &e) {
          if (std::string(e.what()) != "test interruption after two frames")
            throw;
        }
        if (fs::exists(path) || viewer.time() != 2. / 30)
          return 3;
        viewer.on_frame = {};
        if (viewer.capture_sequence(path, cap) != 4 || viewer.time() != 2. / 30)
          return 3;
      } else if (mode == "capture")
        viewer.capture_image(path, cap);
      else if (mode == "capture-sequence") {
        if (viewer.capture_sequence(path, cap) != 4)
          return 3;
      } else if (mode == "capture-video" && argc == 5)
        viewer.capture_video(path, cap, argv[4]);
      else
        return 2;
    }
  }
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
