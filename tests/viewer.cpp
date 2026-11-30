// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include <anima/anima.h>
#include <anima/io.h>
#include <anima/viewer.h>
#include <iostream>
using namespace anima;
int checks = 0;
void check(bool b, const char *m) {
  ++checks;
  if (!b)
    throw std::runtime_error(m);
}
template <class F> void rejects(F f, const char *m) {
  bool bad = false;
  try {
    f();
  } catch (const std::exception &) {
    bad = true;
  }
  check(bad, m);
}
Character object_fixture() {
  Character c;
  c.name = "Triangle";
  Joint j;
  j.name = "object";
  c.skeleton = std::make_shared<const Skeleton>(std::vector<Joint>{j});
  SkinnedMesh m;
  m.mesh_node = 0;
  m.positions.resize(3, 3);
  m.positions << 0, 0, 0, 1, 0, 0, 0, 1, 0;
  m.triangles.resize(1, 3);
  m.triangles << 0, 1, 2;
  m.normals = vertex_normals(m.positions, m.triangles);
  c.meshes = {m};
  return c;
}
int main(int argc, char **argv) {
  try {
    if (argc < 3)
      return 1;
    const std::filesystem::path assets = argv[1], out = argv[2];
    std::filesystem::create_directories(out);
    Viewer v;
    auto m = load_bvh(assets / "reach.bvh");
    auto layer = v.add_motion(m);
    v.set_playing(false);
    Transform t;
    t.translation = {1, 0, 0};
    t.rotation = Eigen::Quaterniond(Eigen::AngleAxisd(.5, Eigen::Vector3d::UnitY()));
    t.scale = {2, 2, 2};
    v.add_object(object_fixture(), "Prop", t);
    check(v.object_count() == 1, "object added");
    auto zero = t;
    zero.scale.x() = 0;
    rejects([&] { v.set_object_placement(0, zero); }, "singular object rejected");
    ViewerTarget target;
    target.target.joint = 8;
    target.target.position = Eigen::Vector3d(.1, .2, .3);
    target.object = 0;
    target.begin = 0;
    target.end = 2;
    v.set_targets(layer, {target});
    auto world = v.world_targets(layer, .5);
    check(
        (world[0].position.value() - (t.translation + t.rotation * target.target.position.value()))
                .norm() < 1e-12,
        "object-relative target excludes mesh scale");
    target.target.orientation = Eigen::Quaterniond(Eigen::AngleAxisd(.3, Eigen::Vector3d::UnitZ()));
    v.set_targets(layer, {target});
    const auto before_reframe = v.world_targets(layer, .5)[0];
    v.set_target_reference(layer, 0, -1, .5);
    check(v.world_targets(layer, .5)[0].position->isApprox(*before_reframe.position),
          "world rebinding preserves position");
    check(v.world_targets(layer, .5)[0].orientation->angularDistance(*before_reframe.orientation) <
              1e-12,
          "world rebinding preserves orientation");
    v.set_target_reference(layer, 0, 0, .5);
    check(v.targets(layer)[0].target.position->isApprox(*target.target.position),
          "object rebinding roundtrip");
    rejects([&] { v.set_target_reference(layer, 0, 99, .5); }, "bad reference rejected");
    check(v.targets(layer)[0].object == 0, "bad rebinding atomic");
    t.translation.z() = 2;
    v.set_object_placement(0, t);
    check(std::abs(v.world_targets(layer, .5)[0].position->z() - world[0].position->z() - 2) <
              1e-12,
          "object movement updates target");
    auto invalid = target;
    invalid.object = 99;
    rejects([&] { v.set_targets(layer, {invalid}); }, "bad binding rejected");
    check(v.targets(layer)[0].object == 0, "failed target mutation atomic");
    target.object = -1;
    target.target.orientation.reset();
    target.target.position = joint_positions(sample(m, 0))[8] + Eigen::Vector3d(-.08, .04, .05);
    v.set_targets(layer, {target});
    IKOptions options;
    options.active_joints = {6, 7};
    options.record_trace = true;
    auto solved = v.apply_ik(layer, 0, options);
    check(v.solver_trace(layer).size() >= 2, "viewer retains solve trace");
    const auto edited_frame = v.motion(layer).frame(0);
    v.select({ViewerSelectionKind::Joint, layer, 8});
    v.preview_solver_step(layer, 0);
    check(v.selection().kind == ViewerSelectionKind::None, "trace preview clears edit handles");
    for (std::size_t j = 0; j < m.skeleton->size(); ++j)
      check(v.motion(layer).frame(0)[j].matrix().isApprox(edited_frame[j].matrix()),
            "trace preview preserves motion");
    rejects([&] { v.preview_solver_step(layer, int(v.solver_trace(layer).size())); },
            "trace step bounds checked");
    auto trace_json = encode_ik_trace(solved);
    check(trace_json["steps"].size() == solved.trace.size() &&
              trace_json["steps"].back()["final"].get<bool>(), "trace JSON final pose retained");
    v.set_time(0);
    auto actual = joint_positions(sample(v.motion(layer), 0))[8];
    check((actual - *target.target.position).norm() < .015, "IK edit reaches target");
    check(std::abs(solved.position_residuals[0] - (actual - *target.target.position).norm()) <
              1e-10,
          "solver reports applied frame residual");
    check(v.motion(layer).frame(1)[6].matrix().isApprox(m.frame(1)[6].matrix()),
          "frame edit preserves neighbors");
    v.set_targets(layer, {target});
    check(v.solver_trace(layer).empty(), "changed targets invalidate the previous solve trace");
    v.set_contacts(layer, detect_contacts(v.motion(layer), {16, 20}));
    v.set_schedule(layer, contact_schedule(detect_contacts(v.motion(layer), {16, 20})));
    auto other = v.add_motion(m, "Mapped");
    ViewerMapping map;
    map.source = layer;
    map.target = other;
    map.map = map_by_name(*m.skeleton, *m.skeleton);
    map.options.source_root = map.options.target_root = 0;
    v.set_mapping(map);
    v.apply_mapping();
    check(v.motion(other).local[6].matrix().isApprox(v.motion(layer).local[6].matrix()),
          "mapping delegates public retarget");
    ContactSchedule moving;
    moving.skeleton = m.skeleton;
    moving.start = 2;
    moving.end = 6;
    Attachment a;
    a.begin = 3;
    a.end = 5;
    a.fade_in = .4;
    a.fade_out = .2;
    a.local_target = target.target;
    Transform p0, p1;
    p1.translation.x() = 2;
    a.reference = {{2, 6}, {p0, p1}};
    moving.attachments = {a};
    auto faster = retime(moving, 2.);
    check(faster.start == 2 && faster.end == 4 && faster.attachments[0].begin == 2.5 &&
              faster.attachments[0].fade_in == .2,
          "schedule retimes bounds and fades");
    check((sample(moving.attachments[0].reference, 4).matrix() -
           sample(faster.attachments[0].reference, 3).matrix())
                  .norm() < 1e-12,
          "moving reference follows retimed clock");
    v.retime_layer(layer, 2);
    check(v.motion(layer).duration() == 1 && v.targets(layer)[0].end == 1,
          "viewer retiming preserves target timing");
    v.retime_layer(layer, .5);
    check(v.motion(layer).duration() == 2 && v.targets(layer)[0].end == 2,
          "viewer inverse retiming restores timing");
    v.set_time(.75);
    v.set_color(0, {.4f, .5f, .6f});
    v.set_skeleton_visible(1, false);
#ifdef ANIMA_TEST_GLTF
    v.save_session(out / "session.json");
    Viewer loaded;
    loaded.load_session(out / "session.json");
    check(loaded.layer_count() == 2 && loaded.object_count() == 1, "session restores scene");
    check(loaded.color(0) == v.color(0) && loaded.time() == v.time(),
          "session restores color/time");
    check(loaded.skeleton_visible(0) && !loaded.skeleton_visible(1),
          "session restores per-layer skeleton overlays");
    check(loaded.object(0).placement.matrix().isApprox(t.matrix()),
          "session restores object placement");
    check(loaded.mapping()->map.target_to_source == map.map.target_to_source,
          "session restores mapping");
    for (std::size_t f = 0; f < m.frames(); ++f)
      for (std::size_t j = 0; j < m.skeleton->size(); ++j)
        check(loaded.motion(0).frame(f)[j].matrix() == v.motion(0).frame(f)[j].matrix(),
              "session preserves edited transforms exactly");
    auto document = read_json(out / "session.json");
    for (auto &layer : document["layers"])
      layer.erase("skeleton_visible");
    write_json(out / "legacy-visibility-session.json", document);
    Viewer legacy_visibility;
    legacy_visibility.load_session(out / "legacy-visibility-session.json");
    check(legacy_visibility.skeleton_visible(0) && legacy_visibility.skeleton_visible(1),
          "Older sessions retain visible skeleton defaults");
    document = read_json(out / "session.json");
    document["layers"][0]["bindings"][0] = 42;
    write_json(out / "bad-session.json", document);
    rejects([&] { loaded.load_session(out / "bad-session.json"); },
            "invalid session binding rejected");
    check(loaded.layer_count() == 2 && loaded.time() == .75,
          "failed session load preserves working scene");
    document = read_json(out / "session.json");
    auto foreign = decode_schedule(document["layers"][0]["targets"]);
    auto foreign_joints = foreign.skeleton->joints();
    foreign_joints[0].rest.translation.x() += 1;
    foreign.skeleton = std::make_shared<const Skeleton>(foreign_joints);
    document["layers"][0]["targets"] = encode(foreign);
    write_json(out / "bad-skeleton-session.json", document);
    rejects([&] { loaded.load_session(out / "bad-skeleton-session.json"); },
            "different target skeleton rejected before restoring state");
    auto keys = to_clip(m);
    loaded.set_clip(0, keys, 30);
    ViewerCamera camera;
    camera.center = {.2f, .7f, -.4f};
    camera.yaw = 1.2f;
    camera.pitch = .4f;
    camera.distance = 3.1f;
    loaded.set_camera(camera);
    loaded.set_follow(true);
    loaded.save_session(out / "keyed-session.json");
    Viewer keyed;
    keyed.load_session(out / "keyed-session.json");
    check(keyed.camera().center == camera.center && keyed.camera().yaw == camera.yaw &&
              keyed.camera().distance == camera.distance,
          "camera survives session restoration");
    keyed.save_session(out / "keyed-restored-session.json");
    auto key_document = read_json(out / "keyed-session.json");
    auto restored_document = read_json(out / "keyed-restored-session.json");
    check(key_document["layers"][0]["keys"] == restored_document["layers"][0]["keys"],
          "authored key channels survive session round trip");
    check(restored_document["playback"]["follow"].get<bool>(),
          "follow-camera state survives session restoration");
#endif
    PlaybackState state;
    int resets = 0, updates = 0;
    PlaybackOptions playback;
    playback.loop = false;
    v.replay_controller(
        layer, 61, 1. / 30,
        [&] {
          ++resets;
          state.reset();
          return sample(m, m.start);
        },
        [&](double dt) {
          ++updates;
          return update_player(m, state, dt, playback);
        });
    check(resets == 1 && updates == 60, "controller executes reset and ordered steps");
    for (int k : {0, 50, 5, 60, 12}) {
      v.set_time(k / 30.);
      auto a = sample(v.motion(0), v.time()), b = sample(m, k / 30.);
      for (std::size_t j = 0; j < m.skeleton->size(); ++j)
        check(a.local[j].matrix().isApprox(b.local[j].matrix(), 1e-10),
              "seek uses replayed motion");
    }
    auto before = v.motion(0);
    rejects(
        [&] {
          v.replay_controller(
              layer, 2, .1, [&] { return sample(m, 0); },
              [](double) -> ControllerFrame { throw std::runtime_error("failure"); });
        },
        "controller failure propagated");
    check(v.motion(0).local.size() == before.local.size(), "failed replay preserves viewer motion");
    if (argc > 3) {
      std::vector<double> callback_times;
      v.on_frame = [&](Viewer &viewer, double) { callback_times.push_back(viewer.time()); };
      v.set_time(0);
      v.set_playing(true);
      ViewerOptions o;
      o.visible = false;
      o.frame_limit = 3;
      o.fixed_step = 1. / 30;
      o.throw_on_render_error = true;
      o.capture = out / "viewer.ppm";
      o.sequence = out / "sequence";
      v.launch(o);
      check(callback_times.size() == 3 && callback_times[0] == 0 &&
                std::abs(callback_times[1] - 1. / 30) < 1e-12 &&
                std::abs(callback_times[2] - 2. / 30) < 1e-12,
            "frame callback observes displayed playback time");
    }
    std::cout << checks << " viewer scene, IK, session, and replay checks passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
