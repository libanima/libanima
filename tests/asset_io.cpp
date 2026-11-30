// SPDX-License-Identifier: MPL-2.0
#include "../src/sampling_grid.h"
#include <anima/asset_io.h>
#include <anima/compression.h>
#include <anima/io.h>
#include <anima/kinematics.h>
#include <anima/processing.h>
#include <iostream>
using namespace anima;
void check(bool b, const char *s) {
  if (!b)
    throw std::runtime_error(s);
}
template <class F> void rejects(F f) {
  bool rejected = false;
  try {
    f();
  } catch (const std::exception &) {
    rejected = true;
  }
  check(rejected, "Expected import rejection");
}
template <class S>
void check_budget(const std::filesystem::path &path, AssetLoadOptions options,
                  std::size_t transforms) {
  options.max_decoded_transforms = transforms;
  const auto motion = load_asset<S>(path, options).motion.motion;
  check(motion.local.size() == transforms,
        "Exact import budget returned a different transform count");
  --options.max_decoded_transforms;
  rejects([&] { load_asset<S>(path, options); });
}
template <class S>
void check_import_limits(const std::filesystem::path &assets, const std::filesystem::path &out) {
  AssetLoadOptions options;
  for (const auto &name : {"reach.bvh", "interchange/arm.amc", "interchange/arm.asf"}) {
    const auto path = assets / name;
    check_budget<S>(path, options, load_asset<S>(path, options).motion.motion.local.size());
  }
  auto native = load_asset<S>(assets / "interchange/arm.amc").motion;
  const auto path = out / (std::is_same_v<S, float> ? "budget-float.anima" : "budget-double.anima");
  using Other = std::conditional_t<std::is_same_v<S, float>, double, float>;
  native.id = "source-recording";
  native.metadata["take"] = "42";
  auto &m = native.motion;
  m.events = {{"marker", m.start + .3 * m.interval, m.start + .3 * m.interval}};
  auto &track = native.contacts.emplace();
  track.skeleton = m.skeleton;
  track.start = m.start;
  track.end = m.end();
  track.contacts.push_back({0, m.start, m.end(), Vec3<S>(1, 2, 3),
                            Quat<S>(Eigen::AngleAxis<S>(S(.73), Vec3<S>::UnitX()))});
  {
    auto exact = native;
    auto rig = m.skeleton->joints();
    rig[0].labels.push_back("pelvis");
    rig[0].rest.scale = {S(2), S(.75), S(1)};
    JointT<S> prop;
    prop.name = "held prop";
    rig.push_back(prop);
    auto skeleton = std::make_shared<const SkeletonT<S>>(rig);
    exact.motion.skeleton = skeleton;
    exact.motion.local.clear();
    exact.motion.start = 2.;
    exact.motion.events = {{"grip", 2. + .3 * m.interval, 2. + .7 * m.interval}};
    exact.motion.morph_weights[0] = Matrix<S>::Constant(m.frames(), 1, S(.36));
    for (std::size_t f = 0; f < m.frames(); ++f) {
      auto frame = m.frame(f);
      exact.motion.local.insert(exact.motion.local.end(), frame.begin(), frame.end());
      exact.motion.local.back().translation.y() += S(.011 * f);
      exact.motion.local.emplace_back();
      auto &root = exact.motion.frame(f)[0];
      root.scale = {S(1.3 + .02 * f), S(.8), S(1.1)};
    }
    exact.contacts->skeleton = skeleton;
    exact.contacts->start = 2;
    exact.contacts->end = exact.motion.end();
    exact.contacts->contacts.front().begin = 2;
    exact.contacts->contacts.front().end = exact.motion.end();
    const auto exchange =
        out / (std::is_same_v<S, float> ? "scaled-float.bvh" : "scaled-double.bvh");
    save_bvh_exchange(exchange, exact);
    AssetLoadOptions recover;
    recover.bvh_companion = true;
    const auto restored = load_asset<S>(exchange, recover).motion;
    const auto projected = load_bvh<S>(exchange);
    check(restored.motion.skeleton->joints()[0].labels == rig[0].labels &&
              restored.motion.events[0].begin == exact.motion.events[0].begin &&
              restored.contacts &&
              restored.motion.morph_weights.at(0) == exact.motion.morph_weights.at(0),
          "Companion restores authored semantics");
    for (std::size_t f = 0; f < m.frames(); ++f) {
      const auto expected = joint_positions(sample(exact.motion, 2 + f * m.interval));
      const auto received = joint_positions(sample(projected, f * m.interval));
      for (std::size_t j = 0; j < rig.size(); ++j) {
        check(restored.motion.frame(f)[j].matrix().isApprox(exact.motion.frame(f)[j].matrix()),
              "Native affine source channels round trip");
        check((expected[j] - received[j + 1]).norm() < S(2e-5),
              "Ordinary BVH preserves the sampled joint origins of a scaled forest");
      }
    }
  }
  for (bool packed : {false, true}) {
    if (packed)
      save_compressed_asset(path, native);
    else
      save_motion(path, native);
    check_budget<S>(path, options, m.local.size());
    check_budget<Other>(path, options, m.local.size());
    const auto other = load_asset<Other>(path).motion;
    check(other.id == native.id && other.metadata == native.metadata && other.contacts &&
              other.contacts->skeleton == other.motion.skeleton &&
              other.contacts->contacts.size() == 1 && other.contacts->contacts[0].orientation &&
              other.motion.events.at(0).begin == m.events[0].begin,
          "Mixed-precision native asset lost annotations");
    for (std::size_t i = 0; i < m.local.size(); ++i)
      check((other.motion.local[i].matrix().template cast<double>() -
             m.local[i].matrix().template cast<double>())
                    .norm() < .003,
            "Mixed-precision decoded transform");
    if (!packed)
      rejects([&] { load_motion<Other>(path); });
    else
      rejects([&] { load_compressed_motion<Other>(path); });
  }
  auto streaming = path;
  streaming.replace_extension(".animmap");
  save_mapped_motion(streaming, native);
  const auto player = map_motion<S>(streaming), in_memory = compress_motion(m);
  for (double fraction : {1., .25, 0., .83, .25}) {
    const double when = m.start + fraction * m.duration();
    const auto p = sample(player, when), q = sample(in_memory, when);
    for (size_t j = 0; j < p.local.size(); ++j)
      check(p.local[j].matrix().isApprox(q.local[j].matrix()), "Disk-backed random seek");
  }
  const auto mapped_asset = load_asset<Other>(streaming).motion;
  check(mapped_asset.id == native.id && mapped_asset.contacts &&
            mapped_asset.motion.events.size() == 1,
        "Mapped editable metadata");
  check_budget<Other>(streaming, options, m.local.size());
  auto changed = native;
  changed.motion.local.front().translation.x() += 1;
  save_mapped_motion(streaming, changed);
  check(sample(player, m.start).local.front().translation.isApprox(m.local.front().translation) &&
            sample(map_motion<S>(streaming), m.start)
                .local.front()
                .translation.isApprox(changed.motion.local.front().translation, S(1e-4)),
        "A playing clip keeps its generation after atomic replacement");
  rejects([&] { map_motion<S>(streaming, 1); });
  save_compressed_motion(path, compress_motion(m));
  check(load_asset<Other>(path).motion.id == path.stem().string(),
        "Legacy packed asset fallback ID");
  check(detail::clip_frame_count({0, 1}, 100000000, 1, 100000001) == 100000001,
        "Raised keyed import budget ignored");
#ifdef ANIMA_TEST_GLTF
  std::vector<JointT<S>> joints(2);
  joints[0].name = "root";
  joints[1].name = "hand";
  joints[1].parent = 0;
  CharacterT<S> character;
  character.skeleton = std::make_shared<const SkeletonT<S>>(joints);
  MotionClipT<S> clip;
  clip.skeleton = character.skeleton;
  clip.end = .375;
  AnimationChannelT<S> channel;
  channel.joint = 0;
  channel.times = {0, clip.end};
  channel.values = Matrix<S>::Zero(2, 3);
  channel.values(1, 0) = 1;
  clip.channels = {channel};
  character.clips = {clip};
  const auto glb = out / "off-grid.glb";
  save_gltf(glb, character);
  options.fps = 10;
  check_budget<S>(glb, options, 8);
  options.fps = 8;
  check_budget<S>(glb, options, 8);
#endif
}
template <class S> void keyed_archive(const std::filesystem::path &out) {
  JointT<S> root;
  root.name = "Root";
  MotionClipT<S> key;
  key.skeleton = std::make_shared<const SkeletonT<S>>(std::vector<JointT<S>>{root});
  key.name = "original take";
  key.end = .9;
  key.events = {{"mark", .205, .205}};
  AnimationChannelT<S> ch;
  ch.joint = 0;
  ch.property = ChannelProperty::Translation;
  ch.times = {0, .201, .206, .212, .9};
  ch.values = Matrix<S>::Zero(5, 3);
  ch.values(2, 0) = S(.017);
  ch.values(4, 2) = S(.7);
  key.channels = {ch};
  MotionAssetT<S> asset;
  asset.id = "archive";
  asset.motion = resample(key, 30);
  auto path = out / (sizeof(S) == 4 ? "source32.anima" : "source64.anima");
  save_motion(path, asset, key);
  const auto wide = load_asset<double>(path);
  const auto narrow = load_asset<float>(path);
  check(wide.character.clips.at(0).channels.at(0).times == ch.times &&
            narrow.character.clips.at(0).channels.at(0).times == ch.times,
        "Converting precision should retain authored clocks");
  check(std::abs(sample(wide.character.clips.at(0), .206).local[0].translation.x() - .017) < 1e-8 &&
            std::abs(sample(narrow.character.clips.at(0), .206).local[0].translation.x() - .017) <
                1e-8,
        "Subframe excursion disappeared on native readback");
  auto edited = wide;
  edited.motion.motion.frame(10)[0].translation.y() += .1;
  auto combined = character_for_export(edited.character, edited.motion, 0, true, false);
  const auto &result = combined.clips.front();
  check(std::abs(sample(result, .206).local[0].translation.x() - .017) < 1e-8 &&
            std::abs(sample(result, 10 * edited.motion.motion.interval).local[0].translation.y() -
                     .1) < 1e-8,
        "Changing one frame erased an off-grid key in the same channel");
  auto altered = read_bundle(path);
  auto corrupt = ch.values;
  corrupt(0, 0) += S(.1);
  altered.arrays.at("key_0_values") = numeric_array(corrupt);
  const auto damaged = out / "mismatched-archive.anima";
  write_bundle(damaged, altered);
  rejects([&] { load_asset<double>(damaged); });
  rejects([&] { load_asset<float>(damaged); });
}
template <class S> void authored_contact_edits(const std::filesystem::path &out) {
  JointT<S> root;
  root.name = "Foot";
  MotionClipT<S> clip;
  clip.skeleton = std::make_shared<const SkeletonT<S>>(std::vector<JointT<S>>{root});
  clip.start = 1;
  clip.end = 2.01;
  const double begin = 2.003, end = 2.008;
  clip.events = {{"stance", begin, end}};
  ImportedAssetT<S> input;
  input.selected_clip = 1;
  input.motion.motion = resample(clip, 60);
  input.character.skeleton = clip.skeleton;
  input.character.clips = {clip, clip};
  auto &track = input.motion.contacts.emplace();
  track.skeleton = clip.skeleton;
  track.start = begin;
  track.end = end;
  track.contacts.push_back({0, begin, end, Vec3<S>::UnitY(), {}});
  const auto sibling = encode(track).dump();
  input.character.clip_contact_annotations = {{0, sibling}, {1, sibling}};
  auto verify = [&](const ImportedAssetT<S> &a, const std::vector<ContactWindow> &windows) {
    check(a.character.clip_contact_annotations.at(0) == sibling,
          "Sibling take annotations changed");
    check(a.motion.contacts && a.motion.contacts->contacts.size() == windows.size(),
          "Authored contact was lost by the sampled view");
    const auto saved = Json::parse(a.character.clip_contact_annotations.at(1));
    check(saved == encode(*a.motion.contacts), "Character and motion carry different contacts");
    auto coverage = contact_windows(*a.motion.contacts);
    check(coverage.size() == windows.size(), "Contact observation windows changed");
    const auto &events = a.character.clips.at(1).events;
    check(events.size() == windows.size(), "Authored timeline lost an event");
    for (size_t k = 0; k < windows.size(); ++k) {
      const auto &c = a.motion.contacts->contacts.at(k);
      check(std::abs(c.begin - windows[k].begin) < 1e-12 &&
                std::abs(c.end - windows[k].end) < 1e-12 &&
                std::abs(coverage[k].begin - c.begin) < 1e-12 &&
                std::abs(coverage[k].end - c.end) < 1e-12 &&
                std::abs(events[k].begin - c.begin) < 1e-12 &&
                std::abs(events[k].end - c.end) < 1e-12 && c.position == Vec3<S>::UnitY(),
            "Contact anchor, observation window or event moved");
    }
  };
  const std::vector<ContactWindow> tail{{begin, end}};
  const auto frames = input.motion.motion.frames();
  const double period = frames * input.motion.motion.interval;
  verify(resample(input, 30), tail);
  verify(crop(input, 0, frames), tail);
  verify(reverse(reverse(input)), tail);
  verify(smooth(input, 1), tail);
  verify(make_loop(input, 3), tail);
  verify(repeat(input, 2), {{begin, end}, {begin + period, end + period}});
  verify(time_warp(input, TimeMap{{3, 4.01}, {1, 2.01}}, 30), {{begin + 2, end + 2}});
  auto before_contact = crop(input, 0, frames - 1);
  check(!before_contact.motion.contacts &&
            !before_contact.character.clip_contact_annotations.count(1),
        "A crop before the contact retained its character annotation");
  auto faster = retime(input, 2);
  verify(faster, {{1 + (begin - 1) / 2, 1 + (end - 1) / 2}});
  auto detached = input;
  detached.motion.contacts.reset();
  check(!reverse(detached).character.clip_contact_annotations.count(1),
        "Removed annotations returned on a subsequent edit");
  const auto selected = character_for_export(faster.character, faster.motion, 1, true, true);
  check(selected.clip_contact_annotations.size() == 1 &&
            Json::parse(selected.clip_contact_annotations.at(0)) == encode(*faster.motion.contacts),
        "Single-take export changed the selected annotation");
#ifdef ANIMA_TEST_GLTF
  const auto path =
      out / (std::is_same_v<S, float> ? "tail-contact-float.glb" : "tail-contact-double.glb");
  save_gltf(path, faster.character);
  AssetLoadOptions options;
  options.clip = 1;
  auto reopened = load_asset<S>(path, options);
  verify(reopened, {{1 + (begin - 1) / 2, 1 + (end - 1) / 2}});
#endif
}
int main(int argc, char **argv) {
  try {
    if (argc != 3)
      return 2;
    const std::filesystem::path source = argv[1], out = argv[2];
    std::filesystem::create_directories(out);
    authored_contact_edits<float>(out);
    authored_contact_edits<double>(out);
    keyed_archive<float>(out);
    keyed_archive<double>(out);
    check_import_limits<float>(source, out);
    check_import_limits<double>(source, out);
    AssetLoadOptions options;
    options.amc.fps = 30;
    auto arm = load_asset(source / "interchange/arm.amc", options);
    check(arm.motion.motion.frames() == 4 && arm.motion.motion.interval == 1. / 30, "AMC timing");
    check(arm.character.clips.size() == 1 && arm.character.skeleton == arm.motion.motion.skeleton,
          "Unified hierarchy");
    std::filesystem::copy_file(source / "interchange/arm.amc", out / "CUSTOM.AMC",
                               std::filesystem::copy_options::overwrite_existing);
    rejects([&] { load_asset(out / "CUSTOM.AMC", options); });
    options.asf_path = source / "interchange/arm.asf";
    auto uppercase = load_asset<float>(out / "CUSTOM.AMC", options);
    check(uppercase.motion.motion.frames() == 4,
          "Case-insensitive extension and companion override");
    auto rest = load_asset(source / "interchange/arm.asf");
    check(rest.motion.motion.frames() == 1 && rest.character.clips.empty(), "ASF rest pose");
    auto bvh = load_asset(source / "reach.bvh");
    check(bvh.motion.motion.frames() == 121, "BVH original samples retained");
    auto hands = load_bvh(source / "humanoid-hands.bvh");
    auto z_up = convert_coordinates(hands, Eigen::Matrix3d(up_axis_basis("z").transpose()));
    save_bvh(out / "z-up.bvh", z_up);
    AssetLoadOptions axes;
    axes.auto_bvh_up = true;
    auto automatic = load_asset(out / "z-up.bvh", axes);
    auto automatic_float = load_asset<float>(out / "z-up.bvh", axes);
    check(!automatic.warnings.empty() && automatic_float.motion.motion.frames() == hands.frames(),
          "Automatic axis conversion must report its choice and retain timing");
    auto expected_hands = joint_positions(sample(hands, .5));
    auto actual_hands = joint_positions(sample(automatic.motion.motion, .5));
    for (std::size_t j = 0; j < expected_hands.size(); ++j)
      check(expected_hands[j].isApprox(actual_hands[j], 1e-6),
            "Automatic BVH coordinate conversion");
    axes.bvh.basis = up_axis_basis("z");
    rejects([&] { load_asset(out / "z-up.bvh", axes); });
    axes.auto_bvh_up = false;
    auto manual = load_asset(out / "z-up.bvh", axes);
    check(joint_positions(sample(manual.motion.motion, .5))
              .back()
              .isApprox(actual_hands.back(), 1e-6),
          "Manual axis override differs from automatic conversion");
    auto native = bvh.motion;
    native.id = "retained";
    native.metadata["purpose"] = "roundtrip";
    save_motion(out / "sample.anima", native);
    auto loaded = load_asset(out / "sample.anima");
    check(loaded.motion.id == native.id && loaded.motion.metadata == native.metadata,
          "Native metadata retained");
    auto packed = compress_motion(native.motion);
    save_compressed_motion(out / "packed.anima", packed);
    auto decoded = load_asset(out / "packed.anima");
    check(decoded.motion.motion.frames() == native.motion.frames() && !decoded.warnings.empty(),
          "Packed edit decode");
    for (std::size_t f = 0; f < packed.frames(); ++f) {
      auto p = sample(packed, packed.start() + f * packed.interval());
      for (std::size_t j = 0; j < p.local.size(); ++j)
        check(p.local[j].matrix().isApprox(decoded.motion.motion.frame(f)[j].matrix(), 1e-10),
              "Packed sample fidelity");
    }
    options.max_decoded_transforms = 1;
    rejects([&] { load_asset(out / "packed.anima", options); });
    options = AssetLoadOptions{};
    options.clip = 1;
    rejects([&] { load_asset(source / "reach.bvh", options); });
    rejects([&] { load_asset(source / "interchange/arm.asf", options); });
#ifdef ANIMA_TEST_OBJ
    auto obj = load_asset(source / "interchange/prop.obj");
    check(obj.character.meshes.size() == 1 && obj.motion.motion.frames() == 1,
          "Unified OBJ rest asset");
#else
    rejects([&] { load_asset(source / "interchange/prop.obj"); });
#endif
#ifdef ANIMA_TEST_GLTF
    save_gltf(out / "arm.glb", arm.character);
    options = AssetLoadOptions{};
    options.fps = 30;
    auto glb = load_asset(out / "arm.glb", options);
    check(glb.motion.motion.frames() == 4, "Unified GLB animation");
    auto expected = forward_kinematics(sample(arm.motion.motion, .1));
    auto actual = forward_kinematics(sample(glb.motion.motion, .1));
    check(actual.back().isApprox(expected.back(), 1e-6), "AMC to GLB endpoint");
    options.fps = 1e12;
    rejects([&] { load_asset(out / "arm.glb", options); });
#endif
#ifdef ANIMA_TEST_USD
    save_usd(out / "arm.usda", arm.character);
    options = AssetLoadOptions{};
    options.fps = 30;
    const auto usd = load_asset(out / "arm.usda", options);
    check(usd.motion.motion.frames() == 4, "Unified USD selected animation");
    const auto usd_world = forward_kinematics(sample(usd.motion.motion, .1));
    const auto arm_world = forward_kinematics(sample(arm.motion.motion, .1));
    for (std::size_t j = 0; j < arm.character.skeleton->size(); ++j) {
      const int found = usd.character.skeleton->find_joint(arm.character.skeleton->joints()[j].name);
      check(found >= 0 && usd_world[found].isApprox(arm_world[j], 1e-5), "Shared USD loader pose");
    }
#else
    rejects([&] { load_asset(out / "arm.usda"); });
#endif
    std::cout
        << "Shared loading, native metadata, companion selection, and resource bounds passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
