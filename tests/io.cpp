// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include <anima/anima.h>
#include <anima/io.h>
#include <fstream>
#include <iostream>
using namespace anima;
int checks = 0;
void check(bool v, const char *m) {
  ++checks;
  if (!v)
    throw std::runtime_error(m);
}
template <class F> void rejects(F f, const char *m) {
  bool threw = false;
  try {
    f();
  } catch (const std::exception &) {
    threw = true;
  }
  check(threw, m);
}
template <class S> void motion_roundtrip(const std::filesystem::path &dir) {
  std::vector<JointT<S>> joints(2);
  joints[0].name = "root";
  joints[0].labels = {"root"};
  joints[1].name = "finger";
  joints[1].parent = 0;
  joints[1].rest.translation = Vec3<S>(1, 0, 0);
  MotionAssetT<S> a;
  a.id = "original";
  a.metadata = {{"license", "original test fixture"}};
  a.motion.skeleton = std::make_shared<const SkeletonT<S>>(joints);
  a.motion.interval = .2;
  a.motion.start = 3;
  a.motion.name = "finger";
  for (int f = 0; f < 3; ++f) {
    auto p = rest_pose(a.motion.skeleton);
    p.local[0].translation = Vec3<S>(S(f) * S(.1), 0, 0);
    p.local[1].rotation = rotation_exp<S>(Vec3<S>(0, 0, S(f) * S(.2)));
    a.motion.local.insert(a.motion.local.end(), p.local.begin(), p.local.end());
  }
  a.motion.events = {{"grip", 3.1, 3.3}};
  a.motion.morph_weights[1] = Matrix<S>::Constant(3, 2, S(.25));
  ContactTrackT<S> contacts;
  contacts.skeleton = a.motion.skeleton;
  contacts.start = 3;
  contacts.end = 3.4;
  contacts.contacts = {{1, 3, 3.4, Vec3<S>(1, 0, 0), Quat<S>::Identity()}};
  contacts.detection = ContactDetectionOptions{};
  a.contacts = contacts;
  const auto path = dir / (std::is_same<S, float>::value ? "float.anima" : "double.anima");
  save_motion(path, a);
  auto b = load_motion<S>(path);
  check(b.id == a.id && b.metadata == a.metadata && b.motion.frames() == 3 &&
            compatible(*a.motion.skeleton, *b.motion.skeleton),
        "native metadata and skeleton");
  for (std::size_t k = 0; k < a.motion.local.size(); ++k)
    check(a.motion.local[k].matrix() == b.motion.local[k].matrix(),
          "native exact transform round trip");
  check(b.motion.events[0].name == "grip" &&
            b.motion.morph_weights[1] == a.motion.morph_weights[1] &&
            b.contacts->contacts.size() == 1 && b.contacts->detection_valid,
        "native events morph contacts");
  const auto file_bytes = [&] {
    std::ifstream file(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(file), {});
  };
  const auto baseline = file_bytes();
  auto mismatched = a;
  joints[1].name = "ankle";
  mismatched.contacts->skeleton = std::make_shared<const SkeletonT<S>>(joints);
  rejects([&] { save_motion(path, mismatched); }, "save accepted a foreign contact skeleton");
  check(file_bytes() == baseline && load_motion<S>(path).contacts->contacts.size() == 1,
        "rejected replacement changed the saved motion");
  a.contacts->skeleton = std::make_shared<const SkeletonT<S>>(a.motion.skeleton->joints());
  save_motion(path, a);
  check(load_motion<S>(path).motion.name == a.motion.name, "compatible replacement failed");
  auto marked = a.motion;
  marked.events.push_back({"between", 3.1, 3.1});
  auto halves = split(marked, 1);
  auto disk_piece = [&](const SampledMotionT<S> &piece, const char *filename) {
    MotionAssetT<S> asset;
    asset.motion = piece;
    save_motion(dir / filename, asset);
    return load_motion<S>(dir / filename).motion;
  };
  auto left = disk_piece(halves.first, "cut-left.anima");
  auto right = disk_piece(halves.second, "cut-right.anima");
  const auto rejoined = concatenate<S>({left, right});
  check(rejoined.frames() == 3 && rejoined.events.size() == 2 &&
            rejoined.events[0].name == "grip" && rejoined.events[0].begin == 3.1 &&
            rejoined.events[0].end == 3.3 && rejoined.events[1].name == "between" &&
            rejoined.events[1].begin == 3.1 && rejoined.events[1].end == 3.1 &&
            rejoined.morph_weights.at(1) == marked.morph_weights.at(1),
        "independently saved and loaded split clips restore their original annotations");
  check(!motion_bundle(a).metadata.contains("split_events"),
        "ordinary native files need no cut metadata");
  auto donor = marked;
  donor.events = {{"tap", 3.05, 3.05}, {"land", 3.4, 3.4}};
  auto donor_halves = split(donor, 1);
  const auto edit = [](const auto &base, const auto &overlay) {
    return retime(reverse(blend(base, overlay, S(.5), EventPolicy::Merge)), 2.);
  };
  const auto disk_last = disk_piece(edit(right, donor_halves.second), "edited-last.anima");
  const auto disk_first = disk_piece(edit(left, donor_halves.first), "edited-first.anima");
  const auto joined_edit = concatenate<S>({disk_last, disk_first});
  const auto whole_edit = edit(marked, donor);
  check(joined_edit.events.size() == whole_edit.events.size(), "saved edits lost cut annotations");
  for (std::size_t i = 0; i < whole_edit.events.size(); ++i) {
    const auto &x = joined_edit.events[i], &y = whole_edit.events[i];
    const auto shift = joined_edit.start - whole_edit.start;
    check(x.name == y.name && std::abs((x.begin - y.begin) - shift) < 1e-13 &&
              std::abs((x.end - y.end) - shift) < 1e-13,
          "saved edits changed marker identity or time");
  }
  auto prefixed = concatenate<S>({a.motion, left});
  auto suffix = concatenate<S>({right, a.motion});
  auto expected = concatenate<S>({a.motion, marked, a.motion});
  auto grouped =
      concatenate<S>({disk_piece(prefixed, "prefix.anima"), disk_piece(suffix, "suffix.anima")});
  check(grouped.frames() == expected.frames() &&
            grouped.morph_weights.at(1) == expected.morph_weights.at(1) &&
            grouped.events.size() == expected.events.size(),
        "serialized groups lost cut marker");
  for (std::size_t i = 0; i < expected.events.size(); ++i)
    check(grouped.events[i].name == expected.events[i].name &&
              grouped.events[i].begin == expected.events[i].begin &&
              grouped.events[i].end == expected.events[i].end,
          "serialized groups changed authored times");
  MotionAssetT<S> piece_asset;
  piece_asset.motion = left;
  auto bad_cut = motion_bundle(piece_asset);
  bad_cut.metadata["split_events"][0]["frames"] = 0;
  rejects([&] { bundle_motion<S>(bad_cut); }, "inconsistent stored cut rejected");
  bad_cut = motion_bundle(piece_asset);
  bad_cut.metadata["split_events"][0]["source_frames"] = -1;
  rejects([&] { bundle_motion<S>(bad_cut); }, "negative source length rejected");
  piece_asset.motion = prefixed;
  bad_cut = motion_bundle(piece_asset);
  bad_cut.metadata["split_events"][0]["parts"][0]["frames"] = 1;
  rejects([&] { bundle_motion<S>(bad_cut); }, "invalid stored compound range rejected");
  bad_cut = motion_bundle(piece_asset);
  auto &published = bad_cut.metadata["split_events"][0]["parts"][0]["published_events"];
  check(!published.empty(), "expected saved event references");
  published[0] = -1;
  rejects([&] { bundle_motion<S>(bad_cut); }, "invalid published marker reference accepted");
  auto legacy = motion_bundle(piece_asset);
  for (auto &part : legacy.metadata["split_events"][0]["parts"])
    part.erase("published_events");
  auto legacy_join = concatenate<S>({bundle_motion<S>(legacy).motion, right, a.motion});
  check(legacy_join.events.size() == expected.events.size(),
        "older sequential cut file lost events");

  // Reverse an overlay with a crossing hold on each track, retime, then edit its
  // marker list after reopening it. A rounded endpoint must keep its source identity.
  auto x = a.motion;
  x.start = 0;
  x.interval = 1. / 30;
  x.morph_weights.clear();
  x.local.resize(9 * x.skeleton->size());
  x.events = {{"base_hold", .2 * x.interval, 7.8 * x.interval}};
  auto y = x;
  y.events[0].name = "donor_hold";
  auto cut_overlay = [&](const auto &m) {
    auto outer = split(m, 1);
    auto inner = split(outer.second, 2);
    return std::array<SampledMotionT<S>, 3>{inner.second, inner.first, outer.first};
  };
  auto xs = cut_overlay(x), ys = cut_overlay(y);
  auto edited_overlay = [](const auto &m, const auto &n) {
    return retime(reverse(blend(m, n, S(.4), EventPolicy::Merge)), 1.5);
  };
  auto first = disk_piece(edited_overlay(xs[0], ys[0]), "reversed-holds.anima");
  const auto donor_hold = std::find_if(first.events.begin(), first.events.end(),
                                       [](const Event &e) { return e.name == "donor_hold"; });
  check(donor_hold != first.events.end(), "missing donor hold before the manual edit");
  first.events.erase(donor_hold);
  first.events.push_back({"new", first.start, first.start});
  auto middle = edited_overlay(xs[1], ys[1]);
  auto last = edited_overlay(xs[2], ys[2]);
  auto restored_edits = concatenate<S>({concatenate<S>({first, middle}), last});
  const auto whole = edited_overlay(x, y);
  check(restored_edits.events.size() == 3, "manual change fragmented a neighboring hold");
  for (const auto &e : restored_edits.events) {
    const double start = e.begin - restored_edits.start;
    if (e.name == "base_hold")
      check(std::abs(start - whole.events[0].begin) < 1e-13 &&
                std::abs(e.end - restored_edits.start - whole.events[0].end) < 1e-13,
            "untouched crossing hold changed after a manual edit");
    else if (e.name == "donor_hold")
      check(e.begin > first.end(), "deleted visible fragment of donor hold was restored");
    else
      check(e.name == "new" && start == 0, "manually inserted marker changed");
  }
  auto constraints = contact_constraints(contacts);
  JointLimit limit;
  limit.joint = 1;
  limit.max_swing = .8;
  constraints.limits = {limit};
  auto back = decode_constraints<S>(encode(constraints));
  check(back.targets.size() == 1 && back.limits[0].max_swing == .8, "constraint JSON round trip");
  auto schedule = contact_schedule(constraints);
  schedule.attachments[0].reference.times = {3, 3.4};
  TransformT<S> t;
  t.translation = Vec3<S>(2, 0, 0);
  schedule.attachments[0].reference.transforms.push_back(t);
  schedule.attachments[0].transition = ContactTransition::PreserveContact;
  auto restored = decode_schedule<S>(encode(schedule));
  check(restored.attachments[0].transition == ContactTransition::PreserveContact,
        "contact transition policy roundtrip");
  auto legacy_schedule = encode(schedule);
  legacy_schedule["attachments"][0].erase("transition");
  check(decode_schedule<S>(legacy_schedule).attachments[0].transition ==
            ContactTransition::FadeInside,
        "old schedules retain their original fade behavior");
  check(restored.attachments[0].reference.transforms[1].translation.x() == 2,
        "moving frame JSON round trip");
  auto norm = fit_normalization(Matrix<S>(Matrix<S>::Identity(3, 3)));
  auto decoded = decode_normalization<S>(encode(norm));
  check(decoded.mean == norm.mean && decoded.scale == norm.scale && decoded.weights == norm.weights,
        "normalization JSON round trip");
  auto malformed = motion_bundle(a);
  malformed.metadata["convention"]["up"] = "+Z";
  rejects([&] { bundle_motion<S>(malformed); }, "convention mismatch rejected");
  malformed = motion_bundle(a);
  malformed.arrays["local"].shape[2] = 9;
  rejects([&] { bundle_motion<S>(malformed); }, "array layout mismatch rejected");
}
int main(int argc, char **argv) {
  try {
    if (argc < 3)
      throw std::runtime_error("output and fixture directories required");
    const std::filesystem::path dir = argv[1], fixtures = argv[2];
    std::filesystem::create_directories(dir);
    const auto animation = dir / "capture.apng";
    Image red{1, 1, {255, 0, 0, 255}};
    save_apng(animation, 2, 1, 30, [&](std::size_t) { return red; });
    auto contents = [&]() {
      std::ifstream stream(animation, std::ios::binary);
      return std::string(std::istreambuf_iterator<char>(stream), {});
    };
    const auto previous = contents();
    rejects(
        [&] {
          save_apng(animation, 3, 1, 30, [&](std::size_t i) {
            if (i == 1)
              throw std::runtime_error("frame source unavailable");
            return red;
          });
        },
        "APNG propagates a producer failure");
    check(previous.size() > 100 && contents() == previous,
          "A failed frame leaves the prior APNG byte-identical");
    const auto a = numeric_array<double>({1.25, -2, 3, 4, 5, 6}, {2, 3});
    write_npy(dir / "values.npy", a);
    auto b = read_npy(dir / "values.npy");
    check(a.bytes == b.bytes && a.shape == b.shape && a.type == b.type, "NPY round trip");
    for (bool compress : {false, true}) {
      write_npz(dir / (compress ? "compressed.npz" : "stored.npz"),
                {{"values", a},
                 {"empty", numeric_array<std::int32_t>({}, {0, 3})},
                 {"scalar", numeric_array<std::int64_t>({42}, {})}},
                compress);
      auto r = read_npz(dir / (compress ? "compressed.npz" : "stored.npz"));
      check(r.size() == 3 && r.at("values").bytes == a.bytes && r.at("empty").elements() == 0 &&
                array_values<std::int64_t>(r.at("scalar"))[0] == 42,
            "NPZ compressed/stored scalar empty round trip");
    }
    NumericArray boolean;
    boolean.type = ArrayType::Bool;
    boolean.shape = {3};
    boolean.bytes = {0, 1, 0};
    write_npy(dir / "bool.npy", boolean);
    check(read_npy(dir / "bool.npy").bytes == boolean.bytes, "bool round trip");
    rejects([&] { array_values<float>(a); }, "dtype mismatch rejected");
    auto invalid = a;
    invalid.shape = {100, 3};
    rejects([&] { write_npy(dir / "bad.npy", invalid); }, "shape mismatch rejected");
    rejects([&] { read_npy(dir / "values.npy", {16, 10}); }, "read size budget enforced");
    CsvTable csv;
    csv.columns = {"time, seconds", "joint \"x\""};
    csv.values.resize(2, 2);
    csv.values << .1, 1.23456789012345, .2, -3;
    write_csv(dir / "values.csv", csv);
    auto read = read_csv(dir / "values.csv");
    check(read.columns == csv.columns && read.values == csv.values,
          "quoted CSV precision round trip");
    {
      std::ofstream f(dir / "bad.csv");
      f << "x\nno-number\n";
    }
    rejects([&] { read_csv(dir / "bad.csv"); }, "nonnumeric CSV rejected");
    DatasetManifest m;
    m.name = "test";
    m.entries = {
        {"a", "train", "a.bvh", "rig.json", "contacts.json", "mesh.glb", {{"action", "walk"}}}};
    write_json(dir / "manifest.json", encode(m));
    auto manifest = decode_manifest(read_json(dir / "manifest.json"));
    check(manifest.entries[0].metadata == m.entries[0].metadata &&
              resolve_paths(manifest, dir).entries[0].motion == dir / "a.bvh",
          "manifest and explicit relative path resolution");
    SkeletonMap map;
    map.target_to_source = {1, -1, 0};
    check(decode_skeleton_map(encode(map)).target_to_source == map.target_to_source,
          "skeleton map JSON");
    std::vector<RecordedInput> inputs = {{.1, {{{"speed", 2}}}}, {0, {}}};
    auto replay = decode_recorded_inputs(encode(inputs));
    check(replay[0].dt == .1 && replay[0].input.parameters.at("speed") == 2,
          "recorded controller input JSON");
    auto wrong = encode(map);
    wrong["version"] = 2;
    rejects([&] { decode_skeleton_map(wrong); }, "unknown version rejected");
    Json inf = std::numeric_limits<double>::infinity();
    rejects([&] { write_json(dir / "nonfinite.json", inf); }, "nonfinite JSON rejected");
    motion_roundtrip<float>(dir);
    motion_roundtrip<double>(dir);
    if (std::filesystem::exists(fixtures / "big_fortran.npy")) {
      auto f = read_npy(fixtures / "big_fortran.npy");
      check(f.shape == std::vector<std::size_t>({2, 3}) &&
                array_values<double>(f) == std::vector<double>({1, 2, 3, 4, 5, 6}),
            "external big endian Fortran layout");
      auto archive = read_npz(fixtures / "numpy.npz");
      check(array_values<double>(archive.at("big_fortran")) ==
                std::vector<double>({1, 2, 3, 4, 5, 6}),
            "external ZIP64 local header and deflate");
      rejects([&] { read_npz(fixtures / "corrupt.npz"); }, "corrupt CRC rejected");
      rejects([&] { read_npy(fixtures / "object.npy"); }, "object arrays rejected");
    }
    std::cout << checks << " IO checks passed\n";
  } catch (const std::exception &e) {
    std::cerr << "After " << checks << " checks: " << e.what() << '\n';
    return 1;
  }
}
