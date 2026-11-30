// SPDX-License-Identifier: MPL-2.0
#include <anima/kinematics.h>
#include <anima/motion_input.h>
#ifdef ANIMA_TEST_IO
#include <anima/motion_input_io.h>
#endif
#include <iostream>
#include <limits>
using namespace anima;
namespace {
int checks = 0;
void check(bool v, const char *m) {
  ++checks;
  if (!v)
    throw std::runtime_error(m);
}
template <class F> void rejects(F f) {
  bool threw = false;
  try {
    f();
  } catch (const std::exception &) {
    threw = true;
  }
  check(threw, "Expected rejected input");
}
template <class S> void run() {
  std::vector<JointT<S>> j(3);
  j[0].name = "tip";
  j[0].parent = 2;
  j[0].rest.translation = Vec3<S>(0, 2, 0);
  j[1].name = "root";
  j[2].name = "arm";
  j[2].parent = 1;
  j[2].rest.translation = Vec3<S>(1, 0, 0);
  const auto rig = std::make_shared<const SkeletonT<S>>(j);
  JointTrackLayoutT<S> l;
  l.joints = {"arm", "tip", "root"};
  l.start = 2;
  l.interval = .1;
  l.unit_scale = 1;
  Matrix<S> q(3, 12), t(3, 9);
  for (int f = 0; f < 3; ++f)
    for (int k = 0; k < 3; ++k) {
      Quat<S> r(Eigen::AngleAxis<S>(S(.15 * (f + 1) * (k + 1)), Vec3<S>::UnitZ()));
      q.template block<1, 4>(f, 4 * k) << r.w(), r.x(), r.y(), r.z();
      t.template block<1, 3>(f, 3 * k) =
          rig->joints()[rig->find_joint(l.joints[k])].rest.translation.transpose();
      if (k == 2)
        t(f, 3 * k) = S(f * .2);
    }
  const auto original =
      motion_from_rotations(rig, q, l, QuaternionOrder::WXYZ, RotationSpace::Local, t);
  check(original.start == 2 && original.interval == .1 && original.frames() == 3,
        "Time grid preserved");
  const S eps = S(2e-5);
  Matrix<S> world = q;
  for (int f = 0; f < 3; ++f) {
    const auto r = forward_rotations(sample(original, original.start + f * original.interval));
    for (int k = 0; k < 3; ++k)
      world.template block<1, 4>(f, 4 * k) = r[rig->find_joint(l.joints[k])].coeffs().transpose();
  }
  const auto from_world =
      motion_from_rotations(rig, world, l, QuaternionOrder::XYZW, RotationSpace::World, t);
  for (int f = 0; f < 3; ++f)
    for (int k = 0; k < 3; ++k)
      check(original.frame(f)[k].matrix().isApprox(from_world.frame(f)[k].matrix(), eps),
            "World/local reconstruction independent of storage order");
  Matrix<S> scales(3, 9);
  for (int f = 0; f < 3; ++f)
    for (int k = 0; k < 3; ++k)
      scales.template block<1, 3>(f, 3 * k) << S(1 + .1 * f), S(-1 - .2 * k), S(.8);
  const auto scaled =
      motion_from_rotations(rig, q, l, QuaternionOrder::WXYZ, RotationSpace::Local, t, scales);
  const auto scaled_world =
      motion_from_rotations(rig, world, l, QuaternionOrder::XYZW, RotationSpace::World, t, scales);
  for (int f = 0; f < 3; ++f)
    for (int k = 0; k < 3; ++k) {
      const int index = rig->find_joint(l.joints[k]);
      auto expected = original.frame(f)[index];
      expected.scale = scales.template block<1, 3>(f, 3 * k).transpose();
      check(scaled.frame(f)[index].matrix().isApprox(expected.matrix(), eps),
            "Animated signed scales follow named joints");
      check(scaled_world.frame(f)[index].matrix().isApprox(expected.matrix(), eps),
            "World rotation channels are independent of scale");
    }
  auto zero_scale = scales;
  zero_scale(1, 0) = 0;
  const auto collapsed =
      motion_from_rotations(rig, q, l, QuaternionOrder::WXYZ, RotationSpace::Local, t, zero_scale);
  check(collapsed.frame(1)[2].scale.x() == 0, "Zero scale retained without conversion");
  auto invalid_scale = scales;
  invalid_scale(0, 0) = std::numeric_limits<S>::infinity();
  rejects([&] {
    motion_from_rotations(rig, q, l, QuaternionOrder::WXYZ, RotationSpace::Local, t, invalid_scale);
  });
  invalid_scale = scales.topRows(2);
  rejects([&] {
    motion_from_rotations(rig, q, l, QuaternionOrder::WXYZ, RotationSpace::Local, t, invalid_scale);
  });
  l.basis << 1, 0, 0, 0, 0, 1, 0, 1, 0;
  l.unit_scale = S(.01);
  const auto converted_scale =
      motion_from_rotations(rig, q, l, QuaternionOrder::WXYZ, RotationSpace::Local, t, scales);
  for (int f = 0; f < 3; ++f) {
    auto before = forward_kinematics(sample(scaled, scaled.start + f * scaled.interval));
    auto after = forward_kinematics(sample(converted_scale, scaled.start + f * scaled.interval));
    for (int j = 0; j < 3; ++j) {
      Mat4<S> expected = Mat4<S>::Identity();
      expected.template block<3, 3>(0, 0) =
          l.basis * before[j].template block<3, 3>(0, 0) * l.basis.transpose();
      expected.template block<3, 1>(0, 3) =
          l.unit_scale * l.basis * before[j].template block<3, 1>(0, 3);
      check(after[j].isApprox(expected, eps), "Scale conversion preserves affine FK");
    }
  }
  rejects([&] {
    motion_from_rotations(rig, q, l, QuaternionOrder::WXYZ, RotationSpace::Local, t, zero_scale);
  });
  auto sheared_layout = l;
  sheared_layout.basis = Eigen::AngleAxis<S>(S(.3), Vec3<S>::UnitZ()).toRotationMatrix();
  rejects([&] {
    motion_from_rotations(rig, q, sheared_layout, QuaternionOrder::WXYZ, RotationSpace::Local, t,
                          scales);
  });
  const auto converted =
      motion_from_rotations(rig, q, l, QuaternionOrder::WXYZ, RotationSpace::Local, t);
  Matrix<S> positions(3, 9);
  for (int f = 0; f < 3; ++f) {
    const auto a = joint_positions(sample(original, original.start + f * original.interval));
    const auto b = joint_positions(sample(converted, converted.start + f * converted.interval));
    for (int k = 0; k < 3; ++k) {
      const auto index = rig->find_joint(l.joints[k]);
      positions.template block<1, 3>(f, 3 * k) = a[index].transpose();
      check((b[index] - l.unit_scale * l.basis * a[index]).norm() < eps,
            "Reflected basis and units preserve FK");
    }
  }
  Matrix<S> confidence = Matrix<S>::Ones(3, 3);
  confidence(1, 1) = 0;
  positions(1, 3) = std::numeric_limits<S>::quiet_NaN();
  const auto obs = observations_from_positions(rig, positions, l, confidence);
  check(compatible(*converted.skeleton, *obs.skeleton), "Skeleton conversion shared by both paths");
  auto fit = fit_motion(converted, obs);
  check(fit.after.skipped_count == 1 && fit.after.position_rms < eps,
        "Masked NaN skipped; matching motion remains fit");
  auto bad = l;
  bad.joints[1] = "arm";
  rejects([&] { motion_from_rotations(rig, q, bad, QuaternionOrder::WXYZ, RotationSpace::Local); });
  bad = l;
  bad.joints[1] = "missing";
  rejects([&] { observations_from_positions(rig, positions, bad, confidence); });
  bad = l;
  bad.unit_scale = 0;
  rejects([&] { observations_from_positions(rig, positions, bad, confidence); });
  bad = l;
  bad.interval = 0;
  rejects([&] { observations_from_positions(rig, positions, bad, confidence); });
  bad = l;
  bad.basis(0, 0) = 2;
  rejects([&] { motion_from_rotations(rig, q, bad, QuaternionOrder::WXYZ, RotationSpace::Local); });
  auto invalid = q;
  invalid(0, 0) = 2;
  rejects(
      [&] { motion_from_rotations(rig, invalid, l, QuaternionOrder::WXYZ, RotationSpace::Local); });
  rejects([&] { observations_from_positions(rig, positions, l); });
  auto c = confidence;
  c(0, 0) = -1;
  rejects([&] { observations_from_positions(rig, positions, l, c); });
  c = confidence;
  c(0, 0) = S(1.1);
  rejects([&] { observations_from_positions(rig, positions, l, c); });
  Matrix<S> empty(3, 0);
  rejects([&] { observations_from_positions(rig, positions, l, empty); });
  rejects([&] {
    motion_from_rotations(rig, q, l, QuaternionOrder::WXYZ, RotationSpace::Local, empty);
  });
  auto initial = converted;
  initial.start = 0;
  rejects([&] { fit_motion(initial, obs); });
  bad = l;
  bad.joints = {"arm"};
  Matrix<S> one = q.leftCols(4);
  rejects(
      [&] { motion_from_rotations(rig, one, bad, QuaternionOrder::WXYZ, RotationSpace::Local); });
  const auto partial = motion_from_rotations(rig, one, bad, QuaternionOrder::WXYZ,
                                             RotationSpace::Local, Matrix<S>{}, true);
  check(partial.frames() == 3, "Explicit reference-joint policy supported");
  // Endpoint twist changes no observed origin; retain supplied twist, do not refit it.
  const auto twist = Quat<S>(Eigen::AngleAxis<S>(S(.7), Vec3<S>::UnitY()));
  q.template block<1, 4>(0, 4) << twist.w(), twist.x(), twist.y(), twist.z();
  l.basis = Mat3<S>::Identity();
  l.unit_scale = 1;
  const auto twisted =
      motion_from_rotations(rig, q, l, QuaternionOrder::WXYZ, RotationSpace::Local, t);
  check(std::abs(twisted.frame(0)[0].rotation.dot(twist)) > S(1) - eps,
        "Supplied endpoint twist preserved");
}
#ifdef ANIMA_TEST_IO
void files(const std::filesystem::path &dir) {
  std::filesystem::create_directories(dir);
  std::vector<Joint> j(1);
  j[0].name = "root";
  auto rig = std::make_shared<const Skeleton>(j);
  Json meta = {{"format", "libanima.motion-input"},
               {"version", 1},
               {"kind", "rotations"},
               {"skeleton", encode(*rig)},
               {"joints", {"root"}},
               {"start", 1.},
               {"interval", .1},
               {"unit_scale", .01},
               {"basis", {1, 0, 0, 0, 0, 1, 0, -1, 0}},
               {"quaternion_order", "xyzw"},
               {"rotation_space", "local"},
               {"rotations", {{"path", "tracks.npz"}, {"key", "r"}}},
               {"local_translations", {{"path", "tracks.npz"}, {"key", "t"}}}};
  write_npz(
      dir / "tracks.npz",
      {{"r", numeric_array<float>({0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1}, {3, 1, 4})},
       {"t", numeric_array<float>({100, 200, 300, 200, 200, 300, 300, 200, 300}, {3, 1, 3})}});
  write_json(dir / "input.json", meta);
  auto m = read_rotation_tracks(dir / "input.json");
  check((m.frame(0)[0].translation - Vec3<double>(1, 3, -2)).norm() < 1e-10,
        "File import units and source Z up");
  check(motion_input_files(dir / "input.json").size() == 3, "Resource paths retained");
  meta["local_scales"] = {{"path", "scales.npy"}};
  write_npy(dir / "scales.npy", numeric_array<double>({2, 3, 4, 3, 4, 5, 4, 5, 6}, {3, 1, 3}));
  write_json(dir / "input.json", meta);
  m = read_rotation_tracks(dir / "input.json");
  check((m.frame(0)[0].scale - Vec3<double>(2, 4, 3)).norm() < 1e-10,
        "Scale factors permute with axes without length-unit multiplication");
  const auto sources = motion_input_files(dir / "input.json");
  check(std::find(sources.begin(), sources.end(), dir / "scales.npy") != sources.end(),
        "Scale resource is protected as input");
  rejects([&] { read_position_tracks(dir / "input.json"); });
  auto bad = meta;
  bad["version"] = 1.0;
  write_json(dir / "bad.json", bad);
  rejects([&] { read_rotation_tracks(dir / "bad.json"); });
  bad = meta;
  bad["rotations"]["key"] = "absent";
  write_json(dir / "bad.json", bad);
  rejects([&] { read_rotation_tracks(dir / "bad.json"); });
  bad = meta;
  bad.erase("unit_scale");
  write_json(dir / "bad.json", bad);
  rejects([&] { read_rotation_tracks(dir / "bad.json"); });
  meta.erase("rotations");
  meta.erase("local_translations");
  meta.erase("quaternion_order");
  meta.erase("rotation_space");
  meta["kind"] = "positions";
  meta["positions"] = {{"path", "p.npy"}};
  meta["confidence"] = {{"path", "c.npy"}};
  auto p = numeric_array<double>(
      {100, 200, 300, std::numeric_limits<double>::quiet_NaN(), 0, 0, 300, 200, 300}, {3, 3});
  write_npy(dir / "p.npy", p);
  write_npy(dir / "c.npy", numeric_array<double>({1, 0, 1}, {3, 1}));
  write_json(dir / "position.json", meta);
  rejects([&] { read_position_tracks(dir / "position.json"); });
  meta.erase("local_scales");
  write_json(dir / "position.json", meta);
  auto obs = read_position_tracks(dir / "position.json");
  check(obs.frames == 3 && obs.observations.positions[1].confidence == 0,
        "File missing sample explicit");
  auto fit = fit_motion(obs);
  check(fit.after.skipped_count == 1, "Fit accepts missing file sample");
  CsvTable table;
  table.columns = {"z", "x", "y"};
  table.values.resize(3, 3);
  table.values << 300, 100, 200, 300, 200, 200, 300, 300, 200;
  write_csv(dir / "p.csv", table);
  meta.erase("confidence");
  meta["positions"] = {{"path", "p.csv"}, {"columns", {"x", "y", "z"}}};
  write_json(dir / "csv.json", meta);
  auto csv = read_position_tracks(dir / "csv.json");
  check((csv.observations.positions[0].position - Vec3<double>(1, 3, -2)).norm() < 1e-10,
        "CSV columns selected explicitly");
  meta["positions"]["columns"] = {"x", "x", "z"};
  write_json(dir / "bad.json", meta);
  rejects([&] { read_position_tracks(dir / "bad.json"); });
}
#endif
} // namespace
int main(int argc, char **argv) {
  try {
    run<float>();
    run<double>();
#ifdef ANIMA_TEST_IO
    files(argc > 1 ? argv[1] : "motion-input-test");
#endif
    std::cout << checks << " motion input checks passed\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
