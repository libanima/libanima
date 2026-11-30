// SPDX-License-Identifier: MPL-2.0
#include <anima/acclaim.h>
#include <anima/kinematics.h>
#include <anima/motion.h>
#include <fstream>
#include <iostream>
#include <sstream>
using namespace anima;
void check(bool b, const char *s) {
  if (!b)
    throw std::runtime_error(s);
}
template <class F> void rejects(F f) {
  bool bad = false;
  try {
    f();
  } catch (const std::exception &) {
    bad = true;
  }
  check(bad, "expected rejected malformed input");
}
template <class S> void run(const std::filesystem::path &dir) {
  auto rig = load_asf<S>(dir / "arm.asf");
  AmcOptions o;
  o.fps = 30;
  auto m = load_amc<S>(dir / "arm.amc", rig, o);
  check(m.frames() == 4 && m.skeleton->size() == 4, "ASF endpoints and AMC frames");
  auto p = joint_positions(sample(m, .1));
  check((p[3] - Vec3<S>(S(-.3), S(.4), S(0))).norm() < 1e-5, "analytic 90-degree endpoint");
  check(std::abs(m.interval - 1. / 30) < 1e-12 && m.start == 0, "AMC timing");
  check(rig.bones[1].limits.size() == 1, "limits retained");
  auto out = std::filesystem::current_path() /
             (std::is_same_v<S, float> ? "acclaim-export-f.amc" : "acclaim-export-d.amc");
  save_asf_amc(out, dir / "arm.asf", m, {}, 30.);
  auto copied_asf = out;
  copied_asf.replace_extension(".asf");
  auto copied = load_asf_amc<S>(copied_asf, out, {}, o);
  check(copied.frames() == m.frames() &&
            joint_positions(sample(copied, .1))[3].isApprox(p[3], S(1e-5)),
        "AMC and ASF exchange");
  auto incompatible = m;
  incompatible.local[1].scale.x() = 2;
  rejects([&] { save_asf_amc(out, dir / "arm.asf", incompatible); });
  check(load_asf_amc<S>(copied_asf, out, {}, o).frames() == m.frames(),
        "Rejected save preserves prior ASF and AMC");
  std::istringstream sparse(":DEGREES\n5\nupper 90\nlower 90\n7\nroot 1 0 0 0 0 0\n");
  auto n = read_amc<S>(sparse, rig, o);
  auto q = joint_positions(sample(n, n.end()));
  check((q[3] - Vec3<S>(S(1), S(.4), S(.3))).norm() < 1e-5,
        "axis conjugation and sparse carry forward");
  check(std::abs(n.start - 4. / 30) < 1e-12 && std::abs(n.interval - 2. / 30) < 1e-12,
        "frame numbering preserved");
  std::istringstream rad(":RADIANS\n1\nlower 1.5707963267948966\n");
  auto r = read_amc<S>(rad, rig, o);
  check((joint_positions(sample(r, 0))[3] - p[3]).norm() < 1e-5, "radians override");
  AsfOptions scaled;
  scaled.unit_scale = 2;
  scaled.basis = Eigen::AngleAxisd(std::acos(-1.) / 2, Eigen::Vector3d::UnitX()).toRotationMatrix();
  auto converted = load_asf<S>(dir / "arm.asf", scaled);
  auto cm = load_amc<S>(dir / "arm.amc", converted, o);
  check((joint_positions(sample(cm, .1))[3] - Vec3<S>(S(-.6), S(0), S(.8))).norm() < 1e-5,
        "unit/basis overrides");
  save_amc(out, converted, cm, 30.);
  check(joint_positions(sample(load_amc<S>(out, converted, o), .1))[3].isApprox(
            joint_positions(sample(cm, .1))[3], S(1e-5)),
        "Basis and units preserved on writing");
  for (auto text : {":FULLY-SPECIFIED\n1\nroot 0 0 0 0 0 0\n", ":DEGREES\n1\nunknown 1\n",
                    ":DEGREES\n1\nlower 0\n2\nlower 1\n4\nlower 2\n", ":DEGREES\n1\nlower nan\n"})
    rejects([&] {
      std::istringstream f(text);
      read_amc<S>(f, rig, o);
    });
  o.max_transforms = 1;
  rejects([&] { load_amc<S>(dir / "arm.amc", rig, o); });
  std::ifstream in(dir / "arm.asf");
  std::string text((std::istreambuf_iterator<char>(in)), {});
  auto pos = text.find("dof rx");
  text.replace(pos, 6, "dof l");
  std::istringstream with_length(text);
  auto stretching = read_asf<S>(with_length);
  std::istringstream stretch(":DEGREES\n1\nupper 0.4\n3\nupper 0.8\n4\nupper 0.9\n");
  o.max_transforms = 100;
  o.fill_missing_frames = true;
  auto length_motion = read_amc<S>(stretch, stretching, o);
  check(length_motion.frames() == 4 &&
            std::abs(length_motion.frame(1)[2].translation.y() - S(.6)) < 1e-5 &&
            std::abs(length_motion.frame(3)[2].translation.y() - S(.9)) < 1e-5,
        "Absolute length and missing-frame interpolation");
  save_amc(out, stretching, length_motion, 30.);
  check(std::abs(load_amc<S>(out, stretching, o).frame(3)[2].translation.y() - S(.9)) < 1e-5,
        "AMC length channel export");
}
int main(int argc, char **argv) {
  try {
    if (argc != 2)
      return 2;
    run<float>(argv[1]);
    run<double>(argv[1]);
    std::cout << "Acclaim analytic import checks passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
