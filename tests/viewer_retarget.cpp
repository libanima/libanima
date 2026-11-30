// SPDX-License-Identifier: MPL-2.0
#include "../examples/procedural.h"
#include <anima/anima.h>
#include <anima/io.h>
#include <anima/viewer.h>
#include <iostream>
using namespace anima;
void check(bool b, const char *m) {
  if (!b)
    throw std::runtime_error(m);
}
template <class F> void rejects(F f) {
  bool failed = false;
  try {
    f();
  } catch (const std::exception &) {
    failed = true;
  }
  check(failed, "Expected rejection");
}
int main(int argc, char **argv) {
  try {
    if (argc != 2)
      return 1;
    std::filesystem::path out = argv[1];
    std::filesystem::create_directories(out);
    auto ex = examples::locomotion("humanoid", .45, 1, 30);
    auto m = ex.motion;
    Viewer v;
    v.add_motion(m, "Source");
    auto joints = m.skeleton->joints();
    for (auto &j : joints)
      j.rest.translation *= 1.1;
    Character c;
    c.skeleton = std::make_shared<const Skeleton>(joints);
    auto t = v.add_retarget_target(c, "Target");
    auto suggestions = v.configure_mapping(0, t);
    check(suggestions.source_root == 0 && v.mapping()->options.source_root == 0,
          "Viewer root suggestion");
    check(std::abs(v.mapping()->options.root_scale - 1.1) < 1e-10, "Viewer chain-scale suggestion");
    auto feet = v.setup_mapping_feet(
        {c.skeleton->find_joint("LeftAnkle"), c.skeleton->find_joint("RightAnkle")});
    check(feet.complete(), "Viewer setup feet");
    auto r = v.calibrate_mapping_reference();
    check(!r.adjusted.empty(), "Viewer reference calibration");
    v.set_reference_preview(true);
    check(v.reference_preview(), "Reference preview switch");
    ContactTrack contacts;
    contacts.skeleton = m.skeleton;
    contacts.start = m.start;
    contacts.end = m.end();
    for (const auto &e : m.events) {
      Contact q;
      q.joint = m.skeleton->find_joint(e.name.find("Left") == 0 ? "LeftAnkle" : "RightAnkle");
      q.begin = e.begin;
      q.end = e.end;
      contacts.contacts.push_back(q);
    }
    v.set_contacts(0, contacts);
    auto prior = v.motion(t);
    v.show_retarget_preview(true, true);
    check(v.motion(t).frames() == prior.frames(), "Preview mutated editable motion");
    auto result = v.preview_mapping(true);
    check(result.satisfied && result.contacts_applied, "Viewer contact preview failed");
    v.apply_mapping(true);
    check(v.motion(t).frames() == m.frames() && !v.reference_preview(),
          "Viewer apply and reference mode");
    auto profile = v.mapping_profile();
    v.save_mapping_profile(out / "profile.json");
    v.load_mapping_profile(out / "profile.json", 0, t);
    check(v.mapping()->feet.size() == 2, "Viewer profile foot restore");
    v.save_session(out / "session.json");
    Viewer loaded;
    loaded.load_session(out / "session.json");
    check(loaded.mapping()->source_reference && loaded.mapping()->feet.size() == 2,
          "Session calibration restore");
    auto wrong = profile;
    auto foreign = wrong.target_reference.skeleton->joints();
    foreign[0].name = "foreign";
    wrong.target_reference.skeleton = std::make_shared<const Skeleton>(foreign);
    rejects([&] { v.set_mapping_profile(0, t, wrong); });
    check(v.mapping()->map.target_to_source == profile.map.target_to_source,
          "Bad profile mutation not atomic");
    auto bad = profile;
    bad.cleanup.ground_height = -5;
    bad.cleanup.max_root_shift = 0;
    v.set_mapping_profile(0, t, bad);
    auto failed = v.preview_mapping(true);
    check(!failed.satisfied, "Impossible ground target reported feasible");
    auto old = v.motion(t).local[0].matrix();
    rejects([&] { v.apply_mapping(true); });
    check(v.motion(t).local[0].matrix().isApprox(old), "Rejected correction mutated target");
    check(v.motion(0).local[0].matrix() == m.local[0].matrix(), "Source motion altered");
    std::cout << "Viewer mapping, calibration, contact preview, profiles, sessions, and "
                 "transactional failures passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
