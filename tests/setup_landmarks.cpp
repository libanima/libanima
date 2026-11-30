// SPDX-License-Identifier: MPL-2.0
#include "../examples/procedural.h"
#include <anima/anima.h>
#include <iostream>
using namespace anima;
int checks = 0;
void check(bool b, const char *m) {
  ++checks;
  if (!b)
    throw std::runtime_error(m);
}
template <class F> void rejects(F f) {
  bool b = false;
  try {
    f();
  } catch (const std::invalid_argument &) {
    b = true;
  }
  check(b, "Invalid landmark input accepted");
}
template <class S> void run() {
  using V = Vec3<S>;
  JointT<S> j;
  j.name = "mesh";
  auto sk = std::make_shared<const SkeletonT<S>>(std::vector<JointT<S>>{j});
  auto p = rest_pose(sk);
  CharacterT<S> c;
  c.skeleton = sk;
  SkinnedMeshT<S> m;
  m.mesh_node = 0;
  m.positions.resize(3, 3);
  m.positions << 0, 0, 0, 1, 0, 0, 0, 1, 0;
  m.triangles.resize(1, 3);
  m.triangles << 0, 1, 2;
  c.meshes = {m};
  auto hit = closest_surface_landmark(c, p, V(S(.2), S(.3), 1));
  check(bool(hit), "Triangle not found");
  check(hit->position.isApprox(V(S(.2), S(.3), 0), S(1e-5)), "Wrong closest point");
  check(hit->landmark.barycentric.isApprox(Eigen::Vector3d(.5, .2, .3), 1e-5),
        "Wrong barycentrics");
  auto edge = closest_surface_landmark(c, p, V(1, 1, 0));
  check(edge->position.isApprox(V(S(.5), S(.5), 0), S(1e-5)), "Outside projection failed");
  auto vertex = closest_surface_landmark(c, p, V(-1, -1, 0));
  check(vertex->position.norm() < S(1e-6), "Vertex projection failed");
  auto ray = ray_surface_landmark(c, p, V(S(.2), S(.3), 1), V(0, 0, -4));
  check(ray && std::abs(ray->distance - S(1)) < S(1e-5), "Ray normalization/hit distance failed");
  check(!ray_surface_landmark(c, p, V(S(.2), S(.3), 1), V(0, 0, 1)), "Behind-ray hit accepted");
  check(!ray_surface_landmark(c, p, V(2, 2, 1), V(0, 0, -1)), "Ray miss accepted");
  SurfaceSelectionOptions o;
  o.max_distance = .5;
  check(!closest_surface_landmark(c, p, V(0, 0, 1), o), "Distance bound ignored");
  o.max_distance = 2;
  o.influence_root = 0;
  check(bool(closest_surface_landmark(c, p, V(0, 0, 1), o)), "Rigid subtree filter failed");
  o.meshes = {1};
  rejects([&] { closest_surface_landmark(c, p, V(0, 0, 1), o); });
  rejects([&] { ray_surface_landmark(c, p, V(0, 0, 1), V::Zero().eval()); });
  auto landmark = SurfaceLandmarkT<S>(hit->landmark);
  p.local[0].translation = V(2, 3, 4);
  p.local[0].rotation = Quat<S>(Eigen::AngleAxis<S>(S(.6), V::UnitY()));
  auto point = bind_landmark(c, p, landmark);
  V expected = p.local[0].translation + p.local[0].rotation * V(S(.2), S(.3), 0);
  check(skin_point(p, point).isApprox(expected, S(1e-5)), "Selected point failed pose rebinding");
  MorphTargetT<S> morph;
  morph.positions = Matrix<S>::Zero(3, 3);
  morph.positions.col(2).setConstant(S(.4));
  c.meshes[0].morph_targets = {morph};
  c.meshes[0].morph_defaults = {S(.5)};
  auto morphed = bind_landmark(c, p, landmark);
  expected += p.local[0].rotation * V(0, 0, S(.2));
  check(skin_point(p, morphed).isApprox(expected, S(1e-5)), "Selected point lost morph");
  c.meshes[0].triangles << 0, 0, 0;
  check(!closest_surface_landmark(c, p, V::Zero().eval()), "Degenerate surface not skipped");
  std::vector<JointT<S>> js(4);
  for (int i = 0; i < 4; ++i)
    js[i].name = "joint" + std::to_string(i);
  js[1].parent = 0;
  js[1].name = "Palm";
  js[1].rest.translation = V(0, 0, S(.1));
  js[2].parent = 1;
  js[2].name = "IndexBase";
  js[2].rest.translation = V(0, 0, S(.1));
  js[3].parent = 2;
  js[3].name = "IndexTip";
  js[3].rest.translation = V(0, 0, S(.1));
  js[3].end_site = true;
  auto hp = rest_pose(std::make_shared<const SkeletonT<S>>(js));
  auto hand = setup_hand_landmarks(hp, 0);
  check(hand.palm.joint == 1 && hand.tips.at("index").joint == 3, "Named hand landmarks failed");
  check(!hand.tips.at("thumb").point, "Missing thumb invented");
  HandLandmarkHintsT<S> hints;
  hints.palm = joint_point<S>(1, V(S(.01), 0, 0));
  hand = setup_hand_landmarks(hp, 0, hints);
  check(hand.palm.source == LandmarkSource::Supplied, "Manual palm ignored");
  check(hand.tips.at("index").source == LandmarkSource::Joint,
        "Manual palm changed automatic finger");
  hints.stick_tips = true;
  hand = setup_hand_landmarks(hp, 0, hints);
  check(hand.tips.at("index").source == LandmarkSource::StickGeometry,
        "Stick surface not reported");
  auto tip = skin_point(hp, *hand.tips.at("index").point);
  check(tip.z() > S(.3), "Tip point did not reach stick surface");
  js.push_back(js[3]);
  js[4].name = "other";
  js[4].parent = 1;
  js[3].labels = {"hand.index.tip"};
  js[4].labels = js[3].labels;
  hp = rest_pose(std::make_shared<const SkeletonT<S>>(js));
  hand = setup_hand_landmarks(hp, 0);
  check(!hand.tips.at("index").point, "Ambiguous label selected");
  hints.tip_joints["index"] = 3;
  check(bool(setup_hand_landmarks(hp, 0, hints).tips.at("index").point), "Explicit tip failed");
  hints.tip_joints["invalid"] = 3;
  rejects([&] { setup_hand_landmarks(hp, 0, hints); });
  rejects([&] { stick_tip_point(hp, 1); });
}
int main() {
  try {
    run<float>();
    run<double>();
    for (const auto &kind : {"humanoid-hands", "hand"}) {
      auto motion = std::string(kind) == "hand" ? examples::hand(.2, 30)
                                                : examples::locomotion(kind, 0, .2, 30);
      auto p = rest_pose(motion.motion.skeleton);
      int wrist = p.skeleton->find_joint(std::string(kind) == "hand" ? "Wrist" : "LeftWrist");
      HandLandmarkHints hints;
      hints.stick_tips = true;
      auto hand = setup_hand_landmarks(p, wrist, hints);
      check(bool(hand.palm.point), "Supplied character palm unresolved");
      for (const auto &d : hand.tips)
        check(bool(d.second.point), "Supplied character fingertip unresolved");
    }
    std::cout << checks << " landmark setup checks passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
