// SPDX-License-Identifier: MPL-2.0
#include <anima/anima.h>
#include <iostream>
using namespace anima;
void check(bool ok, const char *m) {
  if (!ok)
    throw std::runtime_error(m);
}
template <class S> void run() {
  JointT<S> joint;
  joint.name = "Face";
  CharacterT<S> c;
  c.skeleton = std::make_shared<const SkeletonT<S>>(std::vector<JointT<S>>{joint});
  SkinnedMeshT<S> face;
  face.mesh_node = 0;
  face.positions.resize(3, 3);
  face.positions << 0, 0, 0, 1, 0, 0, 0, 1, 0;
  face.triangles.resize(1, 3);
  face.triangles << 0, 1, 2;
  for (int k = 0; k < 2; ++k) {
    MorphTargetT<S> target;
    target.positions = Matrix<S>::Zero(3, 3);
    target.positions(k, 2) = 1;
    face.morph_targets.push_back(target);
  }
  face.morph_defaults = {S(.1), S(0)};
  c.meshes = {face};
  FacialPoses expressions{
      {"open", {{0, {.8, 0}}}}, {"round", {{0, {.4, 0}}}}, {"blink", {{0, {0, 1}}}}};
  FacialPerformance timed(facial_neutral(c), expressions,
                          {{"open", .25, .75, .2, .2, 1, "speech"},
                           {"round", .5, 1., 0, .2, 1, "speech"},
                           {"blink", .5, .5, 0, 0, 1, "eyes"}});
  auto before = timed.sample(-1), after = timed.sample(2), overlap = timed.sample(.5);
  check(std::abs(before.at(0)[0] - .1) < 1e-6 && before == after &&
            std::abs(overlap.at(0)[0] - .7) < 1e-6 && overlap.at(0)[1] == 1,
        "Overlapping speech averages while blink remains independent");
  auto evaluation = timed.apply(rest_pose(c.skeleton), .15);
  check(std::abs(evaluation.morph_weights.at(0)[0] - .5) < 1e-6 &&
            evaluation.morph_weights.at(0)[1] == 0,
        "Smooth anticipation at half attack");
  const auto surface = deform_mesh(face, evaluation);
  check(std::abs(surface.positions(0, 2) - .5) < 1e-6, "Facial cue moves the bound mesh vertex");
  SampledMotionT<S> motion;
  motion.skeleton = c.skeleton;
  motion.start = 0;
  motion.interval = .25;
  motion.local.resize(6);
  motion.morph_weights[0] = Matrix<S>::Zero(6, 2);
  motion.morph_weights[0].col(0).setConstant(S(.2));
  motion.events = {{"speech", .13, .51}};
  motion.frame(2)[0].translation.x() = 3;
  const auto baked = timed.bake(motion);
  for (std::size_t f = 0; f < motion.frames(); ++f) {
    auto ref = timed.apply(sample(motion, f * .25), f * .25);
    check(baked.frame(f)[0].matrix() == motion.frame(f)[0].matrix() &&
              std::abs(baked.morph_weights.at(0)(f, 0) - ref.morph_weights.at(0)[0]) < 1e-6,
          "Baked expression agrees with live sampling and preserves the body");
  }
  check(std::abs(baked.morph_weights.at(0)(2, 0) - .8) < 1e-6 && baked.events[0].begin == .13 &&
            baked.events[0].end == .51,
        "Existing face animation and event track");
  bool rejected = false;
  try {
    FacialPerformance f(facial_neutral(c), expressions, {{"unknown", 0, 1}});
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  check(rejected, "Reject an unknown cue name");
}
int main() {
  try {
    run<float>();
    run<double>();
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
