// SPDX-License-Identifier: MPL-2.0
#include <anima/anima.h>
#include <iostream>
using namespace anima;
void require(bool x, const char *reason) {
  if (!x)
    throw std::runtime_error(reason);
}
template <class F> void rejects(F f) {
  try {
    f();
  } catch (const std::exception &) {
    return;
  }
  throw std::runtime_error("Required plug-in rejection");
}
template <class S> void exercise(const MotionPlugin &module) {
  JointT<S> child, root;
  child.name = "leaf";
  child.parent = 1;
  root.name = "root";
  SampledMotionT<S> m;
  m.skeleton = std::make_shared<const SkeletonT<S>>(std::vector<JointT<S>>{child, root});
  m.start = -.5;
  m.interval = .25;
  m.local.resize(6);
  m.events = {{"contact", -.23, -.11}};
  m.morph_weights[0] = Matrix<S>::Zero(3, 2);
  const auto out = module.apply(m, "morph");
  require(out.start == m.start && out.interval == m.interval && out.events.size() == 1 &&
              out.events[0].begin == -.23 && out.events[0].end == -.11,
          "Clock and subframe events");
  for (int f = 0; f < 3; ++f) {
    require(out.frame(f)[0].translation.x() == 0 && out.frame(f)[1].translation.x() == .25,
            "Frame-major non-topological hierarchy");
    for (int j = 0; j < 2; ++j)
      require(out.morph_weights.at(0)(f, j) == S(10 * f + j), "Morph track stride");
  }
  rejects([&] { module.apply(m, "reject"); });
  rejects([&] { module.apply(m, "invalid"); });
  require(m.frame(0)[1].translation.x() == 0 && m.morph_weights.at(0).isZero(),
          "Rejected edit preserves original");
}
int main(int argc, char **argv) {
  try {
    if (argc != 3)
      return 1;
    MotionPlugin plugin(argv[1]);
    auto retained = plugin;
    require(plugin.name() == "offset", "Plug-in descriptor");
    exercise<float>(retained);
    exercise<double>(plugin);
    rejects([&] { MotionPlugin incompatible(argv[2]); });
    rejects([&] { MotionPlugin missing("no-such-plugin"); });
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
