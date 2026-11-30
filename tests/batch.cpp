// SPDX-License-Identifier: MPL-2.0
#include <anima/anima.h>
#include <anima/batch.h>
#include <iostream>
using namespace anima;
int checks = 0;
void check(bool b, const char *s) {
  ++checks;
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
  check(bad, "Expected rejection");
}
template <class S> void run() {
  std::vector<JointT<S>> j(2);
  j[0].name = "root";
  j[1].name = "tip";
  j[1].parent = 0;
  j[1].rest.translation = {1, 0, 0};
  SampledMotionT<S> m;
  m.skeleton = std::make_shared<const SkeletonT<S>>(j);
  m.interval = .1;
  for (int f = 0; f < 10; ++f) {
    auto p = rest_pose(m.skeleton);
    p.local[0].rotation = Quat<S>(Eigen::AngleAxis<S>(S(.1 * f), Vec3<S>::UnitY()));
    m.local.insert(m.local.end(), p.local.begin(), p.local.end());
  }
  auto compressed = compress_motion(m);
  std::vector<SamplingRequestT<S>> requests;
  for (int k = 0; k < 80; ++k) {
    SamplingRequestT<S> r;
    r.time = (k - 5) * .017;
    r.boundary = Boundary::Loop;
    if (k % 2)
      r.motion = &compressed;
    else
      r.motion = &m;
    requests.push_back(r);
  }
  auto serial = sample_batch(requests, {1, true}), parallel = sample_batch(requests, {4, true});
  check(serial.size() == requests.size(), "Batch output count");
  std::vector<PoseT<S>> poses;
  for (std::size_t i = 0; i < serial.size(); ++i) {
    poses.push_back(serial[i].pose);
    for (std::size_t j = 0; j < m.skeleton->size(); ++j)
      check((serial[i].globals[j].array() == parallel[i].globals[j].array()).all(),
            "Parallel and serial FK identical");
  }
  auto fk = forward_kinematics_batch(poses, {3, true});
  for (std::size_t i = 0; i < fk.size(); ++i)
    check((fk[i][1].array() == serial[i].globals[1].array()).all(), "Independent FK batch");
  auto only_poses = sample_batch(requests, {2, false});
  check(only_poses[0].globals.empty(), "Optional FK omitted");
  check(sample_batch<S>({}).empty(), "Empty batch");
  requests[3].motion = static_cast<const SampledMotionT<S> *>(nullptr);
  requests[5].time = std::numeric_limits<double>::infinity();
  rejects([&] { sample_batch(requests, {4, true}); });
  rejects([&] { sample_batch<S>({}, {257, true}); });
  poses[2].local.clear();
  rejects([&] { forward_kinematics_batch(poses, {3, true}); });
}
int main() {
  try {
    run<float>();
    run<double>();
    std::cout << checks << " batch checks passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
