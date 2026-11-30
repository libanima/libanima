// SPDX-License-Identifier: MPL-2.0
#include <anima/anima.h>
#include <iostream>
using namespace anima;
namespace {
void require(bool value, const char *message) {
  if (!value)
    throw std::runtime_error(message);
}
template <class S> void run() {
  std::vector<JointT<S>> joints(4);
  for (int j = 0; j < 4; ++j) {
    joints[j].name = std::to_string(j);
    joints[j].parent = j - 1;
  }
  joints[0].rest.translation = {0, 1, 0};
  joints[0].rest.scale = {S(-1.2), S(.8), S(.9)};
  joints[1].rest.translation = {S(.15), 0, 0};
  joints[2].rest.translation = {0, S(-.5), S(.12)};
  joints[3].rest.translation = {0, S(-.5), S(-.12)};
  SampledMotionT<S> motion;
  motion.skeleton = std::make_shared<const SkeletonT<S>>(joints);
  motion.interval = .1;
  for (int f = 0; f < 9; ++f) {
    auto pose = rest_pose(motion.skeleton);
    pose.local[0].translation.x() += S(.02 * std::sin(f * .5));
    pose.local[0].scale.y() += S(.04 * std::sin(f * .6));
    motion.local.insert(motion.local.end(), pose.local.begin(), pose.local.end());
  }
  motion.events = {{"plant", .1, .7}};
  FootLimbT<S> foot;
  foot.chain = {1, 2, 3};
  foot.heel = {0, 0, S(-.05)};
  foot.toe = {0, 0, S(.15)};
  ContactTrackT<S> contacts;
  contacts.skeleton = motion.skeleton;
  contacts.end = motion.end();
  contacts.contacts = {{3, 0, motion.end(), {}, {}}};
  const auto anchors = footplants(motion, {foot}, contacts);
  require(std::abs((*anchors[0].toe - *anchors[0].heel).norm() - S(.18)) < S(1e-6),
          "Observed sole length lost affine scale");
  FootskateOptions options;
  options.position_tolerance = 3e-5;
  auto fixed = cleanup_footskate(motion, {foot}, anchors, options);
  require(fixed.method == FootskateMethod::WholeBody && fixed.satisfied,
          "Automatic scaled foot cleanup failed");
  for (std::size_t f = 0; f < motion.frames(); ++f) {
    const auto pose = sample(fixed.motion, f * motion.interval);
    for (std::size_t j = 0; j < 4; ++j) {
      require(pose.local[j].scale == motion.frame(f)[j].scale, "Cleanup changed scale channel");
      if (j)
        require(pose.local[j].translation == motion.frame(f)[j].translation,
                "Cleanup changed bone offset");
    }
    require((skin_point(pose, joint_point<S>(3, foot.heel)) - *anchors[0].heel).norm() <= S(3e-5),
            "Scaled heel anchor missed");
    require(fixed.reports[f].root_shift.norm() <= S(options.max_root_shift + 3e-5),
            "Root shift bound lost");
  }
  options.method = FootskateMethod::Analytic;
  bool rejected = false;
  try {
    (void)cleanup_footskate(motion, {foot}, anchors, options);
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  require(rejected, "Explicit analytic request silently changed method");
  options.method = FootskateMethod::WholeBody;
  options.temporal.fixed_frames = {0, 0};
  rejected = false;
  try {
    (void)cleanup_footskate(motion, {foot}, anchors, options);
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  require(rejected, "Duplicate fixed frames accepted");
  options.temporal.fixed_frames.clear();
  Matrix<S> vertices(4, 3);
  vertices << -3, 0, -3, 3, 0, -3, 3, 0, 3, -3, 0, 3;
  Eigen::Matrix<int, Eigen::Dynamic, 3, Eigen::RowMajor> faces(2, 3);
  faces << 0, 2, 1, 0, 3, 2;
  auto terrain =
      terrain_footplants(motion, {foot}, contacts, CollisionSurfaceT<S>(vertices, faces));
  require(terrain.plants.size() == 1 && !terrain.plants[0].orientation,
          "Scaled terrain used a rigid orientation target");
  require(std::abs((*terrain.plants[0].toe - *terrain.plants[0].heel).norm() - S(.18)) < S(1e-6),
          "Scaled terrain changed observed sole length");
  options.max_root_shift = .4;
  require(cleanup_footskate(motion, {foot}, terrain.plants, options).satisfied,
          "Scaled terrain anchors failed numerical cleanup");
  options.method = FootskateMethod::WholeBody;
  options.temporal.solver.variables = PoseVariables{{}, {}};
  require(!cleanup_footskate(motion, {foot}, anchors, options).satisfied,
          "Locked scaled feet reported success");
  // Zero axes are valid inputs to the numerical solver; impossible anchors
  // must be reported, not hidden by dropping the constraint.
  for (auto &t : motion.local)
    t.scale.setZero();
  require(!cleanup_footskate(motion, {foot}, anchors, options).satisfied,
          "Collapsed foot reported feasible separated anchors");
}
} // namespace
int main() {
  try {
    run<float>();
    run<double>();
    std::cout << "Scaled foot contact checks passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
