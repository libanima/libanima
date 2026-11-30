// SPDX-License-Identifier: MPL-2.0
#include <anima/anima.h>
#include <iostream>
using namespace anima;
void require(bool x, const char *message) {
  if (!x)
    throw std::runtime_error(message);
}
template <class F> void rejects(F f) {
  bool threw = false;
  try {
    f();
  } catch (const std::exception &) {
    threw = true;
  }
  require(threw, "Expected invalid request rejection");
}
template <class S> void check() {
  std::vector<JointT<S>> joints(4);
  for (int j = 0; j < 4; ++j)
    joints[j].name = std::to_string(j);
  joints[1].parent = 0;
  joints[1].rest.translation = {1, 0, 0};
  joints[2].parent = 1;
  joints[2].rest.translation = {1, 0, 0};
  joints[3].rest.translation = {3, 0, 0};
  auto skeleton = std::make_shared<const SkeletonT<S>>(joints);
  auto p = rest_pose(skeleton);
  p.local[0].rotation = rotation_exp<S>({S(.1), S(.2), S(.3)});
  PoseVariables vars{{1, 0}, {0, 1, 3}};
  auto jac = whole_body_jacobian(p, 2, vars, Vec3<S>(.1, .2, .3)).topRows(3).eval();
  const S h = std::is_same_v<S, float> ? S(.001) : S(.000001);
  for (int k = 0; k < jac.cols(); ++k) {
    Eigen::Matrix<S, Eigen::Dynamic, 1> d = Eigen::Matrix<S, Eigen::Dynamic, 1>::Zero(jac.cols());
    d[k] = h;
    auto a = apply_pose_increment(p, vars, d);
    d[k] = -h;
    auto b = apply_pose_increment(p, vars, d);
    Vec3<S> numerical = (skin_point(a, joint_point<S>(2, {.1, .2, .3})) -
                         skin_point(b, joint_point<S>(2, {.1, .2, .3}))) /
                        (2 * h);
    require((numerical - jac.col(k)).norm() < (std::is_same_v<S, float> ? 4e-4 : 2e-8),
            "Whole-body analytic derivative");
  }
  p = rest_pose(skeleton);
  IKPriorityT<S> level;
  level.targets.push_back({2, Vec3<S>(3, 1, 0)});
  WholeBodyOptions options;
  options.variables = PoseVariables{{0, 1}, {0}};
  auto moved = solve_whole_body(p, std::vector<IKPriorityT<S>>{level}, options);
  require(moved.status == SolverStatus::Converged, "Joint root/body reach");
  require(moved.pose.local[0].translation.norm() > .1, "Root participated");
  require(moved.pose.local[1].translation == p.local[1].translation, "Bone length preserved");
  require(p.local[0].translation.isZero(), "Input preserved");
  options.variables = PoseVariables{{}, {0}};
  level.targets[0].position = Vec3<S>(2.2, 0, 0);
  auto translated = solve_whole_body(p, std::vector<IKPriorityT<S>>{level}, options);
  require(translated.status == SolverStatus::Converged, "Translation-only solve");
  require(angular_distance(translated.pose.local[0].rotation, p.local[0].rotation) == 0,
          "Locked rotations");
  options.translation_bounds = {{0, {-0.05, -0.05, -0.05}, {0.05, 0.05, 0.05}}};
  auto bounded = solve_whole_body(p, std::vector<IKPriorityT<S>>{level}, options);
  require(bounded.status != SolverStatus::Converged &&
              bounded.pose.local[0].translation.x() <= S(.050001),
          "Translation bound and nonconvergence");
  options.translation_bounds.clear();
  options.variables = PoseVariables{{}, {0, 3}};
  IKPriorityT<S> attached;
  attached.relationships.push_back({joint_point<S>(2), joint_point<S>(3), Vec3<S>::Zero(), S(1)});
  IKPriorityT<S> destination;
  destination.targets.push_back({3, Vec3<S>(4, 0, 0)});
  auto coupled = solve_whole_body(p, std::vector<IKPriorityT<S>>{attached, destination}, options);
  require(coupled.status == SolverStatus::Converged, "Coupled two-root contact and reach");
  require((joint_positions(coupled.pose)[2] - joint_positions(coupled.pose)[3]).norm() < S(2e-4),
          "Contact retained");
  WholeBodyOptions rotation_only;
  rotation_only.variables = PoseVariables{{0, 1}, {}};
  PriorityIKOptions old;
  old.active_joints = {0, 1};
  level.targets[0].position = Vec3<S>(1.5, .5, 0);
  auto legacy = solve_ik_prioritized(p, std::vector<IKPriorityT<S>>{level}, old);
  auto fresh = solve_whole_body(p, std::vector<IKPriorityT<S>>{level}, rotation_only);
  require((joint_positions(legacy.pose)[2] - joint_positions(fresh.pose)[2]).norm() < S(1e-6),
          "Rotation-only equivalence");
  IKTermT<S> term;
  term.name = "root height";
  term.unit = "m";
  term.rows = 1;
  term.evaluate = [](const PoseT<S> &q, const std::vector<int> &r) {
    IKTermEvaluationT<S> e;
    e.residual.resize(1);
    e.residual[0] = q.local[0].translation.y() - S(.25);
    e.jacobian = Matrix<S>::Zero(1, 3 * r.size());
    return e;
  };
  IKPriorityT<S> custom;
  custom.custom_terms = {term};
  options.variables = PoseVariables{{}, {0}};
  rejects([&] { solve_whole_body(p, std::vector<IKPriorityT<S>>{custom}, options); });
  custom.custom_terms[0].translation_jacobian = [](const PoseT<S> &, const std::vector<int> &t) {
    Matrix<S> j = Matrix<S>::Zero(1, 3 * t.size());
    for (std::size_t i = 0; i < t.size(); ++i)
      if (t[i] == 0)
        j(0, 3 * i + 1) = 1;
    return j;
  };
  require(solve_whole_body(p, std::vector<IKPriorityT<S>>{custom}, options).status ==
              SolverStatus::Converged,
          "Custom translation term");
  SampledMotionT<S> motion;
  motion.skeleton = skeleton;
  motion.interval = .1;
  for (int f = 0; f < 9; ++f) {
    auto q = p;
    q.local[0].translation.y() = f == 4 ? S(.4) : S(0);
    motion.local.insert(motion.local.end(), q.local.begin(), q.local.end());
  }
  WholeBodyTemporalOptions temporal;
  temporal.solver.variables = PoseVariables{{}, {0}};
  temporal.linear_acceleration_weight = .1;
  auto smooth = refine_whole_body(motion, FrameConstraintsT<S>{}, temporal);
  require(smooth.after.linear_acceleration_rms < smooth.before.linear_acceleration_rms * .5,
          "Coupled translation smoothing");
  require(smooth.motion.frame(0)[0].translation == motion.frame(0)[0].translation &&
              smooth.motion.frame(8)[0].translation == motion.frame(8)[0].translation,
          "Pinned endpoints");
  FrameConstraintsT<S> contacts(9);
  for (int f = 0; f < 9; ++f) {
    IKPriorityT<S> c;
    c.targets.push_back({2, Vec3<S>(2, 0, 0)});
    contacts[f].push_back(c);
  }
  auto planted = refine_whole_body(motion, contacts, temporal);
  require(planted.constraints_satisfied, "Contact constraints with moving root");
  contacts[0][0].targets[0].position = Vec3<S>(3, 0, 0);
  require(!refine_whole_body(motion, contacts, temporal).constraints_satisfied,
          "Pinned impossible contact reported");
  auto locked_options = temporal;
  locked_options.solver.variables = PoseVariables{};
  auto locked_motion = refine_whole_body(motion, contacts, locked_options);
  require(!locked_motion.constraints_satisfied &&
              locked_motion.motion.local[0].translation == motion.local[0].translation,
          "Fully locked motion must remain valid and report unresolved constraints");
  temporal.fixed_frames = {99};
  rejects([&] { refine_whole_body(motion, FrameConstraintsT<S>{}, temporal); });
  options.variables = PoseVariables{{0}, {0, 0}};
  rejects([&] { solve_whole_body(p, std::vector<IKPriorityT<S>>{level}, options); });
  // The first hinge starts on its upper bound. It must initially stay there,
  // then be released inward as the second hinge folds to the known solution.
  auto hinge = rest_pose(skeleton);
  hinge.local[0].rotation = rotation_exp<S>({0, 0, S(.1)});
  WholeBodyOptions limited;
  limited.variables = PoseVariables{{0, 1}, {}};
  limited.limits = {{0, Eigen::Vector3d::UnitZ(), 0, 0, .1},
                    {1, Eigen::Vector3d::UnitZ(), 0, 0, 2.5}};
  limited.max_iterations = 120;
  IKPriorityT<S> bend;
  bend.targets.push_back({2, Vec3<S>(1, 1, 0)});
  auto bent = solve_whole_body(hinge, std::vector<IKPriorityT<S>>{bend}, limited);
  require(bent.status == SolverStatus::Converged, "Active hinge bound must allow a feasible reach");
  require(angular_distance(bent.pose.local[0].rotation, Quat<S>::Identity()) < S(.002),
          "Hinge must release its active bound");
}
int main() {
  try {
    check<float>();
    check<double>();
    std::cout << "Whole-body derivatives, root/body constraints, bounds, coupling, and temporal "
                 "checks passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
