// SPDX-License-Identifier: MPL-2.0
#include "../examples/procedural.h"
#include <algorithm>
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
  } catch (const std::exception &) {
    b = true;
  }
  check(b, "Expected rejection");
}
template <class S> std::shared_ptr<const SkeletonT<S>> rig(std::vector<std::string> names) {
  std::vector<JointT<S>> j(names.size());
  for (std::size_t k = 0; k < j.size(); ++k) {
    j[k].name = names[k];
    j[k].parent = int(k) - 1;
    if (k)
      j[k].rest.translation.x() = 1;
  }
  return std::make_shared<const SkeletonT<S>>(j);
}
template <class S> void named_roles() {
  auto source = rig<S>({"source_root", "source_a", "source_b"});
  auto target = rig<S>({"target_root", "target_a", "target_b"});
  const auto before = source->joints();
  MappingSuggestionOptions hints{false, false, {}};
  hints.source_roles = {{"source_root", "pelvis"}, {"source_a", "left.hand"},
                        {"source_b", "right.hand"}};
  hints.target_roles = {{"target_root", "pelvis"}, {"target_a", "left.hand"},
                        {"target_b", "right.hand"}};
  auto report = suggest_mapping(*source, *target, hints);
  check(report.map.target_to_source == std::vector<int>({0, 1, 2}) &&
            report.source_roles == std::vector<std::string>({"pelvis", "left.hand", "right.hand"}) &&
            report.target_roles == report.source_roles && report.source_root == 0 &&
            report.target_root == 0,
        "Exact named role hints match unrelated names without automatic aliases");
  for (const auto &row : report.joints)
    check(row.evidence == MappingEvidence::NamedRole, "Named role evidence is explicit");
  for (int j = 0; j < 3; ++j)
    check(source->joints()[j].name == before[j].name &&
              source->joints()[j].labels == before[j].labels &&
              source->joints()[j].rest.matrix() == before[j].rest.matrix(),
          "Named hints do not mutate source metadata or transforms");
  auto manual = hints;
  manual.overrides = {{1, 2}};
  report = suggest_mapping(*source, *target, manual);
  check(report.map.target_to_source[1] == 2 && report.joints[1].evidence == MappingEvidence::Manual &&
            report.map.target_to_source[2] == -1,
        "Manual pair overrides roles and reserves its source joint");
  auto ambiguous = hints;
  ambiguous.source_roles[2].role = "left.hand";
  report = suggest_mapping(*source, *target, ambiguous);
  check(report.map.target_to_source[1] == -1 && report.joints[1].candidates.size() == 2 &&
            report.joints[1].evidence == MappingEvidence::Ambiguous,
        "Repeated caller roles retain mapping ambiguity");
  auto disabled = hints;
  disabled.source_roles[1].role.clear();
  report = suggest_mapping(*source, *target, disabled);
  check(report.source_roles[1].empty() && report.map.target_to_source[1] == -1,
        "Empty role hint disables semantic matching");
  auto same = rig<S>({"same"});
  MappingSuggestionOptions conflict{false, false, {}};
  conflict.source_roles = {{"same", "left.hand"}};
  conflict.target_roles = {{"same", "right.hand"}};
  check(suggest_mapping(*same, *same, conflict).map.target_to_source[0] == -1,
        "Conflicting explicit roles prevent automatic exact-name pairing");
  conflict.overrides = {{0, 0}};
  check(suggest_mapping(*same, *same, conflict).joints[0].evidence == MappingEvidence::Manual,
        "Manual correspondence may override a semantic disagreement");
  conflict.overrides.clear();
  conflict.target_roles[0].role.clear();
  check(suggest_mapping(*same, *same, conflict).joints[0].evidence == MappingEvidence::ExactName,
        "Role opt-out retains exact-name matching");
  auto labeled_nodes = source->joints();
  labeled_nodes[1].labels = {"role.right.hand"};
  auto labeled = std::make_shared<const SkeletonT<S>>(labeled_nodes);
  check(suggest_mapping(*labeled, *target, hints).map.target_to_source[1] == 1,
        "Named role replaces conflicting existing role label");
  auto target_nodes = target->joints();
  target_nodes[1].labels = {"role.right.hand"};
  auto labeled_target = std::make_shared<const SkeletonT<S>>(target_nodes);
  check(suggest_mapping(*labeled, *labeled_target, disabled).map.target_to_source[1] == -1,
        "Empty hint prevents raw labels from restoring an inferred match");
  auto bad = hints;
  bad.source_roles.push_back(hints.source_roles[1]);
  rejects([&] { suggest_mapping(*source, *target, bad); });
  bad = hints;
  bad.target_roles.push_back(hints.target_roles[1]);
  rejects([&] { suggest_mapping(*source, *target, bad); });
  bad = hints;
  bad.source_roles[0].joint = "missing";
  rejects([&] { suggest_mapping(*source, *target, bad); });
  bad = hints;
  bad.target_roles[0].joint.clear();
  rejects([&] { suggest_mapping(*source, *target, bad); });
  auto namespaced = rig<S>({"A:LeftWrist", "B:LeftWrist"});
  auto single = rig<S>({"LeftWrist"});
  MappingSuggestionOptions nonexact;
  nonexact.source_roles = {{"LeftWrist", "left.hand"}};
  rejects([&] { suggest_mapping(*namespaced, *single, nonexact); });
  MappingSuggestionOptions legacy{false, false, {{0, 1}}};
  check(suggest_mapping(*namespaced, *single, legacy).map.target_to_source[0] == 1,
        "Existing mapping option aggregate retains its meaning");
}
template <class S> void shape_mapping() {
  std::vector<JointT<S>> j(5);
  const int parents[] = {-1, 0, 0, 1, 3};
  for (int k = 0; k < 5; ++k) {
    j[k].name = "a" + std::to_string(k);
    j[k].parent = parents[k];
  }
  j[1].rest.translation.x() = 1;
  j[2].rest.translation.y() = .6;
  j[3].rest.translation.x() = .7;
  j[4].rest.translation.z() = .4;
  SkeletonT<S> source(j);
  const std::array<int, 5> order = {4, 0, 2, 3, 1};
  std::vector<JointT<S>> v(5);
  for (int k = 0; k < 5; ++k) {
    v[k] = j[order[k]];
    v[k].name = "b" + std::to_string(k);
    if (v[k].parent >= 0)
      v[k].parent = int(std::find(order.begin(), order.end(), v[k].parent) - order.begin());
    v[k].rest.translation *= 3;
    if (v[k].parent < 0)
      v[k].rest.rotation = Quat<S>(Eigen::AngleAxis<S>(S(.7), Vec3<S>::UnitZ()));
  }
  auto out = suggest_mapping(source, SkeletonT<S>(v));
  for (int k = 0; k < 5; ++k)
    check(out.map.target_to_source[k] == order[k] &&
              out.joints[k].evidence == MappingEvidence::RestGeometry,
          "Unlabeled rotated and reordered rig");
  j.resize(3);
  j[1].rest.translation = {S(1), S(0), S(0)};
  j[2].rest.translation = {S(-1), S(0), S(0)};
  auto s2 = SkeletonT<S>(j);
  for (auto &node : j)
    node.name = "z" + node.name;
  out = suggest_mapping(s2, SkeletonT<S>(j));
  check(out.map.target_to_source == std::vector<int>({0, -1, -1}),
        "Symmetric unnamed branches keep their ambiguity");
  check(out.joints[1].candidates.size() == 2 && out.joints[2].candidates.size() == 2,
        "Ambiguity lists both indistinguishable branches");
  auto anchored = s2.joints();
  anchored.resize(5);
  anchored[3].name = "Look";
  anchored[3].parent = 0;
  anchored[3].rest.translation = Vec3<S>(0, 0, 1);
  anchored[4].name = "Crown";
  anchored[4].parent = 0;
  anchored[4].rest.translation = Vec3<S>(0, 2, 0);
  auto renamed = anchored;
  std::swap(renamed[1], renamed[2]);
  renamed[1].name = "p";
  renamed[2].name = "q";
  renamed[0].rest.rotation = Quat<S>(Eigen::AngleAxis<S>(S(.8), Vec3<S>::UnitZ()));
  for (auto &v : renamed)
    v.rest.translation *= S(2.5);
  auto known = suggest_mapping(SkeletonT<S>(anchored), SkeletonT<S>(renamed));
  check(known.map.target_to_source[1] == 2 && known.map.target_to_source[2] == 1,
        "Corresponding rest axes distinguish opposite branches after a rigid rotation");
}
template <class S> void calibration_topology() {
  std::vector<JointT<S>> source(4);
  const std::vector<std::string> names{"Hips", "Spine", "LeftUpLeg", "LeftLeg"};
  for (int j = 0; j < 4; ++j)
    source[j].name = names[j];
  source[1].parent = source[2].parent = 0;
  source[3].parent = 2;
  source[1].rest.translation = Vec3<S>(0, 1, 0);
  source[2].rest.translation = Vec3<S>(S(.2), S(-.1), 0);
  source[3].rest.translation = Vec3<S>(0, S(-.7), 0);
  auto target = source;
  target[2].parent = 1; // Rocketbox-style leg attachment under the spine.
  target[2].rest.translation -= target[1].rest.translation;
  target[0].rest.rotation = Quat<S>(Eigen::AngleAxis<S>(S(.3), Vec3<S>::UnitZ()));
  auto a = rest_pose(std::make_shared<const SkeletonT<S>>(source));
  auto b = rest_pose(std::make_shared<const SkeletonT<S>>(target));
  auto fitted = calibrate_reference(a, b, map_by_name(*a.skeleton, *b.skeleton));
  auto used = [&](int parent, int child) {
    return std::find(fitted.target_edges.begin(), fitted.target_edges.end(),
                     std::array<int, 2>{parent, child}) != fitted.target_edges.end();
  };
  check(used(0, 2) && !used(1, 2) && fitted.target_edges.size() == 3,
        "Calibration uses compatible hips ancestor beyond the mapped spine");
  check(fitted.edge_diagnostics.size() == 1 &&
            fitted.edge_diagnostics[0].status == ReferenceEdgeStatus::BypassedAncestor &&
            fitted.edge_diagnostics[0].target_parent == 1 &&
            fitted.edge_diagnostics[0].target_child == 2 &&
            fitted.edge_diagnostics[0].source_parent == 1 &&
            fitted.edge_diagnostics[0].source_child == 2,
        "Bypassed spine/thigh candidate is reported separately from the used edge");
  const S eps = std::is_same_v<S, float> ? S(2e-5) : S(1e-10);
  const auto actual = joint_positions(fitted.source), expected = joint_positions(b);
  for (int j = 0; j < 4; ++j) {
    check((actual[j] - expected[j]).norm() < eps,
          "Different leg attachment topology preserves the known calibration geometry");
    check(fitted.source.local[j].translation == a.local[j].translation &&
              fitted.source.local[j].scale == a.local[j].scale,
          "Topology calibration preserves source translations and scales");
  }
  check(a.local[0].rotation == Quat<S>::Identity(), "Topology calibration leaves input intact");
  target = source;
  target[3].parent = 1;
  target[3].rest.translation = source[2].rest.translation + source[3].rest.translation -
                               source[1].rest.translation;
  b = rest_pose(std::make_shared<const SkeletonT<S>>(target));
  fitted = calibrate_reference(a, b, map_by_name(*a.skeleton, *b.skeleton));
  check(used(0, 3) && !used(1, 3) && fitted.edge_diagnostics.size() == 1 &&
            fitted.edge_diagnostics[0].status == ReferenceEdgeStatus::BypassedAncestor &&
            fitted.edge_diagnostics[0].target_parent == 1 &&
            fitted.edge_diagnostics[0].source_parent == 1,
        "A cross-branch candidate is bypassed and remains visible for mapping review");
  // No ancestor from a different source tree may become a fitted edge.
  source.resize(3);
  source[2].parent = -1;
  target.resize(3);
  target[2].parent = 1;
  a = rest_pose(std::make_shared<const SkeletonT<S>>(source));
  b = rest_pose(std::make_shared<const SkeletonT<S>>(target));
  fitted = calibrate_reference(a, b, map_by_name(*a.skeleton, *b.skeleton));
  check(fitted.target_edges == std::vector<std::array<int, 2>>({{0, 1}}),
        "Calibration never invents an edge across separate source trees");
  check(fitted.edge_diagnostics.size() == 3 &&
            fitted.edge_diagnostics[0].status == ReferenceEdgeStatus::BypassedAncestor &&
            fitted.edge_diagnostics[1].status == ReferenceEdgeStatus::BypassedAncestor &&
            fitted.edge_diagnostics[2].status == ReferenceEdgeStatus::NoCompatibleAncestor &&
            fitted.edge_diagnostics[2].target_parent == -1 &&
            fitted.edge_diagnostics[2].source_parent == -1 &&
            fitted.edge_diagnostics[2].target_child == 2 &&
            fitted.edge_diagnostics[2].source_child == 2,
        "Exhausted incompatible ancestors have an explicit unresolved diagnostic");
}
template <class S> void run() {
  named_roles<S>();
  calibration_topology<S>();
  shape_mapping<S>();
  auto a = rig<S>({"Root", "LeftShoulder", "LeftElbow", "LeftWrist"});
  auto b = rig<S>({"Bip01", "Bip01 L UpperArm", "Bip01 L Forearm", "Bip01 L Hand"});
  auto suggested = suggest_mapping(*a, *b);
  check(suggested.map.target_to_source == std::vector<int>({0, 1, 2, 3}), "Common body aliases");
  check(suggested.source_root == 0 && suggested.target_root == 0, "Root suggestions");
  auto ns = rig<S>(
      {"mixamorig:Root", "mixamorig:LeftShoulder", "mixamorig:LeftElbow", "mixamorig:LeftWrist"});
  check(suggest_mapping(*a, *ns).map.target_to_source == std::vector<int>({0, 1, 2, 3}),
        "Namespace matching");
  auto amb = rig<S>({"A:LeftWrist", "B:LeftWrist"});
  auto wrist = rig<S>({"LeftWrist"});
  auto r = suggest_mapping(*amb, *wrist);
  check(r.map.target_to_source[0] == -1 && r.joints[0].candidates.size() == 2,
        "Ambiguity left unresolved");
  MappingSuggestionOptions o;
  o.overrides = {{0, 1}};
  check(suggest_mapping(*amb, *wrist, o).map.target_to_source[0] == 1, "Manual ambiguity override");
  o.overrides = {{0, -1}};
  check(suggest_mapping(*amb, *wrist, o).joints[0].evidence == MappingEvidence::Manual,
        "Manual exclusion");
  auto two = rig<S>({"A:LeftWrist", "B:LeftWrist"});
  r = suggest_mapping(*wrist, *two);
  check(r.map.target_to_source == std::vector<int>({-1, -1}), "Duplicate source ambiguity");
  o.overrides = {{0, 0}, {1, 0}};
  rejects([&] { suggest_mapping(*wrist, *two, o); });
  auto unknown = rig<S>({"branch", "tip"});
  check(suggest_mapping(*a, *unknown).map.target_to_source == std::vector<int>({-1, -1}),
        "No arbitrary guessing");
  auto labels = unknown->joints();
  labels[0].labels = {"role.left.hand"};
  auto labeled = std::make_shared<const SkeletonT<S>>(labels);
  check(suggest_mapping(*a, *labeled).map.target_to_source[0] == 3,
        "Explicit role label matches common role");
  auto clav = rig<S>({"mixamorig:LeftShoulder", "mixamorig:LeftArm", "mixamorig:LeftForeArm",
                      "mixamorig:LeftHand"});
  check(suggest_mapping(*a, *clav).map.target_to_source[1] == 1,
        "Upper arm distinguished from clavicle");
  // A known planar calibration: unit X bone becomes a -0.6 rad reference bone.
  auto src = rig<S>({"root", "tip"});
  auto jt = src->joints();
  jt[0].rest.rotation = Quat<S>(Eigen::AngleAxis<S>(S(-.6), Vec3<S>::UnitZ()));
  auto dst = std::make_shared<const SkeletonT<S>>(jt);
  auto map = map_by_name(*src, *dst);
  auto source_ref = rest_pose(src), target_ref = rest_pose(dst);
  auto c = calibrate_reference(source_ref, target_ref, map);
  auto points = joint_positions(c.source), target_points = joint_positions(target_ref);
  const S eps = std::is_same<S, float>::value ? S(1e-5) : S(1e-10);
  check((points[1] - target_points[1]).norm() < eps, "Calibrated direction oracle");
  check(c.twist_unconstrained == std::vector<int>{0}, "Single bone twist uncertainty");
  check(source_ref.local[0].rotation == Quat<S>::Identity(), "Input reference immutable");
  auto p = make_retarget_profile(src, dst, map);
  p.source_reference = c.source;
  SampledMotionT<S> motion;
  motion.skeleton = src;
  motion.local = source_ref.local;
  auto output = retarget(motion, p);
  check(output.motion.skeleton == dst, "Original target identity retained");
  check((joint_positions(sample(output.motion, 0))[1] - Vec3<S>(1, 0, 0)).norm() < eps,
        "Calibrated transfer preserves known source pose");
  check(motion.local[0].rotation == Quat<S>::Identity(), "Source samples unchanged");
  p.source_reference.local[1].translation.x() += 1;
  rejects([&] { validate(p); });
  // Recover a known branch rotation beneath a reflected, anisotropic hierarchy.
  // The rotated intermediate parent makes its affine world matrix sheared.
  std::vector<JointT<S>> branch(6);
  for (int j = 0; j < 6; ++j) {
    branch[j].name = "branch" + std::to_string(j);
    branch[j].parent = j < 3 ? j - 1 : 2;
  }
  branch[0].rest.rotation = Quat<S>(Eigen::AngleAxis<S>(S(.3), Vec3<S>::UnitY()));
  branch[0].rest.scale = Vec3<S>(S(-2), S(.7), S(1.5));
  branch[1].rest.translation = Vec3<S>(S(.2), S(.3), S(-.1));
  branch[1].rest.rotation = Quat<S>(Eigen::AngleAxis<S>(S(.4), Vec3<S>::UnitX()));
  branch[1].rest.scale = Vec3<S>(S(1.1), S(.8), S(1.3));
  branch[2].rest.translation = Vec3<S>(S(.3), S(.4), S(.1));
  branch[2].rest.rotation = Quat<S>(Eigen::AngleAxis<S>(S(.2), Vec3<S>::UnitZ()));
  branch[2].rest.scale = Vec3<S>(S(1.2), S(.9), S(1.4));
  for (int j = 3; j < 6; ++j)
    branch[j].rest.translation = Vec3<S>::Unit(j - 3);
  auto branch_source = std::make_shared<const SkeletonT<S>>(branch);
  const Quat<S> desired_rotation =
      Quat<S>(Eigen::AngleAxis<S>(S(.55), Vec3<S>(S(.2), S(.7), S(-.3)).normalized())) *
      branch[2].rest.rotation;
  branch[2].rest.rotation = desired_rotation;
  auto branch_target = std::make_shared<const SkeletonT<S>>(branch);
  const auto branch_ref = rest_pose(branch_source), branch_goal = rest_pose(branch_target);
  ReferenceCalibrationOptions selected;
  selected.target_joints = {2};
  auto fitted = calibrate_reference(branch_ref, branch_goal,
                                    map_by_name(*branch_source, *branch_target), selected);
  check(fitted.source.local[2].rotation.angularDistance(desired_rotation) < eps * S(5),
        "Scaled parent-frame calibration recovers known rotation");
  check(fitted.adjusted == std::vector<int>{2} && fitted.twist_unconstrained.empty() &&
            fitted.target_edges.size() == 3,
        "Three independent scaled branch directions constrain twist");
  const auto fitted_points = joint_positions(fitted.source), goal_points = joint_positions(branch_goal);
  for (int j = 0; j < 6; ++j) {
    check((fitted_points[j] - goal_points[j]).norm() < eps * S(10),
          "Scaled calibration matches world branch geometry");
    check(fitted.source.local[j].translation == branch_ref.local[j].translation &&
              fitted.source.local[j].scale == branch_ref.local[j].scale,
          "Calibration preserves local translations and signed scales");
  }
  auto singular_branch = branch_source->joints();
  singular_branch[0].rest.scale.x() = 0;
  auto singular_ref = rest_pose(std::make_shared<const SkeletonT<S>>(singular_branch));
  rejects([&] { calibrate_reference(singular_ref, branch_goal,
                                    map_by_name(*singular_ref.skeleton, *branch_target), selected); });
  // Bilateral sole detection and a 15 cm height mismatch corrected at fixed bone lengths.
  std::vector<JointT<S>> legs(7);
  legs[0].name = "hips";
  legs[0].rest.translation.y() = S(.85);
  for (int side = 0; side < 2; ++side)
    for (int k = 0; k < 3; ++k) {
      int j = 1 + 3 * side + k;
      legs[j].name = std::to_string(j);
      legs[j].parent = k ? j - 1 : 0;
      legs[j].rest.translation = k ? Vec3<S>(0, S(-.4), 0) : Vec3<S>(side ? S(.15) : S(-.15), 0, 0);
    }
  auto sr = std::make_shared<const SkeletonT<S>>(legs);
  legs[0].rest.translation.y() = 1;
  auto tr = std::make_shared<const SkeletonT<S>>(legs);
  std::vector<FootLimbT<S>> feet(2);
  for (int side = 0; side < 2; ++side) {
    feet[side].chain = {1 + side * 3, 2 + side * 3, 3 + side * 3};
    feet[side].heel = {0, S(-.05), S(-.1)};
    feet[side].toe = {0, S(-.05), S(.1)};
  }
  SampledMotionT<S> standing;
  standing.skeleton = sr;
  standing.interval = .1;
  for (int i = 0; i < 11; ++i) {
    auto pose = rest_pose(sr);
    standing.local.insert(standing.local.end(), pose.local.begin(), pose.local.end());
  }
  auto track = detect_foot_contacts(standing, feet);
  check(track.observed_joints == std::set<int>{feet[0].chain[2], feet[1].chain[2]},
        "Sole observations refer to the original rig's ankle joints");
  check(track.contacts.size() == 2 && track.skeleton == sr,
        "Sole detection returns original ankle intervals");
  check(!track.contacts[0].orientation, "No proxy orientation leak");
  auto prof = make_retarget_profile(sr, tr, map_by_name(*sr, *tr));
  prof.feet = feet;
  prof.cleanup.ground_height = 0;
  auto preview = preview_retarget(standing, prof, &track);
  check(preview.contacts_applied && preview.satisfied && preview.plants.size() == 2,
        "Contact cleanup accepted");
  check(!preview.baseline.local[0].translation.isApprox(preview.motion.local[0].translation),
        "Baseline retained separately");
  for (const auto &report : preview.reports)
    for (S e : report.heel_error)
      check(e < S(1e-4), "Planted heel residual");
  auto plain = preview_retarget(standing, prof);
  check(!plain.contacts_applied && plain.reports.empty(), "No implicit detection");
  auto wrong = track;
  wrong.skeleton = tr;
  rejects([&] { preview_retarget(standing, prof, &wrong); });
  prof.feet[1].chain = prof.feet[0].chain;
  rejects([&] { validate(prof); });
}
void relabelled_rigs() {
  for (const std::string kind : {"humanoid", "humanoid-hands", "quadruped", "trex", "hand"}) {
    auto fixture = kind == "hand" ? examples::hand(.1, 30) : examples::locomotion(kind, .2, .1, 30);
    auto rig = fixture.motion.skeleton;
    const auto positions = joint_positions(rest_pose(rig));
    const int n = int(rig->size()), root = rig->traversal().front();
    int far = root, other = root;
    for (int j = 0; j < n; ++j)
      if ((positions[j] - positions[root]).squaredNorm() >
          (positions[far] - positions[root]).squaredNorm())
        far = j;
    const Vec3<double> axis = (positions[far] - positions[root]).normalized();
    for (int j = 0; j < n; ++j)
      if ((positions[j] - positions[root]).cross(axis).squaredNorm() >
          (positions[other] - positions[root]).cross(axis).squaredNorm())
        other = j;
    std::vector<Joint> rewritten(n);
    for (int s = 0; s < n; ++s) {
      auto &d = rewritten[n - 1 - s];
      d = rig->joints()[s];
      if (s != root && s != far && s != other)
        d.name = "UnlabeledBone" + std::to_string(n - 1 - s);
      d.labels.clear();
      if (d.parent >= 0)
        d.parent = n - 1 - d.parent;
      else
        d.rest.rotation = Quat<double>(Eigen::AngleAxisd(.79, Vec3<double>(1, 2, 3).normalized())) *
                          d.rest.rotation;
      d.rest.translation *= 2.3;
    }
    auto mapped = suggest_mapping(*rig, Skeleton(std::move(rewritten)));
    size_t accepted = 0;
    for (int t = 0; t < n; ++t)
      if (mapped.map.target_to_source[t] >= 0) {
        check(mapped.map.target_to_source[t] == n - 1 - t,
              "Rest geometry assigned a joint to the wrong branch");
        ++accepted;
      }
    check(accepted == rig->size(), "A joint with a known geometric correspondence was omitted");
    std::cout << kind << " " << accepted << "/" << n << " known correspondences recovered\n";
  }
}
int main() {
  try {
    relabelled_rigs();
    run<float>();
    run<double>();
    std::cout << checks << " retarget setup checks passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
