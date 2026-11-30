// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include "../examples/procedural.h"
#include "../src/stick_geometry.h"
#include <iomanip>
#include <iostream>
#include <set>
using namespace anima;
double segment_distance(const Eigen::Vector3d &a, const Eigen::Vector3d &b,
                        const Eigen::Vector3d &c, const Eigen::Vector3d &d) {
  const Eigen::Vector3d u = b - a, v = d - c, w = a - c;
  double A = u.squaredNorm(), B = u.dot(v), C = v.squaredNorm(), D = u.dot(w), E = v.dot(w),
         best = 1e100;
  auto candidate = [&](double t, double s) {
    best = std::min(best, (w + std::clamp(t, 0., 1.) * u - std::clamp(s, 0., 1.) * v).norm());
  };
  if (A < 1e-20 || C < 1e-20) {
    candidate(A > 0 ? -D / A : 0, 0);
    candidate(0, C > 0 ? E / C : 0);
    return best;
  }
  candidate(0, E / C);
  candidate(1, (B + E) / C);
  candidate(-D / A, 0);
  candidate((B - D) / A, 1);
  const double det = A * C - B * B;
  if (det > 1e-20) {
    const double t = (B * E - C * D) / det, s = (A * E - B * D) / det;
    if (t >= 0 && t <= 1 && s >= 0 && s <= 1)
      candidate(t, s);
  }
  return best;
}
double box_distance(const Eigen::Vector3d &p, const Eigen::Vector3d &half) {
  return (p.cwiseAbs() - half).cwiseMax(0).norm();
}
double segment_box_distance(const Eigen::Vector3d &a, const Eigen::Vector3d &b,
                            const Eigen::Vector3d &half) {
  // Distance to a convex box along a segment is convex. Minimize over its parameter.
  double lo = 0, hi = 1;
  for (int i = 0; i < 80; ++i) {
    const double t = (2 * lo + hi) / 3, u = (lo + 2 * hi) / 3;
    if (box_distance(a + t * (b - a), half) < box_distance(a + u * (b - a), half))
      hi = u;
    else
      lo = t;
  }
  return std::min({box_distance(a, half), box_distance(b, half),
                   box_distance(a + ((lo + hi) / 2) * (b - a), half)});
}
int main(int argc, char **argv) {
  try {
    // Imported hands can distribute their branches across small helper joints.
    std::vector<Joint> helper_rig;
    auto add = [&](const std::string &name, int parent, const Eigen::Vector3d &offset) {
      Joint j;
      j.name = name;
      j.parent = parent;
      j.rest.translation = offset;
      helper_rig.push_back(j);
      return int(helper_rig.size() - 1);
    };
    add("body", -1, {0, 0, 0});
    add("elbow", 0, {0, .6, 0});
    const int wrist = add("wrist", 1, {0, .5, 0});
    const int a = add("helper_a", wrist, {.004, 0, 0});
    const int b = add("helper_b", a, {.004, 0, 0});
    for (int d = 0; d < 5; ++d) {
      int p = d < 2 ? wrist : d < 4 ? a : b;
      for (int k = 0; k < 4; ++k)
        p = add("digit" + std::to_string(d) + "_" + std::to_string(k), p,
                {0, k == 0 ? .06 : .025, k == 0 ? (d - 2) * .008 : 0});
    }
    auto helper_geometry = stick_geometry(Skeleton(helper_rig));
    for (int j : {0, 1, wrist})
      if (helper_geometry.bone_radii[j] != helper_geometry.body_radius)
        throw std::runtime_error("Helper hand shrank a body link");
    for (std::size_t j = a; j < helper_rig.size(); ++j)
      if (helper_geometry.bone_radii[j] > .5 * helper_geometry.body_radius)
        throw std::runtime_error("Helper hand retained body-sized fingers");
    for (auto &j : helper_rig)
      j.rest.translation *= 100;
    auto scaled_geometry = stick_geometry(Skeleton(helper_rig));
    for (std::size_t j = 0; j < helper_rig.size(); ++j)
      if (std::abs(scaled_geometry.bone_radii[j] / 100 - helper_geometry.bone_radii[j]) > 1e-10)
        throw std::runtime_error("Finger thickness depends on source units");
    auto upright = examples::locomotion("humanoid", .2, 1).motion;
    for (const std::string up : {"x", "y", "z", "-x", "-y", "-z"}) {
      const Eigen::Matrix3d basis = up_axis_basis(up);
      auto original_axes = convert_coordinates(upright, Eigen::Matrix3d(basis.transpose()));
      if (detect_bvh_up_axis(original_axes) != std::optional<std::string>(up))
        throw std::runtime_error("Incorrect signed up-axis estimate");
      auto converted = convert_coordinates(original_axes, basis);
      const auto actual = joint_positions(sample(converted, .5));
      const auto expected = joint_positions(sample(upright, .5));
      for (std::size_t j = 0; j < actual.size(); ++j)
        if (!actual[j].isApprox(expected[j], 1e-8))
          throw std::runtime_error("Up conversion changed pose beyond its basis");
    }
    auto lying = upright;
    for (std::size_t f = 0; f < lying.frames(); ++f)
      lying.local[f * lying.skeleton->size()].rotation =
          Eigen::Quaterniond(Eigen::AngleAxisd(1.5707963267948966, Eigen::Vector3d::UnitZ()));
    if (detect_bvh_up_axis(lying) || detect_bvh_up_axis(examples::hand().motion))
      throw std::runtime_error("Ambiguous up-axis evidence accepted");
    for (const std::string kind : {"humanoid", "humanoid-hands", "quadruped", "trex", "hand"}) {
      auto example = kind == "hand" ? examples::hand() : examples::locomotion(kind);
      const auto &m = example.motion;
      const auto &joints = m.skeleton->joints();
      auto r = joint_positions(rest_pose(m.skeleton));
      Eigen::Vector3d lo = r[0], hi = r[0];
      for (const auto &p : r) {
        lo = lo.cwiseMin(p);
        hi = hi.cwiseMax(p);
      }
      const double radius = .014 * (hi - lo).maxCoeff();
      std::vector<int> parents;
      for (const auto &j : joints)
        parents.push_back(j.parent);
      const auto geometry = stick_geometry(*m.skeleton);
      auto radii = geometry.bone_radii;
      auto joint_radii = geometry.joint_radii;
      const auto &hands = geometry.hands;
      std::set<int> palm_nodes, palm_links;
      for (const auto &h : hands) {
        palm_nodes.insert(h.palm);
        palm_links.insert(h.palm);
        for (int d = 0; d < 5; ++d) {
          palm_links.insert(h.digits[d][0]);
        }
      }
      if (kind == "humanoid")
        for (double value : radii)
          if (value != radius)
            throw std::runtime_error("Default humanoid thickness changed");
      if (kind == "hand" && hands.size() != 1)
        throw std::runtime_error("Missing rounded standalone palm");
      if (kind == "humanoid-hands") {
        if (hands.size() != 2)
          throw std::runtime_error("Missing rounded hands");
        const auto body = examples::locomotion("humanoid").motion;
        if (m.skeleton->size() != body.skeleton->size() + 40)
          throw std::runtime_error("Expected ten articulated digits with three joints and a tip");
        for (const std::string side : {"Left", "Right"}) {
          for (const std::string digit : {"Thumb", "Index", "Middle", "Ring", "Little"}) {
            const auto name = side + digit;
            const int base = m.skeleton->find_joint(name + "Base");
            const int middle = m.skeleton->find_joint(name + "Middle");
            const int distal = m.skeleton->find_joint(name + "Distal");
            const int tip = m.skeleton->find_joint(name + "Tip");
            const int parent = m.skeleton->find_joint(side + (digit == "Thumb" ? "Wrist" : "Hand"));
            if (base < 0 || middle < 0 || distal < 0 || tip < 0 || joints[base].parent != parent ||
                joints[middle].parent != base || joints[distal].parent != middle ||
                joints[tip].parent != distal || !joints[tip].end_site)
              throw std::runtime_error("Invalid digit hierarchy");
            const auto open = sample(m, 0), curled = sample(m, 1.5);
            for (int j : {base, middle, distal})
              if (angular_distance(open.local[j].rotation, curled.local[j].rotation) < .1)
                throw std::runtime_error("Missing finger articulation");
          }
        }
        for (std::size_t f = 0; f < body.frames(); ++f)
          for (std::size_t j = 0; j < body.skeleton->size(); ++j)
            // Extra fingers extend the rest bounding box and hence the rendered
            // foot radius. Ground contact therefore requires slightly different
            // leg IK; unaffected upper-body transforms must remain identical.
            if (joints[j].name != "LeftHand" && joints[j].name != "RightHand" &&
                joints[j].name.find("Hip") == std::string::npos &&
                joints[j].name.find("Knee") == std::string::npos &&
                joints[j].name.find("Ankle") == std::string::npos &&
                !m.local[f * m.skeleton->size() + j].matrix().isApprox(
                    body.local[f * body.skeleton->size() + j].matrix(), 1e-12))
              throw std::runtime_error("Finger option changed the existing body motion");
        if (argc == 2) {
          const auto loaded = load_bvh(argv[1]);
          if (loaded.frames() != m.frames() || loaded.skeleton->size() != m.skeleton->size())
            throw std::runtime_error("Provided finger asset has different dimensions");
          if (stick_geometry(*loaded.skeleton).hands.size() != 2)
            throw std::runtime_error("Rounded hand display lost after BVH import");
          for (std::size_t f = 0; f < m.frames(); ++f) {
            const auto source = forward_kinematics(sample(m, f * m.interval));
            const auto exported = forward_kinematics(sample(loaded, f * m.interval));
            for (std::size_t j = 0; j < joints.size(); ++j) {
              if (joints[j].end_site)
                continue; // BVH end-site names are generated on import.
              const int target = loaded.skeleton->find_joint(joints[j].name);
              if (target < 0 || !source[j].isApprox(exported[target], 1e-6))
                throw std::runtime_error("Provided finger asset differs from its generator");
            }
          }
        }
      }
      double minimum_clearance = 1e9, ground = 1e9, max_step = 0, max_stance = 0,
             max_support_gap = 0;
      if (!example.feet.empty()) {
        const auto grounded = examples::ground_stick_pose(rest_pose(m.skeleton), example.feet);
        const auto elevated = examples::ground_stick_pose(rest_pose(m.skeleton), example.feet, .4);
        for (int foot : example.feet) {
          if (std::abs(examples::stick_foot_bottom(grounded, foot)) > 1e-10 ||
              std::abs(examples::stick_foot_bottom(elevated, foot) - .4) > 1e-10)
            throw std::runtime_error("Standing stick geometry does not meet its floor");
        }
        const auto base_walk = examples::locomotion(kind, .2, .4, 30).motion;
        const auto raised_walk = examples::locomotion(kind, .2, .4, 30, .4).motion;
        for (std::size_t f = 0; f < base_walk.frames(); ++f) {
          const auto base = joint_positions(sample(base_walk, f * base_walk.interval));
          const auto raised = joint_positions(sample(raised_walk, f * raised_walk.interval));
          for (std::size_t j = 0; j < base.size(); ++j)
            if (!(raised[j] - base[j]).isApprox(Eigen::Vector3d(0, .4, 0), 1e-10))
              throw std::runtime_error("Elevated floor changed the gait instead of translating it");
        }
        for (double speed : {.8, 1.}) {
          const auto fast = examples::locomotion(kind, speed, 1.1, 30).motion;
          const auto raised = examples::locomotion(kind, speed, 1.1, 30, .4).motion;
          for (std::size_t f = 0; f < fast.frames(); ++f) {
            const double t = f * fast.interval;
            const auto pose = sample(fast, t);
            const auto points = joint_positions(pose);
            const auto raised_points = joint_positions(sample(raised, t));
            for (std::size_t j = 0; j < points.size(); ++j) {
              if (!(raised_points[j] - points[j]).isApprox(Eigen::Vector3d(0, .4, 0), 1e-10))
                throw std::runtime_error("Fast gait changed with floor height");
              if (j && !pose.local[j].translation.isApprox(joints[j].rest.translation, 1e-12))
                throw std::runtime_error("Fast gait stretched a bone");
            }
            for (int foot : example.feet) {
              const double bottom = examples::stick_foot_bottom(pose, foot);
              if (bottom < -1e-8)
                throw std::runtime_error("Fast gait foot surface crossed floor");
              for (const auto &event : fast.events)
                if (event.name == joints[foot].name + " stance" && t >= event.begin - 1e-10 &&
                    t <= event.end + 1e-10 && std::abs(bottom) > 1e-8)
                  throw std::runtime_error("Fast gait planted surface left floor");
            }
          }
        }
      }
      int bone_a = -1, bone_b = -1;
      std::size_t nearest_frame = 0;
      std::vector<Eigen::Vector3d> previous;
      for (std::size_t frame = 0; frame < m.frames(); ++frame) {
        const double time = frame * m.interval;
        const auto pose = sample(m, time);
        const auto transforms = forward_kinematics(pose);
        auto p = joint_positions(pose);
        for (std::size_t j = 0; j < p.size(); ++j) {
          if (palm_nodes.count(int(j)))
            continue;
          ground = std::min(ground, p[j].y() - joint_radii[j]);
          if (!previous.empty())
            max_step = std::max(max_step, (p[j] - previous[j]).norm());
          for (std::size_t k = j + 1; k < p.size(); ++k)
            if (!palm_nodes.count(int(k)) && joints[j].parent != int(k) &&
                joints[k].parent != int(j) &&
                (p[j] - p[k]).norm() < joint_radii[j] + joint_radii[k] - 1e-5)
              throw std::runtime_error("Rendered joint spheres intersect: " + joints[j].name +
                                       " and " + joints[k].name);
        }
        for (std::size_t a = 0; a < joints.size(); ++a)
          if (joints[a].parent >= 0 && !palm_links.count(int(a)))
            for (std::size_t b = a + 1; b < joints.size(); ++b)
              if (joints[b].parent >= 0 && !palm_links.count(int(b))) {
                int pa = joints[a].parent, pb = joints[b].parent;
                if (pa == pb || pa == int(b) || pb == int(a))
                  continue;
                double gap = segment_distance(p[pa], p[a], p[pb], p[b]) -
                             std::min(radii[pa], radii[a]) - std::min(radii[pb], radii[b]);
                if (gap < minimum_clearance) {
                  minimum_clearance = gap;
                  bone_a = int(a);
                  bone_b = int(b);
                  nearest_frame = frame;
                }
              }
        for (const auto &h : hands) {
          const Eigen::Matrix3d rotation = transforms[h.palm].block<3, 3>(0, 0) * h.local_basis;
          std::set<int> attachments = {h.wrist, h.palm};
          std::set<int> attachment_bones = attachments;
          for (const auto &digit : h.digits) {
            attachments.insert(digit[0]);
            attachment_bones.insert(digit[0]);
            attachment_bones.insert(digit[1]);
          }
          // The enclosing box is conservative for the rounded palm surface.
          ground =
              std::min(ground, p[h.palm].y() - rotation.row(1).cwiseAbs().dot(h.half_extents()));
          for (std::size_t j = 0; j < joints.size(); ++j) {
            const Eigen::Vector3d local = rotation.transpose() * (p[j] - p[h.palm]);
            if (!attachments.count(int(j)) && !palm_nodes.count(int(j)) &&
                box_distance(local, h.half_extents()) < joint_radii[j] - 1e-5)
              throw std::runtime_error("Palm intersects " + joints[j].name);
            const int parent = joints[j].parent;
            if (parent >= 0 && !palm_links.count(int(j)) && !attachment_bones.count(int(j))) {
              const Eigen::Vector3d first = rotation.transpose() * (p[parent] - p[h.palm]);
              if (segment_box_distance(first, local, h.half_extents()) <
                  std::min(radii[parent], radii[j]) - 1e-5)
                throw std::runtime_error("Palm intersects bone " + joints[j].name);
            }
          }
        }
        for (const auto &e : m.events)
          if (time >= e.begin + 1e-9 && time <= e.end - 1e-9) {
            const auto name = e.name.substr(0, e.name.size() - 7);
            int foot = m.skeleton->find_joint(name);
            if (foot < 0)
              throw std::runtime_error("Invalid stance event joint");
            const auto first = std::size_t(std::ceil(e.begin / m.interval));
            auto reference = joint_positions(sample(m, first * m.interval));
            max_stance = std::max(max_stance, (p[foot] - reference[foot]).norm());
            // Check the rendered surfaces, not merely the ankle origins. Both
            // endpoint spheres must meet Y=0 during these rigid flat-foot plants.
            max_support_gap = std::max(max_support_gap, std::abs(p[foot].y() - joint_radii[foot]));
            for (std::size_t j = 0; j < joints.size(); ++j)
              if (joints[j].parent == foot)
                max_support_gap = std::max(max_support_gap, std::abs(p[j].y() - joint_radii[j]));
          }
        previous = std::move(p);
      }
      std::cout << std::setprecision(9) << kind << " min_bone_clearance=" << minimum_clearance
                << " at_frame=" << nearest_frame << " bones=" << joints[bone_a].name << ","
                << joints[bone_b].name << " ground_clearance=" << ground << " max_step=" << max_step
                << " stance_drift=" << max_stance << " support_gap=" << max_support_gap << '\n';
      if (ground < -1e-8 || minimum_clearance < -1e-4 || max_stance > 1e-5 ||
          max_support_gap > 1e-8)
        throw std::runtime_error("Procedural geometry or planted-foot failure");
    }
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
