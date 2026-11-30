// SPDX-License-Identifier: MPL-2.0
#include "../examples/procedural.h"
#include <anima/anima.h>
#include <anima/viewer.h>
#include <iostream>
using namespace anima;
int checks = 0;
void check(bool b, const char *message) {
  ++checks;
  if (!b)
    throw std::runtime_error(message);
}
template <class F> void rejects(F fn) {
  bool rejected = false;
  try {
    fn();
  } catch (const std::exception &) {
    rejected = true;
  }
  check(rejected, "Expected rejection");
}
int main() {
  try {
    Viewer v;
    auto fixture = examples::locomotion("humanoid", .2, 1, 30);
    auto m = fixture.motion;
    v.add_motion(m, "Original");
    v.add_motion(m, "Target");
    v.set_playing(false);
    v.set_time(.2);
    int hand = m.skeleton->find_joint("LeftWrist"), ankle = m.skeleton->find_joint("LeftAnkle");
    check(hand >= 0 && ankle >= 0, "Fixture joints");
    ViewerViewport viewport{350, 20, 750, 720};
    v.set_camera({{0, .8f, 0}, .6f, .2f, 4});
    Transform scene;
    scene.translation = {2, -1, 3};
    scene.rotation = Eigen::AngleAxisd(.4, Eigen::Vector3d::UnitY());
    v.set_scene_transform(scene);
    v.fit_camera();
    Eigen::Vector3d point(.2, .8, .1);
    auto pixel = v.project(point, viewport);
    check(bool(pixel), "Point projects");
    auto ray = v.screen_ray(pixel->head<2>(), viewport);
    check(ray.direction.cross(point - ray.origin).norm() < 1e-9,
          "Projection and ray agree with scene placement");
    check(!v.project(ray.origin - 2 * ray.direction, viewport),
          "Behind-camera projection rejected");
    rejects([&] { v.screen_ray({0, 0}, {0, 0, 0, 2}); });
    auto hand_position = joint_positions(sample(m, m.start + v.time()))[hand];
    auto hp = v.project(hand_position, viewport);
    check(bool(hp), "Hand projects");
    auto hit = v.pick(hp->head<2>(), viewport, 0, 2);
    check(hit && hit->selection.kind == ViewerSelectionKind::Joint &&
              hit->selection.index == std::size_t(hand),
          "Pick joint at projected location");
    check(v.skeleton_visible(0) && v.skeleton_visible(1), "Layer skeletons default visible");
    v.set_skeleton_visible(0, false);
    check(!v.skeleton_visible(0) && v.skeleton_visible(1) && !v.pick(hp->head<2>(), viewport, 0, 2),
          "Hidden layer skeleton cannot be picked and leaves other layers unchanged");
    v.set_skeleton_visible(false);
    v.set_skeleton_visible(0, true);
    check(v.skeleton_visible(0) && !v.pick(hp->head<2>(), viewport, 0, 2),
          "Global visibility still gates enabled layers");
    v.set_skeleton_visible(true);
    check(bool(v.pick(hp->head<2>(), viewport, 0, 2)), "Global toggle preserves layer preference");
    rejects([&] { v.set_skeleton_visible(v.layer_count(), false); });
    rejects([&] { v.skeleton_visible(v.layer_count()); });
    check(!v.pick({0, 0}, viewport, 0), "Outside viewport does not select");
    auto floor = v.add_plane(4, 4);
    Transform floor_before = v.object(floor).placement;
    auto fp = v.project({.8, 0, .8}, viewport);
    check(bool(fp), "Floor projects");
    auto fh = v.pick(fp->head<2>(), viewport, 0, 2);
    check(fh && fh->selection.kind == ViewerSelectionKind::Object, "Triangle object picking");
    auto profile =
        make_retarget_profile(m.skeleton, m.skeleton, map_by_name(*m.skeleton, *m.skeleton));
    profile.feet = setup_foot_landmarks(profile.target_reference, std::vector<int>{ankle}).limbs();
    v.set_mapping_profile(0, 1, profile);
    v.clear_history();
    v.begin_edit("No-op");
    check(!v.commit_edit() && !v.can_undo(), "No-op does not create history");
    v.begin_edit("Mixed edit");
    rejects([&] { v.begin_edit(); });
    v.select({ViewerSelectionKind::Object, 0, floor});
    auto move = v.selection_transform();
    move.translation.x() += .3;
    v.transform_selection(move, ViewerTransformMode::Translate);
    ViewerTarget target;
    target.target.joint = hand;
    target.target.position = hand_position + Eigen::Vector3d(.1, .1, 0);
    target.begin = m.start;
    target.end = m.end();
    target.object = -1;
    v.set_targets(0, {target});
    auto overlapping = target;
    overlapping.target.position = hand_position;
    v.set_targets(0, {overlapping});
    auto target_pick = v.pick(hp->head<2>(), viewport, 0, 2);
    check(target_pick && target_pick->selection.kind == ViewerSelectionKind::Target,
          "Coincident target handle takes priority over joint");
    v.set_targets(0, {target});
    profile.source_reference.local[hand].rotation =
        Eigen::AngleAxisd(.15, Eigen::Vector3d::UnitX());
    v.set_mapping_profile(0, 1, profile);
    check(v.commit_edit(), "Mixed edit committed");
    check(v.undo(), "Undo mixed edit");
    check(v.targets(0).empty() &&
              v.object(floor).placement.matrix().isApprox(floor_before.matrix()),
          "Undo targets and object together");
    check(v.mapping_profile().source_reference.local[hand].rotation.angularDistance(
              m.skeleton->joints()[hand].rest.rotation) < 1e-10,
          "Undo calibration");
    check(v.redo() && v.targets(0).size() == 1, "Redo mixed edit");
    v.select({ViewerSelectionKind::Target, 0, 0});
    auto target_before = v.selection_transform();
    v.set_target_reference(0, 0, int(floor), m.start + v.time());
    v.begin_edit("Target in object frame");
    move = v.selection_transform();
    move.translation.z() += .2;
    v.transform_selection(move, ViewerTransformMode::Translate);
    v.commit_edit();
    check(v.world_targets(0, m.start + v.time())[0].position->isApprox(move.translation),
          "Target drag converted into object frame");
    v.undo();
    check(v.world_targets(0, m.start + v.time())[0].position->isApprox(target_before.translation),
          "Undo world target");
    v.begin_edit("Branch");
    v.set_color(0, {.2f, .4f, .5f});
    v.commit_edit();
    check(!v.can_redo(), "New edit clears redo branch");
    v.select({ViewerSelectionKind::Object, 0, floor});
    auto original = v.selection_transform();
    v.begin_edit("Cancel");
    move = original;
    move.translation.y() += 3;
    v.transform_selection(move, ViewerTransformMode::Translate);
    v.cancel_edit();
    check(v.object(floor).placement.matrix().isApprox(original.matrix()), "Cancel restores object");
    v.set_targets(0, {});
    v.select({ViewerSelectionKind::Joint, 0, std::size_t(hand)});
    auto initial = sample(v.motion(0), v.time());
    int parent = m.skeleton->joints()[hand].parent;
    auto desired = initial;
    desired.local[parent].rotation *=
        Eigen::Quaterniond(Eigen::AngleAxisd(.12, Eigen::Vector3d::UnitY()));
    move = v.selection_transform();
    move.translation = joint_positions(desired)[hand];
    auto before = v.motion(0);
    v.begin_edit("Joint IK");
    v.transform_selection(move, ViewerTransformMode::Translate);
    v.commit_edit();
    auto result = sample(v.motion(0), v.time());
    check((joint_positions(result)[hand] - move.translation).norm() < .002,
          "IK reaches nearby target");
    for (std::size_t j = 0; j < result.local.size(); ++j)
      check(result.local[j].translation.isApprox(initial.local[j].translation),
            "IK retains bone offsets");
    check(v.motion(0).frame(0)[parent].matrix().isApprox(before.frame(0)[parent].matrix()),
          "Single-frame edit leaves other frames intact");
    v.undo();
    for (std::size_t i = 0; i < before.local.size(); ++i)
      check(v.motion(0).local[i].matrix().isApprox(before.local[i].matrix()),
            "Undo restores motion");
    v.set_reference_preview(true);
    v.select({ViewerSelectionKind::ReferenceJoint, 0, std::size_t(hand)});
    auto reference = v.selection_transform();
    move = reference;
    move.rotation = Eigen::AngleAxisd(.1, Eigen::Vector3d::UnitZ()) * reference.rotation;
    v.begin_edit("Reference rotation");
    v.transform_selection(move, ViewerTransformMode::Rotate);
    v.commit_edit();
    check(v.selection_transform().rotation.angularDistance(move.rotation) < 1e-9,
          "Reference rotation in world frame");
    rejects([&] { v.transform_selection(move, ViewerTransformMode::Translate); });
    v.select({ViewerSelectionKind::FootHeel, 1, 0});
    auto heel = v.selection_transform();
    v.begin_edit("Sole calibration");
    move = heel;
    move.translation.z() += .015;
    v.transform_selection(move, ViewerTransformMode::Translate);
    v.commit_edit();
    check(v.selection_transform().translation.isApprox(move.translation),
          "Heel converts world displacement to ankle coordinates");
    v.undo();
    v.select({ViewerSelectionKind::FootHeel, 1, 0});
    check(v.selection_transform().translation.isApprox(heel.translation), "Undo sole calibration");
    v.clear_history();
    for (int i = 0; i < 35; ++i) {
      v.begin_edit();
      auto p = v.object(floor).placement;
      p.translation.x() += .01;
      v.set_object_placement(floor, p);
      v.commit_edit();
    }
    int undos = 0;
    while (v.undo())
      ++undos;
    check(undos == 32, "History has bounded step count");
    std::cout << checks << " viewport/history checks passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
