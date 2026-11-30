// SPDX-License-Identifier: MPL-2.0
#include "viewer_internal.h"
#include <algorithm>
#include <anima/chain_retarget.h>
#include <anima/rotations.h>
#include <anima/setup.h>
#include <imgui.h>
namespace anima {
namespace {
bool double3(const char *label, double *values) {
  ImGui::TextUnformatted(label);
  return ImGui::InputScalarN((std::string("##") + label).c_str(), ImGuiDataType_Double, values, 3,
                             nullptr, nullptr, "%.4f");
}
bool scalar(const char *label, double *value, double step) {
  ImGui::TextUnformatted(label);
  return ImGui::InputDouble((std::string("##") + label).c_str(), value, step);
}
bool joint_combo(const char *label, int &selected, const Skeleton &rig, bool none = true) {
  bool changed = false;
  const auto &joints = rig.joints();
  const char *name = selected < 0 ? "None" : joints.at(selected).name.c_str();
  ImGui::TextUnformatted(label);
  if (ImGui::BeginCombo((std::string("##") + label).c_str(), name)) {
    if (none && ImGui::Selectable("None", selected < 0)) {
      selected = -1;
      changed = true;
    }
    for (std::size_t j = 0; j < joints.size(); ++j)
      if (ImGui::Selectable(joints[j].name.c_str(), selected == int(j))) {
        selected = int(j);
        changed = true;
      }
    ImGui::EndCombo();
  }
  return changed;
}
} // namespace
void Viewer::Impl::retarget_controls(Viewer &viewer) {
  if (!ImGui::CollapsingHeader("Character retargeting"))
    return;
  auto attempt = [&](auto fn) {
    try {
      fn();
    } catch (const std::exception &e) {
      status = e.what();
    }
  };
  ImGui::PushItemWidth(ImGui::GetContentRegionAvail().x * .96f);
  ImGui::TextUnformatted("Target file");
  ImGui::InputText("##Target file", character_path, sizeof(character_path));
  if (ImGui::Button("Import and prepare target")) {
    attempt([&] {
      mapping_target = int(viewer.import_retarget_target(character_path));
      status = "Added prepared static target; original asset unchanged";
    });
    ImGui::PopItemWidth();
    return; // Adding a layer invalidates existing layer references.
  }
  if (layers.size() < 2) {
    ImGui::TextWrapped("Load a source motion and a target character.");
    ImGui::PopItemWidth();
    return;
  }
  auto layer_combo = [&](const char *label, int &value) {
    value = std::clamp(value, 0, int(layers.size()) - 1);
    ImGui::TextUnformatted(label);
    if (ImGui::BeginCombo((std::string("##") + label).c_str(), layers[value].label.c_str())) {
      for (std::size_t k = 0; k < layers.size(); ++k)
        if (ImGui::Selectable(layers[k].label.c_str(), value == int(k)))
          value = int(k);
      ImGui::EndCombo();
    }
  };
  layer_combo("Source layer", mapping_source);
  layer_combo("Target layer", mapping_target);
  if (ImGui::Button("Suggest mapping"))
    attempt([&] {
      viewer.configure_mapping(mapping_source, mapping_target);
      status = "Review suggested correspondences, motion roots, and scale";
    });
  ImGui::TextUnformatted("Profile");
  ImGui::InputText("##Profile", profile_path, sizeof(profile_path));
  if (ImGui::Button("Load profile"))
    attempt([&] {
      viewer.load_mapping_profile(profile_path, mapping_source, mapping_target);
      status = "Profile loaded for matching rigs";
    });
  if (!mapping) {
    ImGui::PopItemWidth();
    return;
  }
  ImGui::SameLine();
  if (ImGui::Button("Save profile"))
    attempt([&] {
      viewer.save_mapping_profile(profile_path);
      status = "Profile saved";
    });
  auto edited = *mapping;
  const auto a = layers.at(edited.source).motion.skeleton,
             b = layers.at(edited.target).motion.skeleton;
  ImGui::TextWrapped("Active: %s -> %s", layers[edited.source].label.c_str(),
                     layers[edited.target].label.c_str());
  if (ImGui::TreeNode("Correspondences")) {
    if (ImGui::BeginChild("mapping_rows", ImVec2(0, 230)))
      for (std::size_t t = 0; t < edited.map.target_to_source.size(); ++t) {
        ImGui::PushID(int(t));
        int &source = edited.map.target_to_source[t];
        if (joint_combo(b->joints()[t].name.c_str(), source, *a))
          attempt([&] {
            viewer.set_mapping(edited);
            status = "Mapping updated";
          });
        if (mapping_suggestions && t < mapping_suggestions->joints.size()) {
          const auto &row = mapping_suggestions->joints[t];
          if (row.evidence == MappingEvidence::Ambiguous)
            ImGui::TextWrapped("Ambiguous: choose a source or leave unmapped.");
          if (ImGui::IsItemHovered())
            ImGui::SetTooltip("%s", row.explanation.c_str());
        }
        ImGui::PopID();
      }
    ImGui::EndChild();
    ImGui::TreePop();
  }
  if (mapping_roots_pending) {
    edited.options.source_root = mapping_source_root_edit;
    edited.options.target_root = mapping_target_root_edit;
  }
  bool roots_changed = joint_combo("Source motion root", edited.options.source_root, *a);
  roots_changed =
      joint_combo("Target motion root", edited.options.target_root, *b) || roots_changed;
  if (roots_changed) {
    // Both selectors are committed together by the button below.
    mapping_source_root_edit = edited.options.source_root;
    mapping_target_root_edit = edited.options.target_root;
    mapping_roots_pending = true;
  }
  if (mapping_roots_pending) {
    edited.options.source_root = mapping_source_root_edit;
    edited.options.target_root = mapping_target_root_edit;
    ImGui::TextWrapped("Pending roots: select both, then apply.");
    if (ImGui::Button("Apply root selection"))
      attempt([&] {
        viewer.set_mapping(edited);
        mapping_roots_pending = false;
        status = "Motion roots updated";
      });
  }
  if (scalar("Root motion scale", &edited.options.root_scale, .01))
    attempt([&] { viewer.set_mapping(edited); });
  auto angles = to_euler(edited.options.world_alignment, {0, 1, 2});
  double degrees[3];
  for (int k = 0; k < 3; ++k)
    degrees[k] = angles[k] * 180 / std::acos(-1.);
  if (double3("World alignment (deg)", degrees))
    attempt([&] {
      edited.options.world_alignment =
          from_euler<double>({degrees[0] * std::acos(-1.) / 180, degrees[1] * std::acos(-1.) / 180,
                              degrees[2] * std::acos(-1.) / 180},
                             {0, 1, 2});
      viewer.set_mapping(edited);
    });
  if (ImGui::TreeNode("Rotation chains")) {
    chain_source_begin = std::clamp(chain_source_begin, 0, int(a->size()) - 1);
    chain_source_end = std::clamp(chain_source_end, 0, int(a->size()) - 1);
    chain_target_begin = std::clamp(chain_target_begin, 0, int(b->size()) - 1);
    chain_target_end = std::clamp(chain_target_end, 0, int(b->size()) - 1);
    joint_combo("Source chain root", chain_source_begin, *a, false);
    joint_combo("Source chain tip", chain_source_end, *a, false);
    joint_combo("Target chain root", chain_target_begin, *b, false);
    joint_combo("Target chain tip", chain_target_end, *b, false);
    ImGui::Combo("Transfer", &chain_rotation_mode,
                 "Full rotations (e.g. spine)\0Twist only (e.g. forearm)\0");
    if (ImGui::Button("Add rotation chain"))
      attempt([&] {
        auto profile = viewer.mapping_profile();
        auto chain =
            make_rotation_chain(profile.source_reference, chain_source_begin, chain_source_end,
                                profile.target_reference, chain_target_begin, chain_target_end,
                                ChainRotationMode(chain_rotation_mode));
        profile.options.rotation_chains.push_back(chain);
        viewer.set_mapping_profile(mapping->source, mapping->target, profile);
        edited = *mapping;
        status = "Chain added. Review distribution and motion before applying.";
      });
    ImGui::TextWrapped("Twist chains need mapped endpoints and a straight target reference. "
                       "Intermediate rotations follow the root; terminal flex is retained.");
    for (std::size_t k = 0; k < edited.options.rotation_chains.size(); ++k) {
      ImGui::PushID(int(k));
      auto &chain = edited.options.rotation_chains[k];
      std::string name =
          b->joints()[chain.target.front()].name + " -> " + b->joints()[chain.target.back()].name;
      if (ImGui::TreeNode(name.c_str())) {
        ImGui::Text("%zu source / %zu target joints", chain.source.size(), chain.target.size());
        auto profile = viewer.mapping_profile();
        auto weights = chain.target_parameters.empty()
                           ? chain_parameters(profile.target_reference, chain.target)
                           : chain.target_parameters;
        for (std::size_t j = 1; j + 1 < weights.size(); ++j) {
          ImGui::PushID(int(j));
          float value = float(weights[j]);
          if (ImGui::SliderFloat(b->joints()[chain.target[j]].name.c_str(), &value,
                                 float(weights[j - 1] + 1e-5), float(weights[j + 1] - 1e-5),
                                 "%.3f"))
            attempt([&] {
              weights[j] = value;
              chain.target_parameters = weights;
              viewer.set_mapping(edited);
            });
          ImGui::PopID();
        }
        if (ImGui::Button("Automatic distribution"))
          attempt([&] {
            chain.target_parameters.clear();
            viewer.set_mapping(edited);
          });
        if (chain.mode == ChainRotationMode::Twist) {
          bool manual = chain.source_axis.has_value();
          if (ImGui::Checkbox("Override source twist axis", &manual))
            attempt([&] {
              if (manual) {
                auto first = joint_frame(profile.source_reference, chain.source.front());
                auto last = joint_frame(profile.source_reference, chain.source.back());
                Eigen::Vector3d axis =
                    first.rotation.conjugate() * (last.translation - first.translation);
                if (axis.norm() < 1e-8)
                  throw std::invalid_argument("Choose a nonzero reference chain first");
                chain.source_axis = axis.normalized();
              } else
                chain.source_axis.reset();
              viewer.set_mapping(edited);
            });
          if (chain.source_axis) {
            auto axis = *chain.source_axis;
            if (double3("Source root-local axis", axis.data()))
              attempt([&] {
                if (axis.norm() < 1e-8)
                  throw std::invalid_argument("Twist axis cannot be zero");
                chain.source_axis = axis.normalized();
                viewer.set_mapping(edited);
              });
          }
        }
        bool remove = ImGui::Button("Remove chain");
        ImGui::TreePop();
        if (remove) {
          attempt([&] {
            edited.options.rotation_chains.erase(edited.options.rotation_chains.begin() + k);
            viewer.set_mapping(edited);
          });
          ImGui::PopID();
          break;
        }
      }
      ImGui::PopID();
    }
    ImGui::TreePop();
  }
  if (ImGui::TreeNode("Reference poses")) {
    bool show = viewer.reference_preview();
    if (ImGui::Checkbox("Show calibration poses", &show))
      viewer.set_reference_preview(show);
    if (ImGui::Button("Align source bone directions"))
      attempt([&] {
        auto result = viewer.calibrate_mapping_reference();
        double error = 0;
        for (auto r : result.direction_residuals)
          error = std::max(error, r);
        status = "Calibrated " + std::to_string(result.adjusted.size()) + " joints; " +
                 std::to_string(result.twist_unconstrained.size()) +
                 " need twist review; max direction error " + std::to_string(error) + " rad";
      });
    ImGui::Checkbox("Edit target reference", &reference_target);
    attempt([&] {
      auto profile = viewer.mapping_profile();
      auto &pose = reference_target ? profile.target_reference : profile.source_reference;
      reference_joint = std::clamp(reference_joint, 0, int(pose.local.size()) - 1);
      joint_combo("Reference joint", reference_joint, *pose.skeleton, false);
      auto e = to_euler(pose.local[reference_joint].rotation, {0, 1, 2});
      double d[3];
      for (int k = 0; k < 3; ++k)
        d[k] = e[k] * 180 / std::acos(-1.);
      if (double3("Local reference (deg)", d)) {
        pose.local[reference_joint].rotation = from_euler<double>(
            {d[0] * std::acos(-1.) / 180, d[1] * std::acos(-1.) / 180, d[2] * std::acos(-1.) / 180},
            {0, 1, 2});
        viewer.set_mapping_profile(mapping->source, mapping->target, profile);
      }
      if (ImGui::Button("Use current frame as reference")) {
        pose = sample(layers[reference_target ? mapping->target : mapping->source].motion,
                      layers[reference_target ? mapping->target : mapping->source].motion.start +
                          time);
        pose.morph_weights.clear();
        viewer.set_mapping_profile(mapping->source, mapping->target, profile);
      }
      if (ImGui::Button("Reset reference")) {
        pose = rest_pose(pose.skeleton);
        viewer.set_mapping_profile(mapping->source, mapping->target, profile);
      }
    });
    ImGui::TextWrapped("Review twist and hand/foot orientation. Direction matching does not "
                       "determine anatomical twist.");
    ImGui::TreePop();
  }
  if (ImGui::TreeNode("Feet and contacts")) {
    if (!mapping_foot_setup && !mapping->feet.empty()) {
      FootSetup setup;
      for (const auto &limb : mapping->feet) {
        FootLandmarks foot;
        foot.chain = limb.chain;
        foot.heel.offset = limb.heel;
        foot.toe.offset = limb.toe;
        foot.heel.source = foot.toe.source = FootLandmarkSource::Supplied;
        setup.feet.push_back(foot);
      }
      mapping_foot_setup = setup;
    }
    if (ImGui::BeginChild("ankles", ImVec2(0, 130)))
      for (int j : b->traversal()) {
        if (b->joints()[j].end_site)
          continue;
        bool chosen =
            std::find(mapping_ankles.begin(), mapping_ankles.end(), j) != mapping_ankles.end();
        ImGui::PushID(j);
        if (ImGui::Checkbox(b->joints()[j].name.c_str(), &chosen)) {
          if (chosen)
            mapping_ankles.push_back(j);
          else
            mapping_ankles.erase(std::remove(mapping_ankles.begin(), mapping_ankles.end(), j),
                                 mapping_ankles.end());
        }
        ImGui::PopID();
      }
    ImGui::EndChild();
    ImGui::Checkbox("Rigid flat soles: use support plane",
                    &mapping_landmarks.project_to_support_plane);
    if (ImGui::Button("Set up selected feet"))
      attempt([&] {
        auto feet = viewer.setup_mapping_feet(mapping_ankles, mapping_landmarks);
        status = feet.complete()
                     ? "Foot landmarks ready; inspect or override below"
                     : "Foot landmarks incomplete; inspect messages and supply missing points";
      });
    if (mapping_foot_setup) {
      for (std::size_t k = 0; k < mapping_foot_setup->feet.size(); ++k) {
        auto &f = mapping_foot_setup->feet[k];
        ImGui::PushID(int(k));
        ImGui::Text("Foot %zu", k + 1);
        for (const auto &m : f.messages)
          ImGui::TextWrapped("%s", m.c_str());
        for (auto pair : {std::pair<const char *, FootLandmark *>{"Heel local", &f.heel},
                          {"Toe local", &f.toe}}) {
          auto v = pair.second->offset.value_or(Eigen::Vector3d::Zero());
          if (double3(pair.first, v.data())) {
            pair.second->offset = v;
            pair.second->source = FootLandmarkSource::Supplied;
          }
        }
        ImGui::PopID();
      }
      if (ImGui::Button("Use edited sole points"))
        attempt([&] {
          auto p = viewer.mapping_profile();
          p.feet = mapping_foot_setup->limbs();
          viewer.set_mapping_profile(mapping->source, mapping->target, p);
          status = "Manual sole points applied";
        });
    }
    attempt([&] {
      auto p = viewer.mapping_profile();
      bool change = false;
      double ground = p.cleanup.ground_height.value_or(0);
      bool ground_enabled = bool(p.cleanup.ground_height);
      change = ImGui::Checkbox("Project plants to floor", &ground_enabled) || change;
      change = scalar("Floor height (m)", &ground, .01) || change;
      p.cleanup.ground_height = ground_enabled ? std::optional<double>(ground) : std::nullopt;
      change = scalar("Maximum root shift (m)", &p.cleanup.max_root_shift, .01) || change;
      change = scalar("Maximum bone stretch", &p.cleanup.max_stretch, .01) || change;
      if (change)
        viewer.set_mapping_profile(mapping->source, mapping->target, p);
    });
    scalar("Source ground (m)", &mapping_detection.ground_height, .01);
    scalar("Sole height threshold (m)", &mapping_detection.max_height, .01);
    scalar("Sole speed threshold (m/s)", &mapping_detection.max_speed, .01);
    scalar("Minimum plant duration (s)", &mapping_detection.min_duration, .01);
    if (ImGui::Button("Detect source foot contacts"))
      attempt([&] {
        auto result = viewer.detect_mapping_contacts(mapping_detection);
        status = "Detected " + std::to_string(result.contacts.size()) +
                 " intervals; inspect source contact timeline";
      });
    ImGui::Checkbox("Preserve source contact intervals", &mapping_preserve_contacts);
    ImGui::TreePop();
  }
  if (ImGui::Button("Check retarget preview"))
    attempt([&] {
      viewer.show_retarget_preview(true, mapping_preserve_contacts);
      status = mapping_result->satisfied
                   ? "Showing temporary preview; editable target motion unchanged"
                   : "Preview contains unsatisfied foot constraints";
    });
  if (ImGui::Button("Apply retargeting"))
    attempt([&] {
      viewer.apply_mapping(mapping_preserve_contacts);
      status = "Target motion replaced; prior state retained in edit history";
    });
  if (mapping_motion_preview && ImGui::Button("Hide temporary preview"))
    viewer.show_retarget_preview(false);
  if (mapping_result) {
    std::size_t bad = 0;
    double residual = 0;
    for (const auto &r : mapping_result->reports) {
      bad += !r.satisfied;
      for (double e : r.heel_error)
        residual = std::max(residual, e);
      for (double e : r.toe_error)
        residual = std::max(residual, e);
    }
    ImGui::Text("Unresolved frames: %zu", bad);
    ImGui::Text("Maximum sole error: %.6f m", residual);
    ImGui::Text("Plants: %zu; unmapped contacts: %zu", mapping_result->plants.size(),
                mapping_result->unmapped_contacts.size());
  }
  ImGui::PopItemWidth();
}
} // namespace anima
