// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once
#include "frame_recording.h"
#include <anima/viewer.h>
#include <array>
#include <fstream>
namespace anima {
struct ViewerRenderContext;
class ViewerShadowMap;
void write_viewer_image(const std::filesystem::path &, int, int,
                        const std::vector<unsigned char> &);
struct Viewer::Impl {
  std::shared_ptr<detail::ScratchDirectory> session_resources;
  struct Snapshot {
    SampledMotion motion;
    std::optional<ContactTrack> contacts;
    std::optional<ContactSchedule> schedule;
    std::vector<ViewerTarget> targets;
    std::optional<MotionClip> keys;
  };
  struct Layer {
    SampledMotion motion, original;
    std::string label;
    std::optional<std::string> imported_id;
    std::map<std::string, std::string> asset_metadata;
    bool projected_bvh = false;
    std::shared_ptr<const Character> character;
    Eigen::Vector3f color{.30f, .46f, .64f};
    int skinning = 0, backend = 0;
    std::filesystem::path asset;
    std::optional<ContactTrack> contacts;
    std::optional<ContactSchedule> schedule;
    std::vector<ViewerTarget> targets;
    std::optional<IKResult> solver;
    int trace_step = -1;
    EvaluationResult metrics;
    FeatureVector query;
    SearchResult candidates;
    std::optional<MotionClip> keys;
    std::vector<Snapshot> intermediates;
    int head_joint = -2; // -2 automatic, -1 disabled, otherwise explicit node.
    bool show_skeleton = true;
  };
  struct Document {
    std::vector<Layer> layers;
    std::vector<SceneObject> objects;
    std::optional<ViewerMapping> mapping;
    ViewerEnvironment environment;
    Transform scene_transform;
    bool reference_preview = false;
    std::string signature;
  };
  struct HistoryEntry {
    Document document;
    std::string label;
  };
  std::vector<HistoryEntry> undo_steps, redo_steps;
  std::optional<HistoryEntry> edit_input;
  bool ui_edit = false;
  ViewerSelection selection;
  ViewerTransformMode transform_mode = ViewerTransformMode::Translate;
  bool local_axes = false;
  int drag_axis = -2; // -2 inactive; -1 screen-plane translation; 0..2 axis.
  int drag_view = 0;
  Transform drag_transform;
  Eigen::Vector3d drag_direction = Eigen::Vector3d::Zero(), drag_start = Eigen::Vector3d::Zero();
  double drag_parameter = 0, drag_scale = 1;
  Document document(const Viewer &viewer) const;
  void restore(const Document &document);
  std::string document_signature(const Viewer &viewer) const;
  void viewport_controls(Viewer &viewer);
  void viewport_interaction(Viewer &viewer, const ViewerViewport &viewport, std::size_t layer);
  bool viewport_input = false;
  bool orientation_cube = true, cube_drag = false, cube_home_pressed = false;
  ViewerLayout layout = ViewerLayout::Comparison;
  std::array<ViewerCamera, 3> ortho_cameras;
  int viewport_id = 0, navigation_view = -1, cube_drag_view = -1;
  void orientation_widget(Viewer &viewer, const ViewerViewport &viewport);
  void navigate(Viewer &viewer, const ViewerViewport &viewport);
  std::vector<Layer> layers;
  double time = 0;
  bool playing = true, overlay = false, loop = true, trails = true, ghosts = false, follow = false;
  bool show_mesh = false, show_skeleton = true, stick_figure = true, head = false;
  float speed = 1, yaw = .7f, pitch = .25f, distance = 4;
  Eigen::Vector3f center{0, .9f, 0};
  ViewerEnvironment environment;
  ViewerFollow follow_target;
  Transform scene_transform;
  bool shadow_pass = false;
  int style = 1;
  std::shared_ptr<const Image> material_preview;
  std::string material_preview_label;
  bool capture_scene_materials = false;
  std::optional<std::size_t> preview_layer;
  int capture_width = 1920, capture_height = 1080;
  double capture_fps = 60;
  bool capture_clean = true, record_png = true;
  bool recording_start = false, resize_requested = false;
  char video_path[512] = "motion.mp4", ffmpeg_path[512] = "ffmpeg";
  int selected = 0, joint = 0, radius = 2;
  bool paint_skin = false;
  double skin_brush_radius = .05;
  float skin_brush_weight = 1, skin_brush_opacity = .5f;
  float translation[3] = {0, 0, 0}, rotation[3] = {0, 0, 0};
  char export_path[512] = "edited.bvh";
  bool export_bvh_companion = false;
  std::string status;
  std::vector<SceneObject> objects;
  std::optional<ViewerMapping> mapping;
  bool mapping_reference_preview = false, mapping_preserve_contacts = false;
  bool mapping_motion_preview = false;
  int mapping_source = 0, mapping_target = 1, reference_joint = 0;
  bool reference_target = false;
  int chain_source_begin = 0, chain_source_end = 1, chain_target_begin = 0, chain_target_end = 1,
      chain_rotation_mode = 0;
  bool mapping_roots_pending = false;
  int mapping_source_root_edit = -1, mapping_target_root_edit = -1;
  std::vector<int> mapping_ankles;
  std::optional<MappingSuggestions> mapping_suggestions;
  std::optional<FootSetup> mapping_foot_setup;
  std::optional<RetargetPreview> mapping_result;
  ContactDetectionOptions mapping_detection;
  FootLandmarkOptions mapping_landmarks;
  char character_path[512] = "character.glb", profile_path[512] = "retarget-profile.json";
  bool joint_trail = false, axes = false, rest = false, error_colors = false, show_targets = true;
  float error_scale = .1f, edit_speed = 1, edit_fps = 60, influence = 0;
  int selected_object = 0, selected_target = 0, solver_method = 0, chain_root = 0,
      chain_middle = -1;
  float ik_soften = 1, ik_twist = 0, ik_weight = 1;
  IKOptions ik_settings;
  char trace_path[512] = "ik-trace.json";
  float pole[3] = {0, 0, 1};
  bool use_pole = false;
  int curve_channel = 0, curve_component = 0, curve_key = 0, metric_index = 0;
  AssetScan asset_scan;
  char asset_directory[512] = "assets", asset_query[256] = "";
  bool asset_recursive = true;
  int asset_clip = 0;
  int asset_up = 0; // Auto, +Y, +Z, +X, -Y, -Z, -X for BVH.
  double asset_fps = 60, asset_bvh_scale = 1, asset_geometry_time = 0;
  bool asset_geometry_snapshot = false;
  double asset_asf_scale = 0, asset_obj_scale = 1, asset_c3d_scale = 0;
  char asset_asf_path[1024] = {}, asset_c3d_rig[1024] = {};
  bool asset_bvh_companion = false;
  char asset_usd_skeleton[1024] = {}, asset_usd_animation[1024] = {};
  std::filesystem::path asset_selected;
  std::optional<Character> asset_preview;
  std::vector<std::string> asset_warnings;
  std::vector<MeshDiagnostics> mesh_report;
  std::string mesh_report_label;
  void browser_controls(Viewer &viewer);
  char object_path[512] = "object.glb", session_path[512] = "session.json";
  char image_path[512] = "screenshot.png", sequence_path[512] = "frames";
  std::filesystem::path requested_capture;
  std::unique_ptr<detail::FrameRecording> recording;
  std::size_t recorded_frames = 0;
  void finish_recording() {
    if (auto active = std::move(recording))
      active->commit();
  }
  double duration() const;
  void fit();
  Eigen::Vector3f camera_center() const;
  void draw_shadowmap(int layer, ViewerShadowMap &map);
  void draw_shadows(int layer); // -1 casts all layers in overlay mode.
  std::vector<int> visible_joints(const Layer &layer) const;
  void skeleton(const Layer &layer, double elapsed, const Eigen::Vector3f &color, float alpha);
  void mesh(const SkinnedMesh &mesh, const Pose &pose, const Layer &layer,
            ViewerRenderContext &context);
  void draw_layer(std::size_t index, ViewerRenderContext &context);
  void draw_objects(ViewerRenderContext &context);
  void draw_annotations(std::size_t layer, const Viewer &viewer);
  void controls(Viewer &viewer);
  void retarget_controls(Viewer &viewer);
  Pose display_pose(const Layer &layer, double elapsed) const;
  void snapshot(Layer &layer);
  void changed(Layer &layer, bool invalidate_contacts = true);
};
} // namespace anima
