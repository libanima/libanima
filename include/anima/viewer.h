// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once
#include "asset_browser.h"
#include "asset_io.h"
#include "bvh.h"
#include "character.h"
#include "evaluation.h"
#include "retarget.h"
#include "retarget_setup.h"
#include "runtime.h"
#include "parameters.h"
#include <filesystem>
#include <functional>
#include <memory>
#include <string>

namespace anima {
/// Draw schema-driven controls inside an active ImGui window. Returns true only
/// for a valid change; unknown/missing values are rejected. No graphics in core.
bool parameter_controls(const std::vector<ParameterDescriptor> &descriptors, ParameterValues &values);
template<class T> ParameterChanges edit_parameters(const ParameterSchema<T> &schema,T &options) {
  auto values=schema.values(options);
  if(parameter_controls(schema.descriptors(),values))return schema.apply(options,values);
  return {};
}
enum class SkinningBackend { CPU, GPU, Automatic };
struct ViewerOptions {
  int width = 1280, height = 800;
  std::string title = "libanima | Motion viewer";
  bool visible = true;
  int frame_limit = 0;                           // Zero keeps the interactive window open.
  double fixed_step = 0;                         // Positive seconds for reproducible capture.
  std::filesystem::path capture;                 // Final rendered frame, PNG or binary PPM.
  bool throw_on_render_error = false;            // Useful for automated captures.
  std::filesystem::path sequence;                // Directory of frames and timing.csv.
  bool show_controls = true, show_labels = true; // Clean scientific captures can hide UI.
  int samples = 4; // Requested MSAA samples: 0, 2, 4, or 8; actual support is driver-dependent.
  bool sequence_png = false; // Preserve PPM for existing sequence calls.
};
struct ViewerCamera {
  Eigen::Vector3f center{0, .9f, 0};
  float yaw = .7f, pitch = .25f, distance = 4;
};
enum class ViewerView { Perspective, Front, Top, Side };
enum class ViewerLayout { Comparison, FourViews };
enum class ViewerStyle { Preview, Studio, Technical };
enum class ViewerShadowMode { Projected, ShadowMap };
struct ViewerEnvironment {
  Eigen::Vector3f sky_top{.90f, .94f, .98f}, sky_bottom{.97f, .98f, .99f};
  Eigen::Vector3f grid_color{.72f, .76f, .82f};
  bool gradient = true, grid = true, shadows = true, lighting = true;
  float grid_spacing = 0; // Zero selects spacing from the view; positive metres is explicit.
  int grid_lines = 20, shadow_samples = 8;
  float shadow_opacity = .26f, shadow_softness = .025f;
  float ambient = .38f, key = .58f, fill = .22f;
  Eigen::Vector3f light_direction{-.4f, 1.8f, .8f}; // Scene-space direction toward the key light.
  ViewerShadowMode shadow_mode = ViewerShadowMode::Projected;
  int shadow_resolution = 2048; // ShadowMap depth texture, 256..8192.
  float shadow_bias = .0002f;   // Normalized light-depth bias.
  // ShadowMap supports opaque meshes and stick geometry, including mutual occlusion.
  // Alpha-masked/blended meshes, ghosts, trails, and annotations are excluded.
};
ViewerEnvironment viewer_style(ViewerStyle style);
struct ViewerFollow {
  std::size_t layer = 0;
  int joint = -1; // -1 follows the root; otherwise follows the selected joint in 3D.
  Eigen::Vector3f offset{0, .9f,
                         0}; // Scene-space offset; root follow keeps ground-projected height.
};
struct ViewerCapture {
  int width = 1920, height = 1080, samples = 8;
  double fps = 60, begin = 0, end = -1; // End < 0 uses viewer duration; sequence end is exclusive.
  bool controls = false, labels = false;
};
/// Encode sequential frame-000000.png files with FFmpeg (optional external executable).
/// Uses a process argument array, not a shell. Existing output files are rejected.
void encode_video(const std::filesystem::path &frames, const std::filesystem::path &output,
                  double fps = 60, const std::filesystem::path &ffmpeg = "ffmpeg");
struct SceneObject {
  Character character; // Static rest-pose geometry, including source node transforms.
  Transform placement;
  std::string label;
  std::filesystem::path asset;
  bool visible = true;
  bool plane = false; // Built-in unit XZ plane; width/depth are placement scale X/Z.
};
struct ViewerTarget {
  IKTarget target;
  int object = -1;           // -1 world; otherwise a rigid object-placement reference frame.
  double begin = 0, end = 0; // Absolute motion times, inclusive.
};
struct ViewerMapping {
  std::size_t source = 0, target = 0;
  SkeletonMap map;
  RetargetOptions options;
  std::optional<Pose> source_reference, target_reference;
  std::vector<FootLimb> feet;
  FootskateOptions cleanup;
};

enum class ViewerSelectionKind { None, Joint, Target, Object, ReferenceJoint, FootHeel, FootToe };
struct ViewerSelection {
  ViewerSelectionKind kind = ViewerSelectionKind::None;
  std::size_t layer = 0, index = 0; // Joint/target/object/foot index according to kind.
};
enum class ViewerTransformMode { Translate, Rotate, Scale };
/// Logical pixels, top-left origin. One rectangle per comparison view.
struct ViewerViewport {
  double x = 0, y = 0, width = 1, height = 1;
  ViewerView view = ViewerView::Perspective;
};
struct ViewerRay {
  Eigen::Vector3d origin, direction;
};
struct ViewerPick {
  ViewerSelection selection;
  Eigen::Vector3d point = Eigen::Vector3d::Zero(); // Scene coordinates, before display placement.
  double distance = 0;
};

/// Optional viewer. Numerical algorithms do not link to this target.
/// Motions are owned copies; motion() exposes the working copy for custom edits.
/// GLFW operations and launch() must run on the application's main thread.
class Viewer {
public:
  Viewer();
  ~Viewer();
  Viewer(const Viewer &) = delete;
  Viewer &operator=(const Viewer &) = delete;
  std::size_t add_motion(const SampledMotion &motion, const std::string &label = "");
  std::size_t add_character(const Character &character, std::size_t clip = 0, double fps = 60,
                            const std::string &label = "");
  std::size_t add_character(const Character &character, const SampledMotion &motion,
                            const std::string &label = "");
  /// Add a BVH/native motion or one animation from an enabled character adapter.
  /// Existing layers remain. BVH uses explicit caller units/basis; no unit guessing.
  std::size_t import_motion(const std::filesystem::path &path, std::size_t clip = 0,
                            double fps = 60, const BvhOptions &bvh = {});
  std::size_t import_motion(const std::filesystem::path &path, const AssetLoadOptions &options);
  void set_asset_directory(const std::filesystem::path &directory,
                           const AssetScanOptions &options = {});
  const AssetScan &asset_library() const;
  SampledMotion &motion(std::size_t index);
  const SampledMotion &motion(std::size_t index) const;
  std::shared_ptr<const Character> layer_character(std::size_t layer) const;
  /// Apply a brush to the first visible mesh hit on this layer, in the displayed
  /// pose. Radius is in metres and joint is the skeleton index. Returns false on a miss.
  bool paint_weights(std::size_t layer, const ViewerRay &ray, int joint, double radius,
                     double target_weight, double opacity = 1);
  double time() const;
  void set_time(double seconds);
  void set_playing(bool playing);
  void set_overlay(bool overlay);
  /// Configured orbit camera. In follow mode, camera_target() replaces its center.
  ViewerCamera camera() const;
  void set_camera(const ViewerCamera &camera);
  /// Independent orthographic centers and zoom. Front looks from +Z, Top from +Y,
  /// Side from +X. Orthographic yaw/pitch are fixed; distance controls visible height.
  ViewerCamera view_camera(ViewerView view) const;
  void set_view_camera(ViewerView view, const ViewerCamera &camera);
  void set_layout(ViewerLayout layout);
  ViewerLayout layout() const;
  void set_orientation_cube_visible(bool visible);
  bool orientation_cube_visible() const;
  /// Snap the perspective orbit to a signed world axis (axis 0=X, 1=Y, 2=Z).
  void orient_camera(int axis, int sign = 1);
  /// Snap the perspective camera to look toward its focus from this direction.
  /// Preserves focus and distance; finite nonzero directions only.
  void orient_camera(const Eigen::Vector3f &direction);
  void set_follow(bool follow);
  void set_follow_target(const ViewerFollow &target);
  ViewerFollow follow_target() const;
  bool following() const;
  /// Set an orbit camera from explicit world-space eye and look-at positions.
  void look_at(const Eigen::Vector3f &eye, const Eigen::Vector3f &target);
  void set_environment(const ViewerEnvironment &environment);
  ViewerEnvironment environment() const;
  /// Rigid display placement applied to characters, objects, grid, and annotations.
  /// Numerical motion and constraint coordinates are unchanged.
  void set_scene_transform(const Transform &placement);
  Transform scene_transform() const;
  /// Current eye position, including the selected follow target and scene placement.
  Eigen::Vector3f camera_position() const;
  Eigen::Vector3f camera_position(ViewerView view) const;
  /// Current world-space look-at point, including follow and scene placement.
  Eigen::Vector3f camera_target() const;
  Eigen::Vector3f camera_target(ViewerView view) const;
  /// Save working motion, annotations and source metadata to .anima, or use BVH.
  /// A paired BVH also retains the native data alongside the conventional skeleton.
  void save_motion_layer(std::size_t layer, const std::filesystem::path &,
                         bool bvh_companion = false) const;
  /// Render one displayed character at the current playhead in a fitted perspective view.
  /// Uses the layer color and skinning mode. Works without opening a graphics window.
  Image render_layer(std::size_t layer, int width, int height, int samples_per_axis = 2) const;
  /// Render displayed poses, motion ghosts, and visible props through the shared perspective
  /// camera.
  Image render_scene(int width, int height, int samples_per_axis = 2) const;
  /// Display a fitted character preview, or the scene when no layer is supplied.
  void show_material_preview(std::optional<std::size_t> layer = {});
  /// Capture functions open a hidden render context on the main thread. These are
  /// called outside launch(); output dimensions are physical pixels. Playback state is restored;
  /// callbacks retain their normal behavior. A failed capture preserves the previous
  /// image or sequence. If video encoding fails, the captured frames can be retried.
  void capture_image(const std::filesystem::path &path, const ViewerCapture &settings = {});
  std::size_t capture_sequence(const std::filesystem::path &directory,
                               const ViewerCapture &settings = {});
  void capture_video(const std::filesystem::path &path, const ViewerCapture &settings = {},
                     const std::filesystem::path &ffmpeg = "ffmpeg");
  void fit_camera();
  /// Per-layer stick figure, trail, and label color; RGB components in [0,1].
  void set_color(std::size_t layer, const Eigen::Vector3f &color);
  Eigen::Vector3f color(std::size_t layer) const;
  /// Toggle root trajectory overlays, including in image and video captures.
  void set_root_trails_visible(bool visible);
  void set_mesh_visible(bool visible);
  /// Per-layer method/backend selection enables matched-pose comparisons.
  void set_deformation(std::size_t layer, SkinningMethod method,
                       SkinningBackend backend = SkinningBackend::CPU);
  /// Explicit head node for rigs without a recognizable head name. -1 hides it; -2 restores
  /// automatic selection.
  void set_head_joint(std::size_t layer, int joint);
  void set_skeleton_visible(bool visible);
  /// Per-layer skeleton overlay, enabled by default. Current-pose drawing and joint
  /// picks also require the global switch. Disabling this layer hides its rest and
  /// ghost skeletons too. Mesh visibility is unchanged.
  void set_skeleton_visible(std::size_t layer, bool visible);
  /// Per-layer preference, independent of the global skeleton switch.
  bool skeleton_visible(std::size_t layer) const;
  std::size_t layer_count() const;
  std::size_t add_object(const Character &character, const std::string &label = "",
                         const Transform &placement = {}, const std::filesystem::path &asset = {});
  /// Finite XZ floor, centered at the origin, with an upward normal. No asset import needed.
  std::size_t add_plane(double width = 4, double depth = 4, const std::string &label = "Floor");
  void set_plane_size(std::size_t object, double width, double depth);
  std::size_t import_object(const std::filesystem::path &path, const Transform &placement = {});
  std::size_t object_count() const;
  const SceneObject &object(std::size_t index) const;
  void set_object_placement(std::size_t index, const Transform &placement);
  /// Rigid translation/rotation frame. Object mesh scale does not scale reference coordinates.
  ReferenceFrame object_reference(std::size_t index) const;
  void set_targets(std::size_t layer, const std::vector<ViewerTarget> &targets);
  const std::vector<ViewerTarget> &targets(std::size_t layer) const;
  /// Rebind a target while preserving its world pose at the specified time.
  void set_target_reference(std::size_t layer, std::size_t target, int object, double time);
  std::vector<IKTarget> world_targets(std::size_t layer, double absolute_time) const;
  IKResult apply_ik(std::size_t layer, double absolute_time, const IKOptions &options = {},
                    double influence_radius = 0);
  /// Inspect the latest recorded solve without changing motion. -1 restores the
  /// current motion pose. A custom edit invalidates the trace; preview pauses playback.
  void preview_solver_step(std::size_t layer, int step = -1);
  const std::vector<IKIterationT<double>> &solver_trace(std::size_t layer) const;
  /// Retimes motion, authored target intervals, contact observations, and reference frames
  /// together.
  void set_clip(std::size_t layer, const MotionClip &clip, double fps = 60);
  void retime_layer(std::size_t layer, double speed);
  /// Call after custom edits through motion(); clears cached curves/metrics and marks contacts
  /// stale.
  void notify_motion_changed(std::size_t layer);
  void set_contacts(std::size_t layer, const ContactTrack &contacts);
  void set_schedule(std::size_t layer, const ContactSchedule &schedule);
  void set_metrics(std::size_t layer, const EvaluationResult &metrics);
  void set_search_results(std::size_t layer, const FeatureVector &query,
                          const SearchResult &results);
  void set_mapping(const ViewerMapping &mapping);
  const std::optional<ViewerMapping> &mapping() const;
  /// Apply name/role suggestions, unique root suggestions, and a leg-chain scale
  /// when both named legs are available. Every setting remains editable.
  MappingSuggestions configure_mapping(std::size_t source, std::size_t target);
  RetargetProfile mapping_profile() const;
  void set_mapping_profile(std::size_t source, std::size_t target, const RetargetProfile &profile);
  ReferenceCalibration calibrate_mapping_reference();
  FootSetup setup_mapping_feet(const std::vector<int> &target_ankles,
                               const FootLandmarkOptions &options = {});
  ContactTrack detect_mapping_contacts(const ContactDetectionOptions &options = {});
  RetargetPreview preview_mapping(bool preserve_contacts = false) const;
  /// Display a temporary candidate without replacing the target's editable motion.
  void show_retarget_preview(bool enabled, bool preserve_contacts = false);
  /// Rejects unsatisfied contact corrections; preview_mapping() exposes candidates.
  void apply_mapping(bool preserve_contacts = false);
  void save_mapping_profile(const std::filesystem::path &path) const;
  void load_mapping_profile(const std::filesystem::path &path, std::size_t source,
                            std::size_t target);
  /// Adds a new static prepared target; existing layers and input asset stay intact.
  std::size_t add_retarget_target(const Character &character, const std::string &label = "");
  std::size_t import_retarget_target(const std::filesystem::path &path);
  void set_reference_preview(bool enabled);
  bool reference_preview() const;
  /// The immutable asset reference allows sessions to retain textured mesh geometry.
  void set_asset_reference(std::size_t layer, const std::filesystem::path &path);
  /// Self-contained numerical snapshots; meshes use asset references or exported GLB sidecars.
  /// Callback code is not serialized. Session loading is transactional.
  /// The .animasession extension embeds motion, scene settings, and mesh assets
  /// into a relocatable archive. Geometry uses the optional GLB writer.
  void save_session(const std::filesystem::path &path) const;
  void load_session(const std::filesystem::path &path);
  /// Reclaim unreferenced generations owned by this loose session. Neighboring loose session
  /// manifests are inspected automatically. Supply any external manifests that also reference these
  /// files.
  static std::size_t
  prune_session_assets(const std::filesystem::path &path,
                       const std::vector<std::filesystem::path> &external_sessions = {});
  /// Explicit fixed-step replay from reset, then scrubbing samples the recorded result.
  /// reset returns the initial world pose; advance returns each subsequent controller frame.
  /// root_placement is the initial placement when frames separately own root deltas.
  void replay_controller(std::size_t layer, std::size_t frames, double interval,
                         const std::function<Pose()> &reset,
                         const std::function<ControllerFrame(double)> &advance,
                         const Transform &root_placement = {});
  /// Editable scene coordinates. Projection/picking use the same camera as rendering.
  /// Joint/target handles are selectable through geometry; object hits use triangles.
  std::optional<Eigen::Vector3d> project(const Eigen::Vector3d &point,
                                         const ViewerViewport &viewport) const;
  ViewerRay screen_ray(const Eigen::Vector2d &pixel, const ViewerViewport &viewport) const;
  std::optional<ViewerPick> pick(const Eigen::Vector2d &pixel, const ViewerViewport &viewport,
                                 std::size_t layer, double radius_pixels = 10) const;
  ViewerSelection selection() const;
  void select(const ViewerSelection &selection);
  Transform selection_transform() const;
  /// Objects support TRS; targets support translation/orientation; joints support
  /// rotation or IK translation (fixed bone lengths); root translation is direct.
  /// Reference joints rotate only. Heel/toe landmarks translate in ankle coordinates.
  void transform_selection(const Transform &transform, ViewerTransformMode mode,
                           const IKOptions &ik = {}, double influence_radius = 0);
  void set_transform_mode(ViewerTransformMode mode);
  void set_local_axes(bool local);
  /// Explicit transactions also group custom edits. Begin captures the editable document;
  /// commit discards no-ops, clears redo on a branch, and retains at most 32 steps.
  /// Cancel restores the document. Nested transactions are rejected. Camera navigation,
  /// playback, caches, callbacks, and external files are not part of this history.
  /// Native controls and viewport drags create transactions automatically.
  void begin_edit(const std::string &label = "Edit");
  bool commit_edit();
  void cancel_edit();
  bool editing() const;
  bool can_undo() const;
  bool can_redo() const;
  bool undo();
  bool redo();
  void clear_history();
  void launch(const ViewerOptions &options = {});
  /// Optional custom asset loader, used by object import and session restoration.
  std::function<Character(const std::filesystem::path &)> load_character;
  /// Called before sampling with the frame interval in seconds. Can update motion
  /// data using any library/custom method; time() gives the current playback time.
  std::function<void(Viewer &, double)> on_frame;
  /// Called inside a Dear ImGui window for additional controls.
  std::function<void(Viewer &)> on_controls;

private:
  void save_session_files(const std::filesystem::path &, bool embed_assets) const;
  void load_session_files(const std::filesystem::path &, bool local_resources);
  void launch_impl(const ViewerOptions &, bool require_empty_sequence);
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

void view(const Character &character, const ViewerOptions &options = {});
void compare(const Character &character, const SampledMotion &a, const SampledMotion &b,
             const ViewerOptions &options = {});
void view(const SampledMotion &motion, const ViewerOptions &options = {});
void compare(const SampledMotion &a, const SampledMotion &b, const ViewerOptions &options = {});
} // namespace anima
