// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "stick_geometry.h"
#include "surface_retarget.h"
#include <limits>
namespace anima {
struct SurfaceSelectionOptions {
  std::vector<std::size_t> meshes; // Empty selects all meshes.
  int influence_root = -1;         // Optional joint subtree; all three vertices must pass.
  double min_influence = .5, max_distance = std::numeric_limits<double>::infinity();
};
template <class S> struct SurfaceHitT {
  MeshLandmark landmark;
  Vec3<S> position = Vec3<S>::Zero(), normal = Vec3<S>::Zero();
  S distance = 0; // Euclidean distance to query, or distance along a normalized ray.
};
/// Search the currently deformed LBS triangles, including morphs. Returns no hit
/// when the permitted geometry is empty/out of range. Degenerate triangles are
/// skipped. Closest-point ties choose the first mesh/triangle in input order.
/// An influence filter retains only triangles whose three vertices have at least
/// min_influence from the named subtree; it is not an anatomical classifier.
template <class S>
std::optional<SurfaceHitT<S>>
closest_surface_landmark(const CharacterT<S> &character, const PoseT<S> &pose,
                         const Vec3<S> &world_point, const SurfaceSelectionOptions &options = {});
/// Two-sided ray selection with a finite nonzero world direction. The direction
/// is normalized internally. Returned barycentrics bind the selected material
/// point across subsequent poses; rebind the MeshLandmark when morphs change.
template <class S>
std::optional<SurfaceHitT<S>>
ray_surface_landmark(const CharacterT<S> &character, const PoseT<S> &pose, const Vec3<S> &origin,
                     const Vec3<S> &direction, const SurfaceSelectionOptions &options = {});
enum class LandmarkSource { Unresolved, Joint, StickGeometry, Supplied };
template <class S> struct HandLandmarkT {
  int joint = -1;
  std::optional<SkinPointT<S>> point;
  LandmarkSource source = LandmarkSource::Unresolved;
};
template <class S> struct HandLandmarkHintsT {
  int palm_joint = -1;
  std::map<std::string, int> tip_joints; // thumb, index, middle, ring, little.
  std::optional<SkinPointT<S>> palm;
  std::map<std::string, SkinPointT<S>> tips;
  bool stick_tips = false; // Use the shared viewer geometry for terminal tips.
};
template <class S> struct HandLandmarksT {
  int wrist = -1;
  HandLandmarkT<S> palm;
  std::map<std::string, HandLandmarkT<S>> tips;
  std::vector<std::string> messages;
};
/// Resolve a caller-identified wrist's palm and individual fingertip landmarks.
/// Exact labels hand.palm and hand.<digit>.tip take precedence over conventional
/// Hand/Palm and <digit>Tip names. A single leaf under a named <digit>Base is
/// accepted. Missing/ambiguous roles remain unset; a fingerless hand is valid.
/// Joint-derived palm/tips are joint centers, not inferred skin surfaces. Select
/// a mesh surface explicitly for contact. Each manual point/joint overrides only
/// its role. No index or direction is invented for an ambiguous hierarchy.
template <class S>
HandLandmarksT<S> setup_hand_landmarks(const PoseT<S> &calibration, int wrist,
                                       const HandLandmarkHintsT<S> &hints = {});
using SurfaceHit = SurfaceHitT<double>;
using HandLandmarkHints = HandLandmarkHintsT<double>;
using HandLandmarks = HandLandmarksT<double>;
} // namespace anima
