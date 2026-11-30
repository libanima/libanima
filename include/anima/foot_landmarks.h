// SPDX-License-Identifier: MPL-2.0
// See LICENSE in the libanima source distribution.
#pragma once
#include "character.h"
#include "footskate.h"
namespace anima {
enum class FootLandmarkSource { Unresolved, Supplied, Joint, Geometry, Estimated };
template <class S> struct FootLandmarkT {
  std::optional<Vec3<S>> offset; // Ankle-local, never a world planting anchor.
  FootLandmarkSource source = FootLandmarkSource::Unresolved;
  int joint = -1; // Set only for a joint-derived point.
};
template <class S> struct FootLandmarkHintsT {
  int ankle = -1;
  std::optional<Vec3<S>> heel, toe;    // Manual ankle-local overrides, highest priority.
  int heel_joint = -1, toe_joint = -1; // Explicit descendant joint overrides.
  std::optional<Vec3<S>> forward; // World direction, needed for mesh-only feet without toe joints.
};
struct FootLandmarkOptions {
  Eigen::Vector3d up = Eigen::Vector3d::UnitY(); // Calibration-pose world up.
  bool allow_heel_estimate = true;
  bool project_to_support_plane =
      false;                   // Explicit rigid, flat-sole assumption for geometry estimates.
  double heel_fraction = .2;   // Behind ankle, relative to horizontal ankle-to-toe distance.
  double min_foot_weight = .5; // Combined ankle and descendant influence.
  double sole_band_fraction = .1, end_band_fraction = .1;
};
template <class S> struct FootLandmarksT {
  std::array<int, 3> chain = {-1, -1, -1};
  FootLandmarkT<S> heel, toe;
  std::vector<std::string> messages;
};
template <class S> struct FootSetupT {
  std::vector<FootLandmarksT<S>> feet;
  /// Both finite points must exist and be separated for every requested foot.
  bool complete() const;
  /// Throws if incomplete; never substitutes the default FootLimb offsets.
  std::vector<FootLimbT<S>> limbs() const;
};
/// Resolve caller-identified ankles in a calibration pose (normally rest pose
/// with feet flat). Immediate parents define the consecutive knee/hip chain.
/// Manual offsets, then explicit joint hints, take precedence. Otherwise estimate
/// sole points from supplied geometry, then use unambiguous descendant joints.
/// Exact labels "foot.heel"/"foot.toe" outrank conventional name suffixes.
/// A unique end site can supply a toe when neither label nor name matches.
/// Ambiguous matches remain unresolved. No ankle-name or anatomy guessing.
///
/// Geometry uses ankle/subtree skin weights (or a rigidly attached mesh), selects
/// a bottom band, and averages its rear/front end bands. Optional support-plane
/// projection places geometry-derived points at the lowest selected vertex height;
/// supplied points and joint hints keep priority. Use only for rigid flat soles. These are
/// estimates of a rigid sole, not guaranteed surface correspondences. The forward direction comes
/// from a toe or an explicit hint; up is supplied in calibration world space. Without a heel
/// marker/usable geometry, the optional scale-relative heel estimate uses the toe's height. Inspect
/// provenance/messages, especially on articulated toes, unusual shoes, or non-flat calibration
/// poses. Missing toes are not invented. Inputs use the library's meter convention.
template <class S>
FootSetupT<S> setup_foot_landmarks(const PoseT<S> &calibration,
                                   const std::vector<FootLandmarkHintsT<S>> &hints,
                                   const FootLandmarkOptions &options = {},
                                   const std::vector<SkinnedMeshT<S>> &meshes = {});
/// Convenience overload when only ankle indices are needed. The result remains
/// editable; use per-foot hints for manual offsets or explicit landmark joints.
template <class S>
FootSetupT<S> setup_foot_landmarks(const PoseT<S> &calibration, const std::vector<int> &ankles,
                                   const FootLandmarkOptions &options = {},
                                   const std::vector<SkinnedMeshT<S>> &meshes = {});
using FootLandmark = FootLandmarkT<double>;
using FootLandmarkHints = FootLandmarkHintsT<double>;
using FootLandmarks = FootLandmarksT<double>;
using FootSetup = FootSetupT<double>;
} // namespace anima
