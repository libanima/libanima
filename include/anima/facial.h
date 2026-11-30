// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "character.h"
namespace anima {
using FacialWeights = std::map<int, std::vector<double>>; // Mesh node to ordered morph weights.
using FacialPoses =
    std::map<std::string, FacialWeights>; // Pose offsets relative to a neutral face.
/// The cue holds from begin to end in seconds. The approach precedes begin and release follows end.
/// Cues in one group share influence. Different groups, e.g. speech and eyes, add independently.
struct FacialCue {
  std::string pose;
  double begin = 0, end = 0, attack = .06, release = .08, strength = 1;
  std::string group = "speech";
};
/// Read neutral weights from the model, including zero defaults.
template <class S> FacialWeights facial_neutral(const CharacterT<S> &);
class FacialPerformance {
public:
  FacialPerformance(FacialWeights neutral, FacialPoses poses, std::vector<FacialCue> cues);
  /// Sample a timed viseme or expression performance on the neutral face.
  FacialWeights sample(double seconds) const;
  /// Add cue offsets to the animated base weights. Leaves the skeletal pose intact.
  template <class S> PoseT<S> apply(const PoseT<S> &, double seconds) const;
  /// A rest pose expands at its sample rate from the earliest attack through the last release.
  /// An animated base retains its original clock. cue_range() exposes any cropped cues.
  std::optional<std::pair<double, double>> cue_range() const;
  template <class S> SampledMotionT<S> bake(const SampledMotionT<S> &) const;
  template <class S>
  SampledMotionT<S> bake(const SampledMotionT<S> &, std::size_t max_transforms) const;

private:
  struct Data;
  std::shared_ptr<const Data> data_;
};
} // namespace anima
