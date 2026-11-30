// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "character.h"
#include "motion.h"
namespace anima {
template <class S> struct MotionPartT {
  std::shared_ptr<const SkeletonT<S>> skeleton;
  std::string prefix, motion_name;
  std::size_t joint_begin = 0, mesh_begin = 0, mesh_count = 0;
  /// Convert an original joint/mesh index to its assembly index.
  int joint(int original) const;
  std::size_t mesh(std::size_t original) const;
  std::vector<std::size_t> meshes() const;
};
template <class S> struct MotionAssemblyT {
  CharacterT<S> character;
  SampledMotionT<S> motion;
  std::vector<MotionPartT<S>> parts;
};
/// Assemble synchronized characters and rigid props into one forest hierarchy.
/// Sample counts, interval, and start must agree; resample explicitly otherwise.
/// Source rigs/meshes stay unchanged. Skin palettes, morph channels, and events
/// are remapped. Names receive unique component prefixes. This combines the
/// supplied motions, not the source characters' independent clip libraries.
template <class S>
MotionAssemblyT<S> assemble_motions(const std::vector<CharacterT<S>> &,
                                    const std::vector<SampledMotionT<S>> &,
                                    const std::vector<std::string> &names = {});
/// Retain each component's independent keyed clips on the assembled skeleton.
/// Unanimated parts use rest channels. Clip times, interpolation, and events
/// stay intact and the component prefix identifies their origin.
template <class S>
MotionAssemblyT<S> assemble_motion_library(const std::vector<CharacterT<S>> &characters,
                                           const std::vector<SampledMotionT<S>> &motions,
                                           const std::vector<std::string> &names = {});
/// Extract the corresponding channels on the original skeleton after editing.
/// Supports a changed sample grid. Events with this part's prefix are restored;
/// unprefixed assembly events are not assigned to an individual part.
template <class S>
SampledMotionT<S> extract_motion(const MotionAssemblyT<S> &, std::size_t part,
                                 const SampledMotionT<S> &edited);
using MotionAssembly = MotionAssemblyT<double>;
using MotionPart = MotionPartT<double>;
} // namespace anima
