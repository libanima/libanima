// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once
#include "character.h"
#include <filesystem>
namespace anima {
/// Local buffers and images named by the glTF document, including GLB external resources.
std::vector<std::filesystem::path> gltf_resources(const std::filesystem::path &,
                                                  std::size_t max_bytes);
struct GltfOptions {
  int scene = -1; // Default scene, or scene zero if no default is declared.
  std::size_t max_nodes = 10000, max_vertices = 2000000, max_values = 50000000;
  std::size_t max_file_bytes = 268435456, max_image_pixels = 16777216;
};
/// Optional anima::gltf adapter. glTF metres, right-handed Y-up coordinates.
/// Keeps source node indices and keyed interpolation. Geometry is owned.
/// Supports triangle primitives, PNG/JPEG, core skinning and morph animation.
/// Required extensions outside KHR_materials_unlit/KHR_texture_transform fail.
/// PBR factors are retained; viewer uses a simple diffuse preview material.
template <class S = double>
CharacterT<S> load_gltf(const std::filesystem::path &path, const GltfOptions &options = {});
struct GltfWriteReport {
  std::vector<std::string> warnings;
  std::size_t bytes = 0;
  double max_float_absolute_error = 0;
};
/// Edit one take while preserving other scene objects. Successive library edits reuse their
/// animation buffers. After an external scene edit, prior resources are retained in case a
/// mesh, another take, or an extension has begun sharing them.
GltfWriteReport replace_gltf_animation(const std::filesystem::path &, const Character &,
                                       std::size_t take);
/// Writes .glb or self-contained .gltf with embedded buffer/PNG textures.
/// Independent step/linear/cubic channels, morphs, all skin influences, and basic
/// materials are preserved in glTF's float precision. libanima extras preserve
/// joint labels/end sites, source timeline offsets, events, and clip bounds;
/// other readers may ignore these extras. Unsupported bindings throw.
template <class S>
GltfWriteReport save_gltf(const std::filesystem::path &path, const CharacterT<S> &character);
} // namespace anima
