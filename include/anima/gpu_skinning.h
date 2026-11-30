// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once
#include "character.h"
#include <memory>
namespace anima {
struct GpuSkinningCapabilities {
  int max_joints = 0;
  int max_influences = 8;
  bool float_readback = false;
};
/// Determine whether the device can represent this palette and all positive
/// weights without pruning the asset.
template <class S>
bool gpu_palette_fits(const SkinnedMeshT<S> &mesh, const GpuSkinningCapabilities &caps) {
  if (caps.max_joints <= 0 || caps.max_influences <= 0 ||
      std::max<std::size_t>(1, mesh.joint_nodes.size()) > static_cast<std::size_t>(caps.max_joints))
    return false;
  for (Eigen::Index v = 0; v < mesh.weights.rows(); ++v)
    if ((mesh.weights.row(v).array() > S(0)).count() > caps.max_influences)
      return false;
  return true;
}
/// Optional anima::viewer component. Construct, use, and destroy while the same
/// GLFW OpenGL 2.1 compatibility context is current. Owns its buffers/programs.
/// Skinning runs in float vertex shaders; morph accumulation and input validation
/// run on the CPU. No automatic pruning, method switching, or CPU fallback.
class GpuSkinner {
public:
  GpuSkinner();
  ~GpuSkinner();
  GpuSkinner(const GpuSkinner &) = delete;
  GpuSkinner &operator=(const GpuSkinner &) = delete;
  GpuSkinningCapabilities capabilities() const;
  /// Upload geometry and the pose palette. Supports both library scalar types;
  /// GPU computation and readback are float in either case. A failed update
  /// invalidates the previous result until a successful update.
  template <class S>
  void update(const SkinnedMeshT<S> &mesh, const PoseT<S> &pose,
              SkinningMethod method = SkinningMethod::LinearBlend);
  /// Draw using current GL modelview/projection matrices. Base-color texture,
  /// if present, must be bound on texture unit 0. Caller controls depth, blending,
  /// alpha testing, and face culling. Uses the viewer's diffuse lighting model.
  void draw();
  /// Read the same vertex-shader outputs through an RGBA32F framebuffer.
  /// Requires float textures and EXT_framebuffer_object. Does not render a view.
  DeformedMeshT<float> readback();

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
} // namespace anima
