// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "character.h"
#include <functional>
namespace anima {
/// World-space inputs to a custom material shader. Colors are linear RGB.
/// visibility is direct-light transmittance through opaque, masked, and blended geometry.
struct SurfaceShading {
  Eigen::Vector3d point, normal, view, light, base_color;
  double metallic = 0, roughness = 1, visibility = 1;
  bool unlit = false;
};
struct RenderOptions {
  int width = 640, height = 480, samples_per_axis = 2;
  double vertical_fov_degrees = 35;
  Eigen::Vector3d view_direction{.65, .25, 1}, up = Eigen::Vector3d::UnitY();
  // Supply both to keep the same camera across a shot. Otherwise fit the posed geometry.
  std::optional<Eigen::Vector3d> eye, target;
  Eigen::Vector3d light_direction{-.4, 1.8, .8}, background{.82, .88, .95},
      floor_color{.71, .75, .8};
  std::optional<double> floor_y;
  bool shadows = true;
  std::size_t max_layers = 128;
  std::function<Eigen::Vector3d(const SurfaceShading &)> shade;
  Eigen::Vector3d stick_color{.065, .145, .25}; // Linear RGB for a mesh-free skeleton.
  SkinningMethod skinning = SkinningMethod::LinearBlend;
  // Zero uses analytic ambient light. Positive depths sample reflected light from the
  // sky and scene surfaces. The same scene and seed reproduce the same image.
  int indirect_bounces = 0, indirect_samples = 8;
  std::uint32_t seed = 0;
  bool indirect_specular =
      true; // Sample the GGX and diffuse lobes; false selects diffuse transport.
};
/// A posed layer or static prop. Poses are owned, characters are borrowed during rendering.
/// A null character draws a stick skeleton. Placement may include nonuniform scale and shear.
template <class S> struct RenderInstanceT {
  const CharacterT<S> *character = nullptr;
  PoseT<S> pose;
  Mat4<S> placement = Mat4<S>::Identity();
  std::optional<Eigen::Vector3d> stick_color;
  std::optional<SkinningMethod> skinning;
  double opacity = 1;
};
using RenderInstance = RenderInstanceT<double>;
template <class S>
Image render_scene(const std::vector<RenderInstanceT<S>> &instances,
                   const RenderOptions &options = {});
/// Direct-light metallic/roughness shading using GGX, Smith masking, and Schlick Fresnel.
Eigen::Vector3d shade_surface(const SurfaceShading &);
/// CPU ray rendering without a window or graphics context. Supports skinned and
/// morphed meshes, sRGB color textures, normal and metallic/roughness maps,
/// depth-ordered translucency, and antialiasing. Skeletons render as rounded sticks.
template <class S>
Image render_character(const CharacterT<S> &, const PoseT<S> &, const RenderOptions & = {});
} // namespace anima
