// SPDX-License-Identifier: MPL-2.0
#include "image_import_detail.h"
#include "import_resources.h"
#include "interchange_rig.h"
#include "usd_stage_access.h"
#include <algorithm>
#include <anima/kinematics.h>
#include <anima/usd.h>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <opensubdiv/far/primvarRefiner.h>
#include <opensubdiv/far/topologyDescriptor.h>
#include <pxr/base/gf/interval.h>
#include <pxr/base/vt/array.h>
#include <pxr/pxr.h>
#include <pxr/usd/ar/asset.h>
#include <pxr/usd/ar/packageUtils.h>
#include <pxr/usd/ar/resolver.h>
#include <pxr/usd/sdf/assetPath.h>
#include <pxr/usd/sdf/layer.h>
#include <pxr/usd/usd/primRange.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usd/variantSets.h>
#include <pxr/usd/usdGeom/mesh.h>
#include <pxr/usd/usdGeom/metrics.h>
#include <pxr/usd/usdGeom/primvarsAPI.h>
#include <pxr/usd/usdGeom/subset.h>
#include <pxr/usd/usdGeom/xformCache.h>
#include <pxr/usd/usdGeom/xformable.h>
#include <pxr/usd/usdShade/material.h>
#include <pxr/usd/usdShade/materialBindingAPI.h>
#include <pxr/usd/usdShade/shader.h>
#include <pxr/usd/usdSkel/animMapper.h>
#include <pxr/usd/usdSkel/animation.h>
#include <pxr/usd/usdSkel/binding.h>
#include <pxr/usd/usdSkel/bindingAPI.h>
#include <pxr/usd/usdSkel/blendShapeQuery.h>
#include <pxr/usd/usdSkel/cache.h>
#include <pxr/usd/usdSkel/root.h>
#include <pxr/usd/usdSkel/skeleton.h>
#include <pxr/usd/usdSkel/skeletonQuery.h>
#include <pxr/usd/usdSkel/skinningQuery.h>
#include <pxr/usd/usdSkel/tokens.h>
#include <pxr/usd/usdUtils/dependencies.h>
#include <set>

PXR_NAMESPACE_USING_DIRECTIVE
namespace anima {
std::vector<std::filesystem::path> detail::usd_resources(const std::filesystem::path &path) {
  std::vector<SdfLayerRefPtr> layers;
  std::vector<std::string> assets, unresolved;
  if (!UsdUtilsComputeAllDependencies(SdfAssetPath(std::filesystem::absolute(path).string()),
                                      &layers, &assets, &unresolved))
    throw std::runtime_error("USD: cannot resolve stage dependencies");
  for (const auto &layer : layers)
    assets.push_back(layer->GetRealPath());
  std::set<std::filesystem::path> files;
  for (auto &asset : assets) {
    if (ArIsPackageRelativePath(asset))
      asset = ArSplitPackageRelativePathOuter(asset).first;
    if (!asset.empty() && std::filesystem::is_regular_file(asset))
      files.insert(std::filesystem::absolute(asset).lexically_normal());
  }
  return {files.begin(), files.end()};
}
namespace {
void require(bool v, const std::string &why) {
  if (!v)
    throw std::invalid_argument("USD: " + why);
}
struct Budget {
  const UsdOptions &options;
  std::size_t values = 0, vertices = 0;
  void add(std::size_t n, std::size_t width = 1) {
    require(width == 0 || n <= (options.max_values - values) / width,
            "owned scalar value budget exceeded");
    values += n * width;
  }
};
void constant(const UsdAttribute &a, const std::string &what) {
  require(!a || !a.ValueMightBeTimeVarying(),
          "animated " + what + " is not representable by a static mesh");
}
template <class S> Mat4<S> matrix(const GfMatrix4d &m) {
  Mat4<S> out;
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j)
      out(i, j) = S(m[j][i]);
  require(out.allFinite(), "non-finite matrix");
  return out;
}
template <class S> TransformT<S> transform(const Mat4<S> &m) {
  const S tolerance = std::is_same<S, float>::value ? S(2e-5) : S(2e-6);
  require(m.allFinite() && m.row(3).isApprox(Eigen::Matrix<S, 1, 4>(0, 0, 0, 1), tolerance),
          "non-affine transform");
  TransformT<S> out;
  out.translation = m.template block<3, 1>(0, 3);
  Mat3<S> r = m.template block<3, 3>(0, 0);
  for (int j = 0; j < 3; ++j) {
    out.scale[j] = r.col(j).norm();
    require(out.scale[j] > S(1e-12), "singular joint or placement transform");
    r.col(j) /= out.scale[j];
  }
  if (r.determinant() < 0) {
    r.col(0) = -r.col(0);
    out.scale[0] = -out.scale[0];
  }
  require((r.transpose() * r).isApprox(Mat3<S>::Identity(), tolerance),
          "joint or placement transform contains shear");
  out.rotation = Quat<S>(r).normalized();
  return out;
}
template <class S> Vec3<S> vec(const GfVec3f &v) {
  return Vec3<S>(S(v[0]), S(v[1]), S(v[2]));
}
std::vector<std::array<int, 3>> triangulate(const std::vector<Eigen::Vector3d> &p) {
  require(p.size() >= 3, "polygon has fewer than three corners");
  Eigen::Vector3d n = Eigen::Vector3d::Zero();
  for (std::size_t i = 0; i < p.size(); ++i)
    n += p[i].cross(p[(i + 1) % p.size()]);
  Eigen::Index axis;
  n.cwiseAbs().maxCoeff(&axis);
  require(n.norm() > 1e-16, "degenerate polygon");
  std::vector<Eigen::Vector2d> q;
  for (const auto &v : p)
    q.emplace_back(v[(axis + 1) % 3], v[(axis + 2) % 3]);
  auto cross = [](const Eigen::Vector2d &a, const Eigen::Vector2d &b) {
    return a.x() * b.y() - a.y() * b.x();
  };
  double area = 0, extent = 0;
  for (std::size_t i = 0; i < q.size(); ++i) {
    area += cross(q[i], q[(i + 1) % q.size()]);
    extent = std::max(extent, (q[i] - q[0]).squaredNorm());
  }
  const double sign = area > 0 ? 1 : -1, eps = std::max(1e-20, extent * 1e-12);
  std::vector<int> ids(p.size());
  std::iota(ids.begin(), ids.end(), 0);
  std::vector<std::array<int, 3>> out;
  while (ids.size() > 3) {
    bool found = false;
    for (std::size_t k = 0; k < ids.size(); ++k) {
      int a = ids[(k + ids.size() - 1) % ids.size()], b = ids[k], c = ids[(k + 1) % ids.size()];
      if (sign * cross(q[b] - q[a], q[c] - q[b]) <= eps)
        continue;
      bool contains = false;
      for (int d : ids)
        if (d != a && d != b && d != c)
          if (sign * cross(q[b] - q[a], q[d] - q[a]) >= -eps &&
              sign * cross(q[c] - q[b], q[d] - q[b]) >= -eps &&
              sign * cross(q[a] - q[c], q[d] - q[c]) >= -eps) {
            contains = true;
            break;
          }
      if (contains)
        continue;
      out.push_back({a, b, c});
      ids.erase(ids.begin() + k);
      found = true;
      break;
    }
    require(found, "cannot triangulate a degenerate or self-intersecting polygon");
  }
  out.push_back({ids[0], ids[1], ids[2]});
  return out;
}
std::size_t element_index(const TfToken &interpolation, std::size_t face, std::size_t corner,
                          std::size_t point) {
  if (interpolation == UsdGeomTokens->constant)
    return 0;
  if (interpolation == UsdGeomTokens->uniform)
    return face;
  if (interpolation == UsdGeomTokens->faceVarying)
    return corner;
  require(interpolation == UsdGeomTokens->vertex || interpolation == UsdGeomTokens->varying,
          "unsupported attribute interpolation " + interpolation.GetString());
  return point;
}
template <class Array> struct AttributeData {
  Array values;
  TfToken interpolation;
};
template <class Array>
AttributeData<Array> primvar(const UsdGeomPrimvar &p, const std::string &name, Budget &budget,
                             std::size_t width) {
  AttributeData<Array> out;
  if (p && p.HasValue()) {
    constant(p.GetAttr(), name);
    constant(p.GetIndicesAttr(), name + " indices");
    require(p.GetElementSize() == 1, "unsupported grouped attribute " + name);
    Array source;
    require(p.Get(&source, UsdTimeCode::EarliestTime()), "cannot read " + name);
    VtIntArray indices;
    if (p.IsIndexed())
      require(p.GetIndices(&indices, UsdTimeCode::EarliestTime()),
              "cannot read " + name + " indices");
    budget.add(p.IsIndexed() ? indices.size() : source.size(), width);
    require(p.ComputeFlattened(&out.values, UsdTimeCode::EarliestTime()), "cannot read " + name);
    out.interpolation = p.GetInterpolation();
  }
  return out;
}
template <class Array>
const typename Array::value_type &element(const AttributeData<Array> &a, std::size_t face,
                                          std::size_t corner, std::size_t point) {
  auto index = element_index(a.interpolation, face, corner, point);
  require(index < a.values.size(), "attribute array does not cover mesh topology");
  return a.values[index];
}
void warning(UsdReadReport &r, const std::string &s) {
  if (std::find(r.warnings.begin(), r.warnings.end(), s) == r.warnings.end())
    r.warnings.push_back(s);
}
Material material(const UsdPrim &prim, UsdReadReport &report, Budget &budget,
                  UsdTimeCode time = UsdTimeCode::Default()) {
  Material out;
  auto mat = UsdShadeMaterialBindingAPI(prim).ComputeBoundMaterial();
  if (!mat)
    return out;
  out.name = mat.GetPrim().GetPath().GetString();
  auto shader = mat.ComputeSurfaceSource();
  TfToken id;
  if (!shader || !shader.GetIdAttr().Get(&id) || id != TfToken("UsdPreviewSurface")) {
    warning(report, "Material " + out.name +
                        ": unsupported shader network; using default preview factors.");
    return out;
  }
  shader.GetPrim().GetAttribute(TfToken("libanima:unlit")).Get(&out.unlit);
  shader.GetPrim().GetAttribute(TfToken("libanima:magFilter")).Get(&out.mag_filter);
  out.base_color << .18, .18, .18, 1;
  out.metallic = 0;
  out.roughness = .5;
  for (const auto &input : shader.GetInputs()) {
    if (time.IsDefault())
      constant(input.GetAttr(), "material input " + input.GetFullName().GetString());
    if (input.GetBaseName() == TfToken("emissiveColor") && !out.unlit &&
        input.GetAttr().HasAuthoredValueOpinion())
      warning(report, "Material " + out.name +
                          ": authored emission is outside the preview material representation.");
    if (input.HasConnectedSource() &&
        input.GetBaseName() != TfToken(out.unlit ? "emissiveColor" : "diffuseColor") &&
        input.GetBaseName() != TfToken("opacity"))
      warning(report, "Material " + out.name + ": unsupported connected input " +
                          input.GetBaseName().GetString() +
                          "; constant preview factors are retained.");
  }
  auto read = [&](const char *name, auto *value) {
    const auto input = shader.GetInput(TfToken(name));
    return input && input.Get(value, time);
  };
  GfVec3f color;
  float scalar;
  if (read(out.unlit ? "emissiveColor" : "diffuseColor", &color))
    out.base_color.head<3>() = Eigen::Vector3d(color[0], color[1], color[2]);
  if (read("opacity", &scalar))
    out.base_color[3] = scalar;
  if (read("metallic", &scalar))
    out.metallic = scalar;
  if (read("roughness", &scalar))
    out.roughness = scalar;
  if (read("opacityThreshold", &scalar) && scalar > 0) {
    out.alpha_mode = AlphaMode::Mask;
    out.alpha_cutoff = scalar;
  } else if (out.base_color[3] < 1)
    out.alpha_mode = AlphaMode::Blend;
  double texture_alpha = 1;
  auto diffuse = shader.GetInput(TfToken(out.unlit ? "emissiveColor" : "diffuseColor"));
  if (diffuse && diffuse.HasConnectedSource()) {
    try {
      UsdShadeConnectableAPI connection;
      TfToken source_name;
      UsdShadeAttributeType source_type;
      require(diffuse.GetConnectedSource(&connection, &source_name, &source_type),
              "invalid diffuse texture connection");
      UsdShadeShader texture(connection.GetPrim());
      TfToken texture_id;
      require(texture && texture.GetIdAttr().Get(&texture_id) &&
                  texture_id == TfToken("UsdUVTexture") && source_name == TfToken("rgb"),
              "only direct UsdUVTexture rgb is supported for base color");
      for (const auto &input : texture.GetInputs())
        constant(input.GetAttr(), "texture input " + input.GetBaseName().GetString());
      auto texture_read = [&](const char *name, auto *value) {
        auto input = texture.GetInput(TfToken(name));
        return input && input.Get(value, time);
      };
      GfVec4f scale(1), bias(0);
      texture_read("scale", &scale);
      texture_read("bias", &bias);
      require(bias == GfVec4f(0), "nonzero texture bias is unsupported");
      for (int k = 0; k < 4; ++k)
        require(std::isfinite(scale[k]), "invalid texture scale");
      auto st = texture.GetInput(TfToken("st"));
      require(st && st.GetConnectedSource(&connection, &source_name, &source_type),
              "texture must use the st primvar");
      UsdShadeShader reader(connection.GetPrim());
      TfToken reader_id, varname;
      require(reader && reader.GetIdAttr().Get(&reader_id) &&
                  reader_id == TfToken("UsdPrimvarReader_float2"),
              "texture coordinate networks are unsupported");
      auto var_input = reader.GetInput(TfToken("varname"));
      require(bool(var_input), "texture primvar reader has no varname");
      if (!var_input.Get(&varname)) {
        std::string value;
        var_input.Get(&value);
        varname = TfToken(value);
      }
      require(varname == TfToken("st"), "texture must use the st primvar");
      auto wrap = [&](const char *name) {
        TfToken mode;
        texture_read(name, &mode);
        if (mode == TfToken("clamp"))
          return 33071;
        if (mode == TfToken("mirror"))
          return 33648;
        require(mode.IsEmpty() || mode == TfToken("repeat") || mode == TfToken("useMetadata"),
                "unsupported texture wrap mode");
        return 10497;
      };
      out.wrap_s = wrap("wrapS");
      out.wrap_t = wrap("wrapT");
      TfToken color_space;
      texture_read("sourceColorSpace", &color_space);
      require(color_space.IsEmpty() || color_space == TfToken("auto") ||
                  color_space == TfToken("sRGB"),
              "linear texture color-space conversion is unsupported");
      SdfAssetPath asset;
      require(texture_read("file", &asset) && !asset.GetResolvedPath().empty(),
              "texture asset could not be resolved");
      const auto resource = ArGetResolver().OpenAsset(ArResolvedPath(asset.GetResolvedPath()));
      require(bool(resource), "cannot open resolved texture");
      const auto size = resource->GetSize();
      require(size > 0 && size <= budget.options.max_file_bytes, "texture exceeds byte budget");
      const auto data = resource->GetBuffer();
      require(bool(data), "cannot read texture");
      auto pixels =
          detail::decode_image(data.get(), size, (budget.options.max_values - budget.values) / 4);
      budget.add(pixels->rgba.size());
      out.base_color_image = std::move(pixels);
      out.base_color.head<3>() = Eigen::Vector3d(scale[0], scale[1], scale[2]);
      texture_alpha = scale[3];
    } catch (const std::exception &e) {
      warning(report, "Material " + out.name + ": base-color texture omitted: " + e.what());
    }
  }
  auto opacity_input = shader.GetInput(TfToken("opacity"));
  if (opacity_input && opacity_input.HasConnectedSource()) {
    UsdShadeConnectableAPI opacity_source, diffuse_source;
    TfToken on, dn;
    UsdShadeAttributeType ot, dt;
    const bool same = out.base_color_image &&
                      opacity_input.GetConnectedSource(&opacity_source, &on, &ot) &&
                      diffuse.GetConnectedSource(&diffuse_source, &dn, &dt) &&
                      opacity_source.GetPrim() == diffuse_source.GetPrim() && on == TfToken("a");
    if (!same)
      warning(report, "Material " + out.name +
                          ": separate opacity network omitted; constant opacity retained.");
    else {
      out.base_color[3] = texture_alpha;
      if (out.alpha_mode != AlphaMode::Mask)
        out.alpha_mode = AlphaMode::Blend;
    }
  }
  return out;
}
struct MeshContext {
  UsdSkelSkinningQuery skin;
  UsdSkelBlendShapeQuery shapes;
  VtTokenArray blend_order;
  int node = -1;
  bool skinned = true;
  std::vector<std::size_t> output_meshes;
};
VtFloatArray shape_weights(const MeshContext &m, const UsdSkelAnimQuery &anim, UsdTimeCode time) {
  VtFloatArray local(m.shapes.GetNumBlendShapes(), 0.0f);
  if (anim && !anim.GetBlendShapeOrder().empty()) {
    VtFloatArray source;
    if (!anim.ComputeBlendShapeWeights(&source, time)) {
      require(time.IsDefault(), "cannot evaluate blend-shape weights");
      source = VtFloatArray(anim.GetBlendShapeOrder().size(), 0.0f);
    }
    require(source.size() == anim.GetBlendShapeOrder().size(),
            "blend-shape animation width mismatch");
    UsdSkelAnimMapper mapper(anim.GetBlendShapeOrder(), m.blend_order);
    require(mapper.Remap(source, &local), "cannot remap blend-shape weights");
  }
  VtFloatArray flat;
  require(m.shapes.ComputeFlattenedSubShapeWeights(TfMakeSpan(local), &flat),
          "cannot resolve in-between weights");
  for (float v : flat)
    require(std::isfinite(v), "non-finite blend-shape weight");
  return flat;
}
void append_times(const UsdAttribute &a, std::set<double> &times) {
  std::vector<double> v;
  if (a)
    a.GetTimeSamples(&v);
  times.insert(v.begin(), v.end());
}
#include "usd_subdivision.inc"

template <class S>
CharacterT<S> usd_snapshot(const UsdStageRefPtr &stage, const UsdOptions &options,
                           const UsdSkelSkeleton &skel, const Mat4<S> &basis,
                           UsdReadReport &report) {
  const double code = *options.geometry_sample_time * report.time_codes_per_second;
  require(std::isfinite(code), "invalid geometry sample time");
  const UsdTimeCode time(code);
  UsdGeomXformCache transforms(time);
  Budget budget{options};
  UsdSkelCache cache;
  UsdSkelSkeletonQuery query;
  std::vector<std::pair<UsdGeomMesh, UsdSkelSkinningQuery>> meshes;
  if (skel) {
    if (!options.animation_paths.empty()) {
      require(options.animation_paths.size() == 1, "select one animation for a geometry snapshot");
      const SdfPath path(options.animation_paths[0]);
      require(bool(UsdSkelAnimation(stage->GetPrimAtPath(path))),
              "invalid snapshot animation path");
      stage->SetEditTarget(stage->GetSessionLayer());
      require(
          UsdSkelBindingAPI::Apply(skel.GetPrim()).CreateAnimationSourceRel().SetTargets({path}),
          "cannot select snapshot animation");
    }
    const auto root = UsdSkelRoot::Find(skel.GetPrim());
    require(bool(root) && cache.Populate(root, UsdTraverseInstanceProxies()),
            "cannot resolve snapshot bindings");
    query = cache.GetSkelQuery(skel);
    UsdSkelBinding binding;
    require(bool(query) &&
                cache.ComputeSkelBinding(root, skel, &binding, UsdTraverseInstanceProxies()),
            "invalid snapshot skeleton");
    report.source_skeleton_path = skel.GetPath().GetString();
    for (const auto &skin : binding.GetSkinningTargets()) {
      UsdGeomMesh mesh(skin.GetPrim());
      if (mesh)
        meshes.emplace_back(mesh, skin);
    }
  } else {
    require(options.animation_paths.empty(), "animation path requires a skeleton");
    for (const auto &prim : stage->Traverse(UsdTraverseInstanceProxies()))
      if (prim.IsA<UsdGeomMesh>())
        meshes.emplace_back(UsdGeomMesh(prim), UsdSkelSkinningQuery{});
  }
  require(meshes.size() <= options.max_nodes, "snapshot mesh budget exceeded");
  CharacterT<S> out;
  JointT<S> joint;
  joint.name = "snapshot";
  out.skeleton = std::make_shared<SkeletonT<S>>(std::vector<JointT<S>>{joint});
  for (const auto &entry : meshes) {
    const auto &mesh = entry.first;
    const auto &skin = entry.second;
    auto prim = mesh.GetPrim();
    if (mesh.ComputeVisibility(time) == UsdGeomTokens->invisible)
      continue;
    VtVec3fArray points;
    require(mesh.GetPointsAttr().Get(&points, time), "missing snapshot points");
    budget.add(points.size(), 3);
    if (skin) {
      MeshContext context;
      context.skin = skin;
      context.shapes = UsdSkelBlendShapeQuery(UsdSkelBindingAPI(prim));
      if (context.shapes && context.shapes.GetNumBlendShapes()) {
        VtFloatArray local(context.shapes.GetNumBlendShapes(), 0.f), weights;
        VtUIntArray shapes, subshapes;
        const auto animation = query.GetAnimQuery();
        if (animation && !animation.GetBlendShapeOrder().empty()) {
          VtFloatArray source;
          VtTokenArray names;
          require(animation.ComputeBlendShapeWeights(&source, time) &&
                      skin.GetBlendShapeOrder(&names),
                  "cannot evaluate snapshot blend shape weights");
          UsdSkelAnimMapper mapper(animation.GetBlendShapeOrder(), names);
          require(mapper.Remap(source, &local), "cannot map snapshot blend shape weights");
        }
        require(context.shapes.ComputeSubShapeWeights(local, &weights, &shapes, &subshapes),
                "cannot sample blend weights");
        require(context.shapes.ComputeDeformedPoints(
                    weights, shapes, subshapes, context.shapes.ComputeBlendShapePointIndices(),
                    context.shapes.ComputeSubShapePointOffsets(), points),
                "cannot apply snapshot blend shapes");
      }
      if (skin.HasJointInfluences()) {
        VtMatrix4dArray matrices;
        require(query.ComputeSkinningTransforms(&matrices, time) &&
                    skin.ComputeSkinnedPoints(matrices, &points, time),
                "cannot evaluate source skinning at selected time");
      }
    }
    const Mat4<S> world = basis * matrix<S>(transforms.GetLocalToWorldTransform(
                                      skin && skin.HasJointInfluences() ? skel.GetPrim() : prim));
    VtIntArray counts, indices, holes;
    require(mesh.GetFaceVertexCountsAttr().Get(&counts, time) &&
                mesh.GetFaceVertexIndicesAttr().Get(&indices, time),
            "missing sampled topology");
    budget.add(counts.size());
    budget.add(indices.size());
    mesh.GetHoleIndicesAttr().Get(&holes, time);
    std::set<int> empty_faces(holes.begin(), holes.end());
    for (int f : empty_faces)
      require(f >= 0 && std::size_t(f) < counts.size(), "invalid sampled hole face");
    TfToken orientation, subdivision;
    mesh.GetOrientationAttr().Get(&orientation, time);
    mesh.GetSubdivisionSchemeAttr().Get(&subdivision, time);
    if (subdivision != UsdGeomTokens->none && !options.subdivision_level)
      warning(report, "Snapshot uses the control polygons of " + prim.GetPath().GetString());
    const bool flip = (orientation == UsdGeomTokens->leftHanded) !=
                      (world.template block<3, 3>(0, 0).determinant() < 0);
    const auto subsets = UsdShadeMaterialBindingAPI(prim).GetMaterialBindSubsets();
    std::vector<int> assignment(counts.size(), -1);
    for (std::size_t g = 0; g < subsets.size(); ++g) {
      VtIntArray members;
      TfToken element;
      subsets[g].GetElementTypeAttr().Get(&element);
      require(element == UsdGeomTokens->face, "unsupported material subset");
      require(subsets[g].GetIndicesAttr().Get(&members, time), "missing material subset indices");
      for (int f : members) {
        require(f >= 0 && std::size_t(f) < counts.size() && assignment[f] == -1,
                "invalid or overlapping material subset");
        assignment[f] = int(g);
      }
    }
    const auto primvars = UsdGeomPrimvarsAPI(prim);
    auto sample_attribute = [&](auto &attribute, const char *name, std::size_t width) {
      const auto pv = primvars.FindPrimvarWithInheritance(TfToken(name));
      if (pv && pv.HasValue()) {
        require(pv.GetElementSize() == 1 && pv.ComputeFlattened(&attribute.values, time),
                "invalid snapshot primvar");
        budget.add(attribute.values.size(), width);
        attribute.interpolation = pv.GetInterpolation();
      }
    };
    AttributeData<VtVec2fArray> uv;
    AttributeData<VtVec3fArray> colors;
    AttributeData<VtFloatArray> opacity;
    sample_attribute(uv, "st", 2);
    sample_attribute(colors, "displayColor", 3);
    sample_attribute(opacity, "displayOpacity", 1);
    if (subdivision != UsdGeomTokens->none && options.subdivision_level && !counts.empty()) {
      refine_usd_mesh(mesh, time, subdivision, options.subdivision_level, budget, points, counts,
                      indices, holes, assignment, uv, colors, opacity);
      empty_faces.clear(); // Refined topology already excludes holes.
    }
    struct Part {
      std::vector<Vec3<S>> points;
      std::vector<Eigen::Vector2d> uv;
      std::vector<Eigen::Vector4d> color;
      std::vector<std::array<int, 3>> triangles;
    };
    std::map<int, Part> parts;
    std::size_t corner = 0;
    for (std::size_t f = 0; f < counts.size(); ++f) {
      const int count = counts[f];
      require(count >= 3 && std::size_t(count) <= indices.size() - corner, "invalid sampled face");
      if (!empty_faces.count(int(f))) {
        auto &part = parts[assignment[f]];
        const auto first = part.points.size();
        require(std::size_t(count) <= options.max_vertices - budget.vertices &&
                    first + std::size_t(count) <= std::size_t(std::numeric_limits<int>::max()),
                "sampled vertex budget exceeded");
        budget.vertices += count;
        budget.add(count, 6 + (uv.values.empty() ? 0 : 2) +
                              (colors.values.empty() && opacity.values.empty() ? 0 : 4));
        std::vector<Eigen::Vector3d> polygon;
        for (int i = 0; i < count; ++i) {
          const auto c = corner + i;
          const auto j = indices[c];
          require(j >= 0 && std::size_t(j) < points.size(), "snapshot vertex index out of range");
          const Vec3<S> x = world.template block<3, 3>(0, 0) * vec<S>(points[j]) +
                            world.template block<3, 1>(0, 3);
          require(x.allFinite(), "nonfinite snapshot position");
          polygon.push_back(x.template cast<double>());
          part.points.push_back(x);
          if (!uv.values.empty()) {
            auto t = element(uv, f, c, j);
            part.uv.emplace_back(t[0], t[1]);
          }
          if (!colors.values.empty() || !opacity.values.empty()) {
            Eigen::Vector4d color = Eigen::Vector4d::Ones();
            if (!colors.values.empty())
              color.head<3>() = vec<double>(element(colors, f, c, j));
            if (!opacity.values.empty())
              color.w() = element(opacity, f, c, j);
            part.color.push_back(color);
          }
        }
        auto triangles = triangulate(polygon);
        budget.add(triangles.size(), 3);
        for (auto face : triangles) {
          if (flip)
            std::swap(face[1], face[2]);
          for (auto &j : face)
            j += int(first);
          part.triangles.push_back(face);
        }
      }
      corner += count;
    }
    require(corner == indices.size(), "excess sampled face indices");
    bool two_sided = false;
    mesh.GetDoubleSidedAttr().Get(&two_sided, time);
    for (auto &group : parts) {
      auto &part = group.second;
      auto &dest = out.meshes.emplace_back();
      dest.mesh_node = 0;
      dest.name = prim.GetPath().GetString();
      if (group.first >= 0)
        dest.name += "/material_" + std::to_string(group.first);
      dest.material =
          material(group.first < 0 ? prim : subsets[group.first].GetPrim(), report, budget, time);
      dest.material.double_sided = two_sided;
      dest.positions.resize(part.points.size(), 3);
      dest.triangles.resize(part.triangles.size(), 3);
      if (!part.uv.empty())
        dest.texcoords.resize(part.uv.size(), 2);
      if (!part.color.empty())
        dest.colors.resize(part.color.size(), 4);
      for (std::size_t i = 0; i < part.points.size(); ++i) {
        dest.positions.row(i) = part.points[i];
        if (!part.uv.empty())
          dest.texcoords.row(i) = part.uv[i].template cast<S>();
        if (!part.color.empty())
          dest.colors.row(i) = part.color[i].template cast<S>();
      }
      for (std::size_t i = 0; i < part.triangles.size(); ++i)
        for (int k = 0; k < 3; ++k)
          dest.triangles(i, k) = part.triangles[i][k];
      dest.normals = vertex_normals(dest.positions, dest.triangles);
      if (dest.material.base_color_image && !dest.texcoords.size())
        warning(report, "Textured snapshot mesh has no st coordinates: " + dest.name);
    }
  }
  require(!out.meshes.empty(), "snapshot contains no visible polygon meshes");
  report.sampled_frames = 1;
  report.sampled_values = budget.values;
  out.warnings = report.warnings;
  validate(out);
  return out;
}
} // namespace

template <class S>
static CharacterT<S> read_character_stage(const std::filesystem::path &path,
                                          const UsdOptions &options, UsdReadReport *result,
                                          UsdStageRefPtr stage,
                                          const std::set<double> &check_times = {}) {
  require(std::isfinite(options.fps) && options.fps > 0, "fps must be positive and finite");
  require(options.max_nodes > 0 && options.max_vertices > 0 && options.max_values > 0,
          "budgets must be positive");
  require(std::filesystem::file_size(path) <= options.max_file_bytes,
          "root file byte budget exceeded");
  if (!stage)
    stage = options.geometry_sample_time
                ? UsdStage::Open(SdfLayer::FindOrOpen(path.string()),
                                 SdfLayer::CreateAnonymous("snapshot-session.usda"))
                : UsdStage::Open(path.string());
  require(bool(stage), "cannot open stage " + path.string());
  UsdReadReport report;
  report.meters_per_unit = UsdGeomGetStageMetersPerUnit(stage);
  report.up_axis = UsdGeomGetStageUpAxis(stage).GetString();
  report.time_codes_per_second = stage->GetTimeCodesPerSecond();
  require(std::isfinite(report.meters_per_unit) && report.meters_per_unit > 0,
          "invalid metersPerUnit");
  require(std::isfinite(report.time_codes_per_second) && report.time_codes_per_second > 0,
          "invalid timeCodesPerSecond");
  require(report.up_axis == "Y" || report.up_axis == "Z", "unsupported up axis");
  Mat4<S> basis = Mat4<S>::Identity();
  if (report.up_axis == "Z") {
    basis(1, 1) = 0;
    basis(2, 2) = 0;
    basis(1, 2) = 1;
    basis(2, 1) = -1;
  }
  basis.template block<3, 3>(0, 0) *= S(report.meters_per_unit);
  const Mat4<S> invbasis = basis.inverse();
  auto converted = [&](const GfMatrix4d &m) { return Mat4<S>(basis * matrix<S>(m) * invbasis); };
  std::vector<UsdSkelSkeleton> candidates;
  for (auto prim : stage->Traverse())
    if (prim.IsA<UsdSkelSkeleton>())
      candidates.emplace_back(prim);
  UsdSkelSkeleton skel;
  if (options.skeleton_path.empty()) {
    require(candidates.size() == 1 || (candidates.empty() && options.geometry_sample_time),
            "select skeleton_path when the stage has zero or multiple skeletons");
    if (!candidates.empty())
      skel = candidates.front();
  } else {
    skel = UsdSkelSkeleton(stage->GetPrimAtPath(SdfPath(options.skeleton_path)));
    require(bool(skel), "skeleton_path does not name a Skeleton prim");
  }
  if (options.geometry_sample_time) {
    auto snapshot = usd_snapshot(stage, options, skel, basis, report);
    snapshot.name = path.stem().string();
    if (result)
      *result = report;
    return snapshot;
  }
  for (const auto &attribute : {skel.GetJointsAttr(), skel.GetRestTransformsAttr(),
                                skel.GetBindTransformsAttr(), skel.GetJointNamesAttr()})
    require(attribute.GetNumTimeSamples() == 0,
            "time-sampled skeleton definitions are unsupported; use SkelAnimation");
  report.source_skeleton_path = skel.GetPath().GetString();
  UsdSkelRoot root;
  for (auto prim = skel.GetPrim().GetParent(); prim; prim = prim.GetParent())
    if (prim.IsA<UsdSkelRoot>()) {
      root = UsdSkelRoot(prim);
      break;
    }
  require(bool(root), "Skeleton requires an ancestor SkelRoot");
  UsdSkelCache cache;
  require(cache.Populate(root, UsdTraverseInstanceProxies()), "cannot resolve skeleton bindings");
  auto query = cache.GetSkelQuery(skel);
  require(bool(query), "invalid skeleton definition");
  const auto joint_order = query.GetJointOrder();
  require(!joint_order.empty() && joint_order.size() < options.max_nodes,
          "empty skeleton or node budget exceeded");
  const auto parents = query.GetTopology().GetParentIndices();
  std::string reason;
  require(query.GetTopology().Validate(&reason), "invalid joint topology: " + reason);
  VtMatrix4dArray rest, bind;
  require(query.ComputeJointLocalTransforms(&rest, UsdTimeCode::Default(), true) &&
              rest.size() == joint_order.size(),
          "missing or invalid joint rest transforms");
  const bool has_bind = query.GetJointWorldBindTransforms(&bind);
  VtStringArray names;
  VtIntArray endsites;
  skel.GetPrim().GetAttribute(TfToken("anima:jointNames")).Get(&names);
  skel.GetPrim().GetAttribute(TfToken("anima:endSites")).Get(&endsites);
  require(names.empty() || names.size() == joint_order.size(),
          "invalid native joint-name metadata");
  require(endsites.empty() || endsites.size() == joint_order.size(),
          "invalid native end-site metadata");
  std::set<std::string> used_names;
  for (std::size_t i = 0; i < joint_order.size(); ++i)
    used_names.insert(names.empty() ? joint_order[i].GetString() : names[i]);
  auto helper_name = [&](const std::string &base) {
    std::string name = base;
    for (std::size_t suffix = 1; used_names.count(name); ++suffix)
      name = base + std::to_string(suffix);
    used_names.insert(name);
    return name;
  };
  CharacterT<S> out;
  out.name = path.stem().string();
  std::vector<JointT<S>> joints;
  JointT<S> placement;
  placement.labels = {"anima:transform-helper"};
  placement.name = helper_name("__usd_placement__");
  UsdGeomXformCache xforms(UsdTimeCode::EarliestTime());
  placement.rest = transform(converted(xforms.GetLocalToWorldTransform(skel.GetPrim())));
  joints.push_back(placement);
  out.source_node_names.push_back(report.source_skeleton_path);
  std::map<TfToken, int> joint_nodes;
  for (std::size_t i = 0; i < joint_order.size(); ++i) {
    JointT<S> joint;
    joint.name = names.empty() ? joint_order[i].GetString() : names[i];
    joint.parent = parents[i] < 0 ? 0 : parents[i] + 1;
    joint.rest = transform(converted(rest[i]));
    joint.end_site = !endsites.empty() && endsites[i] != 0;
    VtStringArray labels;
    skel.GetPrim().GetAttribute(TfToken("anima:labels:j" + std::to_string(i))).Get(&labels);
    for (const auto &l : labels)
      joint.labels.push_back(l);
    require(joint_nodes.emplace(joint_order[i], int(i + 1)).second, "duplicate joint path");
    report.joint_paths.push_back(joint_order[i].GetString());
    out.source_node_names.push_back(joint_order[i].GetString());
    joints.push_back(std::move(joint));
  }
  Budget budget{options};
  budget.add(joints.size(), 10);
  UsdSkelBinding binding;
  require(cache.ComputeSkelBinding(root, skel, &binding, UsdTraverseInstanceProxies()),
          "cannot compute selected skeleton bindings");
  std::vector<MeshContext> contexts;
  for (const auto &skin : binding.GetSkinningTargets()) {
    auto prim = skin.GetPrim();
    UsdGeomMesh mesh(prim);
    require(bool(mesh), "bound primitive is not a Mesh: " + prim.GetPath().GetString());
    require(!skin.HasJointInfluences() || skin.GetSkinningMethod() == UsdSkelTokens->classicLinear,
            "only classicLinear USD skinning can be represented by this importer");
    auto api = UsdSkelBindingAPI(prim);
    for (auto ancestor = prim; ancestor; ancestor = ancestor.GetParent()) {
      auto joints_attr = UsdSkelBindingAPI(ancestor).GetJointsAttr();
      require(!joints_attr || joints_attr.GetNumTimeSamples() == 0,
              "time-sampled skin palette is unsupported");
    }
    require(api.GetBlendShapesAttr().GetNumTimeSamples() == 0,
            "time-sampled blend-shape order is unsupported");
    constant(skin.GetGeomBindTransformAttr(), "geometry bind transform");
    constant(skin.GetSkinningMethodAttr(), "skinning method");
    constant(skin.GetJointIndicesPrimvar().GetAttr(), "joint indices");
    constant(skin.GetJointWeightsPrimvar().GetAttr(), "joint weights");
    if (skin.GetJointIndicesPrimvar())
      constant(skin.GetJointIndicesPrimvar().GetIndicesAttr(), "joint index indirection");
    if (skin.GetJointWeightsPrimvar())
      constant(skin.GetJointWeightsPrimvar().GetIndicesAttr(), "joint weight indirection");
    constant(mesh.GetPointsAttr(), "mesh points");
    constant(mesh.GetFaceVertexCountsAttr(), "face counts");
    constant(mesh.GetFaceVertexIndicesAttr(), "face indices");
    constant(mesh.GetHoleIndicesAttr(), "hole indices");
    constant(mesh.GetOrientationAttr(), "orientation");
    TfToken subdivision;
    mesh.GetSubdivisionSchemeAttr().Get(&subdivision);
    require(subdivision == UsdGeomTokens->none,
            "subdivision surface requires tessellation before import: " +
                prim.GetPath().GetString());
    VtVec3fArray points;
    VtIntArray counts, indices, holes;
    require(mesh.GetPointsAttr().Get(&points, UsdTimeCode::EarliestTime()) && !points.empty(),
            "missing mesh points");
    require(mesh.GetFaceVertexCountsAttr().Get(&counts, UsdTimeCode::EarliestTime()) &&
                mesh.GetFaceVertexIndicesAttr().Get(&indices, UsdTimeCode::EarliestTime()),
            "missing mesh topology");
    mesh.GetHoleIndicesAttr().Get(&holes, UsdTimeCode::EarliestTime());
    require(points.size() <= options.max_vertices &&
                indices.size() <= options.max_vertices - budget.vertices,
            "mesh vertex budget exceeded");
    std::size_t corner_count = 0;
    for (int count : counts) {
      require(count >= 3, "face has fewer than three corners");
      require(std::size_t(count) <= indices.size() - corner_count, "invalid face counts");
      corner_count += count;
    }
    require(corner_count == indices.size(), "face counts and indices disagree");
    for (int point : indices)
      require(point >= 0 && std::size_t(point) < points.size(), "point index out of bounds");
    std::set<int> hole_set;
    for (int h : holes) {
      require(h >= 0 && std::size_t(h) < counts.size(), "hole face out of bounds");
      hole_set.insert(h);
    }
    SkinnedMeshT<S> base;
    base.name = prim.GetPath().GetString();
    VtTokenArray palette;
    Matrix<S> point_weights;
    if (skin.HasJointInfluences()) {
      VtIntArray influence_indices;
      VtFloatArray influence_weights;
      const auto influence_count = skin.GetNumInfluencesPerComponent();
      require(influence_count > 0, "invalid influence width");
      budget.add(points.size(), std::size_t(influence_count) * 2);
      require(skin.ComputeVaryingJointInfluences(points.size(), &influence_indices,
                                                 &influence_weights, UsdTimeCode::EarliestTime()),
              "invalid joint influences");
      require(has_bind && bind.size() == joint_order.size(),
              "skin binding requires complete bind transforms");
      if (!skin.GetJointOrder(&palette))
        palette = joint_order;
      require(!palette.empty(), "empty authored skin joint palette");
      require(palette.size() <= options.max_nodes, "skin palette budget exceeded");
      const auto geom = converted(skin.GetGeomBindTransform(UsdTimeCode::EarliestTime()));
      for (const auto &token : palette) {
        auto it = joint_nodes.find(token);
        require(it != joint_nodes.end(), "mesh palette names an unknown joint");
        auto b = converted(bind[it->second - 1]);
        require(b.fullPivLu().isInvertible(), "singular bind transform");
        base.joint_nodes.push_back(it->second);
        base.inverse_bind.push_back(b.inverse() * geom);
      }
      require(influence_count > 0 &&
                  influence_indices.size() == points.size() * std::size_t(influence_count) &&
                  influence_weights.size() == influence_indices.size(),
              "invalid influence array widths");
      budget.add(points.size(), palette.size());
      point_weights = Matrix<S>::Zero(points.size(), palette.size());
      for (std::size_t p = 0; p < points.size(); ++p) {
        double total = 0;
        for (int k = 0; k < influence_count; ++k) {
          const auto index = p * influence_count + k;
          const int joint = influence_indices[index];
          const float w = influence_weights[index];
          require(joint >= 0 && std::size_t(joint) < palette.size() && std::isfinite(w) && w >= 0,
                  "invalid skin influence");
          point_weights(p, joint) += S(w);
          total += w;
        }
        require(std::abs(total - 1) <= 1e-5,
                "skin weights must sum to one; normalize them before import");
        point_weights.row(p) /= S(total);
      }
    } else {
      require((!skin.GetJointIndicesPrimvar() ||
               !skin.GetJointIndicesPrimvar().GetAttr().HasAuthoredValueOpinion()) &&
                  (!skin.GetJointWeightsPrimvar() ||
                   !skin.GetJointWeightsPrimvar().GetAttr().HasAuthoredValueOpinion()),
              "incomplete or invalid skin influences");
    }
    UsdGeomPrimvarsAPI primvars(prim);
    auto normals =
        primvar<VtVec3fArray>(primvars.GetPrimvar(TfToken("normals")), "normals", budget, 3);
    if (normals.values.empty()) {
      constant(mesh.GetNormalsAttr(), "normals");
      mesh.GetNormalsAttr().Get(&normals.values, UsdTimeCode::EarliestTime());
      normals.interpolation = mesh.GetNormalsInterpolation();
    }
    auto tangents =
        primvar<VtVec4fArray>(primvars.GetPrimvar(TfToken("tangents")), "tangents", budget, 4);
    auto uv = primvar<VtVec2fArray>(primvars.FindPrimvarWithInheritance(TfToken("st")),
                                    "texture coordinates", budget, 2);
    auto color = primvar<VtVec3fArray>(primvars.FindPrimvarWithInheritance(TfToken("displayColor")),
                                       "display color", budget, 3);
    auto opacity =
        primvar<VtFloatArray>(primvars.FindPrimvarWithInheritance(TfToken("displayOpacity")),
                              "display opacity", budget, 1);
    auto check_attribute = [&](const auto &attribute) {
      if (attribute.values.empty())
        return;
      std::size_t expected = 0;
      if (attribute.interpolation == UsdGeomTokens->constant)
        expected = 1;
      else if (attribute.interpolation == UsdGeomTokens->uniform)
        expected = counts.size();
      else if (attribute.interpolation == UsdGeomTokens->faceVarying)
        expected = indices.size();
      else {
        require(attribute.interpolation == UsdGeomTokens->vertex ||
                    attribute.interpolation == UsdGeomTokens->varying,
                "unsupported primvar interpolation");
        expected = points.size();
      }
      require(attribute.values.size() == expected,
              "attribute count does not match its interpolation and topology");
    };
    check_attribute(normals);
    check_attribute(tangents);
    check_attribute(uv);
    check_attribute(color);
    check_attribute(opacity);
    MeshContext context;
    context.skin = skin;
    context.skinned = skin.HasJointInfluences();
    context.shapes = UsdSkelBlendShapeQuery(api);
    api.GetBlendShapesAttr().Get(&context.blend_order);
    require(context.blend_order.size() == context.shapes.GetNumBlendShapes(),
            "blend-shape order and targets disagree");
    require(joints.size() < options.max_nodes, "mesh node budget exceeded");
    context.node = int(joints.size());
    JointT<S> morph_node;
    morph_node.labels = {"anima:transform-helper"};
    morph_node.name = helper_name("__usd_mesh_" + std::to_string(context.node));
    morph_node.parent = context.skinned ? 0 : -1;
    if (!context.skinned) {
      xforms.SetTime(UsdTimeCode::EarliestTime());
      morph_node.rest = transform(converted(xforms.GetLocalToWorldTransform(prim)));
    }
    joints.push_back(morph_node);
    out.source_node_names.push_back(prim.GetPath().GetString());
    base.mesh_node = context.node;
    require(context.shapes.GetNumSubShapes() <= (options.max_values - budget.values) / 3,
            "blend-shape count exceeds value budget");
    auto shape_indices = context.shapes.ComputeBlendShapePointIndices();
    auto shape_offsets = context.shapes.ComputeSubShapePointOffsets();
    auto normal_offsets = context.shapes.ComputeSubShapeNormalOffsets();
    require(shape_offsets.size() == context.shapes.GetNumSubShapes() &&
                normal_offsets.size() == shape_offsets.size(),
            "invalid sub-shape arrays");
    std::vector<Matrix<S>> dense_offsets, dense_normals;
    for (std::size_t k = 0; k < shape_offsets.size(); ++k) {
      auto shape = context.shapes.GetBlendShape(context.shapes.GetBlendShapeIndex(k));
      constant(shape.GetOffsetsAttr(), "blend-shape offsets");
      constant(shape.GetNormalOffsetsAttr(), "blend-shape normals");
      constant(shape.GetPointIndicesAttr(), "blend-shape indices");
      if (auto inbetween = context.shapes.GetInbetween(k)) {
        constant(inbetween.GetAttr(), "in-between offsets");
        constant(inbetween.GetNormalOffsetsAttr(), "in-between normals");
      }
      const auto &sparse = shape_indices.at(context.shapes.GetBlendShapeIndex(k));
      std::set<int> unique_points;
      for (int index : sparse)
        require(index >= 0 && std::size_t(index) < points.size() &&
                    unique_points.insert(index).second,
                "invalid or duplicate blend-shape point index");
      const auto &offsets = shape_offsets[k];
      const auto &ns = normal_offsets[k];
      require(offsets.empty() || offsets.size() == (sparse.empty() ? points.size() : sparse.size()),
              "blend-shape offset count mismatch");
      require(ns.empty() || ns.size() == offsets.size(), "blend-shape normal count mismatch");
      budget.add(points.size(), 3 + (ns.empty() ? 0 : 3));
      Matrix<S> dense = Matrix<S>::Zero(points.size(), 3), dn;
      if (!ns.empty())
        dn = Matrix<S>::Zero(points.size(), 3);
      for (std::size_t k2 = 0; k2 < offsets.size(); ++k2) {
        int p = sparse.empty() ? int(k2) : sparse[k2];
        require(p >= 0 && std::size_t(p) < points.size(), "blend-shape point index out of bounds");
        dense.row(p) = (basis.template block<3, 3>(0, 0) * vec<S>(offsets[k2])).transpose();
        if (!ns.empty())
          dn.row(p) =
              (basis.template block<3, 3>(0, 0) / S(report.meters_per_unit) * vec<S>(ns[k2]))
                  .transpose();
      }
      dense_offsets.push_back(std::move(dense));
      dense_normals.push_back(std::move(dn));
    }
    // One native mesh has one material. Split subsets without losing corner data.
    auto subsets = UsdShadeMaterialBindingAPI(prim).GetMaterialBindSubsets();
    std::vector<int> face_material(counts.size(), -1);
    for (std::size_t k = 0; k < subsets.size(); ++k) {
      VtIntArray faces;
      constant(subsets[k].GetIndicesAttr(), "material subset indices");
      require(subsets[k].GetIndicesAttr().Get(&faces, UsdTimeCode::EarliestTime()),
              "invalid material subset");
      for (int f : faces) {
        require(f >= 0 && std::size_t(f) < counts.size() && face_material[f] == -1,
                "invalid or overlapping material subsets");
        face_material[f] = int(k);
      }
    }
    TfToken orientation;
    mesh.GetOrientationAttr().Get(&orientation);
    const bool reverse = orientation == UsdGeomTokens->leftHanded;
    bool double_sided = false;
    constant(mesh.GetDoubleSidedAttr(), "double-sided material flag");
    mesh.GetDoubleSidedAttr().Get(&double_sided);
    for (int group = -1; group < int(subsets.size()); ++group) {
      std::vector<std::size_t> corners, faces;
      std::vector<std::array<int, 3>> tris;
      std::size_t corner = 0;
      for (std::size_t f = 0; f < counts.size(); ++f) {
        if (face_material[f] == group && !hole_set.count(int(f))) {
          std::vector<Eigen::Vector3d> polygon;
          for (int c = 0; c < counts[f]; ++c)
            polygon.push_back(vec<double>(points[indices[corner + c]]));
          auto local = triangulate(polygon);
          const int offset = int(corners.size());
          for (auto t : local) {
            if (reverse)
              std::swap(t[1], t[2]);
            for (auto &v : t)
              v += offset;
            tris.push_back(t);
          }
          for (int c = 0; c < counts[f]; ++c) {
            corners.push_back(corner + c);
            faces.push_back(f);
          }
        }
        corner += counts[f];
      }
      if (corners.empty())
        continue;
      const auto n = corners.size();
      budget.vertices += n;
      budget.add(n, 6 + (tangents.values.empty() ? 0 : 4) + (uv.values.empty() ? 0 : 2) +
                        (color.values.empty() && opacity.values.empty() ? 0 : 4) + palette.size());
      budget.add(tris.size(), 3);
      SkinnedMeshT<S> dest = base;
      dest.material = material(group < 0 ? prim : subsets[group].GetPrim(), report, budget);
      dest.material.double_sided = double_sided;
      if (group >= 0)
        dest.name += "/material_" + std::to_string(group);
      dest.positions.resize(n, 3);
      dest.normals.resize(n, 3);
      if (context.skinned)
        dest.weights.resize(n, palette.size());
      dest.triangles.resize(tris.size(), 3);
      if (!uv.values.empty())
        dest.texcoords.resize(n, 2);
      if (!tangents.values.empty())
        dest.tangents.resize(n, 4);
      if (!color.values.empty() || !opacity.values.empty())
        dest.colors = Matrix<S>::Ones(n, 4);
      for (std::size_t k = 0; k < dense_offsets.size(); ++k) {
        budget.add(n, 3 + (dense_normals[k].size() ? 3 : 0));
        MorphTargetT<S> target;
        target.positions.resize(n, 3);
        if (dense_normals[k].size())
          target.normals.resize(n, 3);
        dest.morph_targets.push_back(std::move(target));
      }
      dest.morph_defaults.assign(dest.morph_targets.size(), S(0));
      for (std::size_t i = 0; i < n; ++i) {
        auto c = corners[i], f = faces[i];
        const int p = indices[c];
        dest.positions.row(i) = (basis.template block<3, 3>(0, 0) * vec<S>(points[p])).transpose();
        if (context.skinned)
          dest.weights.row(i) = point_weights.row(p);
        if (!normals.values.empty())
          dest.normals.row(i) = (basis.template block<3, 3>(0, 0) / S(report.meters_per_unit) *
                                 vec<S>(element(normals, f, c, p)))
                                    .transpose();
        if (!tangents.values.empty()) {
          const auto &t = element(tangents, f, c, p);
          dest.tangents.template block<1, 3>(i, 0) =
              (basis.template block<3, 3>(0, 0) / S(report.meters_per_unit) *
               Vec3<S>(S(t[0]), S(t[1]), S(t[2])))
                  .transpose();
          dest.tangents(i, 3) = S(t[3]);
        }
        if (!uv.values.empty()) {
          const auto &v = element(uv, f, c, p);
          dest.texcoords.row(i) << S(v[0]), S(v[1]);
        }
        if (!color.values.empty())
          dest.colors.template block<1, 3>(i, 0) = vec<S>(element(color, f, c, p)).transpose();
        if (!opacity.values.empty())
          dest.colors(i, 3) = S(element(opacity, f, c, p));
        for (std::size_t k = 0; k < dense_offsets.size(); ++k) {
          dest.morph_targets[k].positions.row(i) = dense_offsets[k].row(p);
          if (dense_normals[k].size())
            dest.morph_targets[k].normals.row(i) = dense_normals[k].row(p);
        }
      }
      for (std::size_t t = 0; t < tris.size(); ++t)
        for (int k = 0; k < 3; ++k)
          dest.triangles(t, k) = tris[t][k];
      if (normals.values.empty()) {
        dest.normals.setZero();
        for (std::size_t t = 0; t < tris.size(); ++t) {
          Vec3<S> a = dest.positions.row(tris[t][0]), b = dest.positions.row(tris[t][1]),
                  c = dest.positions.row(tris[t][2]);
          Vec3<S> nrm = (b - a).cross(c - a).normalized();
          for (int v : tris[t])
            dest.normals.row(v) += nrm.transpose();
        }
        for (Eigen::Index i = 0; i < dest.normals.rows(); ++i)
          dest.normals.row(i).normalize();
      }
      context.output_meshes.push_back(out.meshes.size());
      out.meshes.push_back(std::move(dest));
    }
    contexts.push_back(std::move(context));
  }
  for (const auto &m : contexts)
    if (m.shapes.GetNumSubShapes()) {
      const auto defaults = shape_weights(m, query.GetAnimQuery(), UsdTimeCode::Default());
      for (auto index : m.output_meshes)
        out.meshes[index].morph_defaults.assign(defaults.begin(), defaults.end());
    }
  out.skeleton = std::make_shared<const SkeletonT<S>>(std::move(joints));
  std::vector<UsdSkelAnimQuery> animations;
  // Explicit paths select a subset. A native take list retains its authored order;
  // older files and third-party rigs may bind other takes through animation variants.
  std::vector<std::string> paths = options.animation_paths;
  std::vector<UsdStageRefPtr> variant_stages;
  if (paths.empty()) {
    SdfPathVector targets;
    skel.GetPrim().GetRelationship(TfToken("anima:animations")).GetForwardedTargets(&targets);
    for (const auto &p : targets)
      paths.push_back(p.GetString());
  }
  if (!paths.empty()) {
    std::set<std::string> unique;
    for (const auto &name : paths) {
      require(unique.insert(name).second, "duplicate animation path");
      auto anim = cache.GetAnimQuery(UsdSkelAnimation(stage->GetPrimAtPath(SdfPath(name))));
      require(bool(anim), "animation path is not a SkelAnimation");
      animations.push_back(anim);
    }
  } else {
    animations.push_back(query.GetAnimQuery());
    for (auto owner = skel.GetPrim(); owner; owner = owner.GetParent()) {
      auto sets = owner.GetVariantSets();
      if (!sets.HasVariantSet("animation"))
        continue;
      auto variants = sets.GetVariantSet("animation");
      for (const auto &name : variants.GetVariantNames()) {
        if (name == variants.GetVariantSelection())
          continue;
        require(variant_stages.size() < options.max_nodes, "animation variant budget exceeded");
        auto session = SdfLayer::CreateAnonymous("animation-variant.usda");
        auto view = UsdStage::Open(stage->GetRootLayer(), session);
        require(bool(view), "cannot open animation variant");
        view->SetEditTarget(session);
        auto v = view->GetPrimAtPath(owner.GetPath()).GetVariantSets().GetVariantSet("animation");
        require(v.SetVariantSelection(name), "cannot select animation variant");
        auto selected =
            UsdSkelBindingAPI(view->GetPrimAtPath(skel.GetPath())).GetInheritedAnimationSource();
        if (!selected)
          continue;
        auto anim = cache.GetAnimQuery(UsdSkelAnimation(selected));
        require(bool(anim), "invalid variant animation");
        animations.push_back(anim);
        variant_stages.push_back(view);
      }
      break;
    }
  }
  for (const auto &anim : animations) {
    std::set<double> times;
    for (double t : check_times)
      times.insert(t * report.time_codes_per_second);
    if (anim) {
      UsdSkelAnimation schema(anim.GetPrim());
      require(schema.GetJointsAttr().GetNumTimeSamples() == 0 &&
                  schema.GetBlendShapesAttr().GetNumTimeSamples() == 0,
              "time-sampled animation channel order is unsupported");
      std::vector<double> t;
      anim.GetJointTransformTimeSamples(&t);
      times.insert(t.begin(), t.end());
      anim.GetBlendShapeWeightTimeSamples(&t);
      times.insert(t.begin(), t.end());
      for (const auto &token : anim.GetJointOrder())
        require(joint_nodes.count(token) > 0, "animation joint is absent from selected skeleton");
    }
    for (auto p = skel.GetPrim(); p; p = p.GetParent()) {
      std::vector<double> t;
      UsdGeomXformable x(p);
      if (x)
        x.GetTimeSamples(&t);
      times.insert(t.begin(), t.end());
    }
    for (const auto &m : contexts)
      if (!m.skinned)
        for (auto p = m.skin.GetPrim(); p; p = p.GetParent()) {
          std::vector<double> t;
          UsdGeomXformable x(p);
          if (x)
            x.GetTimeSamples(&t);
          times.insert(t.begin(), t.end());
        }
    if (times.empty() && !anim)
      continue;
    double range_start = 0, range_end = 0;
    bool has_range = false;
    if (anim) {
      const bool a = anim.GetPrim().GetAttribute(TfToken("anima:clipStart")).Get(&range_start);
      const bool b = anim.GetPrim().GetAttribute(TfToken("anima:clipEnd")).Get(&range_end);
      require(a == b, "incomplete native clip bounds");
      has_range = a;
      if (has_range) {
        range_start *= report.time_codes_per_second;
        range_end *= report.time_codes_per_second;
      }
    }
    if (!has_range && stage->HasAuthoredTimeCodeRange()) {
      range_start = stage->GetStartTimeCode();
      range_end = stage->GetEndTimeCode();
      has_range = true;
    }
    if (has_range) {
      require(std::isfinite(range_start) && std::isfinite(range_end) && range_end >= range_start,
              "invalid clip time range");
      for (auto it = times.begin(); it != times.end();) {
        if (*it < range_start || *it > range_end)
          it = times.erase(it);
        else
          ++it;
      }
      times.insert(range_start);
      times.insert(range_end);
    }
    if (times.empty())
      times.insert(0);
    require(times.size() <= options.max_values / (10 * (joint_order.size() + 1)),
            "animation source-key budget exceeded");
    const double first = *times.begin(), last = *times.rbegin(),
                 seconds = (last - first) / report.time_codes_per_second;
    require(std::isfinite(first) && std::isfinite(last) && std::isfinite(seconds) && seconds >= 0,
            "invalid animation range");
    const double steps = std::ceil(seconds * options.fps);
    require(std::isfinite(steps) &&
                steps <= double(options.max_values / (10 * (joint_order.size() + 1))),
            "animation sample budget exceeded");
    for (std::size_t k = 0; k < std::size_t(steps); ++k)
      times.insert(first + k * report.time_codes_per_second / options.fps);
    // Flattened in-betweens are piecewise linear in the original weight.
    // Retain each threshold crossing so interpolation does not straddle a knot.
    if (anim && !anim.GetBlendShapeOrder().empty() &&
        stage->GetInterpolationType() == UsdInterpolationTypeLinear) {
      std::vector<double> original(times.begin(), times.end());
      for (const auto &m : contexts)
        if (m.shapes.GetNumBlendShapes()) {
          UsdSkelAnimMapper mapper(anim.GetBlendShapeOrder(), m.blend_order);
          std::vector<std::vector<float>> thresholds(m.blend_order.size());
          for (auto &v : thresholds)
            v = {0, 1};
          for (std::size_t k = 0; k < m.shapes.GetNumSubShapes(); ++k)
            if (auto inbetween = m.shapes.GetInbetween(k)) {
              float weight;
              require(inbetween.GetWeight(&weight) && std::isfinite(weight),
                      "invalid in-between threshold");
              thresholds[m.shapes.GetBlendShapeIndex(k)].push_back(weight);
            }
          for (std::size_t k = 1; k < original.size(); ++k) {
            VtFloatArray wa, wb, la(m.blend_order.size(), 0.0f), lb(m.blend_order.size(), 0.0f);
            require(anim.ComputeBlendShapeWeights(&wa, original[k - 1]) &&
                        anim.ComputeBlendShapeWeights(&wb, original[k]),
                    "cannot read blend-shape animation");
            require(mapper.Remap(wa, &la) && mapper.Remap(wb, &lb), "cannot remap blend shapes");
            for (std::size_t j = 0; j < la.size(); ++j)
              for (float knot : thresholds[j])
                if ((la[j] < knot && knot < lb[j]) || (lb[j] < knot && knot < la[j]))
                  times.insert(original[k - 1] + (original[k] - original[k - 1]) *
                                                     (double(knot) - la[j]) /
                                                     (double(lb[j]) - la[j]));
          }
        }
    }
    MotionClipT<S> clip;
    clip.skeleton = out.skeleton;
    clip.name = anim ? anim.GetPrim().GetPath().GetString() : report.source_skeleton_path;
    clip.start = first / report.time_codes_per_second;
    clip.end = last / report.time_codes_per_second;
    if (anim) {
      auto prim = anim.GetPrim();
      std::string clip_name;
      double start, end;
      if (prim.GetAttribute(TfToken("anima:clipName")).Get(&clip_name))
        clip.name = clip_name;
      if (prim.GetAttribute(TfToken("anima:clipStart")).Get(&start) &&
          prim.GetAttribute(TfToken("anima:clipEnd")).Get(&end)) {
        require(std::isfinite(start) && std::isfinite(end) && end >= start,
                "invalid native clip bounds");
        clip.start = start;
        clip.end = end;
      }
      std::string contact_text;
      if (prim.GetAttribute(TfToken("anima:contacts")).Get(&contact_text))
        out.clip_contact_annotations[out.clips.size()] = std::move(contact_text);
      VtStringArray event_names;
      VtDoubleArray begins, ends;
      prim.GetAttribute(TfToken("anima:eventNames")).Get(&event_names);
      prim.GetAttribute(TfToken("anima:eventBegin")).Get(&begins);
      prim.GetAttribute(TfToken("anima:eventEnd")).Get(&ends);
      require(event_names.size() == begins.size() && begins.size() == ends.size(),
              "invalid event metadata");
      for (std::size_t k = 0; k < begins.size(); ++k)
        clip.events.push_back({event_names[k], begins[k], ends[k]});
    }
    std::vector<double> sample_times, channel_times;
    for (double t : times) {
      double seconds = std::clamp(t / report.time_codes_per_second, clip.start, clip.end);
      if (!channel_times.empty() && seconds == channel_times.back())
        continue;
      sample_times.push_back(t);
      channel_times.push_back(seconds);
    }
    const auto sample_count = sample_times.size();
    const auto interpolation = stage->GetInterpolationType() == UsdInterpolationTypeHeld
                                   ? Interpolation::Step
                                   : Interpolation::Linear;
    for (std::size_t joint = 0; joint <= joint_order.size(); ++joint)
      for (auto property :
           {ChannelProperty::Translation, ChannelProperty::Rotation, ChannelProperty::Scale}) {
        const int width = property == ChannelProperty::Rotation ? 4 : 3;
        budget.add(sample_count, width);
        report.sampled_values += sample_count * width;
        AnimationChannelT<S> channel;
        channel.joint = int(joint);
        channel.property = property;
        channel.interpolation = interpolation;
        channel.times = channel_times;
        channel.values.resize(sample_count, width);
        clip.channels.push_back(std::move(channel));
      }
    std::map<int, std::size_t> rigid_channels;
    for (const auto &m : contexts)
      if (!m.skinned) {
        rigid_channels[m.node] = clip.channels.size();
        for (auto property :
             {ChannelProperty::Translation, ChannelProperty::Rotation, ChannelProperty::Scale}) {
          int width = property == ChannelProperty::Rotation ? 4 : 3;
          budget.add(sample_count, width);
          report.sampled_values += sample_count * width;
          AnimationChannelT<S> channel;
          channel.joint = m.node;
          channel.property = property;
          channel.interpolation = interpolation;
          channel.times = channel_times;
          channel.values.resize(sample_count, width);
          clip.channels.push_back(std::move(channel));
        }
      }
    UsdSkelAnimMapper mapper(anim ? anim.GetJointOrder() : VtTokenArray(), joint_order);
    for (std::size_t k = 0; k < sample_count; ++k) {
      auto locals = rest;
      if (anim && !anim.GetJointOrder().empty()) {
        VtMatrix4dArray source;
        require(anim.ComputeJointLocalTransforms(&source, sample_times[k]),
                "cannot evaluate joint animation");
        require(mapper.RemapTransforms(source, &locals), "cannot remap joint animation");
      }
      xforms.SetTime(sample_times[k]);
      for (std::size_t j = 0; j <= joint_order.size(); ++j) {
        auto value = transform(
            converted(j == 0 ? xforms.GetLocalToWorldTransform(skel.GetPrim()) : locals[j - 1]));
        clip.channels[j * 3].values.row(k) = value.translation.transpose();
        clip.channels[j * 3 + 1].values.row(k) = value.rotation.coeffs().transpose();
        clip.channels[j * 3 + 2].values.row(k) = value.scale.transpose();
      }
    }
    for (const auto &m : contexts)
      if (!m.skinned)
        for (std::size_t k = 0; k < sample_count; ++k) {
          xforms.SetTime(sample_times[k]);
          auto value = transform(converted(xforms.GetLocalToWorldTransform(m.skin.GetPrim())));
          auto offset = rigid_channels.at(m.node);
          clip.channels[offset].values.row(k) = value.translation.transpose();
          clip.channels[offset + 1].values.row(k) = value.rotation.coeffs().transpose();
          clip.channels[offset + 2].values.row(k) = value.scale.transpose();
        }
    for (const auto &m : contexts)
      if (m.shapes.GetNumSubShapes()) {
        const auto width = m.shapes.GetNumSubShapes();
        budget.add(sample_count, width);
        report.sampled_values += sample_count * width;
        AnimationChannelT<S> channel;
        channel.joint = m.node;
        channel.property = ChannelProperty::MorphWeights;
        channel.interpolation = interpolation;
        channel.times = channel_times;
        channel.values.resize(sample_count, width);
        for (std::size_t k = 0; k < sample_count; ++k) {
          const auto weights = shape_weights(m, anim, sample_times[k]);
          require(weights.size() == width, "resolved shape weight count mismatch");
          for (std::size_t j = 0; j < width; ++j)
            channel.values(k, j) = S(weights[j]);
        }
        const auto defaults = shape_weights(m, anim, UsdTimeCode::Default());
        clip.morph_defaults[m.node] = std::vector<S>(defaults.begin(), defaults.end());
        clip.channels.push_back(std::move(channel));
      }
    report.sampled_frames += sample_count;
    validate(clip);
    report.animation_paths.push_back(anim ? anim.GetPrim().GetPath().GetString() : std::string{});
    out.clips.push_back(std::move(clip));
  }
  // Native USD scenes retain the original joints, their order, and mesh owners.
  // Keep an independent placement or geometry node when a subsequent editor animates it.
  VtIntArray indices;
  VtStringArray source_names;
  skel.GetPrim().GetAttribute(TfToken("anima:sourceJointIndices")).Get(&indices);
  skel.GetPrim().GetAttribute(TfToken("anima:sourceNodeNames")).Get(&source_names);
  if (indices.size() == joint_order.size() && names.size() == indices.size() &&
      endsites.size() == indices.size()) {
    std::vector<int> map(out.skeleton->size(), -1), source(indices.size(), -1);
    std::set<int> binding_copies;
    std::vector<std::string> labels(indices.size());
    std::vector<bool> ends(indices.size());
    size_t count = 0;
    bool native = true;
    for (size_t i = 0; i < indices.size(); ++i) {
      int j = indices[i];
      if (j < 0 || size_t(j) >= source.size()) {
        native = false;
        break;
      }
      map[1 + i] = j;
      if (source[j] >= 0) {
        binding_copies.insert(int(1 + i));
        continue;
      }
      source[j] = int(1 + i);
      labels[j] = names[i];
      ends[j] = endsites[i] != 0;
      ++count;
    }
    for (const auto &m : contexts) {
      int owner = -1;
      if (!m.skin.GetPrim().GetAttribute(TfToken("anima:meshOwner")).Get(&owner) || owner < 0 ||
          size_t(owner) >= count) {
        native = false;
        break;
      }
      map[m.node] = owner;
    }
    if (native) {
      source.resize(count);
      labels.resize(count);
      ends.resize(count);
      std::vector<std::string> original = labels;
      if (source_names.size() == count)
        original.assign(source_names.begin(), source_names.end());
      detail::restore_interchange_rig(out, source, map, labels, original, ends, binding_copies);
    }
  }
  if (!out.meshes.empty())
    warning(report, "Skin bindings preserve USD classicLinear point deformation. Native normal "
                    "deformation uses the inverse transpose of the blended matrix; USD blends "
                    "per-influence transformed normals.");
  if (!out.clips.empty())
    warning(report, "Animation was sampled at the requested rate and source keys; arbitrary "
                    "transform-stack interpolation between those samples is not guaranteed exact.");
  out.warnings = report.warnings;
  validate(out);
  if (result)
    *result = std::move(report);
  return out;
}
Character detail::read_composed_usd(const std::filesystem::path &file, const UsdOptions &options,
                                    const UsdStageRefPtr &stage, const std::set<double> &times) {
  return read_character_stage<double>(file, options, nullptr, stage, times);
}
template <class S>
CharacterT<S> load_usd(const std::filesystem::path &file, const UsdOptions &options,
                       UsdReadReport *report) {
  return read_character_stage<S>(file, options, report, {});
}
template CharacterT<float> load_usd(const std::filesystem::path &, const UsdOptions &,
                                    UsdReadReport *);
template CharacterT<double> load_usd(const std::filesystem::path &, const UsdOptions &,
                                     UsdReadReport *);
} // namespace anima
