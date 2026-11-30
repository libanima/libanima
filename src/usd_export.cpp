// SPDX-License-Identifier: MPL-2.0
#include "file_edit.h"
#include "clip_samples.h"
#include "file_extension.h"
#include "staged_output.h"
#include "usd_stage_access.h"
#include <Eigen/LU>
#include <anima/kinematics.h>
#include <anima/usd.h>
#include <pxr/base/arch/hash.h>
#include <pxr/base/gf/matrix4d.h>
#include <pxr/base/gf/quatf.h>
#include <pxr/base/gf/vec3h.h>
#include <pxr/base/vt/array.h>
#include <pxr/pxr.h>
#include <pxr/usd/sdf/attributeSpec.h>
#include <pxr/usd/sdf/primSpec.h>
#include <pxr/usd/sdf/schema.h>
#include <pxr/usd/sdf/zipFile.h>
#include <pxr/usd/usd/editContext.h>
#include <pxr/usd/usd/primRange.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usd/variantSets.h>
#include <pxr/usd/usdGeom/mesh.h>
#include <pxr/usd/usdGeom/metrics.h>
#include <pxr/usd/usdGeom/primvarsAPI.h>
#include <pxr/usd/usdShade/material.h>
#include <pxr/usd/usdShade/materialBindingAPI.h>
#include <pxr/usd/usdShade/shader.h>
#include <pxr/usd/usdSkel/animation.h>
#include <pxr/usd/usdSkel/bindingAPI.h>
#include <pxr/usd/usdSkel/blendShape.h>
#include <pxr/usd/usdSkel/blendShapeQuery.h>
#include <pxr/usd/usdSkel/root.h>
#include <pxr/usd/usdSkel/skeleton.h>
#include <pxr/usd/usdUtils/usdzPackage.h>
#define STB_IMAGE_WRITE_STATIC
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <set>
#include <stb_image_write.h>
namespace anima {
namespace {
PXR_NAMESPACE_USING_DIRECTIVE
void need(bool value, const std::string &message) {
  if (!value)
    throw std::invalid_argument("USD export: " + message);
}

// Keep a published layer's images immutable, including while another save is in progress.
class TextureFiles {
public:
  void add(const UsdShadeInput &input, std::size_t index, const Image &image) {
    int size = 0;
    std::unique_ptr<unsigned char, decltype(&std::free)> png(
        stbi_write_png_to_mem(image.rgba.data(), image.width * 4, image.width, image.height, 4,
                              &size),
        &std::free);
    need(png && size > 0, "cannot encode texture PNG");
    files_.push_back(
        {input, "base_color_" + std::to_string(index) + ".png", {png.get(), png.get() + size}});
  }

  void prepare(const std::filesystem::path &stage) {
    if (files_.empty())
      return;
    std::uint64_t hash = 0;
    for (const auto &file : files_) {
      hash = ArchHash64(file.name.data(), file.name.size(), hash);
      hash = ArchHash64(reinterpret_cast<const char *>(file.bytes.data()), file.bytes.size(), hash);
    }
    const auto basename = stage.stem().string() + "_textures_" + std::to_string(hash);
    std::filesystem::path folder;
    for (std::size_t i = 0;; ++i) {
      folder = stage.parent_path() / (i ? basename + "-" + std::to_string(i) : basename);
      if (detail::reserve_directory(folder)) {
        owned_.swap(folder);
        pending_marker_ = owned_ / ".pending";
        published_marker_ = owned_ / ".published";
        detail::write_file(pending_marker_, nullptr, 0);
        for (const auto &file : files_)
          detail::write_file(owned_ / file.name, file.bytes.data(), file.bytes.size());
        folder = owned_;
        break;
      }
      std::error_code error;
      if (std::filesystem::is_regular_file(folder / ".published", error) &&
          std::all_of(files_.begin(), files_.end(),
                      [&](const File &file) { return same_bytes(folder / file.name, file.bytes); }))
        break;
    }
    for (const auto &file : files_)
      need(file.input.Set(SdfAssetPath((folder.filename() / file.name).generic_string())),
           "cannot set texture path");
  }

  void published() noexcept {
    if (owned_.empty())
      return;
    owned_.clear(); // The layer references these files regardless of future cache reuse.
    std::error_code ignored;
    std::filesystem::rename(pending_marker_, published_marker_, ignored);
  }
  ~TextureFiles() {
    if (!owned_.empty()) {
      std::error_code ignored;
      std::filesystem::remove_all(owned_, ignored);
    }
  }

private:
  struct File {
    UsdShadeInput input;
    std::string name;
    std::vector<unsigned char> bytes;
  };
  static bool same_bytes(const std::filesystem::path &path,
                         const std::vector<unsigned char> &bytes) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in || in.tellg() != static_cast<std::streamoff>(bytes.size()))
      return false;
    in.seekg(0);
    std::array<char, 8192> block;
    for (std::size_t i = 0; i < bytes.size();) {
      const auto n = std::min(block.size(), bytes.size() - i);
      if (!in.read(block.data(), static_cast<std::streamsize>(n)) ||
          std::memcmp(block.data(), bytes.data() + i, n) != 0)
        return false;
      i += n;
    }
    return true;
  }
  std::vector<File> files_;
  std::filesystem::path owned_, pending_marker_, published_marker_;
};
GfMatrix4d gf(const Eigen::Matrix4d &m) {
  GfMatrix4d result(1);
  for (int r = 0; r < 4; ++r)
    for (int c = 0; c < 4; ++c)
      result[r][c] = m(c, r);
  return result;
}
template <class T>
void custom(const UsdPrim &p, const char *name, const SdfValueTypeName &type, const T &value) {
  need(p.CreateAttribute(TfToken(name), type, true).Set(value), "cannot write metadata");
}
struct Writer {
  UsdWriteReport report;
  std::size_t values = 0, limit = 0;
  Eigen::Matrix3d basis = Eigen::Matrix3d::Identity();
  Eigen::Matrix4d coordinate = Eigen::Matrix4d::Identity();
  double units = 1;
  float scalar(double x) {
    const float f = static_cast<float>(x);
    need(std::isfinite(f), "value exceeds USD float range");
    report.max_float_absolute_error =
        std::max(report.max_float_absolute_error, std::abs(x - double(f)));
    return f;
  }
  void budget(std::size_t n, std::size_t width = 1) {
    if (width != 0 && n > (limit - values) / width)
      throw std::length_error("USD export array budget exceeded");
    values += n * width;
  }
  GfVec3f vector(const Eigen::Vector3d &v, bool distance = true) {
    const Eigen::Vector3d out = basis * v / (distance ? units : 1);
    return GfVec3f(scalar(out.x()), scalar(out.y()), scalar(out.z()));
  }
  Eigen::Matrix4d matrix(const Eigen::Matrix4d &m) const {
    return coordinate * m * coordinate.inverse();
  }
};
struct Bone {
  int source = -1;
  TfToken path;
  Eigen::Matrix4d bind = Eigen::Matrix4d::Identity();
};
struct MeshBinding {
  std::vector<int> joints;
  std::vector<std::string> morph_names;
};
template <class S>
void components(Writer &w, const PoseT<S> &pose, const std::vector<Bone> &bones, VtVec3fArray &t,
                VtQuatfArray &r, VtVec3hArray &s) {
  t.resize(bones.size());
  r.resize(bones.size());
  s.resize(bones.size());
  for (std::size_t i = 0; i < bones.size(); ++i) {
    TransformT<S> tr;
    if (bones[i].source >= 0)
      tr = pose.local[bones[i].source];
    t[i] = w.vector(tr.translation.template cast<double>());
    Eigen::Quaterniond q(w.basis * tr.rotation.toRotationMatrix().template cast<double>() *
                         w.basis.transpose());
    q.normalize();
    r[i] = GfQuatf(w.scalar(q.w()), w.scalar(q.x()), w.scalar(q.y()), w.scalar(q.z()));
    const Eigen::Matrix3d scale =
        w.basis * tr.scale.template cast<double>().asDiagonal() * w.basis.transpose();
    for (int k = 0; k < 3; ++k) {
      s[i][k] = GfHalf(scale(k, k));
      const double rounded = float(s[i][k]);
      need(std::isfinite(rounded) && rounded != 0,
           "scale exceeds nonzero USD half precision range");
      w.report.max_float_absolute_error =
          std::max(w.report.max_float_absolute_error, std::abs(scale(k, k) - rounded));
    }
  }
}
void material(Writer &w, const UsdStageRefPtr &stage, const SdfPath &path, const Material &m,
              const UsdGeomMesh &mesh, TextureFiles &images, std::size_t index) {
  need(m.alpha_mode == AlphaMode::Opaque || m.alpha_mode == AlphaMode::Mask ||
           m.alpha_mode == AlphaMode::Blend,
       "invalid alpha mode");
  if (m.alpha_mode == AlphaMode::Mask)
    need(std::isfinite(m.alpha_cutoff) && m.alpha_cutoff >= 0, "invalid alpha cutoff");
  // A zero mask cutoff accepts every texel; PreviewSurface's zero threshold
  // instead enables continuous opacity. Encode the accepted surface as opaque.
  const bool ignore_alpha =
      m.alpha_mode == AlphaMode::Opaque || (m.alpha_mode == AlphaMode::Mask && m.alpha_cutoff == 0);
  auto mat = UsdShadeMaterial::Define(stage, path);
  auto surface = UsdShadeShader::Define(stage, path.AppendChild(TfToken("Surface")));
  surface.CreateIdAttr(VtValue(TfToken("UsdPreviewSurface")));
  surface.CreateInput(TfToken("diffuseColor"), SdfValueTypeNames->Color3f)
      .Set(
          GfVec3f(w.scalar(m.base_color[0]), w.scalar(m.base_color[1]), w.scalar(m.base_color[2])));
  surface.CreateInput(TfToken("opacity"), SdfValueTypeNames->Float)
      .Set(ignore_alpha ? 1.f : w.scalar(m.base_color[3]));
  surface.CreateInput(TfToken("metallic"), SdfValueTypeNames->Float).Set(w.scalar(m.metallic));
  surface.CreateInput(TfToken("roughness"), SdfValueTypeNames->Float).Set(w.scalar(m.roughness));
  if (m.alpha_mode == AlphaMode::Mask && !ignore_alpha) {
    const float cutoff = w.scalar(m.alpha_cutoff);
    need(cutoff > 0, "alpha cutoff underflows USD float precision");
    surface.CreateInput(TfToken("opacityThreshold"), SdfValueTypeNames->Float).Set(cutoff);
  }
  mat.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), TfToken("surface"));
  UsdShadeMaterialBindingAPI::Apply(mesh.GetPrim()).Bind(mat);
  mesh.CreateDoubleSidedAttr().Set(m.double_sided);
  if (m.unlit) {
    surface.GetPrim()
        .CreateAttribute(TfToken("libanima:unlit"), SdfValueTypeNames->Bool, true)
        .Set(true);
    surface.CreateInput(TfToken("emissiveColor"), SdfValueTypeNames->Color3f)
        .Set(GfVec3f(w.scalar(m.base_color[0]), w.scalar(m.base_color[1]),
                     w.scalar(m.base_color[2])));
    surface.GetInput(TfToken("diffuseColor")).Set(GfVec3f(0));
    surface.CreateInput(TfToken("useSpecularWorkflow"), SdfValueTypeNames->Int).Set(1);
    surface.CreateInput(TfToken("specularColor"), SdfValueTypeNames->Color3f).Set(GfVec3f(0));
  }
  surface.GetPrim()
      .CreateAttribute(TfToken("libanima:magFilter"), SdfValueTypeNames->Int, true)
      .Set(m.mag_filter);
  if (m.base_color_image) {
    if (m.mag_filter == 9728)
      w.report.warnings.push_back(
          "Material " + m.name + ": nearest texture magnification is not encoded by UsdUVTexture.");
    const auto &im = *m.base_color_image;
    need(im.width > 0 && im.height > 0 &&
             im.rgba.size() == std::size_t(im.width) * std::size_t(im.height) * 4,
         "invalid texture image");
    need(im.width <= std::numeric_limits<int>::max() / 4,
         "texture row stride exceeds PNG writer range");
    auto reader = UsdShadeShader::Define(stage, path.AppendChild(TfToken("Texcoord")));
    reader.CreateIdAttr(VtValue(TfToken("UsdPrimvarReader_float2")));
    reader.CreateInput(TfToken("varname"), SdfValueTypeNames->Token).Set(TfToken("st"));
    auto texture = UsdShadeShader::Define(stage, path.AppendChild(TfToken("BaseColor")));
    texture.CreateIdAttr(VtValue(TfToken("UsdUVTexture")));
    images.add(texture.CreateInput(TfToken("file"), SdfValueTypeNames->Asset), index, im);
    texture.CreateInput(TfToken("sourceColorSpace"), SdfValueTypeNames->Token).Set(TfToken("sRGB"));
    texture.CreateInput(TfToken("st"), SdfValueTypeNames->Float2)
        .ConnectToSource(reader.ConnectableAPI(), TfToken("result"));
    texture.CreateInput(TfToken("scale"), SdfValueTypeNames->Float4)
        .Set(GfVec4f(float(m.base_color[0]), float(m.base_color[1]), float(m.base_color[2]),
                     float(m.base_color[3])));
    const auto wrap = [](int code) {
      return TfToken(code == 33071 ? "clamp" : code == 33648 ? "mirror" : "repeat");
    };
    texture.CreateInput(TfToken("wrapS"), SdfValueTypeNames->Token).Set(wrap(m.wrap_s));
    texture.CreateInput(TfToken("wrapT"), SdfValueTypeNames->Token).Set(wrap(m.wrap_t));
    surface.GetInput(TfToken(m.unlit ? "emissiveColor" : "diffuseColor"))
        .ConnectToSource(texture.ConnectableAPI(), TfToken("rgb"));
    if (!ignore_alpha)
      surface.GetInput(TfToken("opacity")).ConnectToSource(texture.ConnectableAPI(), TfToken("a"));
  }
}
} // namespace

template <class S>
UsdWriteReport save_usd(const std::filesystem::path &file, const CharacterT<S> &character,
                        const UsdWriteOptions &options) {
  validate(character);
  need(std::isfinite(options.fps) && options.fps > 0, "fps must be positive");
  need(std::isfinite(options.meters_per_unit) && options.meters_per_unit > 0,
       "units must be positive");
  need(options.max_values > 0, "array budget must be positive");
  need(options.up_axis == "Y" || options.up_axis == "Z", "up_axis must be Y or Z");
  const auto extension = detail::file_extension(file);
  if (extension == ".usdz") {
    detail::StagedOutput package(file);
    detail::ScratchDirectory assets(package.path().parent_path());
    const auto root = assets.path() / "character.usdc";
    auto report = save_usd(root, character, options);
    need(UsdUtilsCreateNewUsdzPackage(SdfAssetPath(root.string()), package.path().string()),
         "could not package character and textures into USDZ");
    report.bytes = std::filesystem::file_size(package.path());
    package.commit();
    return report;
  }
  need(extension == ".usd" || extension == ".usda" || extension == ".usdc",
       "use .usd, .usda, or .usdc");
  Writer w;
  w.units = options.meters_per_unit;
  w.limit = options.max_values;
  if (options.up_axis == "Z")
    w.basis << 1, 0, 0, 0, 0, -1, 0, 1, 0;
  w.coordinate.block<3, 3>(0, 0) = w.basis / w.units;
  const auto &rig = *character.skeleton;
  const auto rest = rest_pose(character.skeleton);
  const auto worlds = forward_kinematics(rest);
  std::vector<Bone> bones;
  std::vector<int> canonical(rig.size(), -1);
  std::vector<bool> has_bind(rig.size(), false);
  for (int j : rig.traversal()) {
    w.budget(1, 32);
    const int parent = rig.joints()[j].parent;
    const std::string path =
        (parent < 0 ? std::string{} : bones[canonical[parent]].path.GetString() + "/") + "j" +
        std::to_string(j);
    canonical[j] = int(bones.size());
    bones.push_back({j, TfToken(path), worlds[j].template cast<double>()});
  }
  auto binding_joint = [&](int j, const Eigen::Matrix4d &inverse, std::size_t mesh,
                           std::size_t slot) {
    need(inverse.allFinite() && std::abs(inverse.determinant()) > 1e-15,
         "singular/nonfinite inverse bind");
    if (j < 0) {
      w.budget(1, 32);
      bones.push_back({-1, TfToken("static_" + std::to_string(mesh)), inverse.inverse()});
      return int(bones.size() - 1);
    }
    int out = canonical[j];
    if (!has_bind[j]) {
      bones[out].bind = inverse.inverse();
      has_bind[j] = true;
      return out;
    }
    if ((bones[out].bind * inverse).isApprox(Eigen::Matrix4d::Identity(), 1e-7))
      return out;
    w.budget(1, 32);
    const int parent = rig.joints()[j].parent;
    const std::string path =
        (parent < 0 ? std::string{} : bones[canonical[parent]].path.GetString() + "/") + "bind_" +
        std::to_string(mesh) + "_" + std::to_string(slot);
    bones.push_back({j, TfToken(path), inverse.inverse()});
    w.report.warnings.push_back("Mesh " + std::to_string(mesh) +
                                ": added a binding joint to preserve a distinct inverse bind.");
    return int(bones.size() - 1);
  };
  std::vector<MeshBinding> bindings(character.meshes.size());
  VtTokenArray all_morphs;
  for (std::size_t k = 0; k < character.meshes.size(); ++k) {
    const auto &m = character.meshes[k];
    if (m.material.normal_image || m.material.metallic_roughness_image)
      w.report.warnings.push_back(
          m.name + ": this USD writer exports base-color textures and scalar material factors.");
    auto &b = bindings[k];
    if (m.joint_nodes.empty())
      b.joints.push_back(binding_joint(m.mesh_node, Eigen::Matrix4d::Identity(), k, 0));
    else
      for (std::size_t j = 0; j < m.joint_nodes.size(); ++j)
        b.joints.push_back(
            binding_joint(m.joint_nodes[j], m.inverse_bind[j].template cast<double>(), k, j));
    for (std::size_t j = 0; j < m.morph_targets.size(); ++j) {
      auto name = "mesh_" + std::to_string(k) + "_shape_" + std::to_string(j);
      b.morph_names.push_back(name);
      all_morphs.push_back(TfToken(name));
    }
  }
  // Binding aliases are appended after their already-authored original parents.
  VtTokenArray joints;
  VtMatrix4dArray rests, binds;
  VtStringArray names;
  VtIntArray ends;
  std::set<std::string> used_names;
  VtIntArray source_indices;
  for (const auto &b : bones) {
    joints.push_back(b.path);
    Eigen::Matrix4d local = Eigen::Matrix4d::Identity();
    if (b.source >= 0)
      local = rest.local[b.source].matrix().template cast<double>();
    rests.push_back(gf(w.matrix(local)));
    binds.push_back(gf(w.matrix(b.bind)));
    std::string name = b.source < 0 ? b.path.GetString() : rig.joints()[b.source].name;
    if (!used_names.insert(name).second) {
      name += "__usd_binding_" + std::to_string(names.size());
      need(used_names.insert(name).second, "duplicate generated binding joint name");
    }
    names.push_back(name);
    source_indices.push_back(b.source);
    ends.push_back(b.source >= 0 && rig.joints()[b.source].end_site ? 1 : 0);
  }
  auto stage = UsdStage::CreateInMemory();
  TextureFiles images;
  need(bool(stage), "cannot create stage");
  stage->SetInterpolationType(UsdInterpolationTypeLinear);
  UsdGeomSetStageMetersPerUnit(stage, options.meters_per_unit);
  UsdGeomSetStageUpAxis(stage, TfToken(options.up_axis));
  stage->SetTimeCodesPerSecond(options.fps);
  stage->SetFramesPerSecond(options.fps);
  auto root = UsdSkelRoot::Define(stage, SdfPath("/Character"));
  stage->SetDefaultPrim(root.GetPrim());
  root.GetPrim().SetDisplayName(character.name);
  auto skel = UsdSkelSkeleton::Define(stage, SdfPath("/Character/Skeleton"));
  skel.CreateJointsAttr().Set(joints);
  skel.CreateRestTransformsAttr().Set(rests);
  skel.CreateBindTransformsAttr().Set(binds);
  custom(skel.GetPrim(), "anima:jointNames", SdfValueTypeNames->StringArray, names);
  custom(skel.GetPrim(), "anima:sourceJointIndices", SdfValueTypeNames->IntArray, source_indices);
  if (character.source_node_names.size() == rig.size()) {
    VtStringArray source_names(character.source_node_names.begin(),
                               character.source_node_names.end());
    custom(skel.GetPrim(), "anima:sourceNodeNames", SdfValueTypeNames->StringArray, source_names);
  }
  VtTokenArray joint_names;
  for (const auto &name : names)
    joint_names.push_back(TfToken(name));
  skel.CreateJointNamesAttr().Set(joint_names);
  custom(skel.GetPrim(), "anima:endSites", SdfValueTypeNames->IntArray, ends);
  for (std::size_t j = 0; j < bones.size(); ++j)
    if (bones[j].source >= 0) {
      VtStringArray labels;
      for (const auto &label : rig.joints()[bones[j].source].labels)
        labels.push_back(label);
      custom(skel.GetPrim(), ("anima:labels:j" + std::to_string(j)).c_str(),
             SdfValueTypeNames->StringArray, labels);
    }
  for (std::size_t k = 0; k < character.meshes.size(); ++k) {
    const auto &m = character.meshes[k];
    const auto &b = bindings[k];
    const auto n = std::size_t(m.positions.rows());
    w.budget(n, 3 + 3 + 4 + 2 + 4);
    w.budget(n, b.joints.size());
    w.budget(n, b.joints.size());
    w.budget(std::size_t(m.triangles.size()));
    const SdfPath path("/Character/Mesh_" + std::to_string(k));
    auto mesh = UsdGeomMesh::Define(stage, path);
    custom(mesh.GetPrim(), "anima:meshOwner", SdfValueTypeNames->Int, m.mesh_node);
    mesh.GetPrim().SetDisplayName(m.name);
    mesh.CreateSubdivisionSchemeAttr().Set(TfToken("none"));
    VtVec3fArray points;
    for (std::size_t v = 0; v < n; ++v)
      points.push_back(w.vector(m.positions.row(v).template cast<double>()));
    mesh.CreatePointsAttr().Set(points);
    VtIntArray counts(m.triangles.rows(), 3), indices;
    for (Eigen::Index f = 0; f < m.triangles.rows(); ++f)
      for (int j = 0; j < 3; ++j)
        indices.push_back(m.triangles(f, j));
    mesh.CreateFaceVertexCountsAttr().Set(counts);
    mesh.CreateFaceVertexIndicesAttr().Set(indices);
    if (m.normals.size()) {
      VtVec3fArray normals;
      for (std::size_t v = 0; v < n; ++v)
        normals.push_back(w.vector(m.normals.row(v).template cast<double>(), false));
      mesh.CreateNormalsAttr().Set(normals);
      mesh.SetNormalsInterpolation(UsdGeomTokens->vertex);
    }
    auto primvars = UsdGeomPrimvarsAPI(mesh);
    if (m.texcoords.size()) {
      VtVec2fArray uv;
      for (std::size_t v = 0; v < n; ++v)
        uv.push_back(GfVec2f(w.scalar(m.texcoords(v, 0)), w.scalar(m.texcoords(v, 1))));
      primvars
          .CreatePrimvar(TfToken("st"), SdfValueTypeNames->TexCoord2fArray, UsdGeomTokens->vertex)
          .Set(uv);
    }
    if (m.colors.size()) {
      w.report.warnings.push_back(
          "Mesh " + m.name +
          ": vertex colors are retained as displayColor/displayOpacity primvars; the exported "
          "PreviewSurface network does not multiply them into its material.");
      VtVec3fArray colors;
      VtFloatArray alpha;
      for (std::size_t v = 0; v < n; ++v) {
        colors.push_back(
            GfVec3f(w.scalar(m.colors(v, 0)), w.scalar(m.colors(v, 1)), w.scalar(m.colors(v, 2))));
        alpha.push_back(w.scalar(m.colors(v, 3)));
      }
      mesh.CreateDisplayColorPrimvar(UsdGeomTokens->vertex).Set(colors);
      mesh.CreateDisplayOpacityPrimvar(UsdGeomTokens->vertex).Set(alpha);
    }
    if (m.tangents.size()) {
      VtVec4fArray tangents;
      for (std::size_t v = 0; v < n; ++v) {
        const GfVec3f t =
            w.vector(m.tangents.row(v).template head<3>().template cast<double>(), false);
        tangents.push_back(GfVec4f(t[0], t[1], t[2], w.scalar(m.tangents(v, 3))));
      }
      primvars
          .CreatePrimvar(TfToken("tangents"), SdfValueTypeNames->Float4Array, UsdGeomTokens->vertex)
          .Set(tangents);
    }
    auto api = UsdSkelBindingAPI::Apply(mesh.GetPrim());
    api.CreateSkeletonRel().SetTargets({skel.GetPath()});
    api.CreateSkinningMethodAttr().Set(TfToken("classicLinear"));
    api.CreateGeomBindTransformAttr().Set(GfMatrix4d(1));
    VtTokenArray palette;
    for (int j : b.joints)
      palette.push_back(joints[j]);
    api.CreateJointsAttr().Set(palette);
    VtIntArray ji;
    VtFloatArray jw;
    for (std::size_t v = 0; v < n; ++v)
      for (std::size_t j = 0; j < b.joints.size(); ++j) {
        ji.push_back(int(j));
        jw.push_back(m.joint_nodes.empty() ? 1.f : w.scalar(m.weights(v, j)));
      }
    api.CreateJointIndicesPrimvar(false, int(b.joints.size())).Set(ji);
    api.CreateJointWeightsPrimvar(false, int(b.joints.size())).Set(jw);
    VtTokenArray morph_names;
    SdfPathVector morph_paths;
    for (std::size_t j = 0; j < m.morph_targets.size(); ++j) {
      const auto &target = m.morph_targets[j];
      w.budget(n, 6);
      auto shape =
          UsdSkelBlendShape::Define(stage, path.AppendChild(TfToken("Shape_" + std::to_string(j))));
      VtVec3fArray offsets;
      for (std::size_t v = 0; v < n; ++v)
        offsets.push_back(target.positions.size()
                              ? w.vector(target.positions.row(v).template cast<double>())
                              : GfVec3f(0));
      shape.CreateOffsetsAttr().Set(offsets);
      if (target.normals.size()) {
        VtVec3fArray normal;
        for (std::size_t v = 0; v < n; ++v)
          normal.push_back(w.vector(target.normals.row(v).template cast<double>(), false));
        shape.CreateNormalOffsetsAttr().Set(normal);
      }
      if (target.tangents.size())
        w.report.warnings.push_back("Mesh " + m.name +
                                    ": USD blend shapes do not carry tangent deltas.");
      morph_names.push_back(TfToken(b.morph_names[j]));
      morph_paths.push_back(shape.GetPath());
    }
    if (!morph_paths.empty()) {
      api.CreateBlendShapesAttr().Set(morph_names);
      api.CreateBlendShapeTargetsRel().SetTargets(morph_paths);
    }
    material(w, stage, SdfPath("/Character/Material_" + std::to_string(k)), m.material, mesh,
             images, k);
  }
  const std::size_t clips = std::max(std::size_t(1), character.clips.size());
  auto root_binding = UsdSkelBindingAPI::Apply(root.GetPrim());
  auto variants = root.GetPrim().GetVariantSets().AddVariantSet("animation");
  auto takes = skel.GetPrim().CreateRelationship(TfToken("anima:animations"), true);
  double overall_begin = 0, overall_end = 0;
  for (std::size_t c = 0; c < clips; ++c) {
    const MotionClipT<S> *clip = character.clips.empty() ? nullptr : &character.clips[c];
    auto anim =
        UsdSkelAnimation::Define(stage, SdfPath("/Character/Animation_" + std::to_string(c)));
    takes.AddTarget(anim.GetPath(), UsdListPositionBackOfAppendList);
    anim.CreateJointsAttr().Set(joints);
    if (!all_morphs.empty())
      anim.CreateBlendShapesAttr().Set(all_morphs);
    auto budget_pose = [&]() {
      w.budget(bones.size(), 10);
      w.budget(all_morphs.size());
    };
    auto write_pose = [&](const PoseT<S> &pose, UsdTimeCode time) {
      VtVec3fArray t;
      VtQuatfArray r;
      VtVec3hArray s;
      components(w, pose, bones, t, r, s);
      anim.CreateTranslationsAttr().Set(t, time);
      anim.CreateRotationsAttr().Set(r, time);
      anim.CreateScalesAttr().Set(s, time);
      VtFloatArray weights;
      for (const auto &m : character.meshes) {
        const auto it = pose.morph_weights.find(m.mesh_node);
        for (std::size_t j = 0; j < m.morph_targets.size(); ++j)
          weights.push_back(w.scalar(it != pose.morph_weights.end() ? it->second.at(j)
                                     : m.morph_defaults.empty()     ? S(0)
                                                                    : m.morph_defaults[j]));
      }
      if (!weights.empty())
        anim.CreateBlendShapeWeightsAttr().Set(weights, time);
    };
    auto default_pose = rest;
    if (clip)
      default_pose.morph_weights = clip->morph_defaults;
    budget_pose();
    write_pose(default_pose, UsdTimeCode::Default());
    const double begin = clip ? clip->start : 0, end = clip ? clip->end : 0;
    need(std::isfinite(begin * options.fps) && std::isfinite(end * options.fps),
         "clip bounds exceed finite USD time-code range");
    if (c == 0) {
      overall_begin = begin;
      overall_end = end;
    } else {
      overall_begin = std::min(overall_begin, begin);
      overall_end = std::max(overall_end, end);
    }
    custom(anim.GetPrim(), "anima:clipStart", SdfValueTypeNames->Double, begin);
    custom(anim.GetPrim(), "anima:clipEnd", SdfValueTypeNames->Double, end);
    custom(anim.GetPrim(), "anima:clipName", SdfValueTypeNames->String,
           clip ? clip->name : std::string("Rest"));
    if (clip) {
      if (auto at = character.clip_contact_annotations.find(c);
          at != character.clip_contact_annotations.end())
        custom(anim.GetPrim(), "anima:contacts", SdfValueTypeNames->String, at->second);
      w.budget(clip->events.size(), 3);
      VtStringArray event_names;
      VtDoubleArray event_begin, event_end;
      for (const auto &event : clip->events) {
        event_names.push_back(event.name);
        event_begin.push_back(event.begin);
        event_end.push_back(event.end);
      }
      custom(anim.GetPrim(), "anima:eventNames", SdfValueTypeNames->StringArray, event_names);
      custom(anim.GetPrim(), "anima:eventBegin", SdfValueTypeNames->DoubleArray, event_begin);
      custom(anim.GetPrim(), "anima:eventEnd", SdfValueTypeNames->DoubleArray, event_end);
      const double intervals = std::ceil((end - begin) * options.fps);
      need(std::isfinite(intervals) && intervals >= 0 && intervals < double(options.max_values),
           "animation exceeds sample budget");
      std::set<double> times;
      // Reserve each unique sample's scalar budget before allocating its key.
      // This also bounds source-key insertion before any pose sampling occurs.
      auto add_time = [&](double time) {
        if (times.find(time) != times.end())
          return;
        need(std::isfinite(time) && std::isfinite(time * options.fps),
             "sample exceeds finite USD time-code range");
        w.budget(1);
        budget_pose();
        times.insert(time);
      };
      add_time(begin);
      add_time(end);
      for (std::size_t f = 0; f <= std::size_t(intervals); ++f)
        add_time(std::min(end, begin + f / options.fps));
      bool converted = false;
      for (const auto &channel : clip->channels) {
        converted = converted || channel.interpolation != Interpolation::Linear;
        for (double time : channel.times)
          if (time >= begin && time <= end) {
            add_time(time);
            if (channel.interpolation == Interpolation::Step && time > begin)
              add_time(std::max(begin, time - std::max(1e-9, 1e-7 / options.fps)));
          }
      }
      for (double time : times) {
        write_pose(sample(*clip, time), UsdTimeCode(time * options.fps));
        ++w.report.sampled_frames;
      }
      if (converted)
        w.report.warnings.push_back("Clip " + clip->name +
                                    ": step/cubic channels sampled into standard linear USD TRS "
                                    "arrays; between-sample evaluation is approximate.");
    }
    const std::string variant = "clip_" + std::to_string(c);
    variants.AddVariant(variant);
    variants.SetVariantSelection(variant);
    {
      UsdEditContext edit(variants.GetVariantEditContext());
      root_binding.CreateAnimationSourceRel().SetTargets({anim.GetPath()});
    }
  }
  variants.SetVariantSelection("clip_0");
  stage->SetStartTimeCode(overall_begin * options.fps);
  stage->SetEndTimeCode(overall_end * options.fps);
  detail::StagedOutput output(file);
  images.prepare(output.destination());
  need(stage->GetRootLayer()->Export(output.path().string()), "cannot save stage");
  w.report.bytes = std::filesystem::file_size(output.path());
  w.report.warnings.push_back(
      "USD stores translations/quaternions as float and animated scales as half precision; "
      "sampling preserves evaluated poses within that precision at written times.");
  output.commit();
  images.published();
  return std::move(w.report);
}
namespace {
struct UnrepresentableTake : std::domain_error {
  using std::domain_error::domain_error;
};
struct TakeEdit {
  SdfPath path;
  UsdStageRefPtr source, edits;
  SdfLayerRefPtr session;
  UsdSkelAnimation original, selected;
  explicit TakeEdit(const std::filesystem::path &file, const std::string &prim) : path(prim) {
    need(!prim.empty() && path.IsAbsoluteRootOrPrimPath() && !path.IsAbsoluteRootPath(),
         "a USD stage and animation path are required");
    source = UsdStage::Open(file.string());
    need(bool(source), "cannot open source stage");
    original = UsdSkelAnimation(source->GetPrimAtPath(path));
    need(bool(original), "missing selected animation");
    session = SdfLayer::CreateAnonymous("animation-edits.usda");
    session->SetTimeCodesPerSecond(source->GetTimeCodesPerSecond());
    session->SetFramesPerSecond(source->GetFramesPerSecond());
    edits = UsdStage::Open(source->GetRootLayer(), session);
    edits->SetEditTarget(session);
    selected = UsdSkelAnimation(edits->GetPrimAtPath(path));
    need(bool(selected) && !selected.GetPrim().IsInstanceProxy(),
         "selected animation is an instance proxy");
  }
  void publish(const std::filesystem::path &file, const MotionClip &result,
               const std::string &contacts, const std::string &skeleton = {}, double fps = 60) {
    auto dst = selected.GetPrim();
    custom(dst, "anima:clipStart", SdfValueTypeNames->Double, result.start);
    custom(dst, "anima:clipEnd", SdfValueTypeNames->Double, result.end);
    VtStringArray names;
    VtDoubleArray begin, end;
    for (const auto &e : result.events) {
      names.push_back(e.name);
      begin.push_back(e.begin);
      end.push_back(e.end);
    }
    custom(dst, "anima:eventNames", SdfValueTypeNames->StringArray, names);
    custom(dst, "anima:eventBegin", SdfValueTypeNames->DoubleArray, begin);
    custom(dst, "anima:eventEnd", SdfValueTypeNames->DoubleArray, end);
    if (contacts.empty())
      dst.CreateAttribute(TfToken("anima:contacts"), SdfValueTypeNames->String, true).Block();
    else
      custom(dst, "anima:contacts", SdfValueTypeNames->String, contacts);

    UsdOptions readback;
    readback.animation_paths = {path.GetString()};
    readback.skeleton_path = skeleton;
    readback.fps = fps;
    std::set<double> checks{result.start, result.end};
    for (const auto &ch : result.channels)
      checks.insert(ch.times.begin(), ch.times.end());
    const auto output_character = detail::read_composed_usd(file, readback, edits, checks);
    const auto &written = output_character.clips.at(0);
    need(compatible(*written.skeleton, *result.skeleton),
         "reopening the edited take changed the rig");
    const auto near = [](double a, double b, double epsilon) {
      return std::abs(a - b) <= epsilon * std::max({1., std::abs(a), std::abs(b)});
    };
    need(near(written.start, result.start, 1e-12) && near(written.end, result.end, 1e-12) &&
             written.events.size() == result.events.size(),
         "take bounds or markers changed on readback");
    for (size_t k = 0; k < result.events.size(); ++k) {
      const auto &a = written.events[k], &b = result.events[k];
      need(a.name == b.name && near(a.begin, b.begin, 1e-12) && near(a.end, b.end, 1e-12),
           "event changed on readback");
    }
    // Check every requested key, including placement, unskinned meshes and blend weights.
    // Those can be driven by scene properties shared across takes in foreign stages.
    auto require_pose = [](bool ok, const std::string &reason) {
      if (!ok)
        throw UnrepresentableTake("USD export: " + reason);
    };
    for (double t : checks) {
      const auto actual = detail::sample_validated(written, t),
                 expected = detail::sample_validated(result, t);
      for (size_t j = 0; j < actual.local.size(); ++j) {
        const auto &a = actual.local[j], &b = expected.local[j];
        for (int axis = 0; axis < 3; ++axis)
          require_pose(near(a.translation[axis], b.translation[axis], 2e-6) &&
                           near(a.scale[axis], b.scale[axis], 5e-4),
                       "source stage cannot represent the edit to " +
                           result.skeleton->joints()[j].name);
        const auto dq = std::min((a.rotation.coeffs() - b.rotation.coeffs()).norm(),
                                 (a.rotation.coeffs() + b.rotation.coeffs()).norm());
        require_pose(dq < 3e-6, "joint orientation changed on readback: " +
                                    result.skeleton->joints()[j].name + " at " + std::to_string(t) +
                                    " seconds (quaternion difference " + std::to_string(dq) + ")");
      }
      require_pose(actual.morph_weights.size() == expected.morph_weights.size(),
                   "blend shape owners changed");
      for (const auto &[j, values] : expected.morph_weights) {
        const auto &stored = actual.morph_weights.at(j);
        require_pose(stored.size() == values.size(), "blend shape count changed");
        for (size_t i = 0; i < values.size(); ++i)
          require_pose(near(stored[i], values[i], 1e-5), "blend weight changed on readback");
      }
    }
    auto copy = SdfLayer::CreateAnonymous("edited-stage.usda");
    copy->TransferContent(source->GetRootLayer());
    auto owner = SdfCreatePrimInLayer(copy, path);
    need(bool(owner), "cannot author the selected animation");
    const auto changed = session->GetPrimAtPath(path);
    need(bool(changed), "empty USD animation edit");
    for (const auto &prop : changed->GetAttributes()) {
      const auto prop_path = prop->GetPath();
      auto dest = copy->GetAttributeAtPath(prop_path);
      if (!dest)
        dest = SdfAttributeSpec::New(owner, prop->GetName(), prop->GetTypeName(),
                                     prop->GetVariability(), prop->IsCustom());
      need(bool(dest), "cannot create selected animation channel");
      for (const auto &field : {SdfFieldKeys->TimeSamples, SdfFieldKeys->Default})
        if (session->HasField(prop_path, field))
          copy->SetField(prop_path, field, session->GetField(prop_path, field));
    }
    detail::StagedOutput output(file);
    if (detail::file_extension(file) == ".usdz") {
      auto package = SdfZipFile::Open(file.string());
      need(bool(package) && package.begin() != package.end(), "empty USDZ");
      auto writer = SdfZipFileWriter::CreateNew(output.path().string());
      need(bool(writer), "cannot stage USDZ");
      detail::ScratchDirectory members(output.path().parent_path());
      std::set<std::string> names;
      std::size_t i = 0;
      for (auto it = package.begin(); it != package.end(); ++it, ++i) {
        const std::filesystem::path name(*it);
        need(!name.empty() && !name.has_root_path() && name.lexically_normal() == name &&
                 std::find(name.begin(), name.end(), std::filesystem::path("..")) == name.end() &&
                 names.insert(*it).second,
             "invalid USDZ member name");
        auto temp = members.path() / (std::to_string(i) + name.extension().string());
        if (i == 0)
          need(copy->Export(temp.string()), "cannot write edited USDZ root");
        else {
          const auto info = it.GetFileInfo();
          need(!info.encrypted && info.compressionMethod == 0, "unsupported USDZ member encoding");
          detail::write_file(temp, it.GetFile(), info.size);
        }
        need(writer.AddFile(temp.string(), *it) == *it, "cannot retain USDZ member");
      }
      need(writer.Save(), "cannot publish USDZ members");
    } else
      need(copy->Export(output.path().string()), "cannot publish edited layer");
    output.commit();
  }
};
} // namespace
void retime_usd_animation(const std::filesystem::path &file, const std::string &path, double speed,
                          const MotionClip &result, const std::string &contacts) {
  retime_usd_animation(file, path, speed, result, contacts, UsdOptions{});
}
static void retime_source_take(const std::filesystem::path &file, const std::string &path,
                               double speed, const MotionClip &result, const std::string &contacts,
                               const UsdOptions &selection) {
  validate(result);
  need(std::isfinite(speed) && speed > 0, "invalid retime speed");
  TakeEdit edit(file, path);
  const double origin = result.start * edit.source->GetTimeCodesPerSecond();
  for (const auto &attr :
       {edit.original.GetTranslationsAttr(), edit.original.GetRotationsAttr(),
        edit.original.GetScalesAttr(), edit.original.GetBlendShapeWeightsAttr()}) {
    std::vector<double> times;
    need(attr.GetTimeSamples(&times), "cannot read source sample times");
    auto dst = edit.selected.GetPrim().GetAttribute(attr.GetName());
    double previous = -std::numeric_limits<double>::infinity();
    for (double t : times) {
      VtValue value;
      const double target = origin + (t - origin) / speed;
      need(std::isfinite(target) && target > previous && attr.Get(&value, UsdTimeCode(t)) &&
               dst.Set(value, UsdTimeCode(target)),
           "retimed sample exceeds USD clock precision");
      previous = target;
    }
  }
  try {
    edit.publish(file, result, contacts, selection.skeleton_path, selection.fps);
  } catch (const UnrepresentableTake &) {
    // Composed transforms can also depend on animated properties outside the
    // selected take. Bake the requested poses and verify them before publication.
    auto options = selection;
    options.animation_paths = {path};
    auto source = load_usd<double>(file, options);
    source.clips.at(0) = result;
    source.clip_contact_annotations.erase(0);
    if (!contacts.empty())
      source.clip_contact_annotations[0] = contacts;
    replace_usd_animation(file, path, source, 0, options.fps, options.skeleton_path);
  }
}
void replace_usd_animation(const std::filesystem::path &file, const std::string &path,
                           const Character &character, std::size_t take, double fps) {
  replace_usd_animation(file, path, character, take, fps, {});
}
static void replace_source_take(const std::filesystem::path &file, const std::string &path,
                                const Character &character, std::size_t take, double fps,
                                const std::string &skeleton_path) {
  validate(character);
  need(std::isfinite(fps) && fps > 0, "invalid bake rate");
  const auto &clip = character.clips.at(take);
  TakeEdit edit(file, path);
  Writer w;
  w.limit = 50000000;
  w.units = UsdGeomGetStageMetersPerUnit(edit.source);
  const auto up = UsdGeomGetStageUpAxis(edit.source);
  need(std::isfinite(w.units) && w.units > 0 && (up == TfToken("Z") || up == TfToken("Y")),
       "invalid source basis");
  if (up == TfToken("Z"))
    w.basis << 1, 0, 0, 0, 0, -1, 0, 1, 0;
  std::map<std::string, int> mapping;
  for (std::size_t j = 0; j < character.source_node_names.size(); ++j)
    mapping.emplace(character.source_node_names[j], int(j));
  UsdSkelSkeleton skeleton;
  for (auto prim : edit.source->Traverse())
    if (prim.IsA<UsdSkelSkeleton>()) {
      if (!skeleton_path.empty()) {
        if (prim.GetPath().GetString() == skeleton_path) {
          skeleton = UsdSkelSkeleton(prim);
          break;
        }
        continue;
      }
      if (!character.source_node_names.empty() &&
          prim.GetPath().GetString() == character.source_node_names.front()) {
        skeleton = UsdSkelSkeleton(prim);
        break;
      }
      if (prim.GetAttribute(TfToken("anima:sourceJointIndices"))) {
        need(!skeleton, "ambiguous source skeleton");
        skeleton = UsdSkelSkeleton(prim);
      }
    }
  need(bool(skeleton), "cannot locate the edited skeleton");
  VtTokenArray order;
  need(skeleton.GetJointsAttr().Get(&order), "missing skeleton joint paths");
  VtIntArray saved;
  const bool native =
      skeleton.GetPrim().GetAttribute(TfToken("anima:sourceJointIndices")).Get(&saved) &&
      saved.size() == order.size() && !mapping.count(skeleton.GetPath().GetString());
  std::vector<Bone> bones;
  std::set<int> represented;
  for (std::size_t j = 0; j < order.size(); ++j) {
    const auto found = mapping.find(order[j].GetString());
    const int source = native ? saved[j] : (found == mapping.end() ? -1 : found->second);
    need(source >= 0 && std::size_t(source) < character.skeleton->size(),
         "unknown source joint path");
    bones.push_back({source, order[j]});
    represented.insert(source);
  }
  // Restore scalar USD blend weights from the imported flattened in-between channels.
  VtTokenArray shapes;
  edit.original.GetBlendShapesAttr().Get(&shapes);
  struct MorphBinding {
    int node;
    VtTokenArray names;
    UsdSkelBlendShapeQuery query;
  };
  std::vector<MorphBinding> bindings;
  for (auto prim : edit.source->Traverse())
    if (prim.IsA<UsdGeomMesh>()) {
      int node = -1;
      if (native)
        prim.GetAttribute(TfToken("anima:meshOwner")).Get(&node);
      else if (auto it = mapping.find(prim.GetPath().GetString()); it != mapping.end())
        node = it->second;
      if (node < 0)
        continue;
      UsdSkelBindingAPI api(prim);
      VtTokenArray names;
      if (api.GetBlendShapesAttr().Get(&names) && !names.empty())
        bindings.push_back({node, names, UsdSkelBlendShapeQuery(api)});
    }
  std::map<TfToken, std::size_t> shape_index;
  for (std::size_t j = 0; j < shapes.size(); ++j)
    shape_index[shapes[j]] = j;
  std::set<double> times{clip.start, clip.end};
  for (const auto &ch : clip.channels) {
    times.insert(ch.times.begin(), ch.times.end());
    if (ch.interpolation == Interpolation::Step)
      for (double t : ch.times)
        if (t > clip.start)
          times.insert(std::max(clip.start, t - std::max(1e-9, 1e-7 / fps)));
  }
  const double intervals = std::ceil((clip.end - clip.start) * fps);
  need(std::isfinite(intervals) &&
           intervals < double(w.limit / (10 * bones.size() + shapes.size() + 1)),
       "animation exceeds USD value budget");
  for (std::size_t k = 1; k < std::size_t(intervals); ++k)
    times.insert(clip.start + k / fps);
  w.budget(times.size(), 10 * bones.size() + shapes.size() + 1);
  need(edit.selected.CreateJointsAttr().Set(order), "cannot write joint order");
  const double rate = edit.source->GetTimeCodesPerSecond();
  for (double t : times) {
    const auto pose = detail::sample_validated(clip, t);
    const UsdTimeCode tc(t * rate);
    VtVec3fArray trans;
    VtQuatfArray rot;
    VtVec3hArray scale;
    components(w, pose, bones, trans, rot, scale);
    need(edit.selected.CreateTranslationsAttr().Set(trans, tc) &&
             edit.selected.CreateRotationsAttr().Set(rot, tc) &&
             edit.selected.CreateScalesAttr().Set(scale, tc),
         "cannot write joint samples");
    VtFloatArray weights(shapes.size(), 0.f);
    if (!shapes.empty())
      edit.original.GetBlendShapeWeightsAttr().Get(&weights, tc);
    need(weights.size() == shapes.size(), "blend shape order mismatch");
    std::map<std::size_t, float> resolved;
    for (const auto &binding : bindings) {
      auto it = pose.morph_weights.find(binding.node);
      if (it == pose.morph_weights.end())
        continue;
      const auto &flat = it->second;
      need(flat.size() == binding.query.GetNumSubShapes(), "blend shape layout changed");
      VtFloatArray local(binding.names.size(), 0.f);
      for (std::size_t k = 0; k < flat.size(); ++k) {
        float knot = 1;
        if (auto in = binding.query.GetInbetween(k))
          need(in.GetWeight(&knot), "invalid in-between knot");
        local[binding.query.GetBlendShapeIndex(k)] += w.scalar(flat[k]) * knot;
      }
      VtFloatArray check;
      need(binding.query.ComputeFlattenedSubShapeWeights(TfMakeSpan(local), &check) &&
               check.size() == flat.size(),
           "invalid in-between samples");
      for (std::size_t k = 0; k < flat.size(); ++k)
        need(std::abs(check[k] - flat[k]) <= 1e-5,
             "edited in-betweens do not fit a scalar USD blend channel");
      for (std::size_t k = 0; k < local.size(); ++k)
        if (auto id = shape_index.find(binding.names[k]); id != shape_index.end()) {
          auto pair = resolved.emplace(id->second, local[k]);
          need(pair.second || std::abs(pair.first->second - local[k]) < 1e-5,
               "shared blend target has conflicting weights");
          weights[id->second] = local[k];
        }
    }
    if (!shapes.empty())
      need(edit.selected.CreateBlendShapeWeightsAttr().Set(weights, tc),
           "cannot write blend weights");
  }
  const auto at = character.clip_contact_annotations.find(take);
  edit.publish(file, clip, at == character.clip_contact_annotations.end() ? "" : at->second,
               skeleton.GetPath().GetString(), fps);
}
void retime_usd_animation(const std::filesystem::path &file, const std::string &path, double speed,
                          const MotionClip &result, const std::string &contacts,
                          const UsdOptions &selection) {
  detail::edit_existing_file(
      file, [&] { retime_source_take(file, path, speed, result, contacts, selection); });
}
void replace_usd_animation(const std::filesystem::path &file, const std::string &path,
                           const Character &character, std::size_t take, double fps,
                           const std::string &skeleton_path) {
  detail::edit_existing_file(
      file, [&] { replace_source_take(file, path, character, take, fps, skeleton_path); });
}
template UsdWriteReport save_usd(const std::filesystem::path &, const CharacterT<float> &,
                                 const UsdWriteOptions &);
template UsdWriteReport save_usd(const std::filesystem::path &, const CharacterT<double> &,
                                 const UsdWriteOptions &);
} // namespace anima
