// SPDX-License-Identifier: MPL-2.0
#include "file_set.h"
#include "file_signature.h"
#include "image_export_detail.h"
#include <anima/obj.h>
#include <cctype>
#include <iomanip>
#include <locale>
#include <sstream>

namespace anima {
namespace fs = std::filesystem;
namespace {
std::string path_token(const std::string &name) {
  // Hex escapes keep material and image paths single tokens without losing uniqueness.
  std::ostringstream token;
  token.imbue(std::locale::classic());
  for (unsigned char c : name) {
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-')
      token << char(c);
    else
      token << '_' << std::hex << std::setw(2) << std::setfill('0') << int(c);
  }
  return token.str();
}
} // namespace
template <class S>
ObjExportReport save_obj(const fs::path &path, const CharacterT<S> &character, const PoseT<S> &pose,
                         const std::set<fs::path> &protected_sources) {
  validate(character);
  validate(pose);
  if (character.meshes.empty() || !compatible(*character.skeleton, *pose.skeleton))
    throw std::invalid_argument("OBJ snapshot needs mesh geometry and a matching pose");
  if (path.filename().empty())
    throw std::invalid_argument("Missing OBJ filename");
  const auto stem = path_token(path.stem().u8string());
  detail::OutputSet files;
  ObjExportReport report;
  detail::protect_inputs(protected_sources, path);
  detail::ScratchDirectory resource_data(path.parent_path());
  std::map<fs::path, fs::path> resources;
  std::set<fs::path> new_files;
  // Other scenes may use an existing side file. Reuse identical bytes or choose a free name.
  auto resource = [&](const fs::path &name, const void *bytes, std::size_t size) {
    const auto saved = resource_data.path() / name;
    detail::write_file(saved, bytes, size);
    for (std::size_t version = 0;; ++version) {
      const auto choice = version == 0
                              ? name
                              : fs::path(name.stem().string() + "-" + std::to_string(version) +
                                         name.extension().string());
      const auto dest = path.parent_path() / choice;
      detail::protect_inputs(protected_sources, dest);
      const auto status = fs::symlink_status(dest);
      if (fs::exists(status)) {
        if (!fs::is_regular_file(status) || !detail::same_file_bytes(saved, dest))
          continue;
      } else {
        fs::copy_file(saved, files.add(dest));
        new_files.insert(dest);
      }
      resources.emplace(dest, saved);
      return choice.string();
    }
  };
  std::ostringstream mat;
  mat.exceptions(std::ios::failbit | std::ios::badbit);
  mat.imbue(std::locale::classic());
  mat << std::setprecision(std::numeric_limits<double>::max_digits10);
  for (std::size_t i = 0; i < character.meshes.size(); ++i) {
    const auto &m = character.meshes[i];
    const auto &material = m.material;
    if (material.normal_image || material.metallic_roughness_image)
      report.warnings.push_back(
          m.name +
          ": this OBJ/MTL writer exports base-color textures and scalar material factors.");
    const auto id = "material-" + std::to_string(i);
    mat << "newmtl " << id << "\nKd " << material.base_color.x() << ' ' << material.base_color.y()
        << ' ' << material.base_color.z() << "\nd " << material.base_color.w() << "\nPr "
        << material.roughness << "\nPm " << material.metallic << '\n';
    if (material.base_color_image) {
      const auto image = stem + "-color-" + std::to_string(i) + ".png";
      const auto bytes = detail::material_png(*material.base_color_image);
      mat << "map_Kd " << resource(image, bytes.data(), bytes.size()) << '\n';
      report.textures++;
    }
  }
  const auto materials = mat.str();
  const auto mtl = resource(stem + ".mtl", materials.data(), materials.size());
  std::ofstream obj(files.add(path));
  obj.exceptions(std::ios::failbit | std::ios::badbit);
  obj.imbue(std::locale::classic());
  obj << std::setprecision(std::numeric_limits<S>::max_digits10) << "mtllib " << mtl << '\n';
  std::size_t positions = 1, texcoords = 1, normals = 1;
  for (std::size_t i = 0; i < character.meshes.size(); ++i) {
    const auto &m = character.meshes[i];
    const auto &material = m.material;
    const auto deformed = deform_mesh(m, pose);
    const auto id = "material-" + std::to_string(i);
    obj << "o " << path_token(m.name.empty() ? "mesh-" + std::to_string(i) : m.name) << "\nusemtl "
        << id << '\n';
    for (Eigen::Index v = 0; v < deformed.positions.rows(); ++v) {
      obj << "v "
          << deformed.positions.row(v).format(
                 Eigen::IOFormat(Eigen::StreamPrecision, Eigen::DontAlignCols, " "));
      if (m.colors.size())
        obj << ' '
            << m.colors.row(v).template head<3>().format(
                   Eigen::IOFormat(Eigen::StreamPrecision, Eigen::DontAlignCols, " "));
      obj << '\n';
    }
    for (Eigen::Index v = 0; v < m.texcoords.rows(); ++v)
      obj << "vt " << m.texcoords(v, 0) << ' '
          << (material.base_color_image ? 1 - m.texcoords(v, 1) : m.texcoords(v, 1)) << '\n';
    for (Eigen::Index v = 0; v < deformed.normals.rows(); ++v)
      obj << "vn "
          << deformed.normals.row(v).format(
                 Eigen::IOFormat(Eigen::StreamPrecision, Eigen::DontAlignCols, " "))
          << '\n';
    for (Eigen::Index f = 0; f < m.triangles.rows(); ++f) {
      obj << "f";
      for (int k = 0; k < 3; ++k) {
        const auto v = std::size_t(m.triangles(f, k));
        obj << ' ' << positions + v;
        if (m.texcoords.size() || deformed.normals.size()) {
          obj << '/';
          if (m.texcoords.size())
            obj << texcoords + v;
          if (deformed.normals.size())
            obj << '/' << normals + v;
        }
      }
      obj << '\n';
    }
    report.triangles += m.triangles.rows();
    ++report.meshes;
    positions += deformed.positions.rows();
    texcoords += m.texcoords.rows();
    normals += deformed.normals.rows();
  }
  obj.close();
  auto lock = path;
  lock += ".libanima-lock";
  files.commit(lock, [&] {
    detail::protect_inputs(protected_sources, path);
    for (const auto &[dest, saved] : resources) {
      detail::protect_inputs(protected_sources, dest);
      const auto status = fs::symlink_status(dest);
      if (new_files.count(dest)
              ? fs::exists(status)
              : !fs::is_regular_file(status) || !detail::same_file_bytes(dest, saved))
        throw std::runtime_error("OBJ resource changed during export: " + dest.string());
    }
  });
  return report;
}
template <class S>
ObjExportReport save_obj(const fs::path &path, const CharacterT<S> &character,
                         const PoseT<S> &pose) {
  return save_obj(path, character, pose, {});
}
template ObjExportReport save_obj(const fs::path &, const CharacterT<float> &, const PoseT<float> &,
                                  const std::set<fs::path> &);
template ObjExportReport save_obj(const fs::path &, const CharacterT<double> &,
                                  const PoseT<double> &, const std::set<fs::path> &);
template ObjExportReport save_obj(const fs::path &, const CharacterT<float> &,
                                  const PoseT<float> &);
template ObjExportReport save_obj(const fs::path &, const CharacterT<double> &,
                                  const PoseT<double> &);
} // namespace anima
