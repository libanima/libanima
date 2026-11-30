// SPDX-License-Identifier: MPL-2.0
#include <algorithm>
#include <anima/asset_browser.h>
#include <cctype>
#include <set>
namespace anima {
namespace {
std::string lower(std::string s) {
  for (auto &c : s)
    c = char(std::tolower(static_cast<unsigned char>(c)));
  return s;
}
} // namespace
AssetScan scan_animation_assets(const std::filesystem::path &root, const AssetScanOptions &o) {
  if (o.max_files == 0 || o.max_depth < 0 || o.max_depth > 128)
    throw std::invalid_argument("Invalid asset scan limits");
  if (!std::filesystem::is_directory(root))
    throw std::invalid_argument("Asset scan root must be a directory");
  std::set<std::string> extensions;
  for (auto e : o.extensions) {
    if (e.empty() || e.front() != '.')
      throw std::invalid_argument("Asset extensions must begin with a dot");
    extensions.insert(lower(e));
  }
  AssetScan out;
  std::vector<std::pair<std::filesystem::path, int>> pending{{std::filesystem::absolute(root), 0}};
  auto issue = [&](const std::string &message) {
    out.complete = false;
    out.warnings.push_back(message);
  };
  while (!pending.empty()) {
    auto [directory, depth] = pending.back();
    pending.pop_back();
    std::error_code error;
    std::filesystem::directory_iterator it(directory, error), end;
    if (error) {
      issue(directory.string() + ": " + error.message());
      continue;
    }
    std::vector<std::filesystem::directory_entry> entries;
    while (it != end) {
      entries.push_back(*it);
      it.increment(error);
      if (error) {
        issue(directory.string() + ": " + error.message());
        break;
      }
    }
    std::sort(entries.begin(), entries.end(),
              [](const auto &a, const auto &b) { return a.path() < b.path(); });
    for (const auto &entry : entries) {
      auto status = entry.symlink_status(error);
      if (error) {
        issue(entry.path().string() + ": " + error.message());
        error.clear();
        continue;
      }
      if (std::filesystem::is_directory(status) && o.recursive) {
        if (depth < o.max_depth)
          pending.push_back({entry.path(), depth + 1});
        else
          issue("Depth limit at " + entry.path().string());
      } else if (std::filesystem::is_regular_file(status) &&
                 extensions.count(lower(entry.path().extension().string()))) {
        if (out.entries.size() >= o.max_files) {
          issue("Asset file limit reached");
          pending.clear();
          break;
        }
        auto bytes = entry.file_size(error);
        if (error) {
          issue(entry.path().string() + ": " + error.message());
          error.clear();
          continue;
        }
        out.entries.push_back({entry.path(), bytes});
      }
    }
  }
  std::sort(out.entries.begin(), out.entries.end(),
            [](const auto &a, const auto &b) { return a.path < b.path; });
  return out;
}
std::vector<AssetEntry> filter_assets(const AssetScan &scan, const std::string &query) {
  std::vector<AssetEntry> out;
  auto needle = lower(query);
  for (const auto &e : scan.entries)
    if (lower(e.path.generic_string()).find(needle) != std::string::npos)
      out.push_back(e);
  return out;
}
template <class S>
std::vector<MeshDiagnostics> inspect_meshes(const CharacterT<S> &character, const PoseT<S> &pose) {
  validate(character);
  validate(pose);
  if (!compatible(*character.skeleton, *pose.skeleton))
    throw std::invalid_argument("Mesh inspection pose mismatch");
  std::vector<MeshDiagnostics> out;
  for (std::size_t k = 0; k < character.meshes.size(); ++k) {
    const auto &m = character.meshes[k];
    MeshDiagnostics d;
    d.name = m.name;
    d.vertices = m.positions.rows();
    d.triangles = m.triangles.rows();
    d.skin_joints = m.joint_nodes.size();
    d.morph_targets = m.morph_targets.size();
    d.normals = m.normals.size() > 0;
    d.texcoords = m.texcoords.size() > 0;
    d.texture = bool(m.material.base_color_image);
    d.topology = collision_surface(character, pose, {k}).topology();
    if (!m.joint_nodes.empty()) {
      for (Eigen::Index row = 0; row < m.weights.rows(); ++row) {
        std::size_t n = 0;
        for (Eigen::Index col = 0; col < m.weights.cols(); ++col)
          if (m.weights(row, col) > 0)
            ++n;
        d.max_influences = std::max(d.max_influences, n);
        d.max_weight_sum_error =
            std::max(d.max_weight_sum_error, std::abs(double(m.weights.row(row).sum()) - 1));
      }
      for (Eigen::Index col = 0; col < m.weights.cols(); ++col)
        if (m.weights.rows() == 0 || m.weights.col(col).maxCoeff() == 0)
          ++d.unused_skin_joints;
    }
    out.push_back(d);
  }
  return out;
}
template std::vector<MeshDiagnostics> inspect_meshes(const CharacterT<float> &,
                                                     const PoseT<float> &);
template std::vector<MeshDiagnostics> inspect_meshes(const CharacterT<double> &,
                                                     const PoseT<double> &);
} // namespace anima
