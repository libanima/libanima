// SPDX-License-Identifier: MPL-2.0
#include <anima/motion_input_io.h>
#include <set>
namespace anima {
namespace {
void fields(const Json &j, std::initializer_list<const char *> allowed) {
  if (!j.is_object())
    throw std::invalid_argument("Expected a motion input object");
  for (auto it = j.begin(); it != j.end(); ++it) {
    bool found = false;
    for (auto k : allowed)
      found |= it.key() == k;
    if (!found)
      throw std::invalid_argument("Unknown motion input field: " + it.key());
  }
}
struct Input {
  Json document;
  std::filesystem::path base;
  std::shared_ptr<const Skeleton> rig;
  JointTrackLayout layout;
  ArrayReadOptions options;
  std::map<std::filesystem::path, std::map<std::string, NumericArray>> archives;
  Input(const std::filesystem::path &p, const ArrayReadOptions &o)
      : base(p.parent_path()), options(o) {
    document = read_json(p, o);
    const auto &j = document;
    fields(j, {"format", "version", "kind", "skeleton", "joints", "start", "interval", "unit_scale",
               "basis", "quaternion_order", "rotation_space", "rotations", "local_translations",
               "local_scales", "positions", "confidence", "allow_reference_joints"});
    if (j.at("format") != "libanima.motion-input" || !j.at("version").is_number_integer() ||
        j.at("version") != 1)
      throw std::invalid_argument("Unsupported motion input format/version");
    rig = decode_skeleton(j.at("skeleton"));
    layout.joints = j.at("joints").get<std::vector<std::string>>();
    layout.start = j.at("start").get<double>();
    layout.interval = j.at("interval").get<double>();
    layout.unit_scale = j.at("unit_scale").get<double>();
    const auto &b = j.at("basis");
    if (!b.is_array() || b.size() != 9)
      throw std::invalid_argument("basis needs nine row-major values");
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < 3; ++c)
        layout.basis(r, c) = b.at(3 * r + c).get<double>();
  }
  std::filesystem::path path(const Json &d) const {
    fields(d, {"path", "key", "columns"});
    const auto s = d.at("path").get<std::string>();
    if (s.empty())
      throw std::invalid_argument("Empty motion array path");
    return (base / s).lexically_normal();
  }
  Matrix<double> array(const char *name, std::size_t channels) {
    const auto &d = document.at(name);
    const auto p = path(d);
    auto ext = p.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return char(std::tolower(c)); });
    if (ext == ".csv") {
      if (d.contains("key"))
        throw std::invalid_argument("CSV inputs use columns, not an NPZ key");
      auto columns = d.at("columns").get<std::vector<std::string>>();
      if (columns.size() != layout.joints.size() * channels)
        throw std::invalid_argument("CSV column count does not match joint layout");
      auto table = read_csv(p, options);
      Matrix<double> out(table.values.rows(), columns.size());
      std::set<std::string> used;
      for (std::size_t i = 0; i < columns.size(); ++i) {
        auto it = std::find(table.columns.begin(), table.columns.end(), columns[i]);
        if (it == table.columns.end() || !used.insert(columns[i]).second)
          throw std::invalid_argument("Unknown or repeated CSV column: " + columns[i]);
        out.col(i) = table.values.col(it - table.columns.begin());
      }
      return out;
    }
    if (d.contains("columns"))
      throw std::invalid_argument("Numeric array inputs do not use CSV columns");
    NumericArray a;
    if (ext == ".npy") {
      if (d.contains("key"))
        throw std::invalid_argument("NPY inputs do not use an archive key");
      a = read_npy(p, options);
    } else if (ext == ".npz") {
      const auto key = d.at("key").get<std::string>();
      if (!archives.count(p))
        archives[p] = read_npz(p, options);
      auto it = archives.at(p).find(key);
      if (it == archives.at(p).end())
        throw std::invalid_argument("Missing NPZ array: " + key);
      a = it->second;
    } else
      throw std::invalid_argument("Expected NPY, NPZ, or CSV motion array");
    const auto joints = layout.joints.size();
    if (a.shape.size() == 3 && channels > 1 && a.shape[1] == joints && a.shape[2] == channels)
      a.shape = {a.shape[0], joints * channels};
    if (a.shape.size() != 2 || a.shape[1] != joints * channels)
      throw std::invalid_argument("Motion array shape does not match joint layout");
    if (a.type == ArrayType::Float64)
      return array_matrix<double>(a);
    if (a.type == ArrayType::Float32)
      return array_matrix<float>(a).cast<double>();
    throw std::invalid_argument("Motion arrays require float32 or float64 values");
  }
  void kind(const char *expected) const {
    if (document.at("kind") != expected)
      throw std::invalid_argument("Wrong motion input kind");
    const bool rotations = std::string(expected) == "rotations";
    for (const char *k : {"positions", "confidence"})
      if (rotations && document.contains(k))
        throw std::invalid_argument("Position fields in rotation input");
    for (const char *k : {"rotations", "local_translations", "local_scales", "quaternion_order",
                          "rotation_space", "allow_reference_joints"})
      if (!rotations && document.contains(k))
        throw std::invalid_argument("Rotation fields in position input");
  }
};
} // namespace
SampledMotion read_rotation_tracks(const std::filesystem::path &p, const ArrayReadOptions &o) {
  Input in(p, o);
  in.kind("rotations");
  auto order = in.document.at("quaternion_order").get<std::string>();
  auto space = in.document.at("rotation_space").get<std::string>();
  if ((order != "wxyz" && order != "xyzw") || (space != "local" && space != "world"))
    throw std::invalid_argument("Invalid quaternion order or rotation space");
  const auto rotations = in.array("rotations", 4);
  Matrix<double> translations, scales;
  if (in.document.contains("local_translations"))
    translations = in.array("local_translations", 3);
  if (in.document.contains("local_scales"))
    scales = in.array("local_scales", 3);
  if (in.document.contains("allow_reference_joints") &&
      !in.document.at("allow_reference_joints").is_boolean())
    throw std::invalid_argument("allow_reference_joints must be boolean");
  return motion_from_rotations(
      in.rig, rotations, in.layout, order == "wxyz" ? QuaternionOrder::WXYZ : QuaternionOrder::XYZW,
      space == "local" ? RotationSpace::Local : RotationSpace::World, translations, scales,
      in.document.value("allow_reference_joints", false));
}
JointObservationInput read_position_tracks(const std::filesystem::path &p,
                                           const ArrayReadOptions &o) {
  Input in(p, o);
  in.kind("positions");
  const auto positions = in.array("positions", 3);
  Matrix<double> confidence;
  if (in.document.contains("confidence"))
    confidence = in.array("confidence", 1);
  return observations_from_positions(in.rig, positions, in.layout, confidence);
}
std::vector<std::filesystem::path> motion_input_files(const std::filesystem::path &p,
                                                      const ArrayReadOptions &o) {
  Input in(p, o);
  std::vector<std::filesystem::path> files{p};
  for (const char *key :
       {"rotations", "local_translations", "local_scales", "positions", "confidence"})
    if (in.document.contains(key))
      files.push_back(in.path(in.document.at(key)));
  return files;
}
} // namespace anima
