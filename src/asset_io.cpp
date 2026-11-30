// SPDX-License-Identifier: MPL-2.0
#include "array_io_internal.h"
#include "asset_contacts.h"
#include "clip_samples.h"
#include "file_set.h"
#include "import_resources.h"
#include "mapped_payload.h"
#include "sampling_grid.h"
#include <algorithm>
#include <anima/asset_edit.h>
#include <anima/asset_io.h>
#include <anima/clip_edit.h>
#include <anima/export_group.h>
#include <anima/io.h>
#include <anima/kinematics.h>
#include <anima/motion_warping.h>
#include <anima/processing.h>
#include <cctype>
#include <set>
namespace anima {
namespace {
void check_transform_budget(std::size_t frames, std::size_t joints, std::size_t budget) {
  if (!joints || frames > budget / joints)
    throw std::length_error("Decoded motion transform budget exceeded");
}
template <class To, class From> TransformT<To> cast_transform(const TransformT<From> &v) {
  return {v.translation.template cast<To>(), v.rotation.template cast<To>().normalized(),
          v.scale.template cast<To>()};
}
template <class To, class From> MotionAssetT<To> convert_asset(MotionAssetT<From> source) {
  if constexpr (std::is_same_v<To, From>) {
    return source;
  } else {
    MotionAssetT<To> out;
    out.id = std::move(source.id);
    out.metadata = std::move(source.metadata);
    auto &m = out.motion;
    auto &v = source.motion;
    std::vector<JointT<To>> joints;
    for (const auto &j : v.skeleton->joints())
      joints.push_back({j.name, j.parent, cast_transform<To>(j.rest), j.end_site, j.labels});
    m.skeleton = std::make_shared<const SkeletonT<To>>(std::move(joints));
    m.start = v.start;
    m.interval = v.interval;
    m.events = std::move(v.events);
    m.split_events = std::move(v.split_events);
    m.name = std::move(v.name);
    m.local.reserve(v.local.size());
    for (const auto &t : v.local)
      m.local.push_back(cast_transform<To>(t));
    for (const auto &entry : v.morph_weights)
      m.morph_weights.emplace(entry.first, entry.second.template cast<To>());
    validate(m);
    if (source.contacts) {
      const auto &old = *source.contacts;
      auto &track = out.contacts.emplace();
      track.skeleton = m.skeleton;
      track.start = old.start;
      track.end = old.end;
      track.detection = old.detection;
      track.detection_valid = old.detection_valid;
      track.observation_windows = old.observation_windows;
      track.observed_joints = old.observed_joints;
      for (const auto &c : old.contacts) {
        ContactT<To> next{c.joint, c.begin, c.end, c.position.template cast<To>(), {}};
        if (c.orientation)
          next.orientation = c.orientation->template cast<To>().normalized();
        track.contacts.push_back(std::move(next));
      }
      validate(track);
    }
    return out;
  }
}
template <class S> SampledMotionT<S> bvh_projection(const SampledMotionT<S> &input) {
  const auto &rig = *input.skeleton;
  const auto rest = joint_positions(rest_pose(input.skeleton));
  const bool forest = std::count_if(rig.joints().begin(), rig.joints().end(),
                                    [](const auto &j) { return j.parent < 0; }) > 1;
  const int offset = forest ? 1 : 0;
  auto joints = rig.joints();
  std::set<std::string> names;
  if (forest)
    names.insert("libanima_root");
  for (std::size_t j = 0; j < joints.size(); ++j) {
    auto &node = joints[j];
    for (auto &c : node.name)
      if (std::isspace(static_cast<unsigned char>(c)) || c == '{' || c == '}')
        c = '_';
    std::string base = node.name;
    for (std::size_t k = 1; !names.insert(node.name).second; ++k)
      node.name = base + "_" + std::to_string(k);
    const int parent = node.parent;
    node.parent = parent < 0 ? offset - 1 : parent + offset;
    node.rest = TransformT<S>{};
    node.rest.translation = rest[j];
    if (parent >= 0)
      node.rest.translation -= rest[parent];
    node.labels.clear();
  }
  if (forest) {
    JointT<S> root;
    root.name = "libanima_root";
    joints.insert(joints.begin(), root);
  }
  SampledMotionT<S> out;
  out.interval = input.interval;
  if (input.frames() > out.local.max_size() / joints.size())
    throw std::length_error("BVH joint projection too large");
  out.local.resize(input.frames() * joints.size());
  for (std::size_t f = 0; f < input.frames(); ++f) {
    auto pose = rest_pose(input.skeleton);
    std::copy(input.frame(f).begin(), input.frame(f).end(), pose.local.begin());
    const auto positions = joint_positions(pose);
    const auto rotations = forward_rotations(pose);
    for (std::size_t j = 0; j < rig.size(); ++j) {
      const auto parent = rig.joints()[j].parent;
      auto &t = out.local[f * joints.size() + j + offset];
      t.rotation = pose.local[j].rotation;
      t.translation = positions[j];
      if (parent >= 0)
        t.translation = rotations[parent].conjugate() * (positions[j] - positions[parent]);
      auto &node = joints[j + offset];
      if (node.end_site && (!t.translation.isApprox(node.rest.translation, S(1e-6)) ||
                            angular_distance(t.rotation, Quat<S>::Identity()) > S(1e-6)))
        node.end_site = false;
    }
  }
  out.skeleton = std::make_shared<const SkeletonT<S>>(std::move(joints));
  return out;
}
std::string extension(const std::filesystem::path &p) {
  auto s = p.extension().string();
  for (auto &c : s)
    c = char(std::tolower(static_cast<unsigned char>(c)));
  return s;
}
} // namespace
std::filesystem::path acclaim_companion(const std::filesystem::path &p,
                                        const std::filesystem::path &specified) {
  if (!specified.empty())
    return specified;
  auto same = p;
  same.replace_extension(".asf");
  if (std::filesystem::is_regular_file(same))
    return same;
  auto stem = p.stem().string();
  auto underscore = stem.find('_');
  if (underscore != std::string::npos) {
    auto subject = p.parent_path() / (stem.substr(0, underscore) + ".asf");
    if (std::filesystem::is_regular_file(subject))
      return subject;
  }
  throw std::invalid_argument("AMC requires its ASF skeleton; set AssetLoadOptions::asf_path, "
                              "viewer --asf, or CLI configuration asf");
}
bool bvh_has_companion(const std::filesystem::path &path) {
  if (extension(path) != ".bvh")
    return false;
  const auto side = std::filesystem::path(path.string() + ".anima");
  if (!std::filesystem::is_directory(std::filesystem::absolute(path).parent_path()))
    return false;
  bool found = false;
  inspect_export_group(path, ExportGroup::BvhExchange, [&] {
    if (std::filesystem::exists(side)) {
      auto bundle = read_bundle(side);
      auto member = bundle.arrays.find("exchange_bvh");
      if (member != bundle.arrays.end()) {
        if (!std::filesystem::is_regular_file(path) || member->second.type != ArrayType::UInt8 ||
            member->second.bytes != detail::read_bytes(path, ArrayReadOptions{}.max_bytes))
          throw std::invalid_argument(
              "BVH differs from its lossless companion; both files were preserved");
        found = true;
      }
    }
  });
  return found;
}
template <class S>
static void publish_bvh_exchange(const std::filesystem::path &path, const MotionAssetT<S> &asset,
                                 NativeBundle native) {
  if (extension(path) != ".bvh")
    throw std::invalid_argument("Expected a BVH filename");
  auto sidecar = path;
  sidecar += ".anima";
  inspect_export_group(path, ExportGroup::BvhExchange, [&] {
    if (std::filesystem::exists(std::filesystem::symlink_status(sidecar)) &&
        !bvh_has_companion(path))
      throw std::invalid_argument("BVH companion would replace an unrelated native file");
    detail::OutputSet outputs;
    const auto projected = outputs.add(path);
    save_bvh(projected, bvh_projection(asset.motion));
    const auto bytes = detail::read_bytes(projected, ArrayReadOptions{}.max_bytes);
    native.arrays["exchange_bvh"] = numeric_array(bytes, {bytes.size()});
    write_bundle(outputs.add(sidecar), native);
    auto lock = path;
    lock += ".libanima-lock";
    outputs.commit(lock);
  });
}
template <class S>
void save_bvh_exchange(const std::filesystem::path &path, const MotionAssetT<S> &asset) {
  publish_bvh_exchange(path, asset, motion_bundle(asset));
}
template void save_bvh_exchange(const std::filesystem::path &, const MotionAssetT<float> &);
template void save_bvh_exchange(const std::filesystem::path &, const MotionAssetT<double> &);
void set_import_rate(AssetLoadOptions &o, double fps) {
  if (!std::isfinite(fps) || fps <= 0 || !std::isfinite(1 / fps))
    throw std::invalid_argument("Import fps must be finite and positive");
  o.fps = o.fbx.bake_rate = o.usd.fps = o.amc.fps = fps;
}
void set_source_up(AssetLoadOptions &o, const std::filesystem::path &path, const std::string &up) {
  const auto ext = extension(path);
  if (up != "file" && ext != ".bvh" && ext != ".asf" && ext != ".amc" && ext != ".obj" &&
      ext != ".c3d")
    throw std::invalid_argument("This format declares its own coordinate axes");
  if (up == "auto" && ext != ".bvh")
    throw std::invalid_argument("Automatic up-axis inference requires a BVH");
  const Eigen::Matrix3d basis =
      up == "file" || up == "auto" ? Eigen::Matrix3d::Identity() : up_axis_basis(up);
  o.auto_bvh_up = up == "auto";
  o.bvh.basis = o.obj.basis = o.asf.basis = o.c3d.basis = basis;
}
std::vector<std::string> import_extensions() {
  std::vector<std::string> out = {".bvh", ".anima", ".animmap", ".asf", ".amc", ".c3d"};
#ifdef ANIMA_IMPORT_GLTF
  out.insert(out.end(), {".gltf", ".glb"});
#endif
#ifdef ANIMA_IMPORT_FBX
  out.push_back(".fbx");
#endif
#ifdef ANIMA_IMPORT_OBJ
  out.push_back(".obj");
#endif
#ifdef ANIMA_IMPORT_USD
  out.insert(out.end(), {".usd", ".usda", ".usdc", ".usdz"});
#endif
  return out;
}
std::vector<std::filesystem::path> asset_dependencies(const std::filesystem::path &path,
                                                      const AssetLoadOptions &options) {
  std::vector<std::filesystem::path> files{std::filesystem::absolute(path)};
  const auto ext = extension(path);
  if (!options.c3d_rig.empty())
    files.push_back(std::filesystem::absolute(options.c3d_rig));
  if (!options.asf_path.empty())
    files.push_back(std::filesystem::absolute(options.asf_path));
  else if (ext == ".amc" && std::filesystem::exists(path))
    files.push_back(std::filesystem::absolute(acclaim_companion(path)));
  if (ext == ".bvh" &&
      (options.bvh_companion ||
       std::filesystem::exists(std::filesystem::symlink_status(path.string() + ".anima"))))
    files.emplace_back(files.front().string() + ".anima");
#ifdef ANIMA_IMPORT_GLTF
  if ((ext == ".gltf" || ext == ".glb") && std::filesystem::is_regular_file(path)) {
    auto extra = gltf_resources(path, options.gltf.max_file_bytes);
    files.insert(files.end(), extra.begin(), extra.end());
  }
#endif
#if defined(ANIMA_IMPORT_FBX) || defined(ANIMA_IMPORT_OBJ) || defined(ANIMA_IMPORT_USD)
  if (std::filesystem::is_regular_file(path)) {
    std::vector<std::filesystem::path> related;
#ifdef ANIMA_IMPORT_FBX
    if (ext == ".fbx")
      related = detail::scene_resources(path, options.fbx, nullptr);
#endif
#ifdef ANIMA_IMPORT_OBJ
    if (ext == ".obj")
      related = detail::scene_resources(path, options.obj.resources, &options.obj);
#endif
#ifdef ANIMA_IMPORT_USD
    if (ext == ".usd" || ext == ".usda" || ext == ".usdc" || ext == ".usdz")
      related = detail::usd_resources(path);
#endif
    for (const auto &extra : related)
      if (extra.lexically_normal() != files.front().lexically_normal())
        files.push_back(extra);
  }
#endif
  return files;
}
template <class S>
void update_selected_clip(CharacterT<S> &character, std::size_t selected,
                          const SampledMotionT<S> &motion) {
  if (character.skeleton && !compatible(*character.skeleton, *motion.skeleton))
    throw std::invalid_argument("Cannot replace a take on a different character rig");
  auto clip = to_clip(motion);
  if (character.clips.empty() && selected == 0)
    character.clips.push_back(std::move(clip));
  else
    character.clips.at(selected) = std::move(clip);
  character.skeleton = motion.skeleton;
}
namespace {
// Overlay edits to a sampled view on the original take. A change to one joint
// must not replace independent channels, or erase an excursion between frames.
template <class S>
void synchronize_take(CharacterT<S> &character, std::size_t selected, const SampledMotionT<S> &m) {
  if (character.clips.empty()) {
    update_selected_clip(character, selected, m);
    return;
  }
  auto &source = character.clips.at(selected);
  if (detail::matches_sampled_motion(source, m))
    return;
  const detail::SamplingGrid grid{m.start, m.interval};
  if (source.start != m.start || grid.frames_through(source.end) != double(m.frames()) ||
      !compatible(*source.skeleton, *m.skeleton)) {
    update_selected_clip(character, selected, m);
    return;
  }
  const auto canonical = to_clip(m);
  // A resized or introduced morph channel has the layout supplied by the caller.
  auto same_width = [&](int j) {
    const auto at = m.morph_weights.find(j);
    const auto old = source.morph_defaults.find(j);
    return at != m.morph_weights.end() && old != source.morph_defaults.end() &&
           at->second.cols() == Eigen::Index(old->second.size());
  };
  std::set<int> kept_shapes;
  for (const auto &[j, w] : source.morph_defaults)
    if (same_width(j))
      kept_shapes.insert(j);
  source.channels.erase(std::remove_if(source.channels.begin(), source.channels.end(),
                                       [&](const AnimationChannelT<S> &ch) {
                                         return ch.property == ChannelProperty::MorphWeights &&
                                                !kept_shapes.count(ch.joint);
                                       }),
                        source.channels.end());
  for (auto it = source.morph_defaults.begin(); it != source.morph_defaults.end();)
    if (!kept_shapes.count(it->first))
      it = source.morph_defaults.erase(it);
    else
      ++it;
  for (const auto &[j, w] : canonical.morph_defaults)
    if (!kept_shapes.count(j))
      source.morph_defaults.emplace(j, w);
  for (const auto &ch : canonical.channels)
    if (ch.property == ChannelProperty::MorphWeights && !kept_shapes.count(ch.joint))
      source.channels.push_back(ch);
  const auto projected = resample(source, 1 / m.interval, m.local.size());
  if (projected.frames() != m.frames())
    throw std::range_error("Edited samples no longer fit the source clock");
  std::vector<MotionDeformationKeyT<S>> edits;
  edits.reserve(m.frames());
  bool has_changes = false;
  for (size_t f = 0; f < m.frames(); ++f) {
    const double t = grid.matches(source.end, f) ? source.end : grid.time(f);
    auto pose = detail::sample_validated(source, t);
    auto base = projected.frame(f), now = m.frame(f);
    for (size_t j = 0; j < now.size(); ++j) {
      if (now[j].translation != base[j].translation) {
        pose.local[j].translation = now[j].translation;
        has_changes = true;
      }
      if (now[j].scale != base[j].scale) {
        pose.local[j].scale = now[j].scale;
        has_changes = true;
      }
      const auto &a = now[j].rotation.coeffs(), &b = base[j].rotation.coeffs();
      if (a != b && a != -b) {
        pose.local[j].rotation = now[j].rotation;
        has_changes = true;
      }
    }
    for (const auto &[j, v] : m.morph_weights)
      for (Eigen::Index k = 0; k < v.cols(); ++k)
        if (v(f, k) != projected.morph_weights.at(j)(f, k)) {
          pose.morph_weights.at(j)[k] = v(f, k);
          has_changes = true;
        }
    edits.push_back({t, std::move(pose)});
  }
  if (has_changes)
    source = deform_motion_clip(source, edits, {}, 1e-6,
                                std::max<std::size_t>(10000000, m.local.size()));
  // Keep portions of authored events beyond the sampled endpoint. Their visible
  // parts follow the caller's event list, including edits, deletions, and duplicates.
  std::vector<bool> used(m.events.size());
  std::vector<Event> events = m.events;
  auto equal = [](const Event &a, const Event &b) {
    return a.name == b.name && a.begin == b.begin && a.end == b.end;
  };
  for (const auto &original : source.events) {
    auto visible = original;
    if (!detail::clip_event(visible, grid, m.frames(), m.end())) {
      events.push_back(original);
      continue;
    }
    for (size_t k = 0; k < m.events.size(); ++k)
      if (!used[k] && equal(visible, m.events[k])) {
        events[k] = original;
        used[k] = true;
        break;
      }
  }
  source.events = std::move(events);
  source.skeleton = m.skeleton;
  character.skeleton = m.skeleton;
  if (!detail::matches_sampled_motion(source, m))
    throw std::range_error(
        "Edited samples cannot be reconciled with the authored channels on this clock");
}
template <class S> MotionClipT<S> &current_take(ImportedAssetT<S> &a) {
  synchronize_take(a.character, a.selected_clip, a.motion.motion);
  return a.character.clips.at(a.selected_clip);
}
template <class S> void project_take(ImportedAssetT<S> &a, const MotionClipT<S> &clip, double fps) {
  a.motion.motion = resample(clip, fps);
  detail::intersect_asset_contacts(a.motion.contacts, clip.start, clip.end);
  detail::write_take_contacts(a.character, a.selected_clip, a.motion.contacts);
}
} // namespace
template <class S>
ImportedAssetT<S> crop(ImportedAssetT<S> a, std::size_t first, std::size_t last) {
  auto &keys = current_take(a);
  const auto &m = a.motion.motion;
  if (first >= last || last > m.frames())
    throw std::out_of_range("Crop requires a nonempty frame range");
  const double fps = 1 / m.interval;
  const double begin = std::clamp(m.start + first * m.interval, keys.start, keys.end);
  const double end = last == m.frames()
                         ? keys.end
                         : std::clamp(m.start + (last - 1) * m.interval, begin, keys.end);
  const auto split = m.split_events ? crop(m, first, last).split_events : nullptr;
  keys = crop(keys, begin, end);
  project_take(a, keys, fps);
  a.motion.motion.split_events = split;
  return a;
}
template <class S> ImportedAssetT<S> reverse(ImportedAssetT<S> a) {
  auto &keys = current_take(a);
  reverse_contacts(a.motion.contacts, keys.start, keys.end);
  keys = reverse(keys);
  project_take(a, keys, 1 / a.motion.motion.interval);
  return a;
}
template <class S> ImportedAssetT<S> retime(ImportedAssetT<S> a, double speed) {
  if (speed == 1) {
    if (a.selected_clip < a.character.clips.size())
      detail::write_take_contacts(a.character, a.selected_clip, a.motion.contacts);
    return a;
  }
  auto &keys = current_take(a);
  keys = retime(std::move(keys), speed);
  if (a.motion.contacts)
    a.motion.contacts = retime(*a.motion.contacts, speed, keys.start);
  project_take(a, keys, speed / a.motion.motion.interval);
  return a;
}
template <class S> ImportedAssetT<S> repeat(ImportedAssetT<S> a, std::size_t count) {
  if (count == 1) {
    if (a.selected_clip < a.character.clips.size())
      detail::write_take_contacts(a.character, a.selected_clip, a.motion.contacts);
    return a;
  }
  auto &keys = current_take(a);
  const double period = a.motion.motion.frames() * a.motion.motion.interval;
  detail::intersect_asset_contacts(a.motion.contacts, keys.start, keys.end);
  keys = repeat(keys, count, period);
  detail::repeat_contacts(a.motion.contacts, count, period);
  project_take(a, keys, 1 / a.motion.motion.interval);
  return a;
}
template <class S> ImportedAssetT<S> resample(ImportedAssetT<S> a, double fps) {
  auto &keys = current_take(a);
  if (a.motion.contacts && a.motion.contacts->detection)
    a.motion.contacts->detection_valid = false;
  project_take(a, keys, fps);
  return a;
}
template <class S> ImportedAssetT<S> smooth(ImportedAssetT<S> a, int radius) {
  if (radius == 0) {
    if (a.selected_clip < a.character.clips.size())
      detail::write_take_contacts(a.character, a.selected_clip, a.motion.contacts);
    return a;
  }
  auto &keys = current_take(a);
  const auto interval = a.motion.motion.interval;
  keys = smooth(keys, radius, interval);
  if (a.motion.contacts)
    a.motion.contacts->detection_valid = false;
  project_take(a, keys, 1 / interval);
  return a;
}
template <class S> ImportedAssetT<S> make_loop(ImportedAssetT<S> a, std::size_t window) {
  auto &keys = current_take(a);
  const auto &m = a.motion.motion;
  if (window < 2 || window > m.frames())
    throw std::invalid_argument("Invalid loop window");
  const double begin = m.start + (m.frames() - window) * m.interval, fps = 1 / m.interval;
  keys = make_loop(keys, begin);
  if (a.motion.contacts)
    a.motion.contacts->detection_valid = false;
  project_take(a, keys, fps);
  return a;
}
template <class S>
ImportedAssetT<S> time_warp(ImportedAssetT<S> a, const TimeMap &map, double fps) {
  auto &keys = current_take(a);
  keys = time_warp(keys, map);
  warp_contacts(a.motion.contacts, map, keys.start, keys.end);
  a.motion.motion = resample(keys, fps);
  detail::write_take_contacts(a.character, a.selected_clip, a.motion.contacts);
  return a;
}
namespace {
template <class S>
MotionClipT<S> archive_clip(const NativeBundle &b, const SampledMotionT<S> &m,
                            bool check_samples = true) {
  const auto &doc = b.metadata.at("authored_clip");
  if (doc.at("version") != 1)
    throw std::invalid_argument("Unknown authored clip version");
  MotionClipT<S> c;
  c.skeleton = m.skeleton;
  c.name = doc.at("name");
  c.start = doc.at("start");
  c.end = doc.at("end");
  for (const auto &e : doc.at("events"))
    c.events.push_back({e.at("name"), e.at("begin"), e.at("end")});
  for (const auto &row : doc.at("defaults"))
    c.morph_defaults.emplace(row.at("joint").get<int>(), row.at("values").get<std::vector<S>>());
  auto matrix = [&](const std::string &n) -> Matrix<S> {
    const auto &a = b.arrays.at(n);
    if (a.type == ArrayType::Float32)
      return array_matrix<float>(a).template cast<S>();
    return array_matrix<double>(a).template cast<S>();
  };
  for (const auto &row : doc.at("channels")) {
    AnimationChannelT<S> ch;
    ch.joint = row.at("joint");
    ch.property = ChannelProperty(row.at("property").get<int>());
    ch.interpolation = Interpolation(row.at("interpolation").get<int>());
    const auto prefix = "key_" + std::to_string(c.channels.size());
    ch.times = array_values<double>(b.arrays.at(prefix + "_times"));
    ch.values = matrix(prefix + "_values");
    if (ch.interpolation == Interpolation::CubicSpline) {
      ch.in_tangents = matrix(prefix + "_in");
      ch.out_tangents = matrix(prefix + "_out");
    }
    c.channels.push_back(std::move(ch));
  }
  validate(c);
  if (check_samples && !detail::matches_sampled_motion(c, m))
    throw std::invalid_argument("The archived curves disagree with the stored samples");
  return c;
}
} // namespace
template <class S>
static NativeBundle keyed_bundle(const MotionAssetT<S> &a, const MotionClipT<S> &c) {
  if (!detail::matches_sampled_motion(c, a.motion))
    throw std::invalid_argument("Authored curves disagree with the supplied samples");
  const auto &motion = a.motion;
  bool sampled_layout =
      c.start == motion.start && c.end == motion.end() && c.name == motion.name &&
      c.channels.size() == 3 * motion.skeleton->size() + motion.morph_weights.size() &&
      c.morph_defaults.size() == motion.morph_weights.size() &&
      c.events.size() == motion.events.size();
  if (sampled_layout) {
    for (const auto &channel : c.channels)
      if (channel.interpolation != Interpolation::Linear ||
          channel.times.size() != motion.frames()) {
        sampled_layout = false;
        break;
      }
  }
  if (sampled_layout) {
    // A canonical sampled take round-trips without a second set of key arrays.
    // A different channel order, default, or quaternion sign is part of the authored data.
    const auto canonical = to_clip(motion);
    bool identical = c.morph_defaults == canonical.morph_defaults;
    for (size_t i = 0; identical && i < c.events.size(); ++i) {
      const auto &left = c.events[i], &right = canonical.events[i];
      identical = left.name == right.name && left.begin == right.begin && left.end == right.end;
    }
    for (size_t i = 0; identical && i < c.channels.size(); ++i) {
      const auto &left = c.channels[i], &right = canonical.channels[i];
      identical = left.joint == right.joint && left.property == right.property &&
                  left.times == right.times && left.values == right.values;
    }
    if (identical)
      return motion_bundle(a);
  }
  auto b = motion_bundle(a);
  Json doc = {{"version", 1},
              {"start", c.start},
              {"end", c.end},
              {"name", c.name},
              {"events", Json::array()},
              {"defaults", Json::array()},
              {"channels", Json::array()}};
  for (const auto &e : c.events)
    doc["events"].push_back({{"name", e.name}, {"begin", e.begin}, {"end", e.end}});
  for (const auto &[joint, values] : c.morph_defaults)
    doc["defaults"].push_back({{"joint", joint}, {"values", values}});
  for (size_t k = 0; k < c.channels.size(); ++k) {
    const auto &ch = c.channels[k];
    auto prefix = "key_" + std::to_string(k);
    doc["channels"].push_back({{"joint", ch.joint},
                               {"property", int(ch.property)},
                               {"interpolation", int(ch.interpolation)}});
    b.arrays[prefix + "_times"] = numeric_array(ch.times, {ch.times.size()});
    b.arrays[prefix + "_values"] = numeric_array(ch.values);
    if (ch.interpolation == Interpolation::CubicSpline) {
      b.arrays[prefix + "_in"] = numeric_array(ch.in_tangents);
      b.arrays[prefix + "_out"] = numeric_array(ch.out_tangents);
    }
  }
  b.metadata["authored_clip"] = std::move(doc);
  return b;
}
template <class S>
void save_motion(const std::filesystem::path &path, const MotionAssetT<S> &a,
                 const MotionClipT<S> &clip) {
  protect_bvh_companion(path);
  write_bundle(path, keyed_bundle(a, clip));
}
template <class S>
void save_bvh_exchange(const std::filesystem::path &path, const MotionAssetT<S> &a,
                       const MotionClipT<S> &clip) {
  publish_bvh_exchange(path, a, keyed_bundle(a, clip));
}
template void save_bvh_exchange(const std::filesystem::path &, const MotionAssetT<double> &,
                                const MotionClipT<double> &);
template void save_bvh_exchange(const std::filesystem::path &, const MotionAssetT<float> &,
                                const MotionClipT<float> &);
template void save_motion(const std::filesystem::path &, const MotionAssetT<double> &,
                          const MotionClipT<double> &);
template void save_motion(const std::filesystem::path &, const MotionAssetT<float> &,
                          const MotionClipT<float> &);
template <class S>
CharacterT<S> character_for_export(CharacterT<S> character, const MotionAssetT<S> &asset,
                                   std::size_t selected, bool use_keys, bool single_clip) {
  if (character.skeleton && !compatible(*character.skeleton, *asset.motion.skeleton))
    throw std::invalid_argument("Character and motion rigs differ");
  if (use_keys)
    synchronize_take(character, selected, asset.motion);
  else
    update_selected_clip(character, selected, asset.motion);
  character.skeleton = asset.motion.skeleton;
  if (single_clip) {
    auto key = std::move(character.clips.at(selected));
    character.clips = {std::move(key)};
    character.clip_contact_annotations.clear();
    selected = 0;
  }
  detail::write_take_contacts(character, selected, asset.contacts);
  return character;
}
template ImportedAssetf crop(ImportedAssetf, std::size_t, std::size_t);
template ImportedAssetf reverse(ImportedAssetf);
template ImportedAssetf smooth(ImportedAssetf, int);
template ImportedAssetf make_loop(ImportedAssetf, std::size_t);
template ImportedAssetf retime(ImportedAssetf, double);
template ImportedAssetf repeat(ImportedAssetf, std::size_t);
template ImportedAssetf resample(ImportedAssetf, double);
template ImportedAssetf time_warp(ImportedAssetf, const TimeMap &, double);
template CharacterT<float> character_for_export(CharacterT<float>, const MotionAssetT<float> &,
                                                std::size_t, bool, bool);

template ImportedAsset crop(ImportedAsset, std::size_t, std::size_t);
template ImportedAsset reverse(ImportedAsset);
template ImportedAsset smooth(ImportedAsset, int);
template ImportedAsset make_loop(ImportedAsset, std::size_t);
template ImportedAsset retime(ImportedAsset, double);
template ImportedAsset repeat(ImportedAsset, std::size_t);
template ImportedAsset resample(ImportedAsset, double);
template ImportedAsset time_warp(ImportedAsset, const TimeMap &, double);
template Character character_for_export(Character, const MotionAsset &, std::size_t, bool, bool);

// Keep the double entry points exported by earlier SDKs.
ImportedAsset crop(ImportedAsset a, std::size_t first, std::size_t last) {
  return crop<double>(std::move(a), first, last);
}
ImportedAsset reverse(ImportedAsset a) {
  return reverse<double>(std::move(a));
}
ImportedAsset smooth(ImportedAsset a, int radius) {
  return smooth<double>(std::move(a), radius);
}
ImportedAsset make_loop(ImportedAsset a, std::size_t window) {
  return make_loop<double>(std::move(a), window);
}
ImportedAsset retime(ImportedAsset a, double speed) {
  return retime<double>(std::move(a), speed);
}
ImportedAsset repeat(ImportedAsset a, std::size_t count) {
  return repeat<double>(std::move(a), count);
}
ImportedAsset resample(ImportedAsset a, double fps) {
  return resample<double>(std::move(a), fps);
}
ImportedAsset time_warp(ImportedAsset a, const TimeMap &map, double fps) {
  return time_warp<double>(std::move(a), map, fps);
}
Character character_for_export(Character character, const MotionAsset &asset, std::size_t selected,
                               bool use_keys, bool single_clip) {
  return character_for_export<double>(std::move(character), asset, selected, use_keys, single_clip);
}

template void update_selected_clip(CharacterT<float> &, std::size_t, const SampledMotionT<float> &);
template void update_selected_clip(CharacterT<double> &, std::size_t,
                                   const SampledMotionT<double> &);
template <class S>
static bool read_native_asset(const NativeBundle &bundle, ImportedAssetT<S> &out,
                              const AssetLoadOptions &o, const std::string &id) {
  const bool packed = bundle.metadata.value("kind", std::string{}) == "compressed_motion";
  const bool single = packed ? bundle.metadata.at("scalar") == "float32"
                             : bundle.arrays.at("local").type == ArrayType::Float32;

  auto read_native = [&](auto scalar) {
    using Stored = decltype(scalar);
    auto asset = unpack_motion_asset<Stored>(bundle, o.max_decoded_transforms, id);
    if (packed || !bundle.metadata.contains("authored_clip")) {
      out.motion = convert_asset<S>(std::move(asset));
      return;
    }
    auto keyed = archive_clip(bundle, asset.motion);
    out.motion = convert_asset<S>(std::move(asset));
    if constexpr (std::is_same_v<Stored, S>) {
      out.character.clips.push_back(std::move(keyed));
    } else {
      // Check consistency at the precision the file was authored in, then evaluate
      // the converted keys so subsequent edits share the same playback representation.
      auto converted = archive_clip(bundle, out.motion.motion, false);
      auto sampled = resample(converted, 1 / out.motion.motion.interval, o.max_decoded_transforms);
      sampled.split_events = out.motion.motion.split_events;
      out.motion.motion = std::move(sampled);
      out.character.clips.push_back(std::move(converted));
    }
  };
  if (single)
    read_native(float{});
  else
    read_native(double{});
  return packed;
}
template <class S>
ImportedAssetT<S> load_asset(const std::filesystem::path &p, const AssetLoadOptions &o) {
  if (!std::isfinite(o.fps) || o.fps <= 0 || !std::isfinite(1 / o.fps))
    throw std::invalid_argument("Import fps must be positive");
  if (!o.max_decoded_transforms)
    throw std::length_error("Decoded motion transform budget exceeded");
  ImportedAssetT<S> out;
  out.source = std::filesystem::absolute(p);
  out.selected_clip = o.clip;
  out.motion.id = p.stem().string();
  auto ext = extension(p);
  bool sampled = false;
  if (ext == ".bvh" && (o.bvh_companion || (o.prefer_bvh_companion && o.bvh.unit_scale == 1 &&
                                            o.bvh.basis.isIdentity() && bvh_has_companion(p)))) {
    if (o.bvh.unit_scale != 1 || !o.bvh.basis.isIdentity())
      throw std::invalid_argument(
          "Native BVH companion is already expressed in library coordinates");
    auto name = p.filename();
    name += ".anima";
    const auto files = read_export_group(p, ExportGroup::BvhExchange, {p.filename(), name},
                                         ArrayReadOptions{}.max_bytes);
    detail::ScratchDirectory temp(std::filesystem::temp_directory_path());
    const auto copy = temp.path() / name;
    detail::write_bytes(copy, files[1]);
    auto bundle = read_bundle(copy);
    auto it = bundle.arrays.find("exchange_bvh");
    if (it == bundle.arrays.end() || it->second.type != ArrayType::UInt8 ||
        it->second.bytes != files[0])
      throw std::invalid_argument("BVH differs from its lossless companion");
    read_native_asset(bundle, out, o, p.stem().string());
    sampled = true;
  } else if (ext == ".bvh") {
    if (o.auto_bvh_up && !o.bvh.basis.isApprox(Eigen::Matrix3d::Identity(), 1e-10))
      throw std::invalid_argument("Choose automatic BVH up detection or an explicit basis");
    auto options = o.bvh;
    options.max_transforms = std::min(options.max_transforms, o.max_decoded_transforms);
    out.motion.motion = load_bvh<S>(p, options);
    if (o.auto_bvh_up) {
      const auto up = detect_bvh_up_axis(out.motion.motion);
      if (!up)
        throw std::invalid_argument("Cannot infer BVH up axis confidently; select the source "
                                    "up axis (viewer --up y, z, x, -y, -z, or -x)");
      const Eigen::Matrix3d basis = up_axis_basis(*up);
      out.motion.motion = convert_coordinates(out.motion.motion, Mat3<S>(basis.cast<S>()));
      out.motion.metadata["source_up_axis"] = *up;
      out.warnings.push_back(
          "BVH: inferred " + *up +
          " up from the named humanoid and sampled poses; "
          "converted to Y up. Override with --up or Source up axis. Units remain explicit.");
    }
    sampled = true;
  } else if (ext == ".animmap") {
    auto m = detail::open_mapped_payload(p, 64 * 1024 * 1024);
    auto expand = [&](auto scalar) {
      using Source = decltype(scalar);
      auto packed = detail::decode_packed_payload<Source>(m.metadata, {}, m.data, m.size);
      return convert_asset<S>(detail::expand_packed_asset(
          packed, m.metadata, o.max_decoded_transforms, p.stem().string()));
    };
    out.motion = m.metadata.at("scalar") == "float32" ? expand(float{}) : expand(double{});
    sampled = true;
  } else if (ext == ".anima") {
    auto bundle = read_bundle(p);
    const bool packed = read_native_asset(bundle, out, o, p.stem().string());
    if (packed)
      out.warnings.push_back("Decoded compressed samples for editing at their stored precision.");
    sampled = true;
  } else if (ext == ".c3d") {
    if (o.c3d_rig.empty())
      throw std::invalid_argument("C3D stores marker positions. Supply c3d_rig for skeletal "
                                  "fitting or use load_c3d for the observations.");
    auto rig = decode_skeleton<S>(read_json(o.c3d_rig));
    const auto info = visit_c3d(p, {}, o.c3d);
    check_transform_budget(info.frames, rig->size(), o.max_decoded_transforms);
    auto input = c3d_observations(load_c3d(p, o.c3d), rig, o.c3d_bindings);
    const auto fitted = fit_motion(input, o.c3d_fit);
    out.motion.motion = fitted.motion;
    out.motion.metadata["source_representation"] = "C3D marker fit";
    out.motion.metadata["fit_position_rms_m"] = std::to_string(fitted.after.position_rms);
    out.motion.metadata["fit_position_count"] = std::to_string(fitted.after.position_count);
    out.motion.metadata["fit_status"] = fitted.status == SolverStatus::Converged ? "converged"
                                        : fitted.status == SolverStatus::Stalled
                                            ? "stalled"
                                            : "iteration_limit";
    out.warnings.push_back("Reconstructed joint motion from observed markers. Unobserved rotations "
                           "depend on fitting priors.");
    sampled = true;
  } else if (ext == ".amc") {
    auto options = o.amc;
    options.max_transforms = std::min(options.max_transforms, o.max_decoded_transforms);
    out.motion.motion = load_asf_amc<S>(acclaim_companion(p, o.asf_path), p, o.asf, options);
    sampled = true;
  } else if (ext == ".asf")
    out.character.skeleton = load_asf<S>(p, o.asf).skeleton;
#ifdef ANIMA_IMPORT_GLTF
  else if (ext == ".gltf" || ext == ".glb")
    out.character = load_gltf<S>(p, o.gltf);
#endif
#ifdef ANIMA_IMPORT_FBX
  else if (ext == ".fbx")
    out.character = load_fbx<S>(p, o.fbx);
#endif
#ifdef ANIMA_IMPORT_OBJ
  else if (ext == ".obj")
    out.character = load_obj<S>(p, o.obj);
#endif
#ifdef ANIMA_IMPORT_USD
  else if (ext == ".usd" || ext == ".usda" || ext == ".usdc" || ext == ".usdz") {
    UsdReadReport report;
    out.character = load_usd<S>(p, o.usd, &report);
    out.source_skeleton_path = report.source_skeleton_path;
    if (o.clip < report.animation_paths.size())
      out.source_animation_path = report.animation_paths[o.clip];
  }
#endif
  else
    throw std::invalid_argument(
        "Unsupported input or disabled adapter: " + ext +
        " (enable ANIMA_BUILD_FBX, ANIMA_BUILD_GLTF, ANIMA_BUILD_OBJ, or ANIMA_BUILD_USD as needed)");
  if (sampled) {
    if (o.clip)
      throw std::out_of_range("This format contains one motion");
    out.character.skeleton = out.motion.motion.skeleton;
    out.character.name = p.stem().string();
    if (out.character.clips.empty())
      out.character.clips.push_back(to_clip(out.motion.motion));
    if (out.motion.contacts)
      out.character.clip_contact_annotations[0] = encode(*out.motion.contacts).dump();
  } else if (out.character.clips.empty()) {
    if (o.clip)
      throw std::out_of_range("Asset has no animation clips");
    check_transform_budget(1, out.character.skeleton->size(), o.max_decoded_transforms);
    MotionClipT<S> rest;
    rest.skeleton = out.character.skeleton;
    for (const auto &m : out.character.meshes)
      if (!m.morph_defaults.empty())
        rest.morph_defaults[m.mesh_node] = m.morph_defaults;
    out.motion.motion = resample(rest, o.fps, o.max_decoded_transforms);
  } else {
    const auto &clip = out.character.clips.at(o.clip);
    out.motion.motion = resample(clip, o.fps, o.max_decoded_transforms);
  }
  if (auto at = out.character.clip_contact_annotations.find(o.clip);
      !sampled && at != out.character.clip_contact_annotations.end()) {
    auto track = decode_contacts<S>(Json::parse(at->second));
    auto mapped_joint = [&](int joint) {
      const auto &name = track.skeleton->joints().at(joint).name;
      int result = out.character.skeleton->find_joint(name);
      if (result < 0)
        throw std::invalid_argument("Imported contact joint is missing: " + name);
      return result;
    };
    for (auto &c : track.contacts)
      c.joint = mapped_joint(c.joint);
    if (track.observed_joints) {
      std::set<int> mapped;
      for (int j : *track.observed_joints)
        mapped.insert(mapped_joint(j));
      track.observed_joints = std::move(mapped);
    }
    track.skeleton = out.character.skeleton;
    validate(track);
    out.motion.contacts = std::move(track);
  }
  out.warnings.insert(out.warnings.end(), out.character.warnings.begin(),
                      out.character.warnings.end());
  validate(out.character);
  validate(out.motion.motion);
  out.resources = asset_dependencies(p, o);
  return out;
}
template ImportedAssetT<float> load_asset(const std::filesystem::path &, const AssetLoadOptions &);
template ImportedAssetT<double> load_asset(const std::filesystem::path &, const AssetLoadOptions &);
} // namespace anima
