// SPDX-License-Identifier: MPL-2.0
#include <algorithm>
#include <anima/c3d.h>
#include <array>
#include <cctype>
#include <cstring>
#include <fstream>
#include <set>
namespace anima {
namespace {
using Bytes = std::vector<std::uint8_t>;
void require(bool ok, const char *message) {
  if (!ok)
    throw std::invalid_argument(std::string("C3D: ") + message);
}
struct Numbers {
  int processor;
  std::uint16_t word(const std::uint8_t *p) const {
    return processor == 86 ? std::uint16_t(256u * p[0] + p[1]) : std::uint16_t(256u * p[1] + p[0]);
  }
  double real(const std::uint8_t *p) const {
    if (processor == 85) {
      const auto a = word(p), b = word(p + 2);
      const int e = (a >> 7) & 255;
      if (!e)
        return a & 0x8000 ? std::numeric_limits<double>::quiet_NaN() : 0;
      const auto fraction = (std::uint32_t(a & 127) << 16) | b;
      return std::ldexp((a & 0x8000 ? -1. : 1.) * (1. + fraction / 8388608.), e - 129);
    }
    const std::uint32_t bits = processor == 86 ? (std::uint32_t(word(p)) << 16) | word(p + 2)
                                               : (std::uint32_t(word(p + 2)) << 16) | word(p);
    float value;
    std::memcpy(&value, &bits, sizeof value);
    return value;
  }
};
std::string trimmed(std::string s) {
  while (!s.empty() && (s.back() == '\0' || s.back() == ' '))
    s.pop_back();
  return s;
}
struct Parameter {
  int type;
  Bytes dimensions, data;
};
using Parameters = std::map<std::pair<int, std::string>, Parameter>;
struct Header {
  C3dInfo info;
  Numbers numbers;
  double scale, units;
  std::size_t start, points, analogs;
  std::vector<double> offset, gain;
  bool unsigned_analog = false;
};
Header read_header(std::ifstream &in, const C3dOptions &o, std::uintmax_t size) {
  std::array<std::uint8_t, 512> h{};
  in.read(reinterpret_cast<char *>(h.data()), h.size());
  require(h[1] == 80 && h[0] >= 2, "invalid 3D file header");
  const std::size_t offset = (std::size_t(h[0]) - 1) * 512;
  in.seekg(offset);
  std::array<std::uint8_t, 4> ph{};
  in.read(reinterpret_cast<char *>(ph.data()), ph.size());
  require(ph[2] && ph[3] >= 84 && ph[3] <= 86, "unrecognized parameter section or processor");
  Numbers n{ph[3]};
  const std::size_t parameter_end = offset + std::size_t(ph[2]) * 512;
  require(parameter_end <= size, "truncated parameters");
  Bytes bytes(parameter_end - offset - 4);
  in.read(reinterpret_cast<char *>(bytes.data()), bytes.size());
  std::map<std::string, int> groups;
  Parameters params;
  for (std::size_t at = 0; at + 2 <= bytes.size();) {
    const int name_size = std::abs(int(static_cast<std::int8_t>(bytes[at++])));
    const int id = static_cast<std::int8_t>(bytes[at++]);
    if (!id || !name_size)
      break;
    require(name_size + 2u <= bytes.size() - at, "truncated parameter name");
    std::string name(bytes.begin() + at, bytes.begin() + at + name_size);
    for (auto &c : name)
      c = char(std::toupper(static_cast<unsigned char>(c)));
    at += name_size;
    const auto displacement = n.word(bytes.data() + at);
    const std::size_t end = displacement ? at + displacement : bytes.size();
    at += 2;
    require(at <= end && end <= bytes.size(), "invalid parameter offset");
    if (id < 0)
      groups[name] = -id;
    else {
      require(end - at >= 2, "missing parameter dimensions");
      Parameter p{int(static_cast<std::int8_t>(bytes[at++])), {}, {}};
      const auto dims = bytes[at++];
      require(dims <= end - at && (p.type == -1 || p.type == 1 || p.type == 2 || p.type == 4),
              "invalid parameter type or dimensions");
      std::size_t count = std::size_t(std::abs(p.type));
      for (unsigned i = 0; i < dims; ++i) {
        const auto d = bytes[at++];
        p.dimensions.push_back(d);
        require(!d || count <= bytes.size() / d, "oversized parameter");
        count *= d;
      }
      require(count <= end - at, "truncated parameter values");
      p.data.assign(bytes.begin() + at, bytes.begin() + at + count);
      require(params.emplace(std::make_pair(id, name), std::move(p)).second, "duplicate parameter");
    }
    if (!displacement)
      break;
    at = end;
  }
  auto param = [&](const char *group, const std::string &name) -> const Parameter * {
    const auto g = groups.find(group);
    if (g == groups.end())
      return nullptr;
    const auto it = params.find({g->second, name});
    return it == params.end() ? nullptr : &it->second;
  };
  auto u16 = [&](const std::string &name, unsigned fallback) {
    const auto p = param("POINT", name);
    if (!p)
      return fallback;
    require(p->type == 2 && p->data.size() == 2, "invalid point integer");
    return unsigned(n.word(p->data.data()));
  };
  auto real = [&](const std::string &name, double fallback) {
    const auto p = param("POINT", name);
    if (!p)
      return fallback;
    require(p->type == 4 && p->data.size() == 4, "invalid point scalar");
    return n.real(p->data.data());
  };
  auto field = [&](const char *name, std::uint32_t fallback) {
    const auto p = param("TRIAL", name);
    if (!p)
      return fallback;
    require(p->type == 2 && p->data.size() == 4, "invalid trial frame number");
    return std::uint32_t(n.word(p->data.data())) |
           (std::uint32_t(n.word(p->data.data() + 2)) << 16);
  };
  const auto first = field("ACTUAL_START_FIELD", n.word(h.data() + 6)),
             last = field("ACTUAL_END_FIELD", n.word(h.data() + 8));
  const auto points = u16("USED", n.word(h.data() + 2)),
             block = u16("DATA_START", n.word(h.data() + 16));
  const double scale = real("SCALE", n.real(h.data() + 12)),
               rate = real("RATE", n.real(h.data() + 20));
  require(last >= first && (points || n.word(h.data() + 4)) && points <= o.max_points_per_frame &&
              block && std::isfinite(rate) && rate > 0 && std::isfinite(scale) && scale != 0,
          "invalid marker counts, scale, or frame rate");
  const auto count = std::uint64_t(last) - first + 1;
  require(!points || count <= o.max_samples / points, "marker sample budget exceeded");
  Header out{{first, std::size_t(count), 1 / rate, {}},
             n,
             scale,
             .001,
             (block - 1u) * 512u,
             points,
             n.word(h.data() + 4)};
  if (out.analogs) {
    const auto sub = n.word(h.data() + 18);
    require(sub > 0 && out.analogs % sub == 0, "inconsistent analog samples per frame");
    const auto channels = out.analogs / sub;
    require(count <= o.max_analog_values / out.analogs, "analog value budget exceeded");
    out.info.analog_samples_per_frame = sub;
    out.info.analog_rate = rate * sub;
    if (const auto *p = param("ANALOG", "USED"))
      require(p->type == 2 && p->data.size() == 2 && n.word(p->data.data()) == channels,
              "inconsistent analog channel count");
    if (const auto *p = param("ANALOG", "RATE"))
      require(p->type == 4 && p->data.size() == 4 &&
                  std::abs(n.real(p->data.data()) - out.info.analog_rate) <=
                      1e-5 * out.info.analog_rate,
              "inconsistent analog sampling rate");
    if (const auto *p = param("ANALOG", "FORMAT")) {
      require(p->type == -1, "invalid analog format");
      auto format = trimmed(std::string(p->data.begin(), p->data.end()));
      for (auto &c : format)
        c = char(std::toupper(static_cast<unsigned char>(c)));
      require(format.empty() || format == "SIGNED" || format == "UNSIGNED",
              "unknown analog representation");
      out.unsigned_analog = (format == "UNSIGNED");
    }
    double general = 1;
    if (const auto *p = param("ANALOG", "GEN_SCALE")) {
      require(p->type == 4 && p->data.size() == 4, "invalid analog general scale");
      general = n.real(p->data.data());
    }
    require(std::isfinite(general), "nonfinite analog general scale");
    auto calibration = [&](const char *name, bool offsets) {
      std::vector<double> values;
      for (unsigned b = 1; values.size() < channels; ++b) {
        const auto *p = param("ANALOG", std::string(name) + (b == 1 ? "" : std::to_string(b)));
        if (!p)
          break;
        require(p->type == (offsets ? 2 : 4), "invalid analog calibration type");
        for (std::size_t i = 0; i + p->type <= p->data.size() && values.size() < channels;
             i += p->type) {
          const auto *bytes = p->data.data() + i;
          const double v =
              offsets ? (out.unsigned_analog ? double(n.word(bytes))
                                             : double(static_cast<std::int16_t>(n.word(bytes))))
                      : general * n.real(bytes);
          require(std::isfinite(v), "nonfinite analog calibration");
          values.push_back(v);
        }
      }
      require(values.empty() || values.size() == channels, "missing analog calibration entries");
      values.resize(channels, offsets ? 0. : general);
      return values;
    };
    out.offset = calibration("OFFSET", true);
    out.gain = calibration("SCALE", false);
    auto strings = [&](const char *name) {
      std::vector<std::string> values;
      for (unsigned b = 1; values.size() < channels; ++b) {
        const auto *p = param("ANALOG", std::string(name) + (b == 1 ? "" : std::to_string(b)));
        if (!p)
          break;
        require(p->type == -1 && !p->dimensions.empty(), "invalid analog channel descriptions");
        const auto width = p->dimensions[0];
        if (!width)
          break;
        for (std::size_t i = 0; i + width <= p->data.size() && values.size() < channels; i += width)
          values.push_back(trimmed(std::string(p->data.begin() + i, p->data.begin() + i + width)));
      }
      values.resize(channels);
      return values;
    };
    out.info.analog_labels = strings("LABELS");
    out.info.analog_units = strings("UNITS");
    for (std::size_t j = 0; j < channels; ++j)
      if (out.info.analog_labels[j].empty())
        out.info.analog_labels[j] = "analog-" + std::to_string(j + 1);
  }
  require(out.start >= parameter_end && out.start <= size, "data start overlaps parameters");
  if (o.metres_per_unit)
    out.units = *o.metres_per_unit;
  else if (const auto p = param("POINT", "UNITS")) {
    require(p->type == -1, "invalid point unit");
    std::string u = trimmed(std::string(p->data.begin(), p->data.end()));
    for (auto &c : u)
      c = char(std::tolower(static_cast<unsigned char>(c)));
    const std::map<std::string, double> units{
        {"mm", .001}, {"cm", .01}, {"m", 1}, {"in", .0254}, {"ft", .3048}};
    const auto value = units.find(u);
    require(value != units.end(), "unknown point units; supply metres_per_unit");
    out.units = value->second;
  }
  require(std::isfinite(out.units) && out.units > 0, "invalid unit scale");
  for (unsigned block_id = 1; out.info.labels.size() < points; ++block_id) {
    const auto p = param("POINT", block_id == 1 ? "LABELS" : "LABELS" + std::to_string(block_id));
    if (!p)
      break;
    require(p->type == -1 && !p->dimensions.empty() && p->dimensions[0], "invalid marker labels");
    const auto width = p->dimensions[0];
    for (std::size_t i = 0; i + width <= p->data.size() && out.info.labels.size() < points;
         i += width)
      out.info.labels.push_back(
          trimmed(std::string(p->data.begin() + i, p->data.begin() + i + width)));
  }
  out.info.labels.resize(points);
  for (std::size_t i = 0; i < points; ++i)
    if (out.info.labels[i].empty())
      out.info.labels[i] = "marker-" + std::to_string(i + 1);
  return out;
}
} // namespace
C3dInfo visit_c3d(const std::filesystem::path &path, const C3dVisitor &visit, const C3dOptions &o) {
  const auto size = std::filesystem::file_size(path);
  if (size > o.max_file_bytes)
    throw std::length_error("C3D byte budget exceeded");
  require(o.basis.allFinite() &&
              (o.basis.transpose() * o.basis).isApprox(Eigen::Matrix3d::Identity(), 1e-8),
          "expected orthogonal coordinate basis");
  std::ifstream in(path, std::ios::binary);
  in.exceptions(std::ios::failbit | std::ios::badbit);
  const auto h = read_header(in, o, size);
  const std::size_t width = h.scale < 0 ? 4 : 2, row = (4 * h.points + h.analogs) * width;
  require(h.info.frames <= (size - h.start) / row, "truncated marker frames");
  if (!visit)
    return h.info;
  in.seekg(h.start);
  Bytes frame(row);
  C3dFrame f{Matrix<double>(h.points, 3), std::vector<double>(h.points)};
  f.analog.resize(h.info.analog_samples_per_frame, h.gain.size());
  for (std::size_t i = 0; i < h.info.frames; ++i) {
    in.read(reinterpret_cast<char *>(frame.data()), frame.size());
    for (std::size_t j = 0; j < h.points; ++j) {
      const auto p = frame.data() + 4 * j * width;
      auto scalar = [&](int k) {
        return width == 4 ? h.numbers.real(p + k * width)
                          : double(static_cast<std::int16_t>(h.numbers.word(p + k * width)));
      };
      const auto bits = scalar(3);
      if (!(bits >= 0 && bits <= 32767)) {
        f.residuals[j] = -1;
        f.positions.row(j).setConstant(std::numeric_limits<double>::quiet_NaN());
      } else {
        Eigen::Vector3d v(scalar(0), scalar(1), scalar(2));
        const double factor = (width == 2 ? h.scale : 1) * h.units;
        f.positions.row(j) = (o.basis * v * factor).transpose();
        require(f.positions.row(j).allFinite(), "nonfinite measured marker position");
        f.residuals[j] = (int(bits) & 255) * std::abs(h.scale) * h.units;
      }
    }
    for (std::size_t k = 0; k < h.analogs; ++k) {
      const auto *bytes = frame.data() + (4 * h.points + k) * width;
      const double raw = width == 4 ? h.numbers.real(bytes)
                         : h.unsigned_analog
                             ? double(h.numbers.word(bytes))
                             : double(static_cast<std::int16_t>(h.numbers.word(bytes)));
      const auto j = k % h.gain.size();
      f.analog.data()[k] = (raw - h.offset[j]) * h.gain[j];
    }
    visit(h.info, i, f);
  }
  return h.info;
}
C3dCapture load_c3d(const std::filesystem::path &path, const C3dOptions &options) {
  C3dCapture c;
  c.info =
      visit_c3d(path, [&](const auto &, auto, const auto &f) { c.frames.push_back(f); }, options);
  return c;
}
template <class S>
JointObservationInputT<S> c3d_observations(const C3dCapture &c,
                                           std::shared_ptr<const SkeletonT<S>> rig,
                                           const std::map<std::string, C3dBinding> &bindings) {
  require(rig && c.info.frames == c.frames.size() && c.info.frames &&
              std::isfinite(c.info.interval) && c.info.interval > 0,
          "invalid capture or fitting rig");
  JointObservationInputT<S> out;
  out.skeleton = rig;
  out.frames = c.info.frames;
  out.interval = c.info.interval;
  out.start = (c.info.first_frame ? c.info.first_frame - 1 : 0) * out.interval;
  std::set<std::string> found;
  std::vector<std::pair<std::size_t, SkinPointT<S>>> columns;
  for (std::size_t j = 0; j < c.info.labels.size(); ++j) {
    auto it = bindings.find(c.info.labels[j]);
    if (!bindings.empty() && it == bindings.end())
      continue;
    const auto joint = rig->find_joint(bindings.empty() ? c.info.labels[j] : it->second.joint);
    if (joint < 0 && bindings.empty())
      continue;
    require(joint >= 0 && found.insert(c.info.labels[j]).second,
            "unknown joint or ambiguous mapped label");
    Vec3<S> offset = Vec3<S>::Zero();
    if (it != bindings.end())
      offset = it->second.offset.template cast<S>();
    require(offset.allFinite(), "invalid marker offset");
    columns.emplace_back(j, joint_point<S>(joint, offset));
  }
  require(!columns.empty() && (bindings.empty() || found.size() == bindings.size()),
          "missing marker/joint correspondence");
  for (std::size_t i = 0; i < c.frames.size(); ++i) {
    const auto &f = c.frames[i];
    require(f.positions.rows() == Eigen::Index(c.info.labels.size()) && f.positions.cols() == 3 &&
                f.residuals.size() == c.info.labels.size(),
            "invalid marker frame");
    for (const auto &col : columns)
      if (f.residuals[col.first] >= 0) {
        const Vec3<S> v = f.positions.row(col.first).transpose().template cast<S>();
        require(v.allFinite(), "invalid visible marker");
        out.observations.positions.push_back({i, col.second, v, 1, c.info.labels[col.first]});
      }
  }
  require(!out.observations.positions.empty(), "capture has no observed mapped markers");
  return out;
}
template JointObservationInputT<float> c3d_observations(const C3dCapture &,
                                                        std::shared_ptr<const SkeletonT<float>>,
                                                        const std::map<std::string, C3dBinding> &);
template JointObservationInputT<double> c3d_observations(const C3dCapture &,
                                                         std::shared_ptr<const SkeletonT<double>>,
                                                         const std::map<std::string, C3dBinding> &);
} // namespace anima
