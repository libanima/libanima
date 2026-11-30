// SPDX-License-Identifier: MPL-2.0
// See LICENSE in the libanima source distribution.
#include "file_extension.h"
#include "staged_output.h"
#include "viewer_internal.h"
#include <charconv>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <zlib.h>
#ifdef _WIN32
#include <process.h>
#else
#include <cerrno>
#include <spawn.h>
#include <sys/wait.h>
extern char **environ;
#endif
namespace anima {
namespace {
void integer(std::ostream &out, std::uint32_t v) {
  char b[4] = {char(v >> 24), char(v >> 16), char(v >> 8), char(v)};
  out.write(b, 4);
}
void chunk(std::ostream &out, const char *kind, const std::vector<unsigned char> &bytes) {
  integer(out, std::uint32_t(bytes.size()));
  out.write(kind, 4);
  auto crc = crc32(0, reinterpret_cast<const Bytef *>(kind), 4);
  if (!bytes.empty()) {
    out.write(reinterpret_cast<const char *>(bytes.data()), bytes.size());
    crc = crc32(crc, bytes.data(), uInt(bytes.size()));
  }
  integer(out, std::uint32_t(crc));
}
ViewerOptions capture_options(const ViewerCapture &s) {
  if (s.width < 640 || s.height < 360 || s.width > 8192 || s.height > 8192 ||
      !std::isfinite(s.fps) || s.fps <= 0 || s.fps > 240 || !std::isfinite(s.begin) ||
      !std::isfinite(s.end))
    throw std::invalid_argument("Invalid capture size, rate, or interval");
  ViewerOptions o;
  o.width = s.width;
  o.height = s.height;
  o.visible = false;
  o.show_controls = s.controls;
  o.show_labels = s.labels;
  o.samples = s.samples;
  o.throw_on_render_error = true;
  return o;
}
std::size_t sequence_length(const std::filesystem::path &directory) {
  std::vector<std::size_t> indices;
  for (const auto &entry : std::filesystem::directory_iterator(directory)) {
    const auto name = entry.path().filename().string();
    if (name.size() < 16 || name.compare(0, 6, "frame-") || entry.path().extension() != ".png")
      continue;
    const auto first = name.data() + 6, last = name.data() + name.size() - 4;
    std::size_t index = 0;
    const auto parsed = std::from_chars(first, last, index);
    if (parsed.ec == std::errc{} && parsed.ptr == last && (last - first == 6 || *first != '0'))
      indices.push_back(index);
  }
  std::sort(indices.begin(), indices.end());
  std::size_t count = indices.size();
  const auto manifest = directory / "timing.csv";
  if (std::filesystem::exists(manifest)) {
    std::ifstream times(manifest);
    std::string line;
    std::getline(times, line);
    if (!line.empty() && line.back() == '\r')
      line.pop_back();
    if (line != "frame,motion_time,step_seconds")
      throw std::invalid_argument("Invalid frame timing header");
    count = 0;
    while (std::getline(times, line)) {
      std::size_t index = 0;
      const auto end = line.data() + line.size();
      const auto parsed = std::from_chars(line.data(), end, index);
      if (parsed.ec != std::errc{} || parsed.ptr == end || *parsed.ptr != ',' || index != count)
        throw std::invalid_argument("Invalid frame index in timing.csv");
      ++count;
    }
    if (!times.eof() || count > indices.size())
      throw std::runtime_error("Missing recorded frames");
  }
  if (!count)
    throw std::invalid_argument("No PNG sequence to encode");
  for (std::size_t i = 0; i < count; ++i)
    if (indices[i] != i)
      throw std::invalid_argument("Missing frame " + std::to_string(i));
  return count;
}
template <class T> struct Restore {
  T &s;
  double time;
  bool playing, loop;
  float speed;
  explicit Restore(T &impl)
      : s(impl), time(impl.time), playing(impl.playing), loop(impl.loop), speed(impl.speed) {}
  ~Restore() {
    s.time = time;
    s.playing = playing;
    s.loop = loop;
    s.speed = speed;
  }
};
} // namespace
// RGB rows are supplied top to bottom. PPM remains available for older clients.
void write_viewer_image(const std::filesystem::path &path, int width, int height,
                        const std::vector<unsigned char> &rgb) {
  if (width <= 0 || height <= 0 || rgb.size() != std::size_t(width) * height * 3)
    throw std::invalid_argument("Invalid image buffer");
  const auto ext = detail::file_extension(path);
  if (ext != ".png" && ext != ".ppm")
    throw std::invalid_argument("Capture extension must be .png or .ppm");
  detail::StagedOutput output(path);
  std::ofstream out(output.path(), std::ios::binary);
  if (!out)
    throw std::runtime_error("Cannot write capture: " + path.string());
  if (ext == ".ppm") {
    out << "P6\n" << width << ' ' << height << "\n255\n";
    out.write(reinterpret_cast<const char *>(rgb.data()), rgb.size());
  } else {
    out.write("\211PNG\r\n\032\n", 8);
    std::vector<unsigned char> h(13, 0);
    for (int k = 0; k < 4; ++k) {
      h[k] = static_cast<unsigned char>(width >> (24 - 8 * k));
      h[4 + k] = static_cast<unsigned char>(height >> (24 - 8 * k));
    }
    h[8] = 8;
    h[9] = 2;
    chunk(out, "IHDR", h);
    const std::size_t stride = std::size_t(width) * 3;
    std::vector<unsigned char> scan((stride + 1) * height);
    for (int y = 0; y < height; ++y)
      std::copy_n(rgb.data() + y * stride, stride, scan.data() + y * (stride + 1) + 1);
    uLongf size = compressBound(scan.size());
    std::vector<unsigned char> compressed(size);
    if (compress2(compressed.data(), &size, scan.data(), scan.size(), 6) != Z_OK)
      throw std::runtime_error("PNG compression failed");
    compressed.resize(size);
    chunk(out, "IDAT", compressed);
    chunk(out, "IEND", {});
  }
  out.close();
  if (!out)
    throw std::runtime_error("Capture write failed");
  output.commit();
}
void encode_video(const std::filesystem::path &frames, const std::filesystem::path &output,
                  double fps, const std::filesystem::path &ffmpeg) {
  if (!std::isfinite(fps) || fps <= 0 || fps > 240 || ffmpeg.empty() ||
      detail::file_extension(output) != ".mp4")
    throw std::invalid_argument("Video needs positive fps, FFmpeg, and .mp4 output");
  if (std::filesystem::exists(std::filesystem::symlink_status(output)))
    throw std::invalid_argument("Video output already exists");
  const auto count = sequence_length(frames);
  detail::StagedOutput staged(output, detail::SaveMode::Create);
  std::ostringstream rate;
  rate << std::setprecision(17) << fps;
  std::vector<std::string> args{ffmpeg.string(),
                                "-nostdin",
                                "-hide_banner",
                                "-loglevel",
                                "error",
                                "-xerror",
                                "-n",
                                "-framerate",
                                rate.str(),
                                "-start_number",
                                "0",
                                "-i",
                                (std::filesystem::absolute(frames) / "frame-%06d.png").string(),
                                "-frames:v",
                                std::to_string(count),
                                "-c:v",
                                "libx264",
                                "-crf",
                                "18",
                                "-pix_fmt",
                                "yuv420p",
                                "-vf",
                                "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                                "-movflags",
                                "+faststart",
                                std::filesystem::absolute(staged.path()).string()};
  std::vector<char *> argv;
  for (auto &a : args)
    argv.push_back(a.data());
  argv.push_back(nullptr);
  int status;
#ifdef _WIN32
  status = int(_spawnvp(_P_WAIT, argv[0], argv.data()));
#else
  pid_t child;
  const int started = posix_spawnp(&child, argv[0], nullptr, nullptr, argv.data(), environ);
  if (started != 0)
    throw std::runtime_error("Cannot start FFmpeg; install it or supply its executable path");
  int waited;
  do {
    waited = waitpid(child, &status, 0);
  } while (waited < 0 && errno == EINTR);
  if (waited < 0 || !WIFEXITED(status))
    throw std::runtime_error("FFmpeg did not exit normally");
  status = WEXITSTATUS(status);
#endif
  if (status != 0 || !std::filesystem::is_regular_file(staged.path()) ||
      std::filesystem::file_size(staged.path()) == 0)
    throw std::runtime_error("FFmpeg encoding failed; captured frames remain available");
  staged.commit();
}
void Viewer::capture_image(const std::filesystem::path &path, const ViewerCapture &settings) {
  auto o = capture_options(settings);
  if (settings.begin < 0 || settings.begin > impl_->duration())
    throw std::invalid_argument("Image time outside motion");
  Restore restore(*impl_);
  set_time(settings.begin);
  set_playing(false);
  o.frame_limit = 1;
  o.capture = path;
  launch(o);
}
std::size_t Viewer::capture_sequence(const std::filesystem::path &directory,
                                     const ViewerCapture &settings) {
  auto o = capture_options(settings);
  const double end = settings.end < 0 ? impl_->duration() : settings.end;
  if (settings.begin < 0 || end <= settings.begin || end > impl_->duration() + 1e-9)
    throw std::invalid_argument("Capture interval outside motion");
  if (std::filesystem::exists(directory) && !std::filesystem::is_empty(directory))
    throw std::invalid_argument("Capture directory must be empty");
  const double count = std::ceil((end - settings.begin) * settings.fps - 1e-9);
  if (count < 1 || count > 1000000)
    throw std::invalid_argument("Invalid capture frame count");
  Restore restore(*impl_);
  set_time(settings.begin);
  set_playing(true);
  impl_->loop = false;
  impl_->speed = 1;
  o.frame_limit = int(count);
  o.fixed_step = 1 / settings.fps;
  o.sequence = directory;
  o.sequence_png = true;
  launch_impl(o, true);
  return std::size_t(count);
}
void Viewer::capture_video(const std::filesystem::path &path, const ViewerCapture &settings,
                           const std::filesystem::path &ffmpeg) {
  if (detail::file_extension(path) != ".mp4" || ffmpeg.empty())
    throw std::invalid_argument("Video needs .mp4 output and an FFmpeg executable");
  if (std::filesystem::exists(std::filesystem::symlink_status(path)))
    throw std::invalid_argument("Video output already exists");
  auto frames = std::filesystem::absolute(path).parent_path() /
                (path.stem().string() + "-frames-" +
                 std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  capture_sequence(frames, settings);
  try {
    encode_video(frames, path, settings.fps, ffmpeg);
  } catch (const std::exception &e) {
    throw std::runtime_error(std::string(e.what()) + "; frames: " + frames.string());
  }
  std::filesystem::remove_all(frames);
}
} // namespace anima
