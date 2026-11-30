// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "file_set.h"
#include <anima/export_group.h>
#include <iomanip>

namespace anima::detail {
class FrameRecording {
public:
  FrameRecording(const std::filesystem::path &path, bool require_empty)
      : target_(directory_for(path, require_empty)),
        scratch_(std::filesystem::exists(target_) ? target_ : target_.parent_path()),
        require_empty_(require_empty), timing_(scratch_.path() / "timing.csv") {
    timing_.exceptions(std::ios::failbit | std::ios::badbit);
    timing_.imbue(std::locale::classic());
    timing_ << "frame,motion_time,step_seconds\n" << std::setprecision(17);
  }
  const std::filesystem::path &directory() const { return scratch_.path(); }
  void record(std::size_t frame, double time, double step) {
    timing_ << frame << ',' << time << ',' << step << '\n';
  }
  void commit() {
    namespace fs = std::filesystem;
    timing_.close();
    std::vector<std::pair<fs::path, fs::path>> files;
    for (const auto &entry : fs::directory_iterator(scratch_.path()))
      files.emplace_back(entry.path(), target_ / entry.path().filename());
    const bool created = reserve_directory(target_);
    try {
      publish_files(files, target_ / ".libanima-recording-lock",
                    require_empty_ ? scratch_.path() : fs::path{});
    } catch (...) {
      if (created) {
        std::error_code ignored;
        fs::remove(target_, ignored); // Removes only an empty directory.
      }
      throw;
    }
  }

private:
  static std::filesystem::path directory_for(const std::filesystem::path &path,
                                             bool require_empty) {
    namespace fs = std::filesystem;
    if (path.empty())
      throw std::invalid_argument("Choose a sequence directory");
    auto target = fs::weakly_canonical(fs::absolute(path));
    if (!target.has_filename() && target != target.root_path())
      target = target.parent_path();
    if (fs::exists(target) && !fs::is_directory(target))
      throw std::invalid_argument("Expected a directory for the frame sequence");
    if (fs::exists(target / ".libanima-recording-lock"))
      recover_export_group(target, ExportGroup::FrameSequence);
    if (require_empty && fs::exists(target) && !fs::is_empty(target))
      throw std::invalid_argument("Capture directory must be empty");
    fs::create_directories(target.parent_path());
    return target;
  }
  std::filesystem::path target_;
  ScratchDirectory scratch_;
  bool require_empty_;
  std::ofstream timing_;
};
} // namespace anima::detail
