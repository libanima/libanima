// SPDX-License-Identifier: MPL-2.0
#pragma once
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#ifdef _WIN32
#include <io.h>
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#ifdef __APPLE__
#include <stdio.h>
#elif defined(__linux__)
#include <fcntl.h>
#include <sys/syscall.h>
#endif
#endif

namespace anima::detail {
inline bool reserve_directory(const std::filesystem::path &path) {
  std::error_code error;
  const bool created = std::filesystem::create_directory(path, error);
  if (error && error != std::errc::file_exists)
    throw std::filesystem::filesystem_error("Cannot create export directory", path, error);
  return created;
}

inline void write_file(const std::filesystem::path &file, const void *data, std::size_t size) {
  if (size > static_cast<std::uintmax_t>(std::numeric_limits<std::streamsize>::max()))
    throw std::length_error("Export exceeds stream size");
  std::ofstream stream(file, std::ios::binary);
  if (size)
    stream.write(static_cast<const char *>(data), static_cast<std::streamsize>(size));
  stream.close();
  if (!stream)
    throw std::runtime_error("Cannot write output: " + file.string());
}

class ScratchDirectory {
public:
  explicit ScratchDirectory(const std::filesystem::path &parent)
      : ScratchDirectory(
            parent,
            ".libanima-save-" +
                std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + "-") {
  }
  ScratchDirectory(const std::filesystem::path &parent, const std::string &prefix) {
    for (std::uint64_t i = 0;; ++i) {
      path_ = parent / (prefix + std::to_string(i));
      if (reserve_directory(path_))
        return;
    }
  }
  ScratchDirectory(const ScratchDirectory &) = delete;
  ScratchDirectory &operator=(const ScratchDirectory &) = delete;
  ~ScratchDirectory() {
    std::error_code ignored;
    if (!path_.empty())
      std::filesystem::remove_all(path_, ignored);
  }
  const std::filesystem::path &path() const { return path_; }
  void release() { path_.clear(); }

private:
  std::filesystem::path path_;
};

enum class SaveMode { Replace, Create };

inline std::filesystem::path output_target(std::filesystem::path destination, SaveMode mode) {
  namespace fs = std::filesystem;
  if (mode == SaveMode::Create) {
    if (fs::exists(fs::symlink_status(destination)))
      throw std::invalid_argument("Output already exists: " + destination.string());
    return destination;
  }
  std::set<fs::path> seen;
  while (fs::is_symlink(fs::symlink_status(destination))) {
    if (!seen.insert(fs::absolute(destination).lexically_normal()).second)
      throw std::runtime_error("Cyclic export symlink: " + destination.string());
    destination = destination.parent_path() / fs::read_symlink(destination);
  }
  const auto status = fs::status(destination);
  if (fs::exists(status) && !fs::is_regular_file(status))
    throw std::runtime_error("Expected a file for export: " + destination.string());
  return destination;
}

inline void prepare_replacement(const std::filesystem::path &staged,
                                const std::filesystem::path &destination) {
  const auto previous = std::filesystem::status(destination);
  if (std::filesystem::is_regular_file(previous)) {
#ifdef _WIN32
    const int access = ::_waccess(destination.c_str(), 2);
#else
    const int access = ::access(destination.c_str(), W_OK);
#endif
    if (access != 0)
      throw std::filesystem::filesystem_error("Cannot replace output", destination,
                                              std::error_code(errno, std::generic_category()));
    if (!staged.empty())
      std::filesystem::permissions(staged, previous.permissions());
  }
}

// The destination may have appeared while a video was being encoded.
inline void publish_new_file(const std::filesystem::path &source,
                             const std::filesystem::path &destination) {
#if defined(_WIN32)
  if (::MoveFileExW(source.c_str(), destination.c_str(), 0))
    return;
  throw std::filesystem::filesystem_error(
      "Cannot publish new output", destination,
      std::error_code(::GetLastError(), std::system_category()));
#elif defined(__APPLE__)
  if (::renamex_np(source.c_str(), destination.c_str(), RENAME_EXCL) == 0)
    return;
  if (errno != ENOTSUP && errno != EINVAL)
    throw std::filesystem::filesystem_error("Cannot publish new output", destination,
                                            std::error_code(errno, std::generic_category()));
#elif defined(__linux__) && defined(SYS_renameat2)
  if (::syscall(SYS_renameat2, AT_FDCWD, source.c_str(), AT_FDCWD, destination.c_str(), 1) == 0)
    return;
  if (errno != ENOSYS && errno != EOPNOTSUPP && errno != EINVAL)
    throw std::filesystem::filesystem_error("Cannot publish new output", destination,
                                            std::error_code(errno, std::generic_category()));
#endif
  std::filesystem::create_hard_link(source, destination);
}

class StagedOutput {
public:
  explicit StagedOutput(const std::filesystem::path &destination, SaveMode mode = SaveMode::Replace)
      : destination_(output_target(destination, mode)), directory_(destination_.parent_path()),
        path_(directory_.path() / destination.filename()), mode_(mode) {}
  const std::filesystem::path &path() const { return path_; }
  const std::filesystem::path &destination() const { return destination_; }
  void commit() {
    if (mode_ == SaveMode::Create)
      return publish_new_file(path_, destination_);
    prepare_replacement(path_, destination_);
    std::filesystem::rename(path_, destination_);
  }
private:
  std::filesystem::path destination_;
  ScratchDirectory directory_;
  std::filesystem::path path_;
  SaveMode mode_;
};

inline void save_bytes(const std::filesystem::path &path, const void *data, std::size_t size) {
  StagedOutput output(path);
  write_file(output.path(), data, size);
  output.commit();
}
} // namespace anima::detail
