// SPDX-License-Identifier: MPL-2.0
#include "file_edit.h"
#include "file_set.h"
#include <algorithm>
#include <anima/export_group.h>
#include <array>
#include <cwctype>
#include <iomanip>
#ifndef _WIN32
#include <fcntl.h>
#include <sys/file.h>
#endif

namespace anima {
namespace fs = std::filesystem;
namespace {
class DirectoryLock {
public:
  explicit DirectoryLock(const fs::path &path) : directory(fs::canonical(path)) {
    if (held.count(directory))
      return;
#ifdef _WIN32
    auto name = fs::canonical(path).wstring();
    std::uint64_t hash = 14695981039346656037ull;
    for (auto c : name) {
      hash ^= static_cast<std::uint64_t>(std::towlower(c));
      hash *= 1099511628211ull;
    }
    const auto key = std::wstring(L"Local\\libanima-output-") + std::to_wstring(hash);
    handle = CreateMutexW(nullptr, FALSE, key.c_str());
    if (!handle)
      throw std::runtime_error("Cannot create output mutex");
    auto result = WaitForSingleObject(handle, INFINITE);
    if (result != WAIT_OBJECT_0 && result != WAIT_ABANDONED) {
      CloseHandle(handle);
      throw std::runtime_error("Cannot lock output directory");
    }
#else
    fd = open(path.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (fd < 0)
      throw fs::filesystem_error("Cannot open output directory", path,
                                 std::error_code(errno, std::generic_category()));
    int rc;
    do {
      rc = flock(fd, LOCK_EX);
    } while (rc && errno == EINTR);
    if (rc) {
      const auto err = std::error_code(errno, std::generic_category());
      close(fd);
      throw fs::filesystem_error("Cannot lock output directory", path, err);
    }
#endif
    held.insert(directory);
    owner = true;
  }
  DirectoryLock(const DirectoryLock &) = delete;
  ~DirectoryLock() {
    if (!owner)
      return;
    held.erase(directory);
#ifdef _WIN32
    ReleaseMutex(handle);
    CloseHandle(handle);
#else
    close(fd);
#endif
  }

private:
  inline static thread_local std::set<fs::path> held;
  fs::path directory;
  bool owner = false;
#ifdef _WIN32
  HANDLE handle;
#else
  int fd;
#endif
};
using FilePair = std::pair<fs::path, fs::path>;
fs::path checked_relative(const fs::path &relative) {
  if (relative.empty() || relative.has_root_path() || relative == "." ||
      std::find(relative.begin(), relative.end(), fs::path("..")) != relative.end())
    throw std::invalid_argument("Expected a filename inside the output directory");
  return relative;
}
void snapshot(const fs::path &source, const fs::path &destination) {
  // A stable copy also detects unrelated in-place edits after a writer exits.
  fs::copy_file(source, destination);
}
void sync_file(const fs::path &path, bool directory = false) {
#ifdef _WIN32
  // Directory entries are moved with MOVEFILE_WRITE_THROUGH below.
  if (directory)
    return;
  HANDLE file = CreateFileW(path.c_str(), GENERIC_WRITE,
                            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (file == INVALID_HANDLE_VALUE)
    throw fs::filesystem_error("Cannot open export for flushing", path,
                               std::error_code(GetLastError(), std::system_category()));
  const bool ok = FlushFileBuffers(file);
  const auto err = GetLastError();
  CloseHandle(file);
  if (!ok)
    throw fs::filesystem_error("Cannot flush export", path,
                               std::error_code(err, std::system_category()));
#else
  const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC | (directory ? O_DIRECTORY : 0));
  if (fd < 0)
    throw fs::filesystem_error("Cannot open export for flushing", path,
                               std::error_code(errno, std::generic_category()));
  int result;
  do {
    result = fsync(fd);
  } while (result < 0 && errno == EINTR);
  const auto err = errno;
  close(fd);
  if (result < 0)
    throw fs::filesystem_error("Cannot flush export", path,
                               std::error_code(err, std::generic_category()));
#endif
}
void journal_rename(const fs::path &from, const fs::path &to) {
#ifdef _WIN32
  if (!MoveFileExW(from.c_str(), to.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
    throw fs::filesystem_error("Cannot move export journal", from, to,
                               std::error_code(GetLastError(), std::system_category()));
#else
  fs::rename(from, to);
#endif
}
bool same_file(const fs::path &a, const fs::path &b) {
  if (!fs::is_regular_file(a) || !fs::is_regular_file(b))
    return false;
  if (fs::equivalent(a, b))
    return true;
  if (fs::file_size(a) != fs::file_size(b))
    return false;
  std::ifstream x(a, std::ios::binary), y(b, std::ios::binary);
  x.exceptions(std::ios::badbit);
  y.exceptions(std::ios::badbit);
  if (!x || !y)
    throw std::runtime_error("Cannot compare saved file");
  std::array<char, 16384> left{}, right{};
  do {
    x.read(left.data(), left.size());
    y.read(right.data(), right.size());
    if (x.gcount() != y.gcount() ||
        !std::equal(left.begin(), left.begin() + x.gcount(), right.begin()))
      return false;
  } while (x && y);
  return x.eof() && y.eof();
}
struct Item {
  fs::path destination, staged;
  bool existed;
};
const char *signature = "libanima-file-group-1";
std::vector<Item> read_journal(const fs::path &path) {
  std::ifstream in(path, std::ios::binary);
  std::string magic;
  if (!std::getline(in, magic) || magic != signature)
    throw std::runtime_error("Unrecognized export journal: " + path.string());
  std::vector<Item> items;
  std::string dest, stage;
  bool existed;
  while (in >> std::ws && in.peek() != std::char_traits<char>::eof()) {
    if (!(in >> std::quoted(dest) >> std::quoted(stage) >> existed))
      throw std::runtime_error("Unreadable export journal: " + path.string());
    items.push_back({checked_relative(fs::u8path(dest)), fs::u8path(stage), existed});
  }
  if (!in.eof() || items.empty())
    throw std::runtime_error("Invalid export journal");
  return items;
}
void discard_stage(const fs::path &stage, const fs::path &saved_new) {
  const auto parent = stage.parent_path();
  if (parent.filename().string().rfind(".libanima-save-", 0) != 0)
    return;
  if (fs::is_regular_file(stage) && same_file(stage, saved_new))
    fs::remove(stage);
  std::error_code ignored;
  fs::remove(parent, ignored); // Removes only an empty staging directory.
}
void recover(const fs::path &lock) {
  if (!fs::exists(fs::symlink_status(lock)))
    return;
  if (fs::symlink_status(lock).type() != fs::file_type::directory)
    throw std::runtime_error("Unexpected export lock: " + lock.string());
  const bool committed = fs::is_regular_file(fs::symlink_status(lock / "committed"));
  const auto manifest = lock / (committed ? "committed" : "journal");
  if (!fs::is_regular_file(fs::symlink_status(manifest))) {
    if (fs::is_empty(lock)) {
      fs::remove(lock);
      return;
    }
    throw std::runtime_error("Unrecognized export lock retained: " + lock.string());
  }
  auto items = read_journal(manifest);
  for (std::size_t i = 0; i < items.size(); ++i) {
    const auto &item = items[i];
    const auto newer = lock / ("new-" + std::to_string(i));
    if (!committed) {
      const auto dest =
          detail::output_target(lock.parent_path() / item.destination, detail::SaveMode::Replace);
      const auto old = lock / ("old-" + std::to_string(i));
      const bool exists = fs::exists(dest);
      if (item.existed && !same_file(dest, old)) {
        if (exists && !same_file(dest, newer))
          throw std::runtime_error("Output changed independently during recovery: " +
                                   dest.string());
        detail::StagedOutput restore(dest);
        fs::copy_file(old, restore.path());
        sync_file(restore.path());
        restore.commit();
        sync_file(dest.parent_path(), true);
      } else if (!item.existed && exists && same_file(dest, newer)) {
        fs::remove(dest);
        sync_file(dest.parent_path(), true);
      }
    }
    discard_stage(item.staged, newer);
  }
  // Atomically detach the journal before cleanup. A second recovery never sees half its backups.
  detail::ScratchDirectory retired(lock.parent_path(), ".libanima-retired-");
  journal_rename(lock, retired.path() / "group");
  sync_file(lock.parent_path(), true);
}
// A workflow may publish related files below its root. Keep their directories
// locked until commit, including directories recorded by an interrupted writer.
void while_locked(const fs::path &lock, std::set<fs::path> directories,
                  const std::function<void()> &action) {
  const auto root = lock.parent_path();
  for (const char *name : {"committed", "journal"}) {
    const auto record = lock / name;
    if (fs::is_regular_file(fs::symlink_status(record))) {
      for (const auto &entry : read_journal(record))
        directories.insert(fs::canonical((root / entry.destination).parent_path()));
      break;
    }
  }
  directories.erase(fs::canonical(root));
  std::vector<std::unique_ptr<DirectoryLock>> children;
  for (const auto &dir : directories)
    children.emplace_back(std::make_unique<DirectoryLock>(dir));
  recover(lock);
  action();
}
void with_publication(const fs::path &identity, const std::set<fs::path> &directories,
                      const std::function<void()> &action) {
  auto root = fs::canonical(identity.parent_path());
  const auto lock = root / identity.filename();
  for (;;) {
    fs::path interrupted;
    {
      DirectoryLock guard(root);
      // A reader which acquired its own directory after an outer writer died
      // can encounter the outer journal. Release the child before taking its parent.
      for (auto parent = root;; parent = parent.parent_path()) {
        for (const char *name : {".libanima-workflow-lock", ".libanima-batch-lock"}) {
          const auto enclosing = parent / name;
          if (enclosing != lock && fs::is_directory(fs::symlink_status(enclosing)) &&
              (fs::is_regular_file(fs::symlink_status(enclosing / "journal")) ||
               fs::is_regular_file(fs::symlink_status(enclosing / "committed"))))
            interrupted = enclosing;
        }
        if (parent == parent.root_path())
          break;
      }
      if (interrupted.empty()) {
        while_locked(lock, directories, action);
        return;
      }
    }
    DirectoryLock guard(interrupted.parent_path());
    while_locked(interrupted, {}, [] {});
  }
}
fs::path group_lock(const fs::path &path, ExportGroup group) {
  if (path.empty())
    throw std::invalid_argument("Missing export location");
  switch (group) {
  case ExportGroup::Workflow:
    return fs::absolute(path) / ".libanima-workflow-lock";
  case ExportGroup::Batch:
    return fs::absolute(path) / ".libanima-batch-lock";
  case ExportGroup::FrameSequence:
    return fs::absolute(path) / ".libanima-recording-lock";
  case ExportGroup::BvhExchange:
  case ExportGroup::AcclaimPair:
  case ExportGroup::ViewerSession:
  case ExportGroup::ObjSnapshot:
  case ExportGroup::FeatureCsv: {
    auto lock = fs::absolute(path);
    lock += ".libanima-lock";
    return lock;
  }
  }
  throw std::invalid_argument("Unknown export group");
}
} // namespace
namespace detail {
void edit_existing_file(const fs::path &path, const std::function<void()> &edit) {
  auto journal = fs::weakly_canonical(fs::absolute(path));
  journal += ".libanima-lock";
  with_publication(journal, {}, edit);
}
void publish_files(const std::vector<FilePair> &files, const fs::path &lock_path,
                   const fs::path &allowed, const std::function<void(std::size_t)> &after_publish,
                   const std::function<void()> &before_publish) {
  if (files.empty())
    return;
  const auto lock = fs::absolute(lock_path).lexically_normal();
  const auto root = lock.parent_path();
  std::set<fs::path> directories;
  for (const auto &file : files)
    directories.insert(fs::canonical(fs::absolute(file.second).parent_path()));
  with_publication(lock, directories, [&] {
    if (before_publish)
      before_publish();
    if (!allowed.empty())
      for (const auto &entry : fs::directory_iterator(root))
        if (!fs::equivalent(entry.path(), allowed))
          throw std::invalid_argument("Capture directory must be empty");
    ScratchDirectory prep(root, ".libanima-journal-");
    std::vector<fs::path> targets;
    std::set<fs::path> distinct;
    std::ofstream journal(prep.path() / "journal", std::ios::binary);
    journal.exceptions(std::ios::badbit | std::ios::failbit);
    journal << signature << '\n';
    for (const auto &file : files) {
      const auto relative =
          checked_relative(fs::absolute(file.second).lexically_normal().lexically_relative(root));
      const auto dest = output_target(fs::absolute(file.second), SaveMode::Replace);
      const auto canonical = fs::weakly_canonical(dest);
      if ((!file.first.empty() && !fs::is_regular_file(file.first)) ||
          canonical == fs::weakly_canonical(lock) || !distinct.insert(canonical).second)
        throw std::invalid_argument("Invalid file set for export");
      prepare_replacement(file.first, dest);
      const auto suffix = std::to_string(targets.size());
      if (!file.first.empty())
        snapshot(file.first, prep.path() / ("new-" + suffix));
      if (fs::exists(dest))
        snapshot(dest, prep.path() / ("old-" + suffix));
      journal << std::quoted(relative.generic_u8string()) << ' '
              << std::quoted(file.first.empty() ? std::string{}
                                                : fs::absolute(file.first).generic_u8string())
              << ' ' << fs::exists(dest) << '\n';
      targets.push_back(dest);
    }
    journal.close();
    for (const auto &entry : fs::directory_iterator(prep.path()))
      sync_file(entry.path());
    for (const auto &file : files)
      if (!file.first.empty())
        sync_file(file.first);
    sync_file(prep.path(), true);
    journal_rename(prep.path(), lock);
    prep.release();
    try {
      sync_file(root, true);
      for (std::size_t i = 0; i < files.size(); ++i) {
        if (files[i].first.empty())
          fs::remove(targets[i]);
        else if (fs::exists(lock / ("old-" + std::to_string(i))))
          journal_rename(files[i].first, targets[i]);
        else
          publish_new_file(files[i].first, targets[i]);
        if (after_publish)
          after_publish(i + 1);
      }
      std::set<fs::path> directories;
      for (const auto &dest : targets)
        directories.insert(dest.parent_path());
      for (const auto &dir : directories)
        sync_file(dir, true);
      journal_rename(lock / "journal", lock / "committed");
      sync_file(lock, true);
    } catch (...) {
      recover(lock);
      throw;
    }
    recover(lock);
  });
}
} // namespace detail
void recover_export_group(const fs::path &output, ExportGroup group) {
  const auto lock = group_lock(output, group);
  with_publication(lock, {}, [] {});
}
void inspect_export_group(const fs::path &output, ExportGroup group,
                          const std::function<void()> &read) {
  if (!read)
    throw std::invalid_argument("Expected an export group reader");
  const auto lock = group_lock(output, group);
  with_publication(lock, {}, read);
}
std::vector<std::vector<std::uint8_t>> read_export_group(const fs::path &output, ExportGroup group,
                                                         const std::vector<fs::path> &files,
                                                         std::size_t max_bytes) {
  const auto lock = group_lock(output, group);
  std::vector<std::vector<std::uint8_t>> out;
  with_publication(lock, {}, [&] {
    for (const auto &f : files) {
      const auto path = lock.parent_path() / checked_relative(f);
      auto size = fs::file_size(path);
      if (size > max_bytes ||
          size > static_cast<std::uintmax_t>(std::numeric_limits<std::streamsize>::max()))
        throw std::length_error("Export snapshot exceeds byte budget");
      std::ifstream in(path, std::ios::binary);
      in.exceptions(std::ios::badbit | std::ios::failbit);
      auto &data = out.emplace_back(static_cast<std::size_t>(size));
      if (size)
        in.read(reinterpret_cast<char *>(data.data()), static_cast<std::streamsize>(size));
      max_bytes -= static_cast<std::size_t>(size);
    }
  });
  return out;
}
void snapshot_export_group(const fs::path &output, ExportGroup group,
                           const std::vector<fs::path> &files, const fs::path &destination,
                           std::size_t max_bytes) {
  if (files.empty() || destination.empty())
    throw std::invalid_argument("Missing snapshot files or destination");
  const fs::path dest = fs::absolute(destination).lexically_normal();
  if (fs::exists(fs::symlink_status(dest)))
    throw std::invalid_argument("Snapshot destination is occupied");
  const auto lock = group_lock(output, group);
  std::set<fs::path> names;
  detail::ScratchDirectory staged(dest.parent_path());
  with_publication(lock, {}, [&] {
    for (const auto &file : files) {
      auto relative = checked_relative(file).lexically_normal();
      if (!names.insert(relative).second)
        throw std::invalid_argument("Duplicate snapshot path");
      const auto from = lock.parent_path() / relative;
      if (!fs::is_regular_file(from))
        throw std::invalid_argument("Snapshot member must be a regular file");
      const auto length = fs::file_size(from);
      if (length > max_bytes)
        throw std::length_error("Export snapshot exceeds byte budget");
      max_bytes -= std::size_t(length);
      auto to = staged.path() / relative;
      fs::create_directories(to.parent_path());
      fs::copy_file(from, to);
      sync_file(to);
    }
  });
  for (const auto &dir : fs::recursive_directory_iterator(staged.path()))
    if (dir.is_directory())
      sync_file(dir.path(), true);
  sync_file(staged.path(), true);
  detail::publish_new_file(staged.path(), dest);
  staged.release();
  sync_file(dest.parent_path(), true);
}
} // namespace anima
