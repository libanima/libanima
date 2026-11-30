// SPDX-License-Identifier: MPL-2.0
#pragma once
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <vector>

namespace anima {
enum class ExportGroup {
  Workflow,
  Batch,
  FrameSequence,
  FeatureCsv,
  ObjSnapshot,
  BvhExchange,
  AcclaimPair,
  ViewerSession
};
/// Workflow, Batch, and FrameSequence take the directory. The other groups take the primary file.
/// Recovers a libanima journal left by a terminated writer before returning.
void recover_export_group(const std::filesystem::path &output, ExportGroup group);
/// Read a group using a streaming reader under the publication lock. The reader
/// may use an ordinary importer or publisher in the same directory.
void inspect_export_group(const std::filesystem::path &output, ExportGroup group,
                          const std::function<void()> &read);
/// Read related relative filenames from the same publication while holding the writer's lock.
/// The byte budget applies to their sum. Results follow the requested file order.
std::vector<std::vector<std::uint8_t>>
read_export_group(const std::filesystem::path &output, ExportGroup group,
                  const std::vector<std::filesystem::path> &files,
                  std::size_t max_bytes = 256 * 1024 * 1024);
/// Publish an independent directory for external readers that open related files separately.
/// The destination must be new. Its files retain their relative paths across subsequent saves.
void snapshot_export_group(const std::filesystem::path &output, ExportGroup group,
                           const std::vector<std::filesystem::path> &files,
                           const std::filesystem::path &destination,
                           std::size_t max_bytes = 256 * 1024 * 1024);
} // namespace anima
