// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "io.h"
#include "motion_input.h"
namespace anima {
/// Read a version-1 libanima.motion-input JSON description. It supplies the
/// skeleton, joint column names, start, interval, units, and orthogonal basis.
/// Arrays are explicit NPY files, named NPZ entries, or named CSV columns.
/// Float32 arrays are promoted to double; integer arrays are rejected. Rotation
/// and position arrays accept F x (JC) or F x J x C; confidence accepts F x J.
/// Relative array paths resolve beside the description. No model is executed.
SampledMotion read_rotation_tracks(const std::filesystem::path &description,
                                   const ArrayReadOptions &options = {});
JointObservationInput read_position_tracks(const std::filesystem::path &description,
                                           const ArrayReadOptions &options = {});
/// Resolved metadata and array paths, for provenance and overwrite protection.
std::vector<std::filesystem::path> motion_input_files(const std::filesystem::path &description,
                                                      const ArrayReadOptions &options = {});
} // namespace anima
