// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include "staged_output.h"
#include <anima/mapping_io.h>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
namespace anima {
namespace {
std::ofstream writer(const std::filesystem::path &path) {
  std::ofstream file(path);
  if (!file)
    throw std::runtime_error("Cannot open mapping output: " + path.string());
  file.imbue(std::locale::classic());
  file << std::setprecision(std::numeric_limits<double>::max_digits10);
  return file;
}
std::ifstream reader(const std::filesystem::path &path, const char *header) {
  std::ifstream file(path);
  if (!file)
    throw std::runtime_error("Cannot open mapping input: " + path.string());
  file.imbue(std::locale::classic());
  std::string line;
  if (!std::getline(file, line))
    throw std::invalid_argument("Missing mapping header");
  if (!line.empty() && line.back() == '\r')
    line.pop_back();
  if (line != header)
    throw std::invalid_argument("Unsupported mapping header");
  return file;
}
std::vector<double> row(const std::string &line, size_t columns) {
  std::istringstream input(line);
  input.imbue(std::locale::classic());
  std::vector<double> values;
  for (size_t k = 0; k < columns; ++k) {
    double x;
    if (!(input >> x))
      throw std::invalid_argument("Invalid mapping number");
    values.push_back(x);
    if (k + 1 < columns) {
      char separator;
      if (!(input >> separator) || separator != ',')
        throw std::invalid_argument("Invalid mapping separator");
    }
  }
  input >> std::ws;
  if (!input.eof())
    throw std::invalid_argument("Extra mapping columns");
  return values;
}
} // namespace
void save_time_map(const std::filesystem::path &path, const TimeMap &map) {
  validate(map);
  detail::StagedOutput output(path);
  auto file = writer(output.path());
  file << "libanima_time_map_v1,output_seconds,source_seconds\n";
  for (size_t k = 0; k < map.output_times.size(); ++k)
    file << map.output_times[k] << ',' << map.source_times[k] << '\n';
  file.close();
  if (!file)
    throw std::runtime_error("Cannot write time map");
  output.commit();
}
TimeMap load_time_map(const std::filesystem::path &path) {
  auto file = reader(path, "libanima_time_map_v1,output_seconds,source_seconds");
  TimeMap map;
  std::string line;
  while (std::getline(file, line)) {
    auto v = row(line, 2);
    map.output_times.push_back(v[0]);
    map.source_times.push_back(v[1]);
  }
  if (!file.eof())
    throw std::runtime_error("Cannot read time map");
  validate(map);
  return map;
}
template <class S>
void save_rigid_transform(const std::filesystem::path &path, const TransformT<S> &t) {
  (void)inverse_rigid(t);
  detail::StagedOutput output(path);
  auto file = writer(output.path());
  file << "libanima_rigid_transform_v1\n";
  auto m = t.matrix();
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 4; ++j) {
      if (j)
        file << ',';
      file << m(i, j);
    }
    file << '\n';
  }
  file.close();
  if (!file)
    throw std::runtime_error("Cannot write rigid transform");
  output.commit();
}
template <class S> TransformT<S> load_rigid_transform(const std::filesystem::path &path) {
  auto file = reader(path, "libanima_rigid_transform_v1");
  Mat4<S> m;
  std::string line;
  for (int i = 0; i < 4; ++i) {
    if (!std::getline(file, line))
      throw std::invalid_argument("Incomplete rigid transform");
    auto v = row(line, 4);
    for (int j = 0; j < 4; ++j)
      m(i, j) = S(v[j]);
  }
  if (std::getline(file, line))
    throw std::invalid_argument("Extra rigid transform rows");
  if (!file.eof())
    throw std::runtime_error("Cannot read rigid transform");
  auto t = decompose_trs(m);
  (void)inverse_rigid(t);
  return t;
}
template void save_rigid_transform(const std::filesystem::path &, const TransformT<float> &);
template void save_rigid_transform(const std::filesystem::path &, const TransformT<double> &);
template TransformT<float> load_rigid_transform(const std::filesystem::path &);
template TransformT<double> load_rigid_transform(const std::filesystem::path &);
} // namespace anima
