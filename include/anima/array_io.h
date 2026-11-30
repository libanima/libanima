// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once
#include "types.h"
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
namespace anima {
enum class ArrayType {
  Float32,
  Float64,
  Int8,
  Int16,
  Int32,
  Int64,
  UInt8,
  UInt16,
  UInt32,
  UInt64,
  Bool
};
std::size_t element_bytes(ArrayType type);
/// Owned, C-contiguous, native-endian numeric bytes. Scalar shape {} has one value;
/// a zero dimension creates an empty array. No object, string, or structured dtypes.
struct NumericArray {
  ArrayType type = ArrayType::Float64;
  std::vector<std::size_t> shape;
  std::vector<std::uint8_t> bytes;
  std::size_t elements() const;
};
void validate(const NumericArray &array);
struct ArrayReadOptions {
  std::size_t max_bytes = 512ull * 1024 * 1024, max_entries = 100000;
};
template <class T> constexpr ArrayType array_type() {
  if constexpr (std::is_same<T, float>::value)
    return ArrayType::Float32;
  else if constexpr (std::is_same<T, double>::value)
    return ArrayType::Float64;
  else if constexpr (std::is_same<T, std::int8_t>::value)
    return ArrayType::Int8;
  else if constexpr (std::is_same<T, std::int16_t>::value)
    return ArrayType::Int16;
  else if constexpr (std::is_same<T, std::int32_t>::value)
    return ArrayType::Int32;
  else if constexpr (std::is_same<T, std::int64_t>::value)
    return ArrayType::Int64;
  else if constexpr (std::is_same<T, std::uint8_t>::value)
    return ArrayType::UInt8;
  else if constexpr (std::is_same<T, std::uint16_t>::value)
    return ArrayType::UInt16;
  else if constexpr (std::is_same<T, std::uint32_t>::value)
    return ArrayType::UInt32;
  else if constexpr (std::is_same<T, std::uint64_t>::value)
    return ArrayType::UInt64;
  else {
    static_assert(!std::is_same<T, T>::value, "Unsupported numerical array type");
  }
}
template <class T>
NumericArray numeric_array(const std::vector<T> &values, std::vector<std::size_t> shape) {
  NumericArray a;
  a.type = array_type<T>();
  a.shape = std::move(shape);
  a.bytes.resize(values.size() * sizeof(T));
  if (!values.empty())
    std::memcpy(a.bytes.data(), values.data(), a.bytes.size());
  validate(a);
  return a;
}
template <class T> std::vector<T> array_values(const NumericArray &a) {
  validate(a);
  if (a.type != array_type<T>())
    throw std::invalid_argument("Array dtype mismatch; no implicit conversion");
  std::vector<T> v(a.elements());
  if (!v.empty())
    std::memcpy(v.data(), a.bytes.data(), a.bytes.size());
  return v;
}
template <class S> NumericArray numeric_array(const Matrix<S> &matrix) {
  NumericArray a;
  a.type = array_type<S>();
  a.shape = {std::size_t(matrix.rows()), std::size_t(matrix.cols())};
  a.bytes.resize(std::size_t(matrix.size()) * sizeof(S));
  if (matrix.size())
    std::memcpy(a.bytes.data(), matrix.data(), a.bytes.size());
  return a;
}
template <class S> Matrix<S> array_matrix(const NumericArray &a) {
  validate(a);
  if (a.type != array_type<S>() || a.shape.size() != 2 ||
      a.shape[0] > std::size_t(std::numeric_limits<Eigen::Index>::max()) ||
      a.shape[1] > std::size_t(std::numeric_limits<Eigen::Index>::max()))
    throw std::invalid_argument("Expected compatible two-dimensional numeric array");
  Matrix<S> m(a.shape[0], a.shape[1]);
  if (m.size())
    std::memcpy(m.data(), a.bytes.data(), a.bytes.size());
  return m;
}
/// NPY v1/v2/v3 reading; endian and Fortran layout converted explicitly to native C order.
/// Writes little-endian NPY v1 or v2. Header and data sizes are checked before allocation.
NumericArray read_npy(const std::filesystem::path &path, const ArrayReadOptions &options = {});
void write_npy(const std::filesystem::path &path, const NumericArray &array);
/// Reads ZIP stored/deflate entries, checking CRC and size budgets. Rejects encryption,
/// multi-disk archives. Single-disk ZIP64 directories and NumPy ZIP64 local
/// headers with ordinary central records are supported. No entries are extracted to disk.
std::map<std::string, NumericArray> read_npz(const std::filesystem::path &path,
                                             const ArrayReadOptions &options = {});
void write_npz(const std::filesystem::path &path, const std::map<std::string, NumericArray> &arrays,
               bool compress = true);
struct CsvTable {
  std::vector<std::string> columns;
  Matrix<double> values;
};
/// RFC 4180 quoted header, finite numeric rows, round-trip double precision.
CsvTable read_csv(const std::filesystem::path &path, const ArrayReadOptions &options = {});
void write_csv(const std::filesystem::path &path, const CsvTable &table);
} // namespace anima
