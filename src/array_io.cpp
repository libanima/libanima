// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include "array_io_internal.h"
#include "staged_output.h"
#include <algorithm>
#include <anima/array_io.h>
#include <fstream>
#include <iomanip>
#include <regex>
#include <sstream>
#include <zlib.h>
namespace anima {
std::size_t element_bytes(ArrayType t) {
  switch (t) {
  case ArrayType::Float32:
  case ArrayType::Int32:
  case ArrayType::UInt32:
    return 4;
  case ArrayType::Float64:
  case ArrayType::Int64:
  case ArrayType::UInt64:
    return 8;
  case ArrayType::Int16:
  case ArrayType::UInt16:
    return 2;
  case ArrayType::Int8:
  case ArrayType::UInt8:
  case ArrayType::Bool:
    return 1;
  }
  throw std::invalid_argument("Unknown array type");
}
std::size_t NumericArray::elements() const {
  std::size_t n = 1;
  for (auto d : shape) {
    if (d && n > std::numeric_limits<std::size_t>::max() / d)
      throw std::length_error("Array shape overflow");
    n *= d;
  }
  return n;
}
void validate(const NumericArray &a) {
  const auto size = element_bytes(a.type), n = a.elements();
  if (n > std::numeric_limits<std::size_t>::max() / size || a.bytes.size() != n * size)
    throw std::invalid_argument("Array byte/shape mismatch");
  if (a.type == ArrayType::Bool)
    for (auto b : a.bytes)
      if (b > 1)
        throw std::invalid_argument("Boolean array values must be zero or one");
}
namespace detail {
Bytes read_bytes(const std::filesystem::path &p, std::size_t max) {
  std::ifstream f(p, std::ios::binary | std::ios::ate);
  if (!f)
    throw std::runtime_error("Cannot open input: " + p.string());
  auto n = f.tellg();
  if (n < 0 || std::uintmax_t(n) > max)
    throw std::length_error("Input exceeds byte budget");
  Bytes out(static_cast<std::size_t>(n));
  f.seekg(0);
  if (!out.empty() && !f.read(reinterpret_cast<char *>(out.data()), std::streamsize(out.size())))
    throw std::runtime_error("Truncated input");
  return out;
}
void write_bytes(const std::filesystem::path &p, const Bytes &bytes) {
  save_bytes(p, bytes.data(), bytes.size());
}
std::uint64_t read_le(const Bytes &b, std::size_t p, int n) {
  if (p > b.size() || std::size_t(n) > b.size() - p)
    throw std::runtime_error("Truncated binary header");
  std::uint64_t out = 0;
  for (int i = 0; i < n; ++i)
    out |= std::uint64_t(b[p + i]) << (8 * i);
  return out;
}
void put(Bytes &b, std::uint64_t v, int n) {
  for (int i = 0; i < n; ++i)
    b.push_back(std::uint8_t(v >> (8 * i)));
}
bool little() {
  std::uint16_t n = 1;
  return *reinterpret_cast<std::uint8_t *>(&n) == 1;
}
std::string descriptor(ArrayType t) {
  switch (t) {
  case ArrayType::Float32:
    return "<f4";
  case ArrayType::Float64:
    return "<f8";
  case ArrayType::Int8:
    return "|i1";
  case ArrayType::Int16:
    return "<i2";
  case ArrayType::Int32:
    return "<i4";
  case ArrayType::Int64:
    return "<i8";
  case ArrayType::UInt8:
    return "|u1";
  case ArrayType::UInt16:
    return "<u2";
  case ArrayType::UInt32:
    return "<u4";
  case ArrayType::UInt64:
    return "<u8";
  case ArrayType::Bool:
    return "|b1";
  }
  throw std::invalid_argument("Unknown dtype");
}
ArrayType dtype(const std::string &d) {
  for (auto t : {ArrayType::Float32, ArrayType::Float64, ArrayType::Int8, ArrayType::Int16,
                 ArrayType::Int32, ArrayType::Int64, ArrayType::UInt8, ArrayType::UInt16,
                 ArrayType::UInt32, ArrayType::UInt64, ArrayType::Bool})
    if (d.size() == 3 && descriptor(t).substr(1) == d.substr(1))
      return t;
  throw std::invalid_argument("Unsupported NPY dtype: " + d);
}
Bytes encode_npy(const NumericArray &a) {
  validate(a);
  std::ostringstream shape;
  shape << '(';
  for (auto n : a.shape)
    shape << n << ", ";
  shape << ')';
  std::string header = "{'descr': '" + descriptor(a.type) +
                       "', 'fortran_order': False, 'shape': " + shape.str() + ", }";
  int version = header.size() + 64 < 65536 ? 1 : 2;
  const std::size_t prefix = version == 1 ? 10 : 12;
  header.append((64 - (prefix + header.size() + 1) % 64) % 64, ' ');
  header += '\n';
  if (header.size() > std::numeric_limits<std::uint32_t>::max())
    throw std::length_error("NPY header too large");
  Bytes out = {0x93, 'N', 'U', 'M', 'P', 'Y', std::uint8_t(version), 0};
  put(out, header.size(), version == 1 ? 2 : 4);
  out.insert(out.end(), header.begin(), header.end());
  const auto first = out.size();
  out.insert(out.end(), a.bytes.begin(), a.bytes.end());
  if (!little() && element_bytes(a.type) > 1)
    for (std::size_t i = first; i < out.size(); i += element_bytes(a.type))
      std::reverse(out.begin() + i, out.begin() + i + element_bytes(a.type));
  return out;
}
NumericArray decode_npy(const Bytes &b, const ArrayReadOptions &o) {
  if (b.size() < 10 || b[0] != 0x93 || std::string(b.begin() + 1, b.begin() + 6) != "NUMPY" ||
      b[7] != 0 || b[6] < 1 || b[6] > 3)
    throw std::runtime_error("Invalid NPY header/version");
  const std::size_t prefix = b[6] == 1 ? 10 : 12, len = read_le(b, 8, b[6] == 1 ? 2 : 4);
  if (len > 1024 * 1024 || prefix > b.size() || len > b.size() - prefix)
    throw std::length_error("Invalid NPY header size");
  const std::string header(b.begin() + prefix, b.begin() + prefix + len);
  std::smatch match;
  if (!std::regex_search(header, match, std::regex("['\"]descr['\"]\\s*:\\s*['\"]([^'\"]+)['\"]")))
    throw std::runtime_error("Unsupported NPY dtype declaration");
  const std::string desc = match[1];
  NumericArray a;
  a.type = dtype(desc);
  if (desc[0] != '<' && desc[0] != '>' && desc[0] != '=' && desc[0] != '|')
    throw std::runtime_error("Invalid NPY byte order");
  if (desc[0] == '|' && element_bytes(a.type) != 1)
    throw std::runtime_error("Ambiguous multibyte NPY byte order");
  if (!std::regex_search(header, match, std::regex("['\"]fortran_order['\"]\\s*:\\s*(True|False)")))
    throw std::runtime_error("Missing NPY layout");
  const bool fortran = match[1] == "True";
  if (!std::regex_search(header, match, std::regex("['\"]shape['\"]\\s*:\\s*\\(([^)]*)\\)")))
    throw std::runtime_error("Missing NPY shape");
  std::string dims = match[1];
  std::size_t pos = 0;
  while (pos < dims.size()) {
    while (pos < dims.size() && std::isspace(static_cast<unsigned char>(dims[pos])))
      ++pos;
    if (pos == dims.size())
      break;
    if (!std::isdigit(static_cast<unsigned char>(dims[pos])))
      throw std::runtime_error("Invalid NPY shape");
    std::size_t n = 0;
    while (pos < dims.size() && std::isdigit(static_cast<unsigned char>(dims[pos]))) {
      const auto digit = std::size_t(dims[pos++] - '0');
      if (n > (std::numeric_limits<std::size_t>::max() - digit) / 10)
        throw std::length_error("NPY dimension overflow");
      n = 10 * n + digit;
    }
    a.shape.push_back(n);
    if (a.shape.size() > 64)
      throw std::length_error("Too many array dimensions");
    while (pos < dims.size() && std::isspace(static_cast<unsigned char>(dims[pos])))
      ++pos;
    if (pos < dims.size() && dims[pos++] != ',')
      throw std::runtime_error("Invalid NPY shape separator");
  }
  const auto count = a.elements(), stride = element_bytes(a.type);
  if (count > o.max_bytes / stride || count > (b.size() - prefix - len) / stride ||
      count * stride != b.size() - prefix - len)
    throw std::length_error("NPY data size mismatch or budget exceeded");
  a.bytes.assign(b.begin() + prefix + len, b.end());
  const bool source_little = desc[0] == '<' || (desc[0] == '=' && little());
  if (stride > 1 && source_little != little())
    for (std::size_t i = 0; i < a.bytes.size(); i += stride)
      std::reverse(a.bytes.begin() + i, a.bytes.begin() + i + stride);
  if (fortran && a.shape.size() > 1 && count) {
    Bytes reordered(a.bytes.size());
    for (std::size_t dst = 0; dst < count; ++dst) {
      std::size_t rem = dst, src = 0, fstride = 1;
      std::vector<std::size_t> coord(a.shape.size());
      for (std::size_t axis = a.shape.size(); axis > 0; --axis) {
        coord[axis - 1] = rem % a.shape[axis - 1];
        rem /= a.shape[axis - 1];
      }
      for (std::size_t axis = 0; axis < a.shape.size(); ++axis) {
        src += coord[axis] * fstride;
        fstride *= a.shape[axis];
      }
      std::copy_n(a.bytes.begin() + src * stride, stride, reordered.begin() + dst * stride);
    }
    a.bytes = std::move(reordered);
  }
  validate(a);
  return a;
}
std::map<std::string, Bytes> read_zip(const std::filesystem::path &p, const ArrayReadOptions &o) {
  const auto b = read_bytes(p, o.max_bytes);
  if (b.size() < 22)
    throw std::runtime_error("Truncated ZIP");
  std::size_t end = b.size() - 22;
  bool found = false;
  for (std::size_t scanned = 0; scanned <= 65535 && scanned <= b.size() - 22; ++scanned) {
    end = b.size() - 22 - scanned;
    if (read_le(b, end, 4) == 0x06054b50 && end + 22 + read_le(b, end + 20, 2) == b.size()) {
      found = true;
      break;
    }
  }
  if (!found)
    throw std::runtime_error("ZIP directory not found");
  if (read_le(b, end + 4, 2) || read_le(b, end + 6, 2) ||
      read_le(b, end + 8, 2) != read_le(b, end + 10, 2))
    throw std::runtime_error("Multi-disk ZIP unsupported");
  auto count = read_le(b, end + 10, 2), length = read_le(b, end + 12, 4),
       offset = read_le(b, end + 16, 4);
  std::size_t directory_end = end;
  if (end >= 20 && read_le(b, end - 20, 4) == 0x07064b50) {
    const auto zip64 = read_le(b, end - 12, 8);
    if (read_le(b, end - 16, 4) != 0 || read_le(b, end - 4, 4) != 1 || zip64 > end - 20 ||
        end - 20 - zip64 < 56 || read_le(b, zip64, 4) != 0x06064b50 ||
        read_le(b, zip64 + 4, 8) != end - 20 - zip64 - 12 || read_le(b, zip64 + 16, 4) != 0 ||
        read_le(b, zip64 + 20, 4) != 0 || read_le(b, zip64 + 24, 8) != read_le(b, zip64 + 32, 8))
      throw std::runtime_error("Invalid or multi-disk ZIP64 directory");
    auto resolve = [&](std::uint64_t legacy, std::uint64_t sentinel, int pos) {
      const auto value = read_le(b, zip64 + pos, 8);
      if (legacy != sentinel && value != legacy)
        throw std::runtime_error("Conflicting ZIP directories");
      return value;
    };
    count = resolve(count, 65535, 32);
    length = resolve(length, 0xffffffff, 40);
    offset = resolve(offset, 0xffffffff, 48);
    directory_end = std::size_t(zip64);
  }
  if (count > o.max_entries || offset > directory_end || length > directory_end - offset)
    throw std::length_error("Invalid ZIP directory/budget");
  std::size_t cursor = std::size_t(offset), total = 0;
  std::map<std::string, Bytes> out;
  for (std::size_t k = 0; k < count; ++k) {
    if (read_le(b, cursor, 4) != 0x02014b50)
      throw std::runtime_error("Invalid ZIP central entry");
    if (cursor > offset + length || offset + length - cursor < 46)
      throw std::runtime_error("Truncated ZIP central entry");
    const auto flags = read_le(b, cursor + 8, 2), method = read_le(b, cursor + 10, 2),
               crc = read_le(b, cursor + 16, 4);
    const auto names = read_le(b, cursor + 28, 2), extra = read_le(b, cursor + 30, 2),
               comment = read_le(b, cursor + 32, 2);
    auto compressed = read_le(b, cursor + 20, 4), size = read_le(b, cursor + 24, 4),
         local = read_le(b, cursor + 42, 4), disk = read_le(b, cursor + 34, 2);
    if ((flags & 65) || (method != 0 && method != 8) ||
        names + extra + comment > offset + length - cursor - 46)
      throw std::runtime_error("Unsupported or truncated ZIP entry");
    const auto extra_end = cursor + 46 + names + extra;
    for (std::size_t k = cursor + 46 + names; k < extra_end;) {
      if (extra_end - k < 4)
        throw std::runtime_error("Invalid ZIP extra field");
      const auto tag = read_le(b, k, 2), n = read_le(b, k + 2, 2);
      k += 4;
      if (n > extra_end - k)
        throw std::runtime_error("Truncated ZIP extra field");
      if (tag == 1) {
        auto at = k;
        auto expand = [&](std::uint64_t &value, std::uint64_t sentinel, int width) {
          if (value != sentinel)
            return;
          if (k + n - at < std::size_t(width))
            throw std::runtime_error("Truncated ZIP64 field");
          value = read_le(b, at, width);
          at += width;
        };
        expand(size, 0xffffffff, 8);
        expand(compressed, 0xffffffff, 8);
        expand(local, 0xffffffff, 8);
        expand(disk, 65535, 4);
      }
      k += n;
    }
    if (disk || local > offset || offset - local < 30 || size > o.max_bytes - total)
      throw std::length_error("ZIP entry exceeds file or output budget");
    std::string name(b.begin() + cursor + 46, b.begin() + cursor + 46 + names);
    if (name.empty() || name.find('\0') != std::string::npos || out.count(name))
      throw std::runtime_error("Invalid/duplicate ZIP entry name");
    if (read_le(b, local, 4) != 0x04034b50 || read_le(b, local + 8, 2) != method)
      throw std::runtime_error("Invalid ZIP local entry");
    const auto start = local + 30 + read_le(b, local + 26, 2) + read_le(b, local + 28, 2);
    if (start > offset || compressed > offset - start)
      throw std::runtime_error("Truncated ZIP payload");
    Bytes data(size);
    if (method == 0) {
      if (compressed != size)
        throw std::runtime_error("ZIP stored size mismatch");
      std::copy_n(b.begin() + start, size, data.begin());
    } else {
      z_stream z{};
      if (inflateInit2(&z, -MAX_WBITS) != Z_OK)
        throw std::runtime_error("Cannot initialize ZIP inflater");
      std::uint8_t dummy = 0;
      std::size_t consumed = 0, produced = 0;
      int result = Z_OK;
      while (result == Z_OK) {
        const auto in_count = static_cast<uInt>(
            std::min<std::uint64_t>(compressed - consumed, std::numeric_limits<uInt>::max()));
        const auto out_count = static_cast<uInt>(
            std::min<std::uint64_t>(size - produced, std::numeric_limits<uInt>::max()));
        z.next_in = const_cast<Bytef *>(b.data() + start + consumed);
        z.avail_in = in_count;
        z.next_out = out_count ? data.data() + produced : &dummy;
        z.avail_out = out_count ? out_count : 1;
        result = inflate(&z, Z_NO_FLUSH);
        consumed += in_count - z.avail_in;
        produced += (out_count ? out_count : 1) - z.avail_out;
        if (produced > size ||
            (result == Z_OK && in_count == z.avail_in && out_count == z.avail_out))
          break;
      }
      inflateEnd(&z);
      if (result != Z_STREAM_END || consumed != compressed || produced != size)
        throw std::runtime_error("Invalid ZIP deflate stream");
    }
    uLong checksum = crc32(0, Z_NULL, 0);
    for (std::size_t at = 0; at < data.size();) {
      auto chunk = static_cast<uInt>(
          std::min<std::size_t>(data.size() - at, std::numeric_limits<uInt>::max()));
      checksum = crc32(checksum, data.data() + at, chunk);
      at += chunk;
    }
    if (checksum != crc)
      throw std::runtime_error("ZIP CRC mismatch");
    total += size;
    out.emplace(std::move(name), std::move(data));
    cursor += 46 + names + extra + comment;
  }
  if (cursor != offset + length)
    throw std::runtime_error("ZIP directory length mismatch");
  return out;
}
void write_zip(const std::filesystem::path &p, const std::map<std::string, Bytes> &entries,
               bool compress) {
  if (entries.size() >= 65535)
    throw std::length_error("Too many ZIP entries");
  Bytes out, directory;
  for (const auto &entry : entries) {
    const auto &name = entry.first;
    const auto &data = entry.second;
    if (name.empty() || name.size() > 65535 || name.find('\0') != std::string::npos ||
        data.size() >= 0xffffffff || out.size() >= 0xffffffff)
      throw std::length_error("ZIP entry exceeds supported limits");
    Bytes encoded = data;
    if (compress) {
      z_stream z{};
      if (deflateInit2(&z, Z_DEFAULT_COMPRESSION, Z_DEFLATED, -MAX_WBITS, 8, Z_DEFAULT_STRATEGY) !=
          Z_OK)
        throw std::runtime_error("Cannot initialize ZIP compressor");
      const auto bound = deflateBound(&z, uLong(data.size()));
      if (bound > std::numeric_limits<uInt>::max()) {
        deflateEnd(&z);
        throw std::length_error("ZIP compression bound exceeded");
      }
      encoded.resize(bound);
      z.next_in = const_cast<Bytef *>(data.data());
      z.avail_in = uInt(data.size());
      z.next_out = encoded.data();
      z.avail_out = uInt(encoded.size());
      const int result = deflate(&z, Z_FINISH);
      const auto size = z.total_out;
      deflateEnd(&z);
      if (result != Z_STREAM_END)
        throw std::runtime_error("ZIP compression failed");
      encoded.resize(size);
    }
    const auto crc = crc32(0, data.data(), uInt(data.size())), offset = out.size();
    put(out, 0x04034b50, 4);
    put(out, 20, 2);
    put(out, 0x800, 2);
    put(out, compress ? 8 : 0, 2);
    put(out, 0, 2);
    put(out, 0x21, 2);
    put(out, crc, 4);
    put(out, encoded.size(), 4);
    put(out, data.size(), 4);
    put(out, name.size(), 2);
    put(out, 0, 2);
    out.insert(out.end(), name.begin(), name.end());
    out.insert(out.end(), encoded.begin(), encoded.end());
    put(directory, 0x02014b50, 4);
    put(directory, 20, 2);
    put(directory, 20, 2);
    put(directory, 0x800, 2);
    put(directory, compress ? 8 : 0, 2);
    put(directory, 0, 2);
    put(directory, 0x21, 2);
    put(directory, crc, 4);
    put(directory, encoded.size(), 4);
    put(directory, data.size(), 4);
    put(directory, name.size(), 2);
    put(directory, 0, 2);
    put(directory, 0, 2);
    put(directory, 0, 2);
    put(directory, 0, 2);
    put(directory, 0, 4);
    put(directory, offset, 4);
    directory.insert(directory.end(), name.begin(), name.end());
  }
  const auto offset = out.size();
  if (offset >= 0xffffffff || directory.size() >= 0xffffffff)
    throw std::length_error("ZIP directory exceeds supported limit");
  out.insert(out.end(), directory.begin(), directory.end());
  put(out, 0x06054b50, 4);
  put(out, 0, 2);
  put(out, 0, 2);
  put(out, entries.size(), 2);
  put(out, entries.size(), 2);
  put(out, directory.size(), 4);
  put(out, offset, 4);
  put(out, 0, 2);
  write_bytes(p, out);
}
} // namespace detail
NumericArray read_npy(const std::filesystem::path &p, const ArrayReadOptions &o) {
  return detail::decode_npy(detail::read_bytes(p, o.max_bytes), o);
}
void write_npy(const std::filesystem::path &p, const NumericArray &a) {
  detail::write_bytes(p, detail::encode_npy(a));
}
std::map<std::string, NumericArray> read_npz(const std::filesystem::path &p,
                                             const ArrayReadOptions &o) {
  std::map<std::string, NumericArray> out;
  for (auto &e : detail::read_zip(p, o)) {
    if (e.first.size() < 5 || e.first.substr(e.first.size() - 4) != ".npy")
      throw std::runtime_error("NPZ contains non-array entry");
    out.emplace(e.first.substr(0, e.first.size() - 4), detail::decode_npy(e.second, o));
  }
  return out;
}
void write_npz(const std::filesystem::path &p, const std::map<std::string, NumericArray> &arrays,
               bool compress) {
  std::map<std::string, detail::Bytes> entries;
  for (const auto &a : arrays) {
    if (a.first.empty() || a.first.find('/') != std::string::npos ||
        a.first.find('\\') != std::string::npos)
      throw std::invalid_argument("NPZ keys must be nonempty flat names");
    entries[a.first + ".npy"] = detail::encode_npy(a.second);
  }
  detail::write_zip(p, entries, compress);
}
namespace {
std::vector<std::vector<std::string>> csv_rows(const std::string &text) {
  std::vector<std::vector<std::string>> rows;
  std::vector<std::string> row;
  std::string field;
  bool quoted = false, closed = false, start = true;
  for (std::size_t i = 0; i < text.size(); ++i) {
    char c = text[i];
    if (quoted) {
      if (c == '"') {
        if (i + 1 < text.size() && text[i + 1] == '"') {
          field += '"';
          ++i;
        } else {
          quoted = false;
          closed = true;
        }
      } else
        field += c;
      continue;
    }
    if (c == '"' && start) {
      quoted = true;
      start = false;
      continue;
    }
    if (c == ',' || c == '\n' || c == '\r') {
      row.push_back(field);
      field.clear();
      start = true;
      closed = false;
      if (c != ',') {
        if (c == '\r' && i + 1 < text.size() && text[i + 1] == '\n')
          ++i;
        rows.push_back(row);
        row.clear();
      }
      continue;
    }
    if (closed || c == '"')
      throw std::runtime_error("Malformed CSV quoting");
    start = false;
    field += c;
  }
  if (quoted)
    throw std::runtime_error("Unclosed CSV quote");
  if (!row.empty() || !field.empty() || closed) {
    row.push_back(field);
    rows.push_back(row);
  }
  return rows;
}
} // namespace
CsvTable read_csv(const std::filesystem::path &p, const ArrayReadOptions &o) {
  auto b = detail::read_bytes(p, o.max_bytes);
  const auto rows = csv_rows(std::string(b.begin(), b.end()));
  if (rows.empty() || rows.front().empty())
    throw std::runtime_error("CSV header missing");
  CsvTable out;
  out.columns = rows.front();
  out.values.resize(rows.size() - 1, out.columns.size());
  for (std::size_t r = 1; r < rows.size(); ++r) {
    if (rows[r].size() != out.columns.size())
      throw std::runtime_error("CSV row width mismatch");
    for (std::size_t c = 0; c < out.columns.size(); ++c) {
      std::istringstream input(rows[r][c]);
      input.imbue(std::locale::classic());
      double v = 0;
      if (!(input >> v))
        throw std::runtime_error("Invalid numeric CSV cell");
      input >> std::ws;
      if (!input.eof() || !std::isfinite(v) || input.bad() || rows[r][c].empty())
        throw std::runtime_error("Invalid numeric CSV cell");
      out.values(r - 1, c) = v;
    }
  }
  return out;
}
void write_csv(const std::filesystem::path &p, const CsvTable &t) {
  if (t.columns.empty() || std::size_t(t.values.cols()) != t.columns.size() ||
      !t.values.allFinite())
    throw std::invalid_argument("Invalid CSV table");
  std::ostringstream s;
  s.imbue(std::locale::classic());
  s << std::setprecision(std::numeric_limits<double>::max_digits10);
  for (std::size_t c = 0; c < t.columns.size(); ++c) {
    if (c)
      s << ',';
    s << '"';
    for (char x : t.columns[c]) {
      s << x;
      if (x == '"')
        s << x;
    }
    s << '"';
  }
  s << '\n';
  for (Eigen::Index r = 0; r < t.values.rows(); ++r) {
    for (Eigen::Index c = 0; c < t.values.cols(); ++c) {
      if (c)
        s << ',';
      s << t.values(r, c);
    }
    s << '\n';
  }
  const auto text = s.str();
  detail::write_bytes(p, detail::Bytes(text.begin(), text.end()));
}
} // namespace anima
