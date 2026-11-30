// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once
#include <anima/array_io.h>
namespace anima {
namespace detail {
using Bytes = std::vector<std::uint8_t>;
Bytes read_bytes(const std::filesystem::path &, std::size_t);
void write_bytes(const std::filesystem::path &, const Bytes &);
Bytes encode_npy(const NumericArray &);
NumericArray decode_npy(const Bytes &, const ArrayReadOptions &);
std::map<std::string, Bytes> read_zip(const std::filesystem::path &, const ArrayReadOptions &);
void write_zip(const std::filesystem::path &, const std::map<std::string, Bytes> &, bool);
} // namespace detail
} // namespace anima
