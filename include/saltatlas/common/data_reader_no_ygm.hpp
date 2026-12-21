// Copyright 2026 Lawrence Livermore National Security, LLC and other
// saltatlas Project Developers. See the top-level COPYRIGHT file for details.
//
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "saltatlas/common/detail/data_reader_kernel.hpp"
#include "saltatlas/common/point_store.hpp"
#include "saltatlas/neo_dnnd/mpi.hpp"

namespace saltatlas {

/// MPI-only alternative to read_points in data_reader.hpp. Ranks read disjoint
/// files, then exchange points with their destination ranks in bounded batches.
/// All ranks must call this function with the same files in the same order.
template <typename id_type, typename point_t, typename H, typename E,
          typename PA>
inline void read_points(
    const std::vector<std::filesystem::path> &point_file_names,
    const std::string &format, const bool verbose,
    const std::function<int(const id_type &id)> &point_partitioner,
    point_store<id_type, point_t, H, E, PA>     &local_point_store,
    mpi::communicator                           &comm) {
  using element_t = typename point_t::value_type;
  static_assert(std::is_trivially_copyable_v<element_t>);
  static_assert(std::is_trivially_copyable_v<id_type> ||
                std::is_same_v<id_type, std::string>);

  const auto fail = [&](const std::string &message) {
    std::cerr << "Rank " << comm.rank() << ": " << message << std::endl;
    comm.abort();
    std::abort();
  };

  const bool binary  = format == "bin-id";
  const bool with_id = format == "wsv-id" || format == "tsv-id" ||
                       format == "csv-id" || format == "str-id" || binary;
  const bool without_id =
      format == "wsv" || format == "tsv" || format == "csv" || format == "str";
  if (!with_id && !without_id) fail("Unsupported point file format: " + format);
  if ((format == "str" || format == "str-id") &&
      !std::is_same_v<element_t, char>) {
    fail("Point type must be a vector of char for STR format");
  }
  if constexpr (!std::is_integral_v<id_type>) {
    if (without_id) fail("ID type must be integral for formats without IDs");
  }
  if constexpr (!std::is_trivially_copyable_v<id_type>) {
    if (binary) fail("Binary format requires a trivially copyable ID type");
  }

  const bool csv = format == "csv" || format == "csv-id";

  // For formats without IDs, count lines on the assigned reader rank and
  // broadcast each count so every rank computes the same file offsets.
  std::vector<std::size_t> offsets(point_file_names.size(), 0);
  if (without_id) {
    std::size_t offset = 0;
    for (std::size_t i = 0; i < point_file_names.size(); ++i) {
      const int   owner = static_cast<int>(i % comm.size());
      std::size_t count = 0;
      if (owner == comm.rank()) {
        std::ifstream input(point_file_names[i]);
        if (!input) fail("Failed to open " + point_file_names[i].string());
        for (std::string line; std::getline(input, line);) ++count;
        if (input.bad()) fail("Failed reading " + point_file_names[i].string());
      }
      comm.bcast(count, owner);
      offsets[i] = offset;
      if (count > std::numeric_limits<std::size_t>::max() - offset) {
        fail("Too many input points");
      }
      offset += count;
    }
    if (verbose) comm.cout0() << "#of total points: " << offset << std::endl;
  }

  const auto insert = [&](const id_type &id, point_t &&point) {
    if (local_point_store.contains(id)) fail("Duplicate point ID");
    local_point_store[id] = std::move(point);
  };

  constexpr std::size_t               batch_bytes = 4 * 1024 * 1024;
  std::vector<std::vector<std::byte>> to_send(comm.size());
  std::size_t                         buffered_bytes = 0;
  const auto append_bytes = [](std::vector<std::byte> &buffer, const void *src,
                               std::size_t bytes) {
    const auto old_size = buffer.size();
    buffer.resize(old_size + bytes);
    if (bytes) std::memcpy(buffer.data() + old_size, src, bytes);
  };
  const auto send_point = [&](const id_type &id, point_t &&point) {
    const int owner = point_partitioner(id);
    if (owner < 0 || owner >= comm.size()) {
      fail("Invalid destination rank for point ID");
    }
    if (owner == comm.rank()) {
      insert(id, std::move(point));
      return;
    }

    const std::uint64_t id_bytes = [&] {
      if constexpr (std::is_same_v<id_type, std::string>) {
        return static_cast<std::uint64_t>(id.size());
      } else {
        return static_cast<std::uint64_t>(sizeof(id));
      }
    }();
    const std::uint64_t point_size = point.size();
    if (id_bytes >
        static_cast<std::uint64_t>(std::numeric_limits<int>::max() / 2) -
            2 * sizeof(std::uint64_t)) {
      fail("Point ID is too large for MPI exchange");
    }
    if (point_size >
        (static_cast<std::uint64_t>(std::numeric_limits<int>::max() / 2) -
         2 * sizeof(std::uint64_t) - id_bytes) /
            sizeof(element_t)) {
      fail("Point is too large for MPI exchange");
    }
    auto &buffer = to_send[owner];
    append_bytes(buffer, &id_bytes, sizeof(id_bytes));
    append_bytes(buffer, &point_size, sizeof(point_size));
    if constexpr (std::is_same_v<id_type, std::string>) {
      append_bytes(buffer, id.data(), id_bytes);
    } else {
      append_bytes(buffer, &id, sizeof(id));
    }
    append_bytes(buffer, point.data(), point_size * sizeof(element_t));
    buffered_bytes +=
        2 * sizeof(std::uint64_t) + id_bytes + point_size * sizeof(element_t);
  };

  std::size_t   file_index              = 0;
  std::size_t   line_num                = 0;
  std::uint64_t remaining_binary_points = 0;
  std::uint64_t binary_dims             = 0;
  std::ifstream input;
  std::size_t   unreadable_lines = 0;

  while (true) {
    while (buffered_bytes < batch_bytes &&
           file_index < point_file_names.size()) {
      if (file_index % comm.size() != static_cast<std::size_t>(comm.rank())) {
        ++file_index;
        continue;
      }

      const auto &file_name = point_file_names[file_index];
      if (!input.is_open()) {
        if (verbose) comm.cout() << "Open " << file_name << std::endl;
        input.open(file_name, binary ? std::ios::binary : std::ios::in);
        if (!input) fail("Failed to open " + file_name.string());
        line_num = 0;
        if (binary) {
          if (!input.read(reinterpret_cast<char *>(&remaining_binary_points),
                          sizeof(remaining_binary_points)) ||
              !input.read(reinterpret_cast<char *>(&binary_dims),
                          sizeof(binary_dims))) {
            fail("Failed reading header from " + file_name.string());
          }
          if (binary_dims > static_cast<std::uint64_t>(
                                std::numeric_limits<std::streamsize>::max() /
                                sizeof(element_t))) {
            fail("Invalid dimensions in " + file_name.string());
          }
        }
      }

      if (binary) {
        if (remaining_binary_points == 0) {
          input.close();
          ++file_index;
          continue;
        }
        id_type id{};
        if (!input.read(reinterpret_cast<char *>(&id), sizeof(id))) {
          fail("Failed reading point ID from " + file_name.string());
        }
        point_t point;
        point.resize(static_cast<std::size_t>(binary_dims));
        if (!input.read(reinterpret_cast<char *>(point.data()),
                        static_cast<std::streamsize>(binary_dims *
                                                     sizeof(element_t)))) {
          fail("Failed reading point from " + file_name.string());
        }
        --remaining_binary_points;
        send_point(id, std::move(point));
        continue;
      }

      std::string line;
      if (!std::getline(input, line)) {
        if (input.bad()) fail("Failed reading " + file_name.string());
        input.close();
        ++file_index;
        continue;
      }
      ++line_num;
      try {
        id_type id{};
        point_t point;
        if (with_id) {
          auto parsed =
              csv ? detail::parse_feature_vector_with_id<id_type, element_t>(
                        line, ',')
                  : detail::parse_feature_vector_with_id<id_type, element_t>(
                        line);
          id = std::move(parsed.first);
          point.assign(parsed.second.begin(), parsed.second.end());
        } else if constexpr (std::is_integral_v<id_type>) {
          const auto offset = offsets[file_index];
          if (line_num - 1 > std::numeric_limits<std::size_t>::max() - offset ||
              offset + line_num - 1 >
                  static_cast<std::size_t>(
                      std::numeric_limits<id_type>::max())) {
            fail("ID type is too small for input points");
          }
          id = static_cast<id_type>(offset + line_num - 1);
          auto elements =
              csv ? detail::parse_feature_vector<element_t>(line, ',')
                  : detail::parse_feature_vector<element_t>(line);
          point.assign(elements.begin(), elements.end());
        }
        send_point(id, std::move(point));
      } catch (const std::exception &) {
        ++unreadable_lines;
        if (verbose) {
          comm.cerr() << "Unable to read line " << line_num << " in "
                      << file_name << ": " << line << std::endl;
        }
      }
    }

    const int has_work = file_index < point_file_names.size() || buffered_bytes;
    if (comm.all_reduce_sum(has_work) == 0) break;

    std::vector<std::byte> received;
    comm.all_to_all_v(to_send, received);
    for (std::size_t pos = 0; pos < received.size();) {
      const auto read_bytes = [&](void *dst, std::size_t bytes) {
        if (bytes > received.size() - pos) fail("Invalid MPI point record");
        if (bytes) std::memcpy(dst, received.data() + pos, bytes);
        pos += bytes;
      };
      std::uint64_t id_bytes   = 0;
      std::uint64_t point_size = 0;
      read_bytes(&id_bytes, sizeof(id_bytes));
      read_bytes(&point_size, sizeof(point_size));
      id_type id{};
      if constexpr (std::is_same_v<id_type, std::string>) {
        if (id_bytes > received.size() - pos) fail("Invalid MPI point ID");
        id.assign(reinterpret_cast<const char *>(received.data() + pos),
                  static_cast<std::size_t>(id_bytes));
        pos += id_bytes;
      } else {
        if (id_bytes != sizeof(id)) fail("Invalid MPI point ID");
        read_bytes(&id, sizeof(id));
      }
      if (point_size > (received.size() - pos) / sizeof(element_t)) {
        fail("Invalid MPI point size");
      }
      point_t point;
      point.resize(static_cast<std::size_t>(point_size));
      read_bytes(point.data(), point.size() * sizeof(element_t));
      insert(id, std::move(point));
    }
    for (auto &buffer : to_send) buffer.clear();
    buffered_bytes = 0;
  }

  const auto total_unreadable = comm.all_reduce_sum(unreadable_lines);
  if (total_unreadable) {
    comm.cerr0() << "Found " << total_unreadable << " unreadable lines"
                 << std::endl;
  }
}

/// Convenience overload for callers that have an MPI_Comm rather than a
/// saltatlas::mpi::communicator.
template <typename id_type, typename point_t, typename H, typename E,
          typename PA>
inline void read_points(
    const std::vector<std::filesystem::path> &point_file_names,
    const std::string &format, const bool verbose,
    const std::function<int(const id_type &id)> &point_partitioner,
    point_store<id_type, point_t, H, E, PA>     &local_point_store,
    MPI_Comm                                     mpi_comm) {
  mpi::communicator comm(mpi_comm);
  read_points(point_file_names, format, verbose, point_partitioner,
              local_point_store, comm);
}

}  // namespace saltatlas
