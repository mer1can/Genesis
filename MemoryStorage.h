//
// Created by tom on 11/29/26.
//

#ifndef GENESIS_MEMORYSTORAGE_H
#define GENESIS_MEMORYSTORAGE_H

#endif //GENESIS_MEMORYSTORAGE_H
#pragma once

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <vector>
#include <cmath>

namespace MemoryStorage {

    template<typename Writer>
    void save(const std::filesystem::path& path,
              Writer writer) {

        if (!path.parent_path().empty()) {
            std::filesystem::create_directories(
                path.parent_path()
            );
        }

        auto temporary = path;
        temporary += ".tmp";

        std::ofstream file(temporary);

        if (!file) {
            throw std::runtime_error(
                "Cannot create memory file"
            );
        }

        file << std::setprecision(
            std::numeric_limits<float>::max_digits10
        );

        writer(file);

        file.close();

        if (!file) {
            throw std::runtime_error(
                "Failed to write memory file"
            );
        }

        std::filesystem::rename(temporary, path);
    }

    inline void writeVector(
        std::ostream& out,
        const std::vector<float>& values
    ) {
        out << values.size() << '\n';

        for (float value : values) {
            out << value << ' ';
        }

        out << '\n';
    }

    inline std::size_t readCount(
        std::istream& in,
        std::size_t maximum
    ) {
        std::size_t count;

        if (!(in >> count) || count > maximum) {
            throw std::runtime_error(
                "Invalid memory size"
            );
        }

        return count;
    }

    inline std::vector<float> readVector(
        std::istream& in,
        std::size_t maximum = 1000000
    ) {
        auto count = readCount(in, maximum);

        std::vector<float> values(count);

        for (auto& value : values) {
            if (!(in >> value) ||
                !std::isfinite(value)) {

                throw std::runtime_error(
                    "Invalid memory value"
                );
            }
        }

        return values;
    }
}