//
// Created by tom on 11/29/26.
//

#ifndef GENESIS_NEURALVISION_H
#define GENESIS_NEURALVISION_H
#endif //GENESIS_NEURALVISION_H

#pragma once

#include "MemoryStorage.h"

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>
#include <stdexcept>
#include <cstddef>
#include <string>

class NeuralVision {
private:
    std::size_t inputs, hidden, outputs;

    std::vector<float> w1, b1, w2, b2;

    struct State {
        std::vector<float> h, p;
    };

    State forward(const std::vector<float>& x) const {
        if (x.size() != inputs) {
            throw std::invalid_argument("Wrong input size");
        }

        State s{b1, b2};

        // Hidden layer with ReLU activation.
        for (std::size_t j = 0; j < hidden; ++j) {
            for (std::size_t i = 0; i < inputs; ++i) {
                s.h[j] += w1[j * inputs + i] * x[i];
            }

            s.h[j] = std::max(0.f, s.h[j]);
        }

        // Output layer.
        for (std::size_t k = 0; k < outputs; ++k) {
            for (std::size_t j = 0; j < hidden; ++j) {
                s.p[k] += w2[k * hidden + j] * s.h[j];
            }
        }

        // Softmax normalization.
        float peak = *std::max_element(
            s.p.begin(), s.p.end()
        );

        float total = 0;

        for (auto& p : s.p) {
            p = std::exp(p - peak);
            total += p;
        }

        for (auto& p : s.p) {
            p /= total;
        }

        return s;
    }

public:
    NeuralVision(std::size_t n,
                 std::size_t h,
                 std::size_t c,
                 unsigned seed)
        : inputs(n),
          hidden(h),
          outputs(c),
          w1(n * h),
          b1(h),
          w2(h * c),
          b2(c) {

        if (!n || !h || !c) {
            throw std::invalid_argument("Empty layer");
        }

        std::mt19937 rng(seed);

        std::normal_distribution<float> first(
            0, std::sqrt(2.f / n)
        );

        std::normal_distribution<float> second(
            0, std::sqrt(2.f / h)
        );

        // Initialize weights without learned knowledge.
        for (auto& w : w1) {
            w = first(rng);
        }

        for (auto& w : w2) {
            w = second(rng);
        }
    }

    std::vector<float>
    predict(const std::vector<float>& x) const {
        return forward(x).p;
    }

    std::vector<float>
    features(const std::vector<float>& x) const {
        return forward(x).h;
    }

    void learn(const std::vector<float>& x,
               std::size_t label,
               float rate) {

        if (label >= outputs) {
            throw std::out_of_range("Invalid label");
        }

        auto s = forward(x);

        // Calculate prediction error.
        s.p[label] -= 1.f;

        std::vector<float> dh(hidden, 0.f);

        // Propagate error backward.
        for (std::size_t k = 0; k < outputs; ++k) {
            for (std::size_t j = 0; j < hidden; ++j) {
                dh[j] += w2[k * hidden + j] * s.p[k];
            }
        }

        for (std::size_t j = 0; j < hidden; ++j) {
            if (s.h[j] <= 0) {
                dh[j] = 0;
            }
        }

        // Update output weights and biases.
        for (std::size_t k = 0; k < outputs; ++k) {
            for (std::size_t j = 0; j < hidden; ++j) {
                w2[k * hidden + j] -=
                    rate * s.p[k] * s.h[j];
            }

            b2[k] -= rate * s.p[k];
        }

        // Update hidden weights and biases.
        for (std::size_t j = 0; j < hidden; ++j) {
            for (std::size_t i = 0; i < inputs; ++i) {
                w1[j * inputs + i] -=
                    rate * dh[j] * x[i];
            }

            b1[j] -= rate * dh[j];
        }
    }
    //SAVE ACQUIRED KNOWLEDGE
    void save(const std::filesystem::path& path) const {

        MemoryStorage::save(path, [&](std::ostream& out) {

            out << "GENESIS_VISION_1\n";

            out << inputs << ' '
                << hidden << ' '
                << outputs << '\n';

            MemoryStorage::writeVector(out, w1);
            MemoryStorage::writeVector(out, b1);
            MemoryStorage::writeVector(out, w2);
            MemoryStorage::writeVector(out, b2);
        });
    }
    //RECALL PREVIOUSLY ACQUIRED KNOWLEDGE
    bool load(const std::filesystem::path& path) {

        if (!std::filesystem::exists(path)) {
            return false;
        }

        std::ifstream file(path);

        std::string signature;

        std::size_t savedInputs;
        std::size_t savedHidden;
        std::size_t savedOutputs;

        if (!(file >> signature
                   >> savedInputs
                   >> savedHidden
                   >> savedOutputs)) {

            throw std::runtime_error(
                "Invalid visual memory file"
            );
                   }

        if (signature != "GENESIS_VISION_1" ||
            savedInputs != inputs ||
            savedHidden != hidden ||
            savedOutputs != outputs) {

            throw std::runtime_error(
                "Incompatible neural architecture"
            );
            }

        auto newW1 = MemoryStorage::readVector(
            file, w1.size()
        );

        auto newB1 = MemoryStorage::readVector(
            file, b1.size()
        );

        auto newW2 = MemoryStorage::readVector(
            file, w2.size()
        );

        auto newB2 = MemoryStorage::readVector(
            file, b2.size()
        );

        if (newW1.size() != w1.size() ||
            newB1.size() != b1.size() ||
            newW2.size() != w2.size() ||
            newB2.size() != b2.size()) {

            throw std::runtime_error(
                "Invalid neural memory dimensions"
            );
            }

        w1.swap(newW1);
        b1.swap(newB1);
        w2.swap(newW2);
        b2.swap(newB2);

        return true;
    }
};
