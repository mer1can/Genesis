//
// Created by tom on 11/29/26.
//

#ifndef GENESIS_PLASTICREGION_H
#define GENESIS_PLASTICREGION_H

#endif //GENESIS_PLASTICREGION_H

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

class PlasticRegion {
    using Pair = std::pair<std::size_t, std::size_t>;

    struct Link {
        const PlasticRegion* peer;
        std::map<Pair, float> weights;
    };

    std::string name;
    std::vector<Link> incoming;
    std::vector<float> stimulus, activity, next;

    static constexpr float eta = .20f;
    static constexpr float depression = .05f;
    static constexpr float transmission = .85f;

public:
    explicit PlasticRegion(std::string id)
        : name(std::move(id)) {}

    PlasticRegion(const PlasticRegion&) = delete;

    PlasticRegion& operator=(
        const PlasticRegion&
    ) = delete;

    void connectFrom(const PlasticRegion& peer) {
        if (&peer == this)
            throw std::invalid_argument("Self link");

        for (const auto& link : incoming)
            if (link.peer == &peer)
                return;

        incoming.push_back({&peer, {}});
    }

    void resize(std::size_t n) {
        if (n < activity.size())
            throw std::invalid_argument(
                "Cannot shrink region"
            );

        stimulus.resize(n);
        activity.resize(n);
        next.resize(n);
    }

    void clear() {
        std::fill(
            stimulus.begin(), stimulus.end(), 0.f
        );

        std::fill(
            activity.begin(), activity.end(), 0.f
        );

        std::fill(
            next.begin(), next.end(), 0.f
        );
    }

    void release() {
        std::fill(
            stimulus.begin(), stimulus.end(), 0.f
        );
    }

    void observe(std::size_t id, float value = 1.f) {
        if (!std::isfinite(value) ||
            value < 0 || value > 1)

            throw std::invalid_argument(
                "Invalid activation"
            );

        stimulus.at(id) = value;
        activity.at(id) = value;
    }

    void learn() {

        // Missing input is not negative evidence.
        if (std::none_of(
                stimulus.begin(),
                stimulus.end(),
                [](float x) { return x > 0; }
            ))
            return;

        for (auto& link : incoming) {

            const auto& source = link.peer->stimulus;

            for (std::size_t i = 0;
                 i < source.size(); ++i) {

                if (source[i] <= 0)
                    continue;

                // Weaken competing associations.
                for (auto& [pair, w] : link.weights) {

                    if (pair.first == i &&
                        stimulus.at(pair.second) == 0)

                        w *= 1.f -
                             depression * source[i];
                }

                // Strengthen coactivated connections.
                for (std::size_t j = 0;
                     j < stimulus.size(); ++j) {

                    if (stimulus[j] <= 0)
                        continue;

                    auto& w = link.weights[{i, j}];

                    w += eta * source[i]
                             * stimulus[j]
                             * (1.f - w);
                }
            }
        }
    }

    void stage() {

        next = stimulus;

        for (const auto& link : incoming) {

            for (const auto& [pair, w] :
                 link.weights) {

                float signal =
                    transmission * w *
                    link.peer->activity.at(pair.first);

                next.at(pair.second) = std::max(
                    next.at(pair.second),
                    signal
                );
            }
        }
    }

    void commit() {
        activity.swap(next);
    }

    float activation(std::size_t id) const {
        return activity.at(id);
    }

    float weightFrom(
        const PlasticRegion& peer,
        std::size_t source,
        std::size_t target
    ) const {

        for (const auto& link : incoming) {

            if (link.peer == &peer) {

                auto it = link.weights.find(
                    {source, target}
                );

                return it == link.weights.end()
                    ? 0.f
                    : it->second;
            }
        }

        return 0.f;
    }

    void save(std::ostream& out) const {

        out << std::quoted(name) << ' '
            << activity.size() << ' '
            << incoming.size() << '\n';

        for (const auto& link : incoming) {

            out << std::quoted(link.peer->name)
                << ' '
                << link.weights.size() << '\n';

            for (const auto& [pair, w] : link.weights) {

                out << pair.first << ' '
                    << pair.second << ' '
                    << w << '\n';
            }
        }
    }

    void load(std::istream& in) {

        std::string id;
        std::size_t size, count;

        if (!(in >> std::quoted(id) >> size >> count)
            || id != name
            || size != activity.size()
            || count != incoming.size())

            throw std::runtime_error("Region mismatch");

        for (auto& link : incoming) {

            std::size_t n;

            if (!(in >> std::quoted(id) >> n)
                || id != link.peer->name
                || n > 1000000)

                throw std::runtime_error(
                    "Invalid peer memory"
                );

            std::map<Pair, float> restored;

            for (std::size_t k = 0; k < n; ++k) {

                std::size_t i, j;
                float w;

                if (!(in >> i >> j >> w)
                    || i >= link.peer->activity.size()
                    || j >= activity.size()
                    || !std::isfinite(w)
                    || w < 0
                    || w > 1
                    || !restored.emplace(
                        Pair{i, j}, w
                    ).second)

                    throw std::runtime_error(
                        "Invalid synapse"
                    );
            }

            link.weights.swap(restored);
        }

        clear();
    }
};

