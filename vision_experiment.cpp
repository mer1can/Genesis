//
// Created by tom on 11/29/26.
//
#include "NeuralVision.h"
#include "LanguageSystem.h"

#include <array>
#include <iostream>
#include <iomanip>
#include <random>
#include <vector>
#include <filesystem>
#include <fstream>
#include <string>

struct Example {
    std::vector<float> pixels;
    std::size_t label;
};

// Generate sensory experiences.
std::vector<Example> makeDataset(
    unsigned seed,
    int perClass
) {
    std::mt19937 rng(seed);

    std::uniform_real_distribution<float>
        offset(-3, 3),
        size(6, 10),
        brightness(.65f, 1.f);

    std::normal_distribution<float>
        noise(0, .07f);

    std::vector<Example> data;

    for (std::size_t label = 0; label < 3; ++label) {
        for (int n = 0; n < perClass; ++n) {

            float cx = 13.5f + offset(rng);
            float cy = 13.5f + offset(rng);
            float r = size(rng);
            float light = brightness(rng);

            Example e{
                std::vector<float>(784),
                label
            };

            for (int y = 0; y < 28; ++y) {
                for (int x = 0; x < 28; ++x) {

                    float dx = x - cx;
                    float dy = y - cy;

                    bool inside = false;

                    // Circle
                    if (label == 0) {
                        inside = dx * dx + dy * dy
                                 <= r * r;
                    }

                    // Square
                    if (label == 1) {
                        inside = std::abs(dx) <= r
                              && std::abs(dy) <= r;
                    }

                    // Triangle
                    if (label == 2) {
                        inside = dy >= -r
                              && dy <= r
                              && std::abs(dx)
                                 <= (dy + r) / 2;
                    }

                    e.pixels[y * 28 + x] =
                        std::clamp(
                            (inside ? light : 0.f)
                            + noise(rng),
                            0.f,
                            1.f
                        );
                }
            }

            data.push_back(std::move(e));
        }
    }

    std::shuffle(data.begin(), data.end(), rng);

    return data;
}

std::size_t guess(
    const NeuralVision& net,
    const Example& e
) {
    auto p = net.predict(e.pixels);

    return std::max_element(p.begin(), p.end())
           - p.begin();
}

int main() {

    try {

        LanguageSystem language;

        for (const auto* word :
             {"circle", "square", "triangle"}) {

            language.process(word);
        }

        const std::filesystem::path memoryPath =
            "memory/neural_vision.dat";

        const std::filesystem::path sessionPath =
            "memory/session.txt";

        std::filesystem::create_directories("memory");

        unsigned session = 0;

        NeuralVision net(784, 64, 3, 123);

        bool restored = net.load(memoryPath);

        if (restored) {

            std::ifstream sessionFile(sessionPath);

            if (!(sessionFile >> session)) {
                throw std::runtime_error(
                    "Missing or invalid session counter"
                );
            }

            std::cout
                << "Previous memory restored.\n";

        } else {

            std::cout
                << "Beginning with no learned knowledge.\n";
        }

        ++session;

        // Control network: no persistent knowledge.
        NeuralVision control(784, 64, 3, 123);

        // Fresh training examples every session.
        auto train = makeDataset(42 + session, 100);

        // Consistent benchmark across sessions.
        const auto test = makeDataset(9001, 200);

        auto evaluate = [&](const NeuralVision& network) {

            std::size_t correct = 0;

            for (const auto& e : test) {
                correct += guess(network, e) == e.label;
            }

            return 100.0 * correct / test.size();
        };

        double before = evaluate(net);

        std::cout
            << "\nSESSION " << session << '\n'
            << "Accuracy before training: "
            << before << "%\n";

        // Both networks receive identical training.
        for (const auto& e : train) {

            net.learn(e.pixels, e.label, .005f);

            control.learn(e.pixels, e.label, .005f);
        }

        double after = evaluate(net);
        double controlAccuracy = evaluate(control);

        std::cout
            << "Accuracy after training: "
            << after << "%\n"

            << "Control network accuracy: "
            << controlAccuracy << "%\n"

            << "Session improvement: "
            << after - before
            << " percentage points\n";

        // Preserve acquired knowledge.
        net.save(memoryPath);

        MemoryStorage::save(
            sessionPath,
            [&](std::ostream& out) {
                out << session << '\n';
            }
        );

        // Record experimental results.
        std::ofstream history(
            "memory/learning_history.csv",
            std::ios::app
        );

        if (!history) {
            throw std::runtime_error(
                "Cannot open learning history"
            );
        }

        if (history.tellp() == 0) {

            history
                << "Session,Before,After,Control\n";
        }

        history
            << session << ','
            << before << ','
            << after << ','
            << controlAccuracy << '\n';

        std::cout
            << "\nMemory consolidated successfully.\n";

        return 0;

    } catch (const std::exception& e) {

        std::cerr
            << "Error: " << e.what() << '\n';

        return 1;
    }
}