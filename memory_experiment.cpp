//
// Created by tom on 11/29/26.
//
#include <iostream>
#include "CognitiveNetwork.h"

int main() {

    try {

        CognitiveNetwork genesis;

        const std::filesystem::path path =
            "memory/cognitive.dat";

        if (genesis.loadMemory(path)) {

            std::cout
                << "Previous cognitive memory restored.\n";

        } else {

            std::cout
                << "First session. Learning new concepts.\n";

            Stimulus dog {
                {0.8f, 0.4f, 0.9f},
                "dog",
                {0.3f, 0.9f, 0.6f}
            };

            Stimulus cat {
                {0.2f, 0.7f, 0.5f},
                "cat",
                {0.6f, 0.2f, 0.8f}
            };

            genesis.learn(dog);
            genesis.learn(dog);
            genesis.learn(cat);

            genesis.saveMemory(path);

            std::cout << "Cognitive memory saved.\n";
        }

        std::cout
            << "Visual memories: "
            << genesis.vision.memorySize() << '\n'
            << "Auditory memories: "
            << genesis.hearing.memorySize() << '\n'
            << "Language memories: "
            << genesis.language.memorySize() << '\n'
            << "Associations: "
            << genesis.ams.memorySize() << '\n';

        auto sound = genesis.hearing.recognize(
            {0.3f, 0.9f, 0.6f}
        );

        if (!sound) {
            return 1;
        }

        auto recalled =
            genesis.ams.recallByAuditory(sound->id);

        if (!recalled) {
            return 1;
        }

        std::cout
            << "Recalled concept: "
            << genesis.language.recall(
                recalled->languageID
            )
            << '\n';

        std::cout
            << "Memory strength: "
            << recalled->strength << '\n';

        bool passed =
            genesis.vision.memorySize() == 2 &&
            genesis.hearing.memorySize() == 2 &&
            genesis.language.memorySize() == 2 &&
            genesis.ams.memorySize() == 2 &&
            recalled->strength == 2 &&
            genesis.language.recall(
                recalled->languageID
            ) == "dog";

        std::cout
            << (passed ? "PASS" : "FAIL")
            << ": Cognitive memory test\n";

        return passed ? 0 : 1;

    } catch (const std::exception& e) {

        std::cerr << e.what() << '\n';

        return 1;
    }
}