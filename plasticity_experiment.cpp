//
// Created by tom on 11/29/26.
//

#include "CognitiveNetwork.h"
#include "MemoryStorage.h"
#include "PlasticRegion.h"

#include <array>
#include <filesystem>
#include <iostream>
#include <stdexcept>

class GenesisPlasticity {

    CognitiveNetwork cognition;

public:

    PlasticRegion vision{"vision"};
    PlasticRegion hearing{"hearing"};
    PlasticRegion language{"language"};
    PlasticRegion ams{"ams"};

private:

    std::array<PlasticRegion*, 4> regions{
        &vision,
        &hearing,
        &language,
        &ams
    };

    void sync() {

        vision.resize(
            cognition.vision.memorySize()
        );

        hearing.resize(
            cognition.hearing.memorySize()
        );

        language.resize(
            cognition.language.memorySize()
        );

        ams.resize(
            cognition.ams.memorySize()
        );
    }

public:

    GenesisPlasticity() {

        // Establish awareness between regions.
        for (auto* target : regions) {

            for (auto* source : regions) {

                if (target != source)
                    target->connectFrom(*source);
            }
        }
    }

    void clear() {

        for (auto* r : regions)
            r->clear();
    }

    void tick() {

        // Each region calculates its next state.
        for (auto* r : regions)
            r->stage();

        // Apply the new states simultaneously.
        for (auto* r : regions)
            r->commit();
    }

    void experience(const Stimulus& s) {

        clear();

        auto v = cognition.vision.process(
            s.visualData
        );

        auto a = cognition.hearing.process(
            s.auditoryData
        );

        auto l = cognition.language.process(
            s.languageData
        );

        cognition.ams.bind(v, a, l);

        auto m = cognition.ams.associationID(
            v, a, l
        );

        sync();

        // Activate the relevant representations.
        vision.observe(v);
        hearing.observe(a);
        language.observe(l);
        ams.observe(m);

        // Each region independently adapts.
        for (auto* r : regions)
            r->learn();

        clear();
    }

    bool see(const std::vector<float>& input) {

        clear();

        auto match =
            cognition.vision.recognize(input);

        if (!match)
            return false;

        vision.observe(
            match->id,
            match->confidence
        );

        return true;
    }

    std::size_t visualID(
        const std::vector<float>& x
    ) const {

        auto r = cognition.vision.recognize(x);

        if (!r)
            throw std::runtime_error(
                "Unknown visual pattern"
            );

        return r->id;
    }

    std::size_t wordID(
        const std::string& word
    ) const {

        auto r = cognition.language.recognize(word);

        if (!r)
            throw std::runtime_error(
                "Unknown word"
            );

        return r->id;
    }

    std::string activeWord() const {

        float best = .20f;
        std::string result = "unknown";

        for (std::size_t i = 0;
             i < cognition.language.memorySize();
             ++i) {

            float a = language.activation(i);

            if (a > best + .0001f) {

                best = a;

                result =
                    cognition.language.recall(i);

            } else if (
                a > .20f &&
                std::abs(a - best) <= .0001f
            ) {

                result = "unknown";
            }
        }

        return result;
    }

    void save(
        const std::filesystem::path& path
    ) const {

        MemoryStorage::save(
            path,
            [&](std::ostream& out) {

                out << "GENESIS_PLASTICITY_1\n";

                cognition.vision.saveMemory(out);
                cognition.hearing.saveMemory(out);
                cognition.language.saveMemory(out);
                cognition.ams.saveMemory(out);

                for (auto* r : regions)
                    r->save(out);
            }
        );
    }

    // Load into a freshly constructed experiment.
    bool load(
        const std::filesystem::path& path
    ) {

        if (!std::filesystem::exists(path))
            return false;

        std::ifstream in(path);

        std::string signature;

        if (!(in >> signature) ||
            signature != "GENESIS_PLASTICITY_1")

            throw std::runtime_error(
                "Incompatible plasticity checkpoint"
            );

        cognition.vision.loadMemory(in);
        cognition.hearing.loadMemory(in);
        cognition.language.loadMemory(in);

        cognition.ams.loadMemory(
            in,
            cognition.vision.memorySize(),
            cognition.hearing.memorySize(),
            cognition.language.memorySize()
        );

        sync();

        for (auto* r : regions)
            r->load(in);

        in >> std::ws;

        if (!in.eof())
            throw std::runtime_error(
                "Unexpected checkpoint data"
            );

        return true;
    }
};


// Automated experimental tests.

void check(bool condition, const char* description) {

    if (!condition)
        throw std::runtime_error(description);

    std::cout
        << "PASS: "
        << description
        << '\n';
}


void testPlasticity() {

    PlasticRegion a("a");
    PlasticRegion b("b");
    PlasticRegion c("c");

    a.resize(1);
    b.resize(2);
    c.resize(1);

    b.connectFrom(a);
    a.connectFrom(b);
    c.connectFrom(b);

    a.observe(0);
    b.observe(0);
    c.observe(0);

    b.learn();
    c.learn();

    float first = b.weightFrom(a, 0, 0);

    b.learn();
    c.learn();

    check(
        b.weightFrom(a, 0, 0) > first,
        "Repeated coactivation strengthens a connection"
    );

    check(
        a.weightFrom(b, 0, 0) == 0,
        "Directions learn independently"
    );

    float before = b.weightFrom(a, 0, 0);

    b.clear();
    b.learn();

    check(
        b.weightFrom(a, 0, 0) == before,
        "Missing input does not weaken a connection"
    );

    b.observe(1);
    b.learn();

    check(
        b.weightFrom(a, 0, 0) < before,
        "Competing local observation weakens old connection"
    );

    check(
        b.weightFrom(a, 0, 1) > 0,
        "New coactivation establishes a connection"
    );

    a.clear();
    b.clear();
    c.clear();

    a.observe(0);

    auto tick = [&]() {

        a.stage();
        b.stage();
        c.stage();

        a.commit();
        b.commit();
        c.commit();
    };

    tick();

    check(
        b.activation(0) > 0 &&
        c.activation(0) == 0,
        "Direct activation precedes relay"
    );

    tick();

    check(
        c.activation(0) > 0,
        "Activity propagates through an intermediate region"
    );

    // Establish a return pathway.
    b.observe(0);
    a.learn();

    a.release();
    b.release();
    c.release();

    for (int i = 0; i < 40; ++i)
        tick();

    check(
        a.activation(0) < .002f &&
        b.activation(0) < .002f,
        "Recurrent activity decays after input ends"
    );
}


int main(int argc, char** argv) {

    try {

        testPlasticity();

        const std::filesystem::path path =
            argc > 1
                ? argv[1]
                : "memory/plasticity.dat";

        GenesisPlasticity genesis;

        bool restored = genesis.load(path);

        std::cout
            << (restored
                ? "Previous connections restored\n"
                : "New connections\n");

        Stimulus dog {
            {.8f, .4f, .9f},
            "dog",
            {.3f, .9f, .6f}
        };

        Stimulus cat {
            {.2f, .7f, .5f},
            "cat",
            {.6f, .2f, .8f}
        };

        float before = 0;

        if (restored) {

            auto v = genesis.visualID(
                dog.visualData
            );

            auto l = genesis.wordID("dog");

            before = genesis.language.weightFrom(
                genesis.vision,
                v,
                l
            );

            genesis.see(dog.visualData);
            genesis.tick();

            std::cout
                << "Recall before new exposure: "
                << genesis.activeWord()
                << '\n';
        }

        // Repeated sensory experiences.
        for (int i = 0; i < 3; ++i) {

            genesis.experience(dog);
            genesis.experience(cat);
        }

        auto v = genesis.visualID(
            dog.visualData
        );

        auto l = genesis.wordID("dog");

        float after =
            genesis.language.weightFrom(
                genesis.vision,
                v,
                l
            );

        std::cout
            << "Vision -> Language (dog): "
            << before
            << " -> "
            << after
            << '\n';

        check(
            after >= before,
            "Connection strength retained and reinforced"
        );

        check(
            genesis.see(dog.visualData),
            "Recognized visual input"
        );

        genesis.tick();

        check(
            genesis.activeWord() == "dog",
            "Direct vision-to-language recall in one tick"
        );

        check(
            genesis.see(cat.visualData),
            "Recognized second visual input"
        );

        genesis.tick();

        check(
            genesis.activeWord() == "cat",
            "Distinct associations activate distinct words"
        );

        check(
            !genesis.see({.1f, .1f, .1f}),
            "Unfamiliar input not assigned a known pattern"
        );

        genesis.tick();

        check(
            genesis.activeWord() == "unknown",
            "No spontaneous label for unfamiliar input"
        );

        genesis.save(path);

        GenesisPlasticity reloaded;

        check(
            reloaded.load(path),
            "Checkpoint reloads"
        );

        check(
            reloaded.language.weightFrom(
                reloaded.vision,
                v,
                l
            ) == after,
            "Exact learned connection restored"
        );

        reloaded.see(dog.visualData);
        reloaded.tick();

        check(
            reloaded.activeWord() == "dog",
            "Restored network recalls without new training"
        );

        std::cout
            << "Memory saved to "
            << std::filesystem::absolute(path)
            << '\n';

        return 0;

    } catch (const std::exception& e) {

        std::cerr
            << "FAIL: "
            << e.what()
            << '\n';

        return 1;
    }
}
