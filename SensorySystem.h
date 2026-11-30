#pragma once
#include "MemoryStorage.h"

#include <vector>
#include <optional>
#include <cmath>
#include <stdexcept>
#include <cstddef>
struct Recognition { std::size_t id; float confidence; };
class SensorySystem {
    std::vector<std::vector<float>> memory;
    float threshold = .15f;
    static void validate(const std::vector<float>& x) {
        if(x.empty()) throw std::invalid_argument("Empty pattern");
        for(float v:x) if(!std::isfinite(v)) throw std::invalid_argument("Nonfinite feature");
    }
public:
    std::optional<Recognition> recognize(const std::vector<float>& x) const {
        validate(x); std::optional<Recognition> best; float nearest=threshold;
        for(std::size_t i=0;i<memory.size();++i) {
            if(memory[i].size()!=x.size()) continue;
            float sum=0; for(std::size_t j=0;j<x.size();++j) { float d=x[j]-memory[i][j]; sum+=d*d; }
            float d=std::sqrt(sum);
            if(d<=threshold && (!best || d<nearest)) { nearest=d; best=Recognition{i,1.f/(1.f+d/threshold)}; }
        } return best;
    }
    std::size_t process(const std::vector<float>& x) { if(auto r=recognize(x)) return r->id; memory.push_back(x); return memory.size()-1; }
    void setRecognitionThreshold(float t) { if(!std::isfinite(t)||t<=0) throw std::invalid_argument("Invalid threshold"); threshold=t; }
    float getRecognitionThreshold() const {return threshold;}
    std::size_t memorySize() const {return memory.size();}
    const std::vector<float>& recall(std::size_t id) const {return memory.at(id);}
    void saveMemory(std::ostream& out) const {

        out << threshold << '\n';
        out << memory.size() << '\n';

        for (const auto& pattern : memory) {
            MemoryStorage::writeVector(out, pattern);
        }
    }

    void loadMemory(std::istream& in) {

        float newThreshold;

        if (!(in >> newThreshold) ||
            !std::isfinite(newThreshold) ||
            newThreshold <= 0) {

            throw std::runtime_error(
                "Invalid recognition threshold"
            );
            }

        auto count = MemoryStorage::readCount(
            in, 100000
        );

        std::vector<std::vector<float>> restored;

        for (std::size_t i = 0; i < count; ++i) {

            auto pattern = MemoryStorage::readVector(in);

            validate(pattern);

            restored.push_back(std::move(pattern));
        }

        threshold = newThreshold;
        memory.swap(restored);
    }
};
