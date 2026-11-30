#pragma once
#include "SensorySystem.h"
#include "MemoryStorage.h"
#include <string>
#include <iomanip>

class LanguageSystem {
    std::vector<std::string> memory;
public:
    std::optional<Recognition> recognize(const std::string& x) const { for(std::size_t i=0;i<memory.size();++i) if(memory[i]==x) return Recognition{i,1}; return std::nullopt; }
    std::size_t process(const std::string& x) {if(x.empty()) throw std::invalid_argument("Empty word"); if(auto r=recognize(x)) return r->id; memory.push_back(x); return memory.size()-1;}
    std::size_t memorySize() const {return memory.size();}
    const std::string& recall(std::size_t id) const {return memory.at(id);}
    void saveMemory(std::ostream& out) const {

        out << memory.size() << '\n';

        for (const auto& word : memory) {
            out << std::quoted(word) << '\n';
        }
    }

    void loadMemory(std::istream& in) {

        auto count = MemoryStorage::readCount(
            in, 100000
        );

        std::vector<std::string> restored;

        for (std::size_t i = 0; i < count; ++i) {

            std::string word;

            if (!(in >> std::quoted(word)) ||
                word.empty()) {

                throw std::runtime_error(
                    "Invalid language memory"
                );
                }

            restored.push_back(std::move(word));
        }

        memory.swap(restored);
    }
};
