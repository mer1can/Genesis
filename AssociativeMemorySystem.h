#pragma once
#include "SensorySystem.h"
#include "MemoryStorage.h"
#include <array>
#include <algorithm>
struct AssociatedMemory { std::size_t visualID, auditoryID, languageID, strength=1; };
enum class Modality { Visual, Auditory, Language };
struct Evidence { Modality source; Recognition match; float weight; };
struct RecallResult { AssociatedMemory memory; float score; };
class AssociativeMemorySystem {
    std::vector<AssociatedMemory> memories;
public:
    std::size_t associationID(
    std::size_t v,
    std::size_t a,
    std::size_t l
) const {

        for (std::size_t i = 0;
             i < memories.size(); ++i) {

            const auto& m = memories[i];

            if (m.visualID == v &&
                m.auditoryID == a &&
                m.languageID == l) {

                return i;
                }
             }

        throw std::out_of_range(
            "Unknown association"
        );
    }
    void bind(std::size_t v,std::size_t a,std::size_t l) {
        for(auto& m:memories) {
            if(m.visualID==v && m.auditoryID==a && m.languageID==l) {++m.strength; return;}
        }
        memories.push_back({v,a,l,1});
    }
    std::vector<RecallResult> rank(const std::vector<Evidence>& evidence) const {
        std::vector<RecallResult> results;
        for(const auto& m:memories) {
            std::array<std::size_t,3> ids{m.visualID,m.auditoryID,m.languageID};
            float score=0; bool matched=false;
            for(const auto& e:evidence) {bool same=ids.at(static_cast<std::size_t>(e.source))==e.match.id; matched|=same; score+=(same?1.f:-1.f)*e.weight*e.match.confidence;}
            if(matched) results.push_back({m,score});
        }
        std::stable_sort(results.begin(),results.end(),[](const auto& a,const auto& b){if(a.score!=b.score)return a.score>b.score;return a.memory.strength>b.memory.strength;}); return results;
    }
    std::optional<AssociatedMemory> recall(const std::vector<Evidence>& e) const {
        auto r=rank(e); if(r.empty()||r[0].score<=0) return std::nullopt;
        if(r.size()>1 && std::abs(r[0].score-r[1].score)<.0001f && r[0].memory.strength==r[1].memory.strength) return std::nullopt;
        return r[0].memory;
    }
    std::optional<AssociatedMemory> recallByVisual(std::size_t id) const {return recall({{Modality::Visual,{id,1},1}});}
    std::optional<AssociatedMemory> recallByAuditory(std::size_t id) const {return recall({{Modality::Auditory,{id,1},1}});}
    std::optional<AssociatedMemory> recallByLanguage(std::size_t id) const {return recall({{Modality::Language,{id,1},1}});}
    std::size_t memorySize() const {return memories.size();}
    void saveMemory(std::ostream& out) const {

        out << memories.size() << '\n';

        for (const auto& m : memories) {

            out << m.visualID << ' '
                << m.auditoryID << ' '
                << m.languageID << ' '
                << m.strength << '\n';
        }
    }

    void loadMemory(
        std::istream& in,
        std::size_t visualCount,
        std::size_t auditoryCount,
        std::size_t languageCount
    ) {

        auto count = MemoryStorage::readCount(
            in, 100000
        );

        std::vector<AssociatedMemory> restored;

        for (std::size_t i = 0; i < count; ++i) {

            AssociatedMemory m{};

            if (!(in >> m.visualID
                     >> m.auditoryID
                     >> m.languageID
                     >> m.strength)) {

                throw std::runtime_error(
                    "Invalid associative memory"
                );
                     }

            if (m.visualID >= visualCount ||
                m.auditoryID >= auditoryCount ||
                m.languageID >= languageCount ||
                m.strength == 0) {

                throw std::runtime_error(
                    "Broken memory association"
                );
                }

            restored.push_back(m);
        }

        memories.swap(restored);
    }
};
