#pragma once
#include "VisualSystem.h"
#include "AuditorySystem.h"
#include "LanguageSystem.h"
#include "AssociativeMemorySystem.h"
#include "Stimulus.h"
#include "MemoryStorage.h"

// Typed peer connection: a sensory endpoint publishes evidence directly to AMS's session.
class RecallSession {
    AssociativeMemorySystem& ams;
    std::vector<Evidence> evidence;
public:
    explicit RecallSession(AssociativeMemorySystem& m):ams(m){}
    void receive(Modality source,std::optional<Recognition> r,float weight) {
        if(!std::isfinite(weight)||weight<0) throw std::invalid_argument("Invalid weight");
        std::erase_if(evidence,[&](const Evidence& e){return e.source==source;});
        if(r && weight>0) evidence.push_back({source,*r,weight});
    }
    auto recall() const {return ams.recall(evidence);}
    auto rank() const {return ams.rank(evidence);}

};
    template<class System,class Input>
class Connection {
    const System& source;
    Modality modality;
    float weight;
public:
    Connection(const System& s,Modality m,float w=1):source(s),modality(m),weight(w){}
    void publish(const Input& input,RecallSession& target,float reliability=1) const {
        if(!std::isfinite(reliability)||reliability<0||reliability>1) throw std::invalid_argument("Invalid reliability");
        target.receive(modality,source.recognize(input),weight*reliability);
    }
};
class CognitiveNetwork {
public:
    VisualSystem vision; AuditorySystem hearing; LanguageSystem language; AssociativeMemorySystem ams;
    Connection<VisualSystem,std::vector<float>> visualLink{vision,Modality::Visual,1.5f};
    Connection<AuditorySystem,std::vector<float>> auditoryLink{hearing,Modality::Auditory,1.f};
    Connection<LanguageSystem,std::string> languageLink{language,Modality::Language,1.f};
    CognitiveNetwork()=default;
    CognitiveNetwork(const CognitiveNetwork&)=delete;
    CognitiveNetwork& operator=(const CognitiveNetwork&)=delete;
    void learn(const Stimulus& s) {auto v=vision.process(s.visualData);auto a=hearing.process(s.auditoryData);auto l=language.process(s.languageData);ams.bind(v,a,l);}
    void saveMemory(
    const std::filesystem::path& path
) const {

        MemoryStorage::save(path, [&](std::ostream& out) {

            out << "GENESIS_NETWORK_1\n";

            vision.saveMemory(out);
            hearing.saveMemory(out);
            language.saveMemory(out);
            ams.saveMemory(out);
        });
    }

    bool loadMemory(
        const std::filesystem::path& path
    ) {

        if (!std::filesystem::exists(path)) {
            return false;
        }

        std::ifstream file(path);

        std::string signature;

        if (!(file >> signature) ||
            signature != "GENESIS_NETWORK_1") {

            throw std::runtime_error(
                "Incompatible cognitive memory"
            );
            }

        VisualSystem restoredVision;
        AuditorySystem restoredHearing;
        LanguageSystem restoredLanguage;
        AssociativeMemorySystem restoredAMS;

        restoredVision.loadMemory(file);
        restoredHearing.loadMemory(file);
        restoredLanguage.loadMemory(file);

        restoredAMS.loadMemory(
            file,
            restoredVision.memorySize(),
            restoredHearing.memorySize(),
            restoredLanguage.memorySize()
        );

        vision = std::move(restoredVision);
        hearing = std::move(restoredHearing);
        language = std::move(restoredLanguage);
        ams = std::move(restoredAMS);

        return true;
    }
};
