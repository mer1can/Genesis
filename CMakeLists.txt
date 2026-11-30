cmake_minimum_required(VERSION 3.16)

project(Genesis LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(Genesis
        main.cpp
        Stimulus.h
        SensorySystem.h
        VisualSystem.h
        AuditorySystem.h
        LanguageSystem.h
        AssociativeMemorySystem.h
        CognitiveNetwork.h
        MemoryStorage.h
)

add_executable(GenesisVision
        vision_experiment.cpp
        NeuralVision.h
        LanguageSystem.h
        MemoryStorage.h
)

add_executable(GenesisMemory
        memory_experiment.cpp
        CognitiveNetwork.h
        MemoryStorage.h
)

enable_testing()

add_test(NAME GenesisIntegration COMMAND Genesis)

add_executable(GenesisPlasticity
        plasticity_experiment.cpp
        PlasticRegion.h
        MemoryStorage.h
        CognitiveNetwork.h
)