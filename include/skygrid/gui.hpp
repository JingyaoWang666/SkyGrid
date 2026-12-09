#pragma once
#include "skygrid/map_catalog.hpp"
#include "skygrid/simulation.hpp"
#include <functional>
#include <memory>

namespace sky {
struct OnlineMatchFactory;
using LocalSimulationFactory = std::function<std::unique_ptr<ISimulation>(unsigned, const MapTerrain&)>;

void runGui(const LocalSimulationFactory& local, const std::vector<MapDefinition>& maps,
            unsigned seed, const OnlineMatchFactory* matches = nullptr);
}
