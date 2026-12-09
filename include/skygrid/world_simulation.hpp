#pragma once
#include "skygrid/map_catalog.hpp"
#include "skygrid/simulation.hpp"
#include <memory>

namespace sky {
std::unique_ptr<ISimulation> makeWorldSimulation(unsigned seed,
                                                const MapTerrain& terrain = defaultMap().blocked);
std::unique_ptr<ITeamSimulation> makeTeamWorldSimulation(
    unsigned seed, const MapTerrain& terrain = defaultMap().blocked);
}
