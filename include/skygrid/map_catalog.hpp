#pragma once
#include "skygrid/game_types.hpp"
#include <array>
#include <vector>

namespace sky {
using MapTerrain = std::array<bool, W * H>; // True for blocked cells, indexed by y * W + x.

struct MapDefinition {
    const char* name; // UTF-8 display name.
    const char* englishName;
    MapTerrain blocked;
};

const std::vector<MapDefinition>& mapCatalog();
// The first entry is the legacy terrain used by callers that omit a map.
const MapDefinition& defaultMap();
}
