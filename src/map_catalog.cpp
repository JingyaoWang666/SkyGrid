#include "skygrid/map_catalog.hpp"

namespace sky {
namespace {
// Mirror each obstacle cluster by rotating it 180 degrees around the board center.
void mirroredBlock(MapTerrain& terrain, Pos first, Pos last) {
    for (int y = first.y; y <= last.y; ++y) {
        for (int x = first.x; x <= last.x; ++x) {
            terrain[y * W + x] = true;
            terrain[(H - 1 - y) * W + (W - 1 - x)] = true;
        }
    }
}

MapTerrain canyon() {
    MapTerrain terrain{};
    mirroredBlock(terrain, {9, 3}, {10, 5});
    for (int y : {0, 3, 4, 5})
        mirroredBlock(terrain, {11, y}, {12, y});
    return terrain;
}

MapTerrain plains() {
    MapTerrain terrain{};
    mirroredBlock(terrain, {8, 4}, {8, 4});
    mirroredBlock(terrain, {11, 10}, {11, 10});
    return terrain;
}

MapTerrain mountains() {
    MapTerrain terrain{};
    mirroredBlock(terrain, {4, 1}, {6, 3});
    mirroredBlock(terrain, {8, 4}, {10, 6});
    mirroredBlock(terrain, {11, 1}, {13, 3});
    mirroredBlock(terrain, {5, 9}, {7, 10});
    mirroredBlock(terrain, {10, 9}, {10, 10});
    return terrain;
}
}

const std::vector<MapDefinition>& mapCatalog() {
    static const std::vector<MapDefinition> maps{
        {u8"峡谷", "Canyon", canyon()},
        {u8"平原", "Plains", plains()},
        {u8"山地", "Mountains", mountains()},
    };
    return maps;
}

const MapDefinition& defaultMap() { return mapCatalog().front(); }
}
