#include "skygrid/gui.hpp"
#include "skygrid/online_match.hpp"
#include "skygrid/world_simulation.hpp"

int main() {
    constexpr unsigned seed = 42;
#ifdef SKYGRID_NETWORK_ENABLED
    const sky::OnlineMatchFactory matches{
        [](unsigned matchSeed, const sky::MapTerrain& terrain) {
            return sky::hostMatch(sky::makeTeamWorldSimulation(matchSeed, terrain), matchSeed);
        },
        sky::joinMatch
    };
    sky::runGui(sky::makeWorldSimulation, sky::mapCatalog(), seed, &matches);
#else
    sky::runGui(sky::makeWorldSimulation, sky::mapCatalog(), seed);
#endif
}
