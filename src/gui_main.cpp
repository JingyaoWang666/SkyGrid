#include "skygrid/gui.hpp"
#include "skygrid/online_match.hpp"
#include "skygrid/world_simulation.hpp"

int main() {
    constexpr unsigned seed = 42;
    auto simulation = sky::makeWorldSimulation(seed);
#ifdef SKYGRID_NETWORK_ENABLED
    const sky::OnlineMatchFactory matches{
        [](unsigned matchSeed) {
            return sky::hostMatch(sky::makeTeamWorldSimulation(matchSeed), matchSeed);
        },
        sky::joinMatch
    };
    sky::runGui(*simulation, seed, matches);
#else
    sky::runGui(*simulation, seed);
#endif
}
