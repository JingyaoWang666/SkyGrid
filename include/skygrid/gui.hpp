#pragma once

namespace sky {
class ISimulation;
struct OnlineMatchFactory;
// The supplied instance is already initialized with seed and lives through the GUI loop.
void runGui(ISimulation& simulation, unsigned seed);
void runGui(ISimulation& simulation, unsigned seed, const OnlineMatchFactory& matches);
}
