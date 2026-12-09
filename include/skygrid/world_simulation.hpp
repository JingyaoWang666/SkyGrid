#pragma once
#include "skygrid/simulation.hpp"
#include <memory>

namespace sky {
std::unique_ptr<ISimulation> makeWorldSimulation(unsigned seed);
std::unique_ptr<ITeamSimulation> makeTeamWorldSimulation(unsigned seed);
}
