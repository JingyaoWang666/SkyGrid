#pragma once
#include "skygrid/policy.hpp"
#include "skygrid/simulation.hpp"
#include <memory>

namespace sky {
struct PolicyRegistration {
    PolicyOption option;
    std::unique_ptr<IPolicy> (*create)(Team);
};

const std::vector<PolicyRegistration>& policyCatalog();
}
