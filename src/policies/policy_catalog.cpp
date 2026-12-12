#include "skygrid/policy_catalog.hpp"
#include "skygrid/builtin_policies.hpp"
#include "skygrid/collaborative_policy.hpp"
#include "actor_network.hpp"

namespace sky {
const std::vector<PolicyRegistration>& policyCatalog() {
    static const std::vector<PolicyRegistration> catalog{
        {{"rule", "Rule"}, [](Team) -> std::unique_ptr<IPolicy> { return std::make_unique<RulePolicy>(); }},
        {{"random", "Random"}, [](Team) -> std::unique_ptr<IPolicy> { return std::make_unique<RandomPolicy>(); }},
        {{CollaborativePolicyId, "Collaborative"},
            [](Team team) -> std::unique_ptr<IPolicy> { return std::make_unique<CollaborativePolicy>(team); }},
        {{"ippo", "IPPO"}, [](Team team) { return neural::makePolicy(neural::Algorithm::IPPO, team); }},
        {{"mappo", "MAPPO"}, [](Team team) { return neural::makePolicy(neural::Algorithm::MAPPO, team); }},
    };
    return catalog;
}
}
