#pragma once
#include "skygrid/policy.hpp"

namespace sky {
class RulePolicy final : public IPolicy {
public:
    PolicyAction decide(const PolicyObservation&, std::mt19937&) const override;
};
class RandomPolicy final : public IPolicy {
public:
    PolicyAction decide(const PolicyObservation&, std::mt19937&) const override;
};
}
