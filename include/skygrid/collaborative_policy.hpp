#pragma once
#include "skygrid/builtin_policies.hpp"
#include "skygrid/map_catalog.hpp"
#include "skygrid/simulation.hpp"

namespace sky {
class CollaborativePolicy final : public IPolicy {
public:
    explicit CollaborativePolicy(Team team) : team_(team) {}

    const TeamCommandStatus& status() const { return status_; }
    bool submit(const TeamDirective&, const Snapshot&, const MapTerrain&);
    void prepare(const Snapshot&, const MapTerrain&);
    void refreshTarget(const Snapshot&);
    PolicyAction decide(const PolicyObservation&, std::mt19937&) const override;

private:
    Team team_;
    RulePolicy rule_;
    TeamCommandStatus status_;
    std::optional<Pos> selectedPosition_;
    MapTerrain blocked_{}, allies_{};
    std::vector<Pos> destinations_;
};
}
