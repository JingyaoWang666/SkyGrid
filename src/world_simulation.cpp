#include "skygrid/world_simulation.hpp"
#include "skygrid/world.hpp"
#include "skygrid/policy_catalog.hpp"
#include <algorithm>

namespace sky {
namespace {
class WorldSimulation final : public ITeamSimulation {
    MapTerrain terrain_;
    World world_;
    std::array<std::string, 2> selected_{{"rule", "rule"}};

public:
    WorldSimulation(unsigned seed, const MapTerrain& terrain)
        : terrain_(terrain), world_(seed, terrain_) {}

    const Snapshot& snapshot() const override { return world_.snapshot(); }
    bool passable(Pos cell) const override { return world_.board().passable(cell); }
    int maxUnitHp(Kind kind) const override { return stats(kind).hp; }
    const std::vector<Event>& latestEvents() const override { return world_.messages().latest(); }
    const std::vector<Event>& eventHistory() const override { return world_.messages().history(); }
    PlayerControl control(Team team) const override {
        return {world_.controlledId(team), world_.ramEngaged(team), world_.ramTarget(team)};
    }

    bool takeControlFor(Team team, int id) override { return world_.takeControl(id, team); }
    void releaseControlFor(Team team) override { world_.releaseControl(team); }
    bool submitFor(Team team, Command command) override { return world_.submit(command, team); }
    void step() override { world_.step(); }
    void reset(unsigned seed) override {
        world_ = World(seed, terrain_);
        const auto selected = selected_;
        selectPolicy(Team::A, selected[0]);
        selectPolicy(Team::B, selected[1]);
    }
    std::vector<PolicyOption> availablePolicies() const override {
        std::vector<PolicyOption> options;
        for (const auto& entry : policyCatalog()) options.push_back(entry.option);
        return options;
    }
    std::string selectedPolicy(Team team) const override {
        return selected_[team == Team::A ? 0 : 1];
    }
    bool selectPolicy(Team team, const std::string& id) override {
        const auto& catalog = policyCatalog();
        const auto entry = std::find_if(catalog.begin(), catalog.end(),
            [&](const PolicyRegistration& candidate) { return candidate.option.id == id; });
        if (entry == catalog.end()) return false;
        auto& selected = selected_[team == Team::A ? 0 : 1];
        world_.setPolicy(team, entry->create(team));
        selected = entry->option.id;
        return true;
    }
};
}

std::unique_ptr<ISimulation> makeWorldSimulation(unsigned seed, const MapTerrain& terrain) {
    return makeTeamWorldSimulation(seed, terrain);
}

std::unique_ptr<ITeamSimulation> makeTeamWorldSimulation(unsigned seed, const MapTerrain& terrain) {
    return std::make_unique<WorldSimulation>(seed, terrain);
}
}
