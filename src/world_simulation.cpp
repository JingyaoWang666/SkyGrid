#include "skygrid/world_simulation.hpp"
#include "skygrid/collaborative_policy.hpp"
#include "skygrid/world.hpp"
#include "skygrid/policy_catalog.hpp"
#include <algorithm>
#include <utility>

namespace sky {
namespace {
class WorldSimulation final : public ITeamSimulation {
    MapTerrain terrain_;
    World world_;
    std::array<std::string, 2> selected_{{"rule", "rule"}};
    // The active policies are owned by World.
    std::array<CollaborativePolicy*, 2> collaborative_{};

    CollaborativePolicy* collaborative(Team team) const {
        return collaborative_[team == Team::A ? 0 : 1];
    }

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

    bool takeControlFor(Team team, int id) override {
        return !collaborative(team) && world_.takeControl(id, team);
    }
    void releaseControlFor(Team team) override { world_.releaseControl(team); }
    bool submitFor(Team team, Command command) override {
        return !collaborative(team) && world_.submit(command, team);
    }
    void step() override {
        if (collaborative_[0] || collaborative_[1]) {
            world_.prepareTick();
            for (auto* policy : collaborative_)
                if (policy) policy->prepare(world_.snapshot(), terrain_);
        }
        world_.step();
        for (auto* policy : collaborative_)
            if (policy) policy->refreshTarget(world_.snapshot());
    }
    void reset(unsigned seed) override {
        world_ = World(seed, terrain_);
        collaborative_.fill(nullptr);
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
        const size_t side = team == Team::A ? 0 : 1;
        auto policy = entry->create(team);
        auto* commandPolicy = dynamic_cast<CollaborativePolicy*>(policy.get());
        if (commandPolicy) world_.releaseControl(team);
        world_.setPolicy(team, std::move(policy));
        collaborative_[side] = commandPolicy;
        selected_[side] = entry->option.id;
        return true;
    }
    std::optional<TeamCommandStatus> teamCommandStatus(Team team) const override {
        const auto* policy = collaborative(team);
        if (!policy) return std::nullopt;
        return policy->status();
    }
    bool submitTeamDirective(Team team, const TeamDirective& directive) override {
        auto* policy = collaborative(team);
        return policy && policy->submit(directive, world_.snapshot(), terrain_);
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
