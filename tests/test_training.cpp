#include "../training/environment.hpp"
#include "skygrid/world_simulation.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

using namespace sky;

namespace {
void check(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

void testDecisionFrame() {
    World world(42);
    auto& units = const_cast<Snapshot&>(world.snapshot()).units;
    units = {
        DroneFactory::create(1, Team::A, Kind::Laser, {8,5}),
        DroneFactory::create(2, Team::A, Kind::Ram, {8,8}),
        DroneFactory::create(3, Team::B, Kind::Laser, {5,6}),
        DroneFactory::create(4, Team::B, Kind::Bomber, {7,5}),
    };
    world.prepareTick();
    world.prepareTick();
    const auto turns = world.policyTurns(Team::A);
    const auto& view = turns.front().observation;
    check(view.tick == 1 && turns.size() == 2, "first decision tick is stable");
    check(view.visibleEnemies.size() == 2 && view.visibleEnemies[1].kind == Kind::Bomber &&
          view.visibleAllies.size() == 1, "typed local contacts");
    check(!view.moveMask[2] && view.attackMask[4], "walls are masked without imposing a firing cooldown");
    check(std::find(view.obstacles.begin(), view.obstacles.end(), Pos{11,13}) == view.obstacles.end(),
          "obstacles beyond vision stay hidden");
    world.stepWithActions(Team::A, {
        {1, {{8,6}, {}, AttackIntent::Left}},
        {2, {{9,8}, Pos{10,8}}},
    });
    const auto& events = world.messages().latest();
    check(std::any_of(events.begin(), events.end(), [](const Event& event) {
        return event.type == EventType::LaserFired && event.sender == 1 && event.origin == Pos{8,6};
    }), "odd-tick laser fires from its actual new position");
    check(units[1].pos == Pos{10,8}, "Ram can submit both steps");
}

void testTrainingResult() {
    training::Environment environment;
    auto turns = environment.reset(42, Team::A, "rule");
    const auto& unit = turns.front();
    const Pos p = unit.observation.self.pos;
    // Use a deterministic test placement adjacent to a wall.
    auto& state = const_cast<Snapshot&>(environment.snapshot());
    state.units.front().pos = {8,4};
    const auto result = environment.step({{unit.id, {{9,4}, {}}}});
    check(result.tick == 1 && result.terrainCollisions == 1, "attempted wall move is counted");
    check(std::abs(result.reward - (-0.10)) < 1e-9, "terrain penalty contributes to team reward");
    check(!result.observations.empty() && result.observations.front().observation.tick == 2,
          "response pairs the completed reward with the next decision frame");
    turns = environment.reset(42);
    check(turns.front().observation.self.pos == p, "reset reproduces initial observation");

    // One moving laser hits a unit on the first tick, while another finishes the base.
    auto& finishing = const_cast<Snapshot&>(environment.snapshot());
    finishing.bases[1].hp = 4;
    finishing.units = {
        DroneFactory::create(1, Team::A, Kind::Laser, {4,8}),
        DroneFactory::create(2, Team::A, Kind::Laser, {W-4,H/2}),
        DroneFactory::create(3, Team::B, Kind::Laser, {7,7}),
        DroneFactory::create(4, Team::A, Kind::Bomber, {7,10}),
    };
    const auto terminal = environment.step({
        {1, {{4,7}, {}, AttackIntent::Right}},
        {2, {{W-4,H/2}, {}, AttackIntent::Right}},
    });
    check(terminal.terminated && !terminal.truncated && terminal.outcome == Outcome::A &&
          terminal.observations.empty(), "base destruction ends the episode");
    check(terminal.enemyHits == 1 && std::abs(terminal.reward - 25.33) < 1e-9,
          "unit hit and base damage are counted separately from winning");
}

void testSwitch() {
    auto simulation = makeWorldSimulation(42);
    check(simulation->selectPolicy(Team::B, "random"), "built-in policy is selectable");
    check(!simulation->selectPolicy(Team::A, "missing"), "unknown policy rejected");
    simulation->step();
    simulation->reset(42);
    check(simulation->selectedPolicy(Team::A) == "rule" &&
          simulation->selectedPolicy(Team::B) == "random", "policy choice is per side and survives reset");
}

void testSwarmDirective() {
    auto simulation = makeTeamWorldSimulation(42, MapTerrain{});
    auto& units = const_cast<Snapshot&>(simulation->snapshot()).units;
    units = {
        DroneFactory::create(1, Team::A, Kind::Ram, {6,7}),
        DroneFactory::create(2, Team::B, Kind::Bomber, {9,7}),
    };
    check(simulation->takeControlFor(Team::A, 1), "manual control is available under Rule");
    check(simulation->selectPolicy(Team::A, CollaborativePolicyId), "switch to collaborative policy");
    check(!simulation->controlledId() && !simulation->submit({1, {1,0}}),
          "team orders control every friendly unit");
    check(simulation->takeControlFor(Team::B, 2), "other side remains independent");
    check(simulation->submitTeamDirective(Team::A, TeamOrder::SwarmAttack) &&
          !simulation->submitTeamDirective(Team::A, EnemySelection{1}), "require an enemy target");
    simulation->step();
    check(units.front().pos == Pos{6,7}, "swarm holds while awaiting a target");

    check(simulation->submitTeamDirective(Team::A, EnemySelection{2}) &&
          simulation->submitFor(Team::B, {2, {0,1}}), "lock the enemy by ID before it moves");
    simulation->step();
    check(units.front().pos == Pos{8,7}, "swarm starts toward the position at selection");
    simulation->step();
    const auto status = simulation->teamCommandStatus(Team::A);
    check(std::none_of(units.begin(), units.end(), [](const Drone& unit) { return unit.id == 2; }) &&
          status && !status->target &&
          status->awaiting == OrderSelection::EnemyTarget, "target death rearms selection");
    simulation->reset(42);
    check(simulation->selectedPolicy(Team::A) == CollaborativePolicyId &&
          simulation->teamCommandStatus(Team::A)->order == TeamOrder::Hold,
          "reset keeps the mode and clears the order");
}

void testSwarmBaseTarget() {
    auto simulation = makeWorldSimulation(42, MapTerrain{});
    auto& state = const_cast<Snapshot&>(simulation->snapshot());
    state.units = {
        DroneFactory::create(1, Team::A, Kind::Ram, {21,7}),
        DroneFactory::create(2, Team::A, Kind::Laser, {23,11}),
    };
    check(simulation->selectPolicy(Team::A, CollaborativePolicyId) &&
          simulation->submitTeamDirective(Team::A, TeamOrder::SwarmAttack) &&
          simulation->submitTeamDirective(Team::A, EnemySelection{EnemyBaseTargetId}),
          "select the enemy base without enemy units");
    simulation->step();
    check(state.bases[1].hp < Base::MaxHp && state.units.size() == 1 &&
          state.units.front().pos == Pos{23,10}, "ram hits the base while laser approaches it");
    const int hp = state.bases[1].hp;
    simulation->step();
    check(state.bases[1].hp < hp &&
          simulation->teamCommandStatus(Team::A)->target == EnemyBaseTargetId,
          "laser attacks the base using its normal rule while the target stays locked");
}

void testRallyAndDefense() {
    auto simulation = makeTeamWorldSimulation(42, MapTerrain{});
    auto& units = const_cast<Snapshot&>(simulation->snapshot()).units;
    units = {
        DroneFactory::create(1, Team::A, Kind::Ram, {3,6}),
        DroneFactory::create(2, Team::A, Kind::Bomber, {4,6}),
    };
    check(simulation->selectPolicy(Team::A, CollaborativePolicyId), "switch to collaborative policy");
    check(simulation->submitTeamDirective(Team::A, TeamOrder::Rally) &&
          !simulation->submitTeamDirective(Team::A, CommandArea{{5,6},{5,6}}),
          "reject an area with too few cells");
    const CommandArea area{{5,5},{6,6}};
    check(simulation->submitTeamDirective(Team::A, area), "accept a reachable rally area");
    simulation->step();
    simulation->step();
    const auto positions = std::array<Pos, 2>{units[0].pos, units[1].pos};
    simulation->step();
    check(area.contains(positions[0]) && area.contains(positions[1]) &&
          units[0].pos == positions[0] && units[1].pos == positions[1], "hold after entering the area");

    simulation->reset(42);
    units = {
        DroneFactory::create(1, Team::A, Kind::Ram, {2,7}),
        DroneFactory::create(2, Team::A, Kind::Bomber, {0,5}),
    };
    check(simulation->submitTeamDirective(Team::A, TeamOrder::DefendBase), "switch to base defense");
    simulation->step();
    simulation->step();
    const auto base = simulation->snapshot().bases[0].pos;
    check(distance(units[0].pos, base) == 1 &&
          distance(units[1].pos, base) == 1, "defenders return to distinct cells beside the base");
}

void testCollaborativeAttack() {
    auto simulation = makeTeamWorldSimulation(42, MapTerrain{});
    auto& units = const_cast<Snapshot&>(simulation->snapshot()).units;
    units = {
        DroneFactory::create(1, Team::A, Kind::Laser, {5,7}),
        DroneFactory::create(2, Team::B, Kind::Bomber, {8,7}),
    };
    check(simulation->selectPolicy(Team::A, CollaborativePolicyId) &&
          simulation->takeControlFor(Team::B, 2), "set up laser in the default hold order");
    simulation->step();
    check(units[1].hp == stats(Kind::Bomber).hp, "Rule laser skips odd ticks");
    simulation->step();
    check(units.front().pos == Pos{5,7} && units[1].hp < stats(Kind::Bomber).hp,
          "hold keeps the laser stationary while preserving Rule attack");

    auto rule = makeWorldSimulation(42);
    auto allOut = makeWorldSimulation(42);
    check(allOut->selectPolicy(Team::A, CollaborativePolicyId) &&
          allOut->submitTeamDirective(Team::A, TeamOrder::AllOutAttack),
          "select the all-out order");
    for (int i = 0; i < 24; ++i) {
        rule->step();
        allOut->step();
        const auto& expected = rule->snapshot();
        const auto& actual = allOut->snapshot();
        check(actual.units.size() == expected.units.size() &&
              actual.bases[0].hp == expected.bases[0].hp &&
              actual.bases[1].hp == expected.bases[1].hp, "all-out matches the Rule outcome");
        for (size_t j = 0; j < expected.units.size(); ++j)
            check(actual.units[j].id == expected.units[j].id &&
                  actual.units[j].pos == expected.units[j].pos &&
                  actual.units[j].hp == expected.units[j].hp, "all-out matches Rule movement and damage");
    }
}
}

int main() {
    testDecisionFrame();
    testTrainingResult();
    testSwitch();
    testSwarmDirective();
    testSwarmBaseTarget();
    testRallyAndDefense();
    testCollaborativeAttack();
}
