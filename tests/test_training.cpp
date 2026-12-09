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
}

int main() {
    testDecisionFrame();
    testTrainingResult();
    testSwitch();
}
