#include "../training/environment.hpp"
#include "actor_network.hpp"
#include "skygrid/world_simulation.hpp"
#include <algorithm>
#include <stdexcept>
#include <utility>

namespace {
using namespace sky;

void check(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

void testPolicySwitching() {
    auto game = makeWorldSimulation(42);
    const auto options = game->availablePolicies();
    check(game->selectedPolicy(Team::A) == "rule" && game->selectedPolicy(Team::B) == "rule",
          "both local teams still default to Rule");
    for (const char* id : {"rule", "random", CollaborativePolicyId, "ippo", "mappo"}) {
        check(std::count_if(options.begin(), options.end(), [&](const PolicyOption& p) {
            return p.id == id;
        }) == 1, "local picker contains each expected policy once");
    }
    for (Team side : {Team::A, Team::B}) {
        const Team other = side == Team::A ? Team::B : Team::A;
        const auto kept = game->selectedPolicy(other);
        for (const auto& option : options) {
            check(game->selectPolicy(side, option.id) && !game->selectPolicy(side, "missing"),
                  "picker accepts registered policies only");
            game->step();
            check(game->selectedPolicy(side) == option.id && game->selectedPolicy(other) == kept,
                  "switching one side leaves the other unchanged");
            check(game->teamCommandStatus(side).has_value() == (option.id == CollaborativePolicyId),
                  "only Collaborative exposes team commands");
            game->reset(73);
            check(game->snapshot().tick == 0 && game->selectedPolicy(side) == option.id &&
                  game->selectedPolicy(other) == kept, "reset preserves both choices");
            game->step();
            check(game->snapshot().tick == 1, "reset game accepts a tick with restored policies");
        }
    }
}

void testMirroredMasksAndTies() {
    PolicyObservation view{};
    view.tick = view.maxTicks = MaxTicks;
    view.self = {Kind::Ram, {W - 1, 0}, 4, 4, false};
    view.ownBase = {{W - 1, H / 2}, 100};
    view.enemyBase = {{0, H / 2}, 100};
    view.obstacles = {{W - 8, 0}};
    view.moveMask[0] = view.moveMask[3] = view.moveMask[4] = true;
    for (int first : {0, 3, 4}) view.secondMoveMask[first][0] = true;
    view.secondMoveMask[4][3] = view.secondMoveMask[4][4] = true;
    view.attackMask[0] = true;
    const auto input = neural::encode(view, Team::B);
    check(input.features[3] == 0.f && input.features[7] == 1.f && input.features[11] == 1.f &&
          input.features[14 + 7 * 15 + 14] == 1.f, "B reflects the board and local grid edges");
    check(input.masks[2] && !input.masks[4] && input.masks[5 + 5 * 2 + 2] &&
          !input.masks[5 + 5 * 2 + 4], "both axes of the conditional move mask reflect");
    neural::Logits scores{};
    scores[1] = scores[5 + 5 * 2 + 4] = scores[35] = 100.f; // Invalid maxima.
    scores[2] = scores[3] = scores[5 + 5 * 2 + 2] = scores[5 + 5 * 2 + 3] = 1.f;
    const auto choice = neural::choose(scores, input);
    check(choice == neural::Choice{2, 2, 0}, "argmax picks the first legal maximum in each head");
    const auto action = neural::decode(view, Team::B, choice);
    check(action.moveTarget == Pos{W - 2, 0} && action.secondMoveTarget == Pos{W - 3, 0},
          "B's second step is relative to its reflected first target");

    view.self = {Kind::Laser, view.self.pos, 10, 10, false};
    view.secondMoveMask[4][3] = view.secondMoveMask[4][4] = false;
    view.attackMask = {true, true, true, true, true, false};
    scores[32] = scores[34] = 2.f;
    const auto laser = neural::choose(scores, neural::encode(view, Team::B));
    check(laser == neural::Choice{2, 0, 2} &&
          neural::decode(view, Team::B, laser).attack == AttackIntent::Left,
          "single-step units stop and B converts directional actions to world coordinates");
}

size_t direction(Pos from, Pos to) {
    for (size_t i = 0; i < MoveOffsets.size(); ++i)
        if (from + MoveOffsets[i] == to) return i;
    throw std::runtime_error("policy returned a non-adjacent move");
}

void checkLegal(const PolicyObservation& view, const PolicyAction& action) {
    const auto first = direction(view.self.pos, action.moveTarget);
    const auto second = action.secondMoveTarget ? direction(action.moveTarget, *action.secondMoveTarget) : 0;
    const auto attack = static_cast<size_t>(action.attack);
    check(view.moveMask[first] && view.secondMoveMask[first][second] &&
          attack < view.attackMask.size() && view.attackMask[attack],
          "actor respects the actual unit's world-coordinate action masks");
}

void testOpening(const MapTerrain& terrain, Team side, neural::Algorithm algorithm) {
    constexpr unsigned seed = 42;
    const bool ippo = algorithm == neural::Algorithm::IPPO;
    const char* opponent = ippo ? "mappo" : "ippo";
    auto game = makeWorldSimulation(73, terrain);
    check(game->selectPolicy(side, ippo ? "ippo" : "mappo") &&
          game->selectPolicy(side == Team::A ? Team::B : Team::A, opponent), "select both actors");
    game->reset(seed);
    training::Environment env;
    auto turns = env.reset(seed, side, opponent, terrain);
    auto actor = neural::makePolicy(algorithm, side);
    std::mt19937 rng(seed);
    for (int tick = 1; tick <= 6 * SpawnEvery; ++tick) {
        std::vector<PolicyOrder> orders;
        for (const auto& turn : turns) {
            const auto action = actor->decide(turn.observation, rng);
            checkLegal(turn.observation, action);
            orders.push_back({turn.id, action});
        }
        auto result = env.step(orders);
        game->step();
        const auto& actual = game->snapshot();
        const auto& expected = env.snapshot();
        check(actual.tick == tick && result.tick == tick && result.outcome == actual.outcome &&
              result.terrainCollisions == 0 && actual.bases[0].hp == expected.bases[0].hp &&
              actual.bases[1].hp == expected.bases[1].hp, "GUI and external actions agree on the tick");
        // The environment prepares next tick's arrivals before returning.
        if (result.outcome != Outcome::Running || expected.tick % SpawnEvery != 0) {
            check(std::equal(actual.units.begin(), actual.units.end(), expected.units.begin(),
                             expected.units.end(), [](const Drone& a, const Drone& b) {
                return a.id == b.id && a.team == b.team && a.kind == b.kind && a.hp == b.hp &&
                       a.pos == b.pos && a.bombSpent == b.bombSpent;
            }), "GUI after reset reproduces the selected actors' actions");
        }
        if (result.outcome != Outcome::Running) break;
        turns = std::move(result.observations);
    }
    check(rng == std::mt19937(seed), "greedy inference leaves the policy RNG unchanged");
}

void testCompleteMatch() {
    auto game = makeWorldSimulation(73);
    check(game->selectPolicy(Team::A, "ippo") && game->selectPolicy(Team::B, "mappo"),
          "start a full local match");
    for (int tick = 1; tick <= MaxTicks && game->snapshot().outcome == Outcome::Running; ++tick) {
        game->step();
        const auto& state = game->snapshot();
        check(state.tick == tick && state.units.size() <= 2 * TeamLimit, "bounded match progression");
        for (const auto& unit : state.units) {
            check(insideBoard(unit.pos) && game->passable(unit.pos) &&
                  unit.hp > 0 && unit.hp <= game->maxUnitHp(unit.kind), "valid live unit state");
        }
    }
    const auto tick = game->snapshot().tick;
    const auto outcome = game->snapshot().outcome;
    game->step();
    check(outcome != Outcome::Running && game->snapshot().tick == tick &&
          game->snapshot().outcome == outcome, "a completed game stays finished");
}
}

int main() {
    testPolicySwitching();
    testMirroredMasksAndTies();
    for (const auto& map : sky::mapCatalog())
        for (auto side : {sky::Team::A, sky::Team::B})
            for (auto algorithm : {sky::neural::Algorithm::IPPO, sky::neural::Algorithm::MAPPO})
                testOpening(map.blocked, side, algorithm);
    testCompleteMatch();
}
