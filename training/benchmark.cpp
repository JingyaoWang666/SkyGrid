// Paired evaluation of the policies registered in the game. CSV is the only stdout output.
#include "environment.hpp"
#include "skygrid/collaborative_policy.hpp"
#include "skygrid/policy_catalog.hpp"
#include "skygrid/world_simulation.hpp"
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace {
using namespace sky;

struct Group {
    int id;
    const char* candidate;
    const char* opponent;
    std::string_view protocol;
};

constexpr Group groups[] = {
    {1, "random", "rule", "autonomous"},
    {2, "rule", "rule", "autonomous"},
    {3, "ippo", "rule", "autonomous"},
    {4, "mappo", "rule", "autonomous"},
    {5, "mappo", "ippo", "autonomous"},
    {6, CollaborativePolicyId, "rule", "hold"},
    {7, CollaborativePolicyId, "rule", "scripted"},
};

std::unique_ptr<IPolicy> makeCandidate(const Group& group, Team side) {
    for (const auto& policy : policyCatalog())
        if (policy.option.id == group.candidate) return policy.create(side);
    throw std::runtime_error("candidate not registered");
}

// The environment has opened the next decision frame. Its only changes since
// settlement are the tick number and up to two arrivals appended to the roster.
void verifyState(const Snapshot& env, const Snapshot& gui) {
    const bool running = gui.outcome == Outcome::Running;
    if (env.outcome != gui.outcome || env.tick != gui.tick + int(running))
        throw std::runtime_error("GUI tick or outcome differs");
    for (size_t i = 0; i < gui.bases.size(); ++i) {
        const auto& a = env.bases[i];
        const auto& b = gui.bases[i];
        if (a.team != b.team || a.pos != b.pos || a.hp != b.hp)
            throw std::runtime_error("GUI base differs");
    }
    const auto extra = running && env.tick % SpawnEvery == 0 ? 2u : 0u;
    if (env.units.size() < gui.units.size() || env.units.size() > gui.units.size() + extra)
        throw std::runtime_error("GUI roster size differs");
    for (size_t i = 0; i < gui.units.size(); ++i) {
        const auto& a = env.units[i];
        const auto& b = gui.units[i];
        if (a.id != b.id || a.team != b.team || a.kind != b.kind || a.pos != b.pos ||
            a.hp != b.hp || a.bombSpent != b.bombSpent)
            throw std::runtime_error("GUI unit state or ordering differs");
    }
}

// Check arrivals via the GUI event stream, even if they leave in the same tick.
void stepGui(ISimulation& gui, const Snapshot& prepared) {
    size_t next = gui.snapshot().units.size();
    gui.step();
    for (const auto& event : gui.latestEvents()) {
        if (event.type != EventType::Spawned) continue;
        if (next >= prepared.units.size()) throw std::runtime_error("extra GUI arrival");
        const auto& unit = prepared.units[next++];
        if (event.tick != prepared.tick || event.subject != unit.id ||
            event.team != unit.team || event.pos != unit.pos)
            throw std::runtime_error("GUI arrival differs");
    }
    if (next != prepared.units.size()) throw std::runtime_error("missing GUI arrival");
}

void play(const Group& group, const MapDefinition& map, unsigned seed, Team side, bool verify) {
    const size_t own = side == Team::A ? 0 : 1;
    const Team other = side == Team::A ? Team::B : Team::A;
    training::Environment env;
    auto turns = env.reset(seed, side, group.opponent, map.blocked);
    auto candidate = makeCandidate(group, side);
    auto* collaborative = dynamic_cast<CollaborativePolicy*>(candidate.get());
    if (bool(collaborative) != (group.protocol != "autonomous"))
        throw std::runtime_error("candidate does not match protocol");
    // The learner replaces only its own policy. This is World's original per-side RNG.
    std::mt19937 rng(seed ^ (side == Team::A ? 0x9e3779b9u : 0x85ebca6bu));
    std::unique_ptr<ISimulation> gui;
    if (verify) {
        gui = makeWorldSimulation(seed, map.blocked);
        if (!gui->selectPolicy(side, group.candidate) || !gui->selectPolicy(other, group.opponent) ||
            gui->selectedPolicy(side) != group.candidate || gui->selectedPolicy(other) != group.opponent)
            throw std::runtime_error("GUI policy selection failed");
        verifyState(env.snapshot(), gui->snapshot());
    }

    double reward = 0;
    int hits = 0, collisions = 0, allyHits = 0, swing = 0;
    training::StepResult result;
    do {
        const auto& frame = env.snapshot();
        if (frame.tick != result.tick + 1 || frame.tick > MaxTicks)
            throw std::runtime_error("unexpected decision tick");
        if (collaborative) {
            if (group.protocol == "scripted" && (frame.tick == 1 || frame.tick == 31)) {
                const auto order = frame.tick == 1 ? TeamOrder::DefendBase : TeamOrder::AllOutAttack;
                if (!collaborative->submit(order, frame, map.blocked) ||
                    (gui && !gui->submitTeamDirective(side, order)))
                    throw std::runtime_error("team order rejected");
            }
            if (gui) {
                const auto status = gui->teamCommandStatus(side);
                if (!status || status->order != collaborative->status().order)
                    throw std::runtime_error("GUI team order differs");
            }
            collaborative->prepare(frame, map.blocked);
        }
        std::vector<PolicyOrder> orders;
        orders.reserve(turns.size());
        for (const auto& turn : turns)
            orders.push_back({turn.id, candidate->decide(turn.observation, rng)});
        // Compare spawn events before env.step invalidates its current frame.
        if (gui) stepGui(*gui, frame);
        result = env.step(orders);
        if (collaborative) collaborative->refreshTarget(env.snapshot());
        if (gui) {
            verifyState(env.snapshot(), gui->snapshot());
            if (result.tick != gui->snapshot().tick || result.outcome != gui->snapshot().outcome)
                throw std::runtime_error("GUI settlement differs");
        }
        turns = std::move(result.observations);
        reward += result.reward;
        hits += result.enemyHits;
        collisions += result.terrainCollisions;
        allyHits += result.allyBlastHits;
        swing += result.baseHpSwing;
    } while (!result.terminated && !result.truncated);

    const auto win = side == Team::A ? Outcome::A : Outcome::B;
    const auto status = result.outcome == win ? "win" : result.truncated ? "timeout"
        : result.outcome == Outcome::Draw ? "draw" : "loss";
    const auto& bases = env.snapshot().bases;
    std::cout << group.id << ',' << map.englishName << ',' << seed << ','
              << (side == Team::A ? 'A' : 'B') << ',' << group.candidate << ',' << group.opponent
              << ',' << group.protocol << ',' << status << ',' << result.tick << ',' << reward
              << ',' << hits << ',' << collisions << ',' << allyHits << ',' << swing
              << ',' << bases[own].hp << ',' << bases[1 - own].hp << '\n';
}
}

int main(int argc, char** argv) {
    using namespace sky;
    if (argc == 2 && std::string_view(argv[1]) == "--metadata") {
        std::cout << "{\"build\":\"" << SKYGRID_BUILD << "\",\"models_sha256\":\""
                  << SKYGRID_MODELS << "\",\"environment\":" << training::EnvironmentVersion
                  << ",\"policy\":" << PolicyVersion << ",\"max_ticks\":" << MaxTicks << "}\n";
        return 0;
    }
    const bool verify = argc == 2 && std::string_view(argv[1]) == "--verify-gui";
    if (argc != 1 && !verify) {
        std::cerr << "usage: skygrid_benchmark [--verify-gui|--metadata]\n";
        return 2;
    }
    std::cout << std::fixed << std::setprecision(8)
              << "group,map,seed,side,candidate,opponent,protocol,result,ticks,return,"
                 "enemy_hits,terrain_collisions,ally_blast_hits,base_hp_swing,own_hp,opponent_hp\n";
    for (const auto& group : groups) {
        for (const auto& map : mapCatalog()) {
            for (unsigned seed = 1000; seed < 1020; ++seed) {
                for (Team side : {Team::A, Team::B}) {
                    try {
                        play(group, map, seed, side, verify);
                    } catch (const std::exception& error) {
                        std::cerr << "group " << group.id << ", " << map.englishName << ", seed "
                                  << seed << ", side " << (side == Team::A ? 'A' : 'B') << ": "
                                  << error.what() << '\n';
                        return 1;
                    }
                }
            }
            std::cout.flush();
        }
    }
    return std::cout ? 0 : 1;
}
