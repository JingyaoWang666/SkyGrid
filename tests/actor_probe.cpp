// Native half of the parity test. Play independently of the Python subprocess.
#include "../training/environment.hpp"
#include "actor_encoding.hpp"
#include "actor_network.hpp"
#include "skygrid/policy_catalog.hpp"
#include "skygrid/world_simulation.hpp"
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <utility>

namespace {
using namespace sky;
using namespace sky::neural;

template<class T, size_t N>
void emit(const std::array<T, N>& values) {
    std::cout << '[';
    for (size_t i = 0; i < N; ++i) {
        if (i) std::cout << ',';
        std::cout << values[i];
    }
    std::cout << ']';
}

void emit(Pos p) { std::cout << '[' << p.x << ',' << p.y << ']'; }

std::unique_ptr<IPolicy> registeredPolicy(const char* name, Team side) {
    for (const auto& item : policyCatalog())
        if (item.option.id == name) return item.create(side);
    throw std::runtime_error("missing registered neural policy");
}

// Inspect all three stages, then advance the game using the public policy.
PolicyOrder probe(const PolicyTurn& turn, Team side, Algorithm algorithm,
                  const IPolicy& policy, std::mt19937& rng) {
    const auto& o = turn.observation;
    const auto input = encode(o, side);
    const auto logits = infer(algorithm, input);
    const auto chosen = choose(logits, input);
    const auto decoded = decode(o, side, chosen);
    const auto action = policy.decide(o, rng);
    if (action.moveTarget != decoded.moveTarget || action.secondMoveTarget != decoded.secondMoveTarget ||
        action.attack != decoded.attack)
        throw std::runtime_error("registered policy and decoded network action disagree");
    std::cout << "{\"id\":" << turn.id << ",\"features\":";
    emit(input.features);
    std::cout << ",\"masks\":";
    emit(input.masks);
    std::cout << ",\"logits\":";
    emit(logits);
    std::cout << ",\"choice\":";
    emit(chosen);
    std::cout << ",\"world\":[";
    emit(action.moveTarget);
    std::cout << ',';
    if (action.secondMoveTarget) emit(*action.secondMoveTarget);
    else std::cout << "null";
    std::cout << ',' << static_cast<int>(action.attack) << "]}";
    return {turn.id, action};
}

void play(const MapDefinition& map, unsigned seed, Team side, Algorithm algorithm) {
    const char* name = algorithm == Algorithm::IPPO ? "ippo" : "mappo";
    const auto policy = registeredPolicy(name, side);
    std::mt19937 rng(seed ^ (side == Team::A ? 0x9e3779b9u : 0x85ebca6bu));
    training::Environment env;
    auto turns = env.reset(seed, side, "rule", map.blocked);
    for (int i = 0; i < 36; ++i) {
        std::cout << "{\"algorithm\":\"" << name << "\",\"map\":\"" << map.englishName
                  << "\",\"side\":\"" << (side == Team::A ? 'A' : 'B') << "\",\"seed\":"
                  << seed << ",\"tick\":" << env.snapshot().tick << ",\"agents\":[";
        std::vector<PolicyOrder> orders;
        for (const auto& turn : turns) {
            if (!orders.empty()) std::cout << ',';
            orders.push_back(probe(turn, side, algorithm, *policy, rng));
        }
        auto result = env.step(orders);
        std::cout << "],\"reward\":" << result.reward
                  << ",\"outcome\":" << static_cast<int>(result.outcome) << "}\n";
        if (result.terminated || result.truncated) break;
        turns = std::move(result.observations);
    }
}

// Replay the same split used by the Python holdout runs, this time through
// the public simulation behind the GUI, without issuing external orders.
void replay() {
    const auto& maps = mapCatalog();
    for (unsigned seed = 930; seed < 990; ++seed) {
        const auto& map = maps.at((seed - 930) % maps.size());
        for (auto side : {Team::A, Team::B}) {
            for (auto id : {"ippo", "mappo"}) {
                auto game = makeWorldSimulation(seed, map.blocked);
                if (!game->selectPolicy(side, id))
                    throw std::runtime_error("cannot select requested model");
                for (int i = 0; i < MaxTicks && game->snapshot().outcome == Outcome::Running; ++i)
                    game->step();
                const auto& s = game->snapshot();
                if (s.outcome == Outcome::Running) throw std::runtime_error("match did not end");
                const int own = side == Team::A ? 0 : 1;
                const auto win = side == Team::A ? Outcome::A : Outcome::B;
                const bool timeout = s.bases[0].hp > 0 && s.bases[1].hp > 0;
                const auto result = timeout ? "timeout" : s.outcome == Outcome::Draw ? "draw"
                                          : s.outcome == win ? "win" : "loss";
                std::cout << "{\"algorithm\":\"" << id << "\",\"seed\":" << seed
                          << ",\"map\":\"" << map.englishName << "\",\"side\":\"" << (own ? 'B' : 'A')
                          << "\",\"result\":\"" << result << "\",\"ticks\":" << s.tick
                          << ",\"base_hp_swing\":" << s.bases[own].hp - s.bases[1 - own].hp << "}\n";
            }
        }
    }
}
}

int main(int argc, char** argv) try {
    std::ios::sync_with_stdio(false);
    if (argc == 2 && std::string(argv[1]) == "--holdout") {
        replay();
        return 0;
    }
    std::cout << std::setprecision(std::numeric_limits<float>::max_digits10);
    unsigned seed = 990;
    for (const auto& map : sky::mapCatalog()) {
        for (auto side : {sky::Team::A, sky::Team::B})
            for (auto algorithm : {sky::neural::Algorithm::IPPO, sky::neural::Algorithm::MAPPO})
                play(map, seed, side, algorithm);
        ++seed;
    }
} catch (const std::exception& e) {
    std::cerr << "Native actor probe failed: " << e.what() << '\n';
    return 1;
}
