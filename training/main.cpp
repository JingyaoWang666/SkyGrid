#include "environment.hpp"
#include "skygrid/policy_catalog.hpp"
#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <utility>

int main(int argc, char** argv) try {
    using namespace sky;
    const std::string candidate = argc > 1 ? argv[1] : "rule";
    const std::string opponent = argc > 2 ? argv[2] : "rule";
    const auto& catalog = policyCatalog();
    const auto policy = std::find_if(catalog.begin(), catalog.end(),
        [&](const PolicyRegistration& registration) { return registration.option.id == candidate; });
    if (policy == catalog.end()) throw std::invalid_argument("unknown candidate policy");

    training::Environment env;
    std::cout << "seed,side,candidate,opponent,result,ticks,return,enemy_hits,terrain_collisions\n";
    for (unsigned seed = 1000; seed < 1020; ++seed) {
        for (Team side : {Team::A, Team::B}) {
            auto turns = env.reset(seed, side, opponent);
            auto agent = policy->create(side);
            std::mt19937 rng(seed ^ (side == Team::A ? 0x9e3779b9u : 0x85ebca6bu));
            training::StepResult result;
            double reward = 0;
            int hits = 0, collisions = 0;
            do {
                std::vector<PolicyOrder> orders;
                for (const auto& turn : turns)
                    orders.push_back({turn.id, agent->decide(turn.observation, rng)});
                result = env.step(orders);
                turns = std::move(result.observations);
                reward += result.reward;
                hits += result.enemyHits;
                collisions += result.terrainCollisions;
            } while (!result.terminated && !result.truncated);
            const auto win = side == Team::A ? Outcome::A : Outcome::B;
            const char* status = result.outcome == win ? "win"
                : result.truncated ? "timeout" : result.outcome == Outcome::Draw ? "draw" : "loss";
            std::cout << seed << ',' << (side == Team::A ? 'A' : 'B') << ','
                      << candidate << ',' << opponent << ',' << status << ','
                      << result.tick << ',' << reward << ',' << hits << ',' << collisions << '\n';
        }
    }
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
