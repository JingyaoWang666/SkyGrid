#include "environment.hpp"
#include "skygrid/policy_catalog.hpp"
#include <algorithm>
#include <stdexcept>
#include <utility>

namespace sky::training {
Environment::Environment(RewardConfig rewards) : rewards_(rewards) {}

std::vector<PolicyTurn> Environment::reset(unsigned seed, Team learner, const std::string& opponent,
                                           const MapTerrain& terrain) {
    if (learner != Team::A && learner != Team::B) throw std::invalid_argument("invalid team");
    const auto& catalog = policyCatalog();
    const auto entry = std::find_if(catalog.begin(), catalog.end(),
        [&](const PolicyRegistration& policy) { return policy.option.id == opponent; });
    if (entry == catalog.end()) throw std::invalid_argument("unknown opponent policy");
    World next(seed, terrain);
    const auto opponentTeam = learner == Team::A ? Team::B : Team::A;
    next.setPolicy(opponentTeam, entry->create(opponentTeam));
    next.prepareTick();
    world_ = std::move(next);
    learner_ = learner;
    running_ = true;
    return world_.policyTurns(learner_);
}

StepResult Environment::step(const std::vector<PolicyOrder>& actions) {
    if (!running_) throw std::logic_error("reset is required before step");
    const auto before = world_.snapshot().bases;
    world_.stepWithActions(learner_, actions);
    const auto& after = world_.snapshot();
    const auto& metrics = world_.lastMetrics();
    const size_t own = learner_ == Team::A ? 0 : 1;
    const size_t enemy = 1 - own;

    StepResult result;
    result.tick = after.tick;
    result.outcome = after.outcome;
    result.enemyHits = metrics.enemyHits[own];
    result.terrainCollisions = metrics.terrainCollisions[own];
    result.allyBlastHits = metrics.allyBlastHits[own];
    result.baseHpSwing = (before[enemy].hp - after.bases[enemy].hp) -
                         (before[own].hp - after.bases[own].hp);
    result.reward = result.enemyHits * rewards_.enemyHit +
                    result.terrainCollisions * rewards_.terrainCollision +
                    result.allyBlastHits * rewards_.allyBlastHit +
                    result.baseHpSwing * rewards_.baseHpSwing;
    const bool baseDestroyed = after.bases[own].hp == 0 || after.bases[enemy].hp == 0;
    result.terminated = baseDestroyed;
    result.truncated = !baseDestroyed && after.outcome == Outcome::Draw;
    if (after.outcome == Outcome::A || after.outcome == Outcome::B) {
        const auto win = learner_ == Team::A ? Outcome::A : Outcome::B;
        result.reward += after.outcome == win ? rewards_.win : rewards_.loss;
    }
    running_ = after.outcome == Outcome::Running;
    if (running_) world_.prepareTick();
    result.observations = world_.policyTurns(learner_);
    return result;
}
}
