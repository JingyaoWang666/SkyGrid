#pragma once
#include "skygrid/world.hpp"
#include <string>

namespace sky::training {
inline constexpr int EnvironmentVersion = 2;

struct RewardConfig {
    double enemyHit = 0.25;
    double terrainCollision = -0.10;
    double allyBlastHit = -0.25;
    double baseHpSwing = 0.02;
    double win = 25.0;
    double loss = -25.0;
};

struct StepResult {
    std::vector<PolicyTurn> observations;
    double reward = 0;
    int tick = 0, enemyHits = 0, terrainCollisions = 0, allyBlastHits = 0, baseHpSwing = 0;
    Outcome outcome = Outcome::Running;
    bool terminated = false, truncated = false;
};

class Environment {
public:
    explicit Environment(RewardConfig rewards = {});
    std::vector<PolicyTurn> reset(unsigned seed, Team learner = Team::A,
                                  const std::string& opponent = "rule",
                                  const MapTerrain& terrain = defaultMap().blocked);
    StepResult step(const std::vector<PolicyOrder>& actions);
    // While running this is the prepared decision frame (including arrivals),
    // one tick ahead of StepResult::tick. At episode end it is the final board.
    const Snapshot& snapshot() const { return world_.snapshot(); }

private:
    World world_;
    RewardConfig rewards_;
    Team learner_ = Team::A;
    bool running_ = false;
};
}
