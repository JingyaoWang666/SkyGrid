#include "skygrid/builtin_policies.hpp"
#include <algorithm>
#include <cstdlib>
#include <queue>

namespace sky {
namespace {
constexpr int RuleLaserPeriod = 2;
constexpr int RuleLaserRange = 3;

int gap(Pos a, Pos b) { return std::abs(a.x - b.x) + std::abs(a.y - b.y); }
size_t cell(Pos p) { return p.y * W + p.x; }
bool obstacle(const PolicyObservation& o, Pos p) {
    return std::find(o.obstacles.begin(), o.obstacles.end(), p) != o.obstacles.end();
}
bool ally(const PolicyObservation& o, Pos p) {
    return std::any_of(o.visibleAllies.begin(), o.visibleAllies.end(),
                       [&](const AllyContact& a) { return a.pos == p; });
}
bool enemy(const PolicyObservation& o, Pos p) {
    return std::any_of(o.visibleEnemies.begin(), o.visibleEnemies.end(),
                       [&](const EnemyContact& e) { return e.pos == p; });
}
AttackIntent aim(const PolicyObservation& o, Pos p) {
    AttackIntent base = AttackIntent::None;
    for (int direction : {2, 4, 3, 1}) {
        Pos end = p;
        for (int step = 0; step < RuleLaserRange; ++step) {
            end = end + MoveOffsets[direction];
            if (!insideBoard(end) || obstacle(o, end) || ally(o, end) || end == o.ownBase.pos) break;
            if (enemy(o, end)) return static_cast<AttackIntent>(direction);
            if (end == o.enemyBase.pos) {
                base = static_cast<AttackIntent>(direction);
                break;
            }
        }
    }
    return base;
}
int sample(const std::vector<int>& candidates, std::mt19937& rng) {
    return candidates[std::uniform_int_distribution<size_t>(0, candidates.size() - 1)(rng)];
}
template <size_t N>
int randomLegal(const std::array<bool, N>& mask, std::mt19937& rng) {
    std::vector<int> candidates;
    for (size_t i = 0; i < N; ++i)
        if (mask[i]) candidates.push_back(static_cast<int>(i));
    return candidates.empty() ? 0 : sample(candidates, rng);
}
int bestMove(const std::array<bool, 5>& mask, Pos start,
             const std::array<int, W * H>& distances, std::mt19937& rng) {
    std::vector<int> candidates;
    int best = W * H + 1;
    for (int i : {0, 2, 4, 3, 1}) {
        if (!mask[i]) continue;
        const int score = distances[cell(start + MoveOffsets[i])] + (i == 0 ? 1 : 0);
        if (score > best) continue;
        if (score < best) candidates.clear();
        best = score;
        candidates.push_back(i);
    }
    return candidates.empty() ? 0 : sample(candidates, rng);
}
}

PolicyAction RulePolicy::decide(const PolicyObservation& o, std::mt19937& rng) const {
    const bool laser = o.self.kind == Kind::Laser;
    const auto currentAim = laser ? aim(o, o.self.pos) : AttackIntent::None;
    if (currentAim != AttackIntent::None)
        return {o.self.pos, {}, o.tick % RuleLaserPeriod == 0 ? currentAim : AttackIntent::None};

    const auto& contacts = o.visibleEnemies.empty() ? o.radioContacts : o.visibleEnemies;
    Pos goal = o.enemyBase.pos;
    int nearest = W + H;
    for (const auto& contact : contacts) {
        const int distance = gap(o.self.pos, contact.pos);
        if (distance < nearest) {
            nearest = distance;
            goal = contact.pos;
        }
    }
    std::array<int, W * H> distances;
    distances.fill(W * H);
    std::queue<Pos> frontier;
    distances[cell(goal)] = 0;
    frontier.push(goal);
    while (!frontier.empty()) {
        const Pos p = frontier.front();
        frontier.pop();
        for (size_t i = 1; i < MoveOffsets.size(); ++i) {
            const Pos next = p + MoveOffsets[i];
            if (!insideBoard(next) || distances[cell(next)] != W * H || obstacle(o, next)) continue;
            distances[cell(next)] = distances[cell(p)] + 1;
            frontier.push(next);
        }
    }
    const int first = bestMove(o.moveMask, o.self.pos, distances, rng);
    PolicyAction action{o.self.pos + MoveOffsets[first], {}};
    if (o.self.kind == Kind::Ram) {
        const int second = bestMove(o.secondMoveMask[first], action.moveTarget, distances, rng);
        if (second) action.secondMoveTarget = action.moveTarget + MoveOffsets[second];
    }
    action.attack = laserAttackAt(o, action.moveTarget);
    return action;
}

AttackIntent RulePolicy::laserAttackAt(const PolicyObservation& o, Pos pos) {
    return o.self.kind == Kind::Laser && o.tick % RuleLaserPeriod == 0
        ? aim(o, pos) : AttackIntent::None;
}

PolicyAction RandomPolicy::decide(const PolicyObservation& o, std::mt19937& rng) const {
    const int first = randomLegal(o.moveMask, rng);
    PolicyAction action{o.self.pos + MoveOffsets[first], {}};
    const int second = randomLegal(o.secondMoveMask[first], rng);
    if (second) action.secondMoveTarget = action.moveTarget + MoveOffsets[second];
    action.attack = static_cast<AttackIntent>(randomLegal(o.attackMask, rng));
    return action;
}
}
