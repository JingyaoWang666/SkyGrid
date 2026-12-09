#include "skygrid/collaborative_policy.hpp"
#include <algorithm>
#include <queue>

namespace sky {
namespace {
constexpr int Unreachable = W * H;
using Distances = std::array<int, W * H>;

size_t cell(Pos p) { return p.y * W + p.x; }

const Drone* enemyById(const Snapshot& state, Team team, int id) {
    const auto found = std::find_if(state.units.begin(), state.units.end(),
        [&](const Drone& drone) { return drone.id == id && drone.team != team; });
    return found == state.units.end() ? nullptr : &*found;
}

MapTerrain movementTerrain(const Snapshot& state, const MapTerrain& terrain) {
    MapTerrain blocked = terrain;
    for (const Base& base : state.bases) blocked[cell(base.pos)] = true;
    return blocked;
}

Distances distancesFrom(const std::vector<Pos>& destinations, const MapTerrain& blocked) {
    Distances distances;
    distances.fill(Unreachable);
    std::queue<Pos> frontier;
    for (Pos p : destinations) {
        distances[cell(p)] = 0;
        frontier.push(p);
    }
    while (!frontier.empty()) {
        const Pos p = frontier.front();
        frontier.pop();
        for (size_t i = 1; i < MoveOffsets.size(); ++i) {
            const Pos next = p + MoveOffsets[i];
            if (!insideBoard(next) || blocked[cell(next)] || distances[cell(next)] != Unreachable)
                continue;
            distances[cell(next)] = distances[cell(p)] + 1;
            frontier.push(next);
        }
    }
    return distances;
}

std::vector<Pos> defenseCells(Pos base, size_t units, const MapTerrain& blocked) {
    const auto distances = distancesFrom({base}, blocked);
    std::vector<Pos> destinations;
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            if (!blocked[cell({x, y})] && distances[cell({x, y})] != Unreachable)
                destinations.push_back({x, y});
    std::stable_sort(destinations.begin(), destinations.end(), [&](Pos a, Pos b) {
        const int first = distances[cell(a)], second = distances[cell(b)];
        if (first != second) return first < second;
        return base.x == 0 ? a.x > b.x : a.x < b.x;
    });
    destinations.resize(std::min(units, destinations.size()));
    return destinations;
}

std::vector<Pos> areaCells(CommandArea area, const MapTerrain& blocked) {
    std::vector<Pos> destinations;
    if (!insideBoard(area.first) || !insideBoard(area.last)) return destinations;
    for (int y = area.first.y; y <= area.last.y; ++y)
        for (int x = area.first.x; x <= area.last.x; ++x)
            if (!blocked[cell({x, y})]) destinations.push_back({x, y});
    return destinations;
}

int nextMove(Pos from, const std::array<bool, 5>& legal, const Distances& distances) {
    int best = 0;
    for (int direction = 1; direction < static_cast<int>(MoveOffsets.size()); ++direction) {
        if (legal[direction] && distances[cell(from + MoveOffsets[direction])] <
                               distances[cell(from + MoveOffsets[best])])
            best = direction;
    }
    return best;
}
}

bool CollaborativePolicy::submit(const TeamDirective& directive, const Snapshot& state,
                                 const MapTerrain& terrain) {
    if (state.outcome != Outcome::Running) return false;
    if (const auto* order = std::get_if<TeamOrder>(&directive)) {
        status_ = {};
        status_.order = *order;
        selectedPosition_.reset();
        if (*order == TeamOrder::SwarmAttack) status_.awaiting = OrderSelection::EnemyTarget;
        if (*order == TeamOrder::Rally) status_.awaiting = OrderSelection::Area;
        return true;
    }
    if (const auto* selection = std::get_if<EnemySelection>(&directive)) {
        if (status_.awaiting != OrderSelection::EnemyTarget) return false;
        if (selection->id != EnemyBaseTargetId) {
            const auto* target = enemyById(state, team_, selection->id);
            if (!target) return false;
            selectedPosition_ = target->pos;
        }
        status_.target = selection->id;
    } else {
        if (status_.awaiting != OrderSelection::Area) return false;
        const auto& area = std::get<CommandArea>(directive);
        const auto blocked = movementTerrain(state, terrain);
        const auto cells = areaCells(area, blocked);
        const auto allies = std::count_if(state.units.begin(), state.units.end(),
            [&](const Drone& drone) { return drone.team == team_; });
        if (cells.empty() || cells.size() < static_cast<size_t>(allies)) return false;
        const auto distances = distancesFrom(cells, blocked);
        if (std::any_of(state.units.begin(), state.units.end(), [&](const Drone& drone) {
                return drone.team == team_ && distances[cell(drone.pos)] == Unreachable;
            })) return false;
        status_.area = area;
    }
    status_.awaiting = OrderSelection::None;
    return true;
}

void CollaborativePolicy::refreshTarget(const Snapshot& state) {
    if (status_.target && *status_.target != EnemyBaseTargetId &&
        !enemyById(state, team_, *status_.target)) {
        status_.target.reset();
        selectedPosition_.reset();
        status_.awaiting = OrderSelection::EnemyTarget;
    }
}

void CollaborativePolicy::prepare(const Snapshot& state, const MapTerrain& terrain) {
    destinations_.clear();
    if (status_.awaiting != OrderSelection::None ||
        status_.order == TeamOrder::Hold || status_.order == TeamOrder::AllOutAttack) return;

    blocked_ = movementTerrain(state, terrain);
    allies_.fill(false);
    size_t units = 0;
    for (const auto& drone : state.units) {
        if (drone.team != team_) continue;
        allies_[cell(drone.pos)] = true;
        ++units;
    }

    switch (status_.order) {
    case TeamOrder::DefendBase:
        destinations_ = defenseCells(state.bases[team_ == Team::A ? 0 : 1].pos, units, blocked_);
        break;
    case TeamOrder::SwarmAttack:
        if (status_.target) {
            if (*status_.target == EnemyBaseTargetId) {
                const Pos base = state.bases[team_ == Team::A ? 1 : 0].pos;
                // The base is a routing goal. The move masks still allow only Rams to enter it.
                blocked_[cell(base)] = false;
                destinations_.push_back(base);
            } else if (const auto* target = enemyById(state, team_, *status_.target)) {
                destinations_.push_back(selectedPosition_.value_or(target->pos));
                selectedPosition_.reset();
            }
        }
        break;
    case TeamOrder::Rally:
        if (status_.area) destinations_ = areaCells(*status_.area, blocked_);
        break;
    case TeamOrder::AllOutAttack:
    case TeamOrder::Hold:
        break;
    }
}

PolicyAction CollaborativePolicy::decide(const PolicyObservation& o, std::mt19937& rng) const {
    if (status_.order == TeamOrder::AllOutAttack) return rule_.decide(o, rng);

    PolicyAction action{o.self.pos, {}};
    if (!destinations_.empty() &&
        std::find(destinations_.begin(), destinations_.end(), o.self.pos) == destinations_.end()) {
        MapTerrain blocked = blocked_;
        for (size_t i = 0; i < blocked.size(); ++i) blocked[i] = blocked[i] || allies_[i];
        blocked[cell(o.self.pos)] = false;
        std::vector<Pos> available;
        for (Pos p : destinations_)
            if (!blocked[cell(p)]) available.push_back(p);
        const auto distances = distancesFrom(available, blocked);
        const int first = nextMove(o.self.pos, o.moveMask, distances);
        action.moveTarget = o.self.pos + MoveOffsets[first];
        if (o.self.kind == Kind::Ram && first != 0) {
            const int second = nextMove(action.moveTarget, o.secondMoveMask[first], distances);
            if (second != 0) action.secondMoveTarget = action.moveTarget + MoveOffsets[second];
        }
    }
    action.attack = RulePolicy::laserAttackAt(o, action.moveTarget);
    return action;
}
}
