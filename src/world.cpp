#include "skygrid/world.hpp"
#include "skygrid/builtin_policies.hpp"
#include <algorithm>
#include <cstdlib>
#include <queue>
#include <stdexcept>
#include <utility>

namespace sky {
namespace {
constexpr Pos Directions[] = {{1,0}, {-1,0}, {0,1}, {0,-1}};
constexpr int RamDamage = 16, RamBaseDamage = 28, LaserDamage = 4, BlastBaseDamage = 40;
constexpr int BlastRadius = 1;

size_t teamIndex(Team team) { return team == Team::A ? 0 : 1; }
Pos basePosition(Team team) { return {team == Team::A ? 0 : W - 1, H / 2}; }
Pos enemyBasePosition(Team team) { return basePosition(team == Team::A ? Team::B : Team::A); }
size_t index(Pos p) { return p.y * W + p.x; }
bool cardinal(Pos p) {
    return (p.x == 0 && (p.y == 1 || p.y == -1)) ||
           (p.y == 0 && (p.x == 1 || p.x == -1));
}
bool inBlast(Pos center, Pos target) {
    return std::abs(center.x - target.x) <= BlastRadius &&
           std::abs(center.y - target.y) <= BlastRadius;
}
}

int distance(Pos a, Pos b) { return std::abs(a.x - b.x) + std::abs(a.y - b.y); }
Stats stats(Kind kind) {
    switch (kind) {
    case Kind::Ram: return {4, 7, 2};
    case Kind::Laser: return {10, 4, 1};
    case Kind::Bomber: return {12, 4, 1};
    }
    throw std::invalid_argument("unknown unit kind");
}

Board::Board() {
    for (int y = 3; y <= 5; ++y) {
        for (int x = 9; x <= 10; ++x) {
            blocked_[index({x,y})] = true;
            blocked_[index({W-1-x,H-1-y})] = true;
        }
    }
    for (int y : {0,3,4,5,8,9,10,13}) {
        blocked_[index({11,y})] = blocked_[index({12,y})] = true;
    }

    for (Team team : {Team::A, Team::B}) {
        auto& distances = baseDistances_[teamIndex(team)];
        distances.fill(W * H);
        std::queue<Pos> frontier;
        const Pos goal = enemyBasePosition(team);
        distances[index(goal)] = 0;
        frontier.push(goal);
        while (!frontier.empty()) {
            const Pos cell = frontier.front();
            frontier.pop();
            for (Pos delta : Directions) {
                const Pos next = cell + delta;
                if (!passable(next) || distances[index(next)] != W * H) continue;
                distances[index(next)] = distances[index(cell)] + 1;
                frontier.push(next);
            }
        }
    }
}
bool Board::inside(Pos p) const { return insideBoard(p); }
bool Board::passable(Pos p) const { return inside(p) && !blocked_[index(p)]; }
int Board::distanceToEnemyBase(Pos p, Team team) const {
    return passable(p) ? baseDistances_[teamIndex(team)][index(p)] : W * H;
}

Drone DroneFactory::create(int id, Team team, Kind kind, Pos p) {
    return {id, team, kind, p, stats(kind).hp};
}
void MessageBus::publish(Event event) { pending_.push_back(event); }
std::vector<Event> MessageBus::inbox(Team team) const {
    std::vector<Event> result;
    for (const auto& event : previous_) if (event.team == team) result.push_back(event);
    return result;
}
void MessageBus::commit() {
    previous_ = std::move(pending_);
    pending_.clear();
    history_.insert(history_.end(), previous_.begin(), previous_.end());
    if (history_.size() > EventHistoryLimit)
        history_.erase(history_.begin(), history_.end() - EventHistoryLimit);
}

namespace {
const PolicyAction* orderFor(const std::vector<PolicyOrder>& orders, int id) {
    const auto it = std::find_if(orders.begin(), orders.end(),
                                 [&](const PolicyOrder& order) { return order.id == id; });
    return it == orders.end() ? nullptr : &it->action;
}

Pos advance(const Drone& drone, const Board& board, const std::vector<Pos>& legal,
            Pos target, std::mt19937& rng) {
    std::array<int, W * H> distances;
    distances.fill(W * H);
    std::queue<Pos> frontier;
    distances[index(target)] = 0;
    frontier.push(target);
    while (!frontier.empty()) {
        const Pos cell = frontier.front();
        frontier.pop();
        for (Pos delta : Directions) {
            const Pos next = cell + delta;
            if (!board.passable(next) || distances[index(next)] != W * H) continue;
            distances[index(next)] = distances[index(cell)] + 1;
            frontier.push(next);
        }
    }
    int best = W * H + 1;
    std::vector<Pos> options;
    for (Pos p : legal) {
        const int next = distances[index(p)] + (p == drone.pos ? 1 : 0);
        if (next > best) continue;
        if (next < best) options.clear();
        best = next;
        options.push_back(p);
    }
    return options[std::uniform_int_distribution<size_t>(0, options.size() - 1)(rng)];
}
}

World::World(unsigned seed)
    : policyRng_{{std::mt19937(seed ^ 0x9e3779b9u), std::mt19937(seed ^ 0x85ebca6bu)}},
      rng_(seed), controlRng_(seed ^ 0xc2b2ae35u) {
    setPolicy(Team::A, std::make_unique<RulePolicy>());
    setPolicy(Team::B, std::make_unique<RulePolicy>());
    state_.bases = {Base{Team::A, basePosition(Team::A)}, Base{Team::B, basePosition(Team::B)}};
    for (Kind kind : {Kind::Ram, Kind::Laser, Kind::Bomber}) {
        spawn(Team::A, kind);
        spawn(Team::B, kind);
    }
    bus_.commit();
}
void World::setPolicy(Team team, std::unique_ptr<IPolicy> policy) {
    if (!policy) throw std::invalid_argument("null policy");
    policies_[teamIndex(team)] = std::move(policy);
}

std::optional<size_t> World::unitAt(Pos p) const {
    for (size_t i = 0; i < state_.units.size(); ++i) {
        if (state_.units[i].pos == p) return i;
    }
    return std::nullopt;
}
std::optional<size_t> World::nearestEnemy(const Drone& drone) const {
    std::optional<size_t> closest;
    int best = stats(drone.kind).vision + 1;
    for (size_t i = 0; i < state_.units.size(); ++i) {
        const Drone& other = state_.units[i];
        const int gap = distance(drone.pos, other.pos);
        if (other.team != drone.team && gap < best) {
            closest = i;
            best = gap;
        }
    }
    return closest;
}
std::optional<Pos> World::ramTargetPosition(const Drone& drone, int targetId) const {
    if (targetId == 0) return enemyBasePosition(drone.team);
    const auto target = std::find_if(state_.units.begin(), state_.units.end(),
        [&](const Drone& unit) { return unit.id == targetId; });
    if (target != state_.units.end() && distance(drone.pos, target->pos) <= stats(drone.kind).vision)
        return target->pos;
    return std::nullopt;
}
int World::controlledId(Team team) const { return controls_[teamIndex(team)].id; }

bool World::ramEngaged(Team team) const {
    return controls_[teamIndex(team)].ramTargetId.has_value();
}

std::optional<Pos> World::ramTarget(Team team) const {
    const auto& control = controls_[teamIndex(team)];
    const auto drone = std::find_if(state_.units.begin(), state_.units.end(),
        [&](const Drone& unit) { return unit.id == control.id && unit.kind == Kind::Ram; });
    if (drone == state_.units.end()) return std::nullopt;
    if (control.ramTargetId) return ramTargetPosition(*drone, *control.ramTargetId);
    if (const auto enemy = nearestEnemy(*drone)) return state_.units[*enemy].pos;
    return enemyBasePosition(drone->team);
}
World::LaserHit World::traceLaser(const Drone& drone, Pos direction) const {
    Pos end = drone.pos;
    for (int i = 0; i < LaserRange; ++i) {
        const Pos next = end + direction;
        if (!board_.passable(next)) break;
        end = next;
        if (end == enemyBasePosition(drone.team)) return {end, std::nullopt, true};
        if (end == basePosition(drone.team)) break;
        if (const auto unit = unitAt(end)) {
            return {end, state_.units[*unit].team == drone.team ? std::nullopt : unit};
        }
    }
    return {end, std::nullopt};
}
void World::spawn(Team team, Kind kind) {
    const auto count = std::count_if(state_.units.begin(), state_.units.end(),
                                     [&](const Drone& d) { return d.team == team; });
    if (count >= TeamLimit) return;
    std::vector<Pos> slots;
    for (int y = 0; y < H; ++y) {
        const Pos p{team == Team::A ? 1 : W - 2, y};
        if (board_.passable(p) && !unitAt(p)) slots.push_back(p);
    }
    if (slots.empty()) return;
    const Pos p = slots[std::uniform_int_distribution<size_t>(0, slots.size() - 1)(rng_)];
    const int id = nextId_++;
    state_.units.push_back(DroneFactory::create(id, team, kind, p));
    bus_.publish({state_.tick, EventType::Spawned, team, id, id, p});
}

bool World::canEnter(const Drone& drone, Pos p) const {
    if (p == drone.pos) return true;
    if (distance(p, drone.pos) != 1 || !board_.passable(p) || p == basePosition(drone.team))
        return false;
    if (p == enemyBasePosition(drone.team)) return drone.kind == Kind::Ram;
    const auto occupant = unitAt(p);
    return !occupant || (drone.kind == Kind::Ram && state_.units[*occupant].team != drone.team);
}

PolicyObservation World::observe(const Drone& d) const {
    const size_t side = teamIndex(d.team);
    const auto& own = state_.bases[side];
    const auto& enemy = state_.bases[1 - side];
    PolicyObservation o{state_.tick, MaxTicks,
        {d.kind, d.pos, d.hp, stats(d.kind).hp, d.kind == Kind::Bomber && !d.bombSpent},
        {own.pos, own.hp}, {enemy.pos, enemy.hp}, {}, {}, {}, {}};
    const int vision = stats(d.kind).vision;
    for (int y = std::max(0, d.pos.y - vision); y < H && y <= d.pos.y + vision; ++y)
        for (int x = std::max(0, d.pos.x - vision); x < W && x <= d.pos.x + vision; ++x)
            if (distance(d.pos, {x,y}) <= vision && !board_.passable({x,y}))
                o.obstacles.push_back({x,y});

    std::vector<int> seen;
    for (const auto& unit : state_.units) {
        if (unit.id == d.id || distance(d.pos, unit.pos) > vision) continue;
        if (unit.team == d.team) {
            o.visibleAllies.push_back({unit.kind, unit.pos, unit.hp,
                                       unit.kind == Kind::Bomber && !unit.bombSpent});
        } else {
            seen.push_back(unit.id);
            o.visibleEnemies.push_back({unit.kind, unit.pos});
        }
    }
    for (const auto& sighting : radio_[side]) {
        if (sighting.sender == d.id ||
            std::find(seen.begin(), seen.end(), sighting.subject) != seen.end()) continue;
        seen.push_back(sighting.subject);
        o.radioContacts.push_back(sighting.contact);
    }
    o.attackMask[0] = true;
    if (d.kind == Kind::Laser) std::fill_n(o.attackMask.begin() + 1, 4, true);
    o.attackMask[5] = o.self.bombAvailable;
    for (size_t first = 0; first < MoveOffsets.size(); ++first) {
        const Pos from = d.pos + MoveOffsets[first];
        o.moveMask[first] = canEnter(d, from);
        if (!o.moveMask[first]) continue;
        o.secondMoveMask[first][0] = true;
        // A Ram's entire two-step reach lies inside its current vision.
        if (d.kind != Kind::Ram || from == enemy.pos ||
            (from != d.pos && unitAt(from))) continue;
        Drone projected = d;
        projected.pos = from;
        for (size_t second = 1; second < MoveOffsets.size(); ++second) {
            const Pos to = from + MoveOffsets[second];
            o.secondMoveMask[first][second] = to == d.pos || canEnter(projected, to);
        }
    }
    return o;
}

std::vector<PolicyTurn> World::policyTurns(Team team) const {
    std::vector<PolicyTurn> turns;
    if (!prepared_) return turns;
    for (const auto& unit : state_.units)
        if (unit.team == team && unit.id != controlledId(team))
            turns.push_back({unit.id, observe(unit)});
    return turns;
}

bool World::takeControl(int id, Team team) {
    if (state_.outcome != Outcome::Running) return false;
    const auto unit = std::find_if(state_.units.begin(), state_.units.end(),
        [&](const Drone& d) { return d.id == id && d.team == team; });
    if (unit == state_.units.end()) return false;
    auto& control = controls_[teamIndex(team)];
    if (control.id != id) {
        control = Control{};
        control.id = id;
    }
    return true;
}
void World::releaseControl(Team team) {
    controls_[teamIndex(team)] = Control{};
}
bool World::submit(Command command, Team team) {
    const auto unit = std::find_if(state_.units.begin(), state_.units.end(),
        [&](const Drone& d) { return d.id == command.id && d.team == team; });
    if (unit == state_.units.end()) return false;
    auto& control = controls_[teamIndex(team)];
    switch (command.action) {
    case Action::Move:
        if (!cardinal(command.delta) && !(command.delta == Pos{})) return false;
        if (!takeControl(command.id, team)) return false;
        control.ramTargetId.reset();
        control.move = command;
        return true;
    case Action::Fire:
        if (unit->kind != Kind::Laser || !cardinal(command.delta)) return false;
        if (!takeControl(command.id, team)) return false;
        control.fire = command;
        return true;
    case Action::DropBomb:
        if (unit->kind != Kind::Bomber || unit->bombSpent || !(command.delta == Pos{})) return false;
        if (!takeControl(command.id, team)) return false;
        control.dropBomb = true;
        return true;
    case Action::ToggleRam:
        if (unit->kind != Kind::Ram || !(command.delta == Pos{})) return false;
        if (!takeControl(command.id, team)) return false;
        control.move.reset();
        if (control.ramTargetId) {
            control.ramTargetId.reset();
        } else {
            const auto enemy = nearestEnemy(*unit);
            control.ramTargetId = enemy ? state_.units[*enemy].id : 0;
        }
        return true;
    }
    return false;
}

void World::moveUnits(int stride, const std::vector<PolicyOrder>& orders) {
    std::vector<Pos> proposals;
    for (const Drone& drone : state_.units) {
        Pos target = drone.pos;
        auto& control = controls_[teamIndex(drone.team)];
        if (stride < stats(drone.kind).speed && drone.id == control.id) {
            if (control.move) target = drone.pos + control.move->delta;
            if (control.ramTargetId) {
                if (const auto locked = ramTargetPosition(drone, *control.ramTargetId)) {
                    std::vector<Pos> legal{drone.pos};
                    for (Pos delta : Directions) {
                        const Pos p = drone.pos + delta;
                        if (canEnter(drone, p) &&
                            (p == *locked || (!unitAt(p) && p != enemyBasePosition(drone.team))))
                            legal.push_back(p);
                    }
                    target = advance(drone, board_, legal, *locked, controlRng_);
                } else {
                    control.ramTargetId.reset();
                }
            }
        } else if (stride < stats(drone.kind).speed) {
            if (const auto* action = orderFor(orders, drone.id)) {
                if (stride == 0) target = action->moveTarget;
                else if (drone.pos == action->moveTarget && action->secondMoveTarget)
                    target = *action->secondMoveTarget;
            }
        }
        if (target != drone.pos) {
            if (target.x >= -1 && target.x <= W && target.y >= -1 && target.y <= H &&
                distance(target, drone.pos) == 1 && !board_.passable(target))
                ++metrics_.terrainCollisions[teamIndex(drone.team)];
            // Check bounds before distance arithmetic on a strategy-provided coordinate.
            if (!insideBoard(target) || !canEnter(drone, target)) target = drone.pos;
        }
        proposals.push_back(target);
    }

    std::vector<int> loss(state_.units.size());
    for (size_t i = 0; i < state_.units.size(); ++i) {
        const Drone& drone = state_.units[i];
        const Pos target = proposals[i];
        if (target == drone.pos) continue;
        const auto occupant = unitAt(target);
        const bool hitsBase = target == enemyBasePosition(drone.team);
        if (!occupant && !hitsBase) continue;
        if (drone.kind != Kind::Ram) continue;
        loss[i] += drone.hp;
        if (occupant) {
            loss[*occupant] += RamDamage;
            ++metrics_.enemyHits[teamIndex(drone.team)];
        } else {
            Base& base = state_.bases[1 - teamIndex(drone.team)];
            base.hp = std::max(0, base.hp - RamBaseDamage);
        }
        bus_.publish({state_.tick, EventType::Rammed, drone.team, drone.id,
                      occupant ? state_.units[*occupant].id : 0, target, drone.pos});
    }

    for (size_t i = 0; i < state_.units.size(); ++i) {
        Drone& drone = state_.units[i];
        const Pos target = proposals[i];
        if (loss[i] == 0 && !unitAt(target)) drone.pos = target;
    }
    applyDamage(loss);
}

void World::fireLasers(const std::vector<PolicyOrder>& orders) {
    std::vector<int> loss(state_.units.size());
    for (const Drone& drone : state_.units) {
        if (drone.kind != Kind::Laser) continue;
        Pos direction{};
        const auto& control = controls_[teamIndex(drone.team)];
        if (drone.id == control.id) {
            if (control.fire) direction = control.fire->delta;
        } else if (const auto* action = orderFor(orders, drone.id)) {
            const int attack = static_cast<int>(action->attack);
            if (attack >= 1 && attack <= 4) direction = MoveOffsets[attack];
        }
        if (direction == Pos{}) continue;
        const auto hit = traceLaser(drone, direction);
        if (hit.target) {
            loss[*hit.target] += LaserDamage;
            ++metrics_.enemyHits[teamIndex(drone.team)];
        }
        if (hit.hitsEnemyBase) {
            Base& base = state_.bases[1 - teamIndex(drone.team)];
            base.hp = std::max(0, base.hp - LaserDamage);
        }
        bus_.publish({state_.tick, EventType::LaserFired, drone.team, drone.id,
                      hit.target ? state_.units[*hit.target].id : 0, hit.end, drone.pos});
    }
    applyDamage(loss);
}

void World::applyDamage(const std::vector<int>& loss,
                        const std::vector<size_t>& releasedBombs) {
    std::queue<size_t> dead;
    for (size_t i = 0; i < state_.units.size(); ++i) {
        auto& drone = state_.units[i];
        drone.hp -= loss[i];
        if (drone.hp <= 0) dead.push(i);
    }
    if (dead.empty() && releasedBombs.empty()) return;

    const auto explode = [&](const Drone& drone) {
        bus_.publish({state_.tick, EventType::Exploded, drone.team, drone.id, 0,
                      drone.pos, {}, BlastRadius});
        for (auto& base : state_.bases) {
            if (inBlast(drone.pos, base.pos)) base.hp = std::max(0, base.hp - BlastBaseDamage);
        }
        for (size_t i = 0; i < state_.units.size(); ++i) {
            auto& neighbor = state_.units[i];
            if (neighbor.id != drone.id && neighbor.hp > 0 && inBlast(drone.pos, neighbor.pos)) {
                auto& hits = neighbor.team == drone.team ? metrics_.allyBlastHits : metrics_.enemyHits;
                ++hits[teamIndex(drone.team)];
                neighbor.hp = 0;
                dead.push(i);
            }
        }
    };
    // All queued releases occur in this phase, even if another blast destroys a carrier.
    for (size_t bomb : releasedBombs) state_.units[bomb].bombSpent = true;
    for (size_t bomb : releasedBombs) explode(state_.units[bomb]);
    while (!dead.empty()) {
        const auto& drone = state_.units[dead.front()];
        dead.pop();
        if (drone.kind == Kind::Bomber && !drone.bombSpent) explode(drone);
        bus_.publish({state_.tick, EventType::Removed, drone.team, drone.id, drone.id, drone.pos});
        if (drone.id == controlledId(drone.team)) releaseControl(drone.team);
    }
    state_.units.erase(std::remove_if(state_.units.begin(), state_.units.end(),
        [](const Drone& d) { return d.hp <= 0; }), state_.units.end());
}

void World::broadcastSightings() {
    for (auto& reports : radio_) reports.clear();
    for (const Drone& drone : state_.units) {
        if (const auto target = nearestEnemy(drone)) {
            const Drone& enemy = state_.units[*target];
            radio_[teamIndex(drone.team)].push_back({drone.id, enemy.id, {enemy.kind, enemy.pos}});
            bus_.publish({state_.tick, EventType::Spotted, drone.team, drone.id, enemy.id,
                          enemy.pos, drone.pos});
        }
    }
}

void World::prepareTick() {
    if (prepared_ || state_.outcome != Outcome::Running) return;
    prepared_ = true;
    ++state_.tick;
    if (state_.tick % SpawnEvery == 0) {
        const auto kind = static_cast<Kind>(std::uniform_int_distribution<int>(0, 2)(rng_));
        spawn(Team::A, kind);
        spawn(Team::B, kind);
    }
}

void World::step() { resolveTick({}, std::nullopt); }

void World::stepWithActions(Team team, const std::vector<PolicyOrder>& actions) {
    resolveTick(actions, team);
}

void World::resolveTick(const std::vector<PolicyOrder>& external, std::optional<Team> team) {
    prepareTick();
    if (!prepared_) return;
    metrics_ = {};
    std::vector<PolicyOrder> orders;
    for (const auto& unit : state_.units) {
        if (unit.id == controlledId(unit.team)) continue;
        if (team && *team == unit.team) {
            if (const auto* action = orderFor(external, unit.id)) orders.push_back({unit.id, *action});
        } else {
            const size_t side = teamIndex(unit.team);
            orders.push_back({unit.id, policies_[side]->decide(observe(unit), policyRng_[side])});
        }
    }

    // A second step is conditional on actually reaching the first target.
    for (int stride = 0; stride < stats(Kind::Ram).speed; ++stride) moveUnits(stride, orders);
    std::vector<size_t> releasedBombs;
    for (size_t i = 0; i < state_.units.size(); ++i) {
        const auto& unit = state_.units[i];
        if (unit.kind != Kind::Bomber || unit.bombSpent) continue;
        const auto& control = controls_[teamIndex(unit.team)];
        const auto* action = orderFor(orders, unit.id);
        if (control.id == unit.id ? control.dropBomb : action && action->attack == AttackIntent::DropBomb)
            releasedBombs.push_back(i);
    }
    if (!releasedBombs.empty())
        applyDamage(std::vector<int>(state_.units.size()), releasedBombs);
    fireLasers(orders);
    for (Team team : {Team::A, Team::B}) {
        auto& control = controls_[teamIndex(team)];
        if (control.ramTargetId && !ramTarget(team)) control.ramTargetId.reset();
    }
    broadcastSightings();
    for (auto& control : controls_) {
        control.move.reset();
        control.fire.reset();
        control.dropBomb = false;
    }

    const int a = state_.bases[0].hp, b = state_.bases[1].hp;
    if (a == 0 || b == 0) state_.outcome = a == b ? Outcome::Draw : a == 0 ? Outcome::B : Outcome::A;
    else if (state_.tick >= MaxTicks) state_.outcome = Outcome::Draw;
    if (state_.outcome != Outcome::Running) controls_ = {};
    bus_.commit();
    prepared_ = false;
}

void World::print(std::ostream& out) const {
    out << "Tick " << state_.tick << " | A " << state_.bases[0].hp << " / B " << state_.bases[1].hp
        << " | " << name(state_.outcome) << '\n';
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const Pos p{x,y};
            char cell = board_.passable(p) ? '.' : '#';
            for (const Base& base : state_.bases) if (base.pos == p) cell = 'H';
            for (const Drone& unit : state_.units) if (unit.pos == p) cell = unit.team == Team::A ? 'A' : 'B';
            out << cell;
        }
        out << '\n';
    }
}
}
