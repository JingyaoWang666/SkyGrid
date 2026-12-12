#include "environment.hpp"
#include <charconv>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace {
using namespace sky;

template <class Range, class Write>
void array(const Range& values, Write write) {
    std::cout << '[';
    // With nested range-for loops MSVC 19.41 /O2 emitted empty second-mask rows.
    for (size_t i = 0; i < values.size(); ++i) {
        if (i) std::cout << ',';
        write(values[i]);
    }
    std::cout << ']';
}

void pos(Pos p) { std::cout << '[' << p.x << ',' << p.y << ']'; }
void base(PolicyBase b) {
    std::cout << '[';
    pos(b.pos);
    std::cout << ',' << b.hp << ']';
}
void mask(const std::array<bool, 5>& values) { array(values, [](bool v) { std::cout << v; }); }
void enemy(EnemyContact e) {
    std::cout << '[' << static_cast<int>(e.kind) << ',';
    pos(e.pos);
    std::cout << ']';
}

void observations(const std::vector<PolicyTurn>& turns) {
    array(turns, [](const PolicyTurn& turn) {
        const auto& o = turn.observation;
        std::cout << "{\"id\":" << turn.id << ",\"tick\":" << o.tick
                  << ",\"max_ticks\":" << o.maxTicks << ",\"self\":["
                  << static_cast<int>(o.self.kind) << ',';
        pos(o.self.pos);
        std::cout << ',' << o.self.hp << ',' << o.self.maxHp << ',' << o.self.bombAvailable
                  << "],\"own_base\":";
        base(o.ownBase);
        std::cout << ",\"enemy_base\":";
        base(o.enemyBase);
        std::cout << ",\"obstacles\":";
        array(o.obstacles, pos);
        std::cout << ",\"allies\":";
        array(o.visibleAllies, [](AllyContact a) {
            std::cout << '[' << static_cast<int>(a.kind) << ',';
            pos(a.pos);
            std::cout << ',' << a.hp << ',' << a.bombAvailable << ']';
        });
        std::cout << ",\"enemies\":";
        array(o.visibleEnemies, enemy);
        std::cout << ",\"radio\":";
        array(o.radioContacts, enemy);
        std::cout << ",\"move_mask\":";
        mask(o.moveMask);
        std::cout << ",\"second_mask\":";
        array(o.secondMoveMask, mask);
        std::cout << ",\"attack_mask\":";
        array(o.attackMask, [](bool v) { std::cout << v; });
        std::cout << '}';
    });
}

const PolicyTurn& turnById(const std::vector<PolicyTurn>& turns, int id) {
    for (const auto& turn : turns)
        if (turn.id == id) return turn;
    throw std::invalid_argument("unknown agent id");
}

// Parse whole tokens so a missing separator cannot turn "42A" into "42 A".
template <class Integer>
Integer number(std::istream& input) {
    std::string token;
    if (!(input >> token)) throw std::invalid_argument("missing integer");
    Integer value{};
    const auto end = token.data() + token.size();
    const auto parsed = std::from_chars(token.data(), end, value);
    if (parsed.ec != std::errc{} || parsed.ptr != end)
        throw std::invalid_argument("invalid integer");
    return value;
}

const MapDefinition& lookupMap(const std::string& name) {
    for (const auto& map : mapCatalog())
        if (name == map.englishName) return map;
    throw std::invalid_argument("unknown map");
}

std::vector<PolicyOrder> readActions(std::istream& input, const std::vector<PolicyTurn>& turns) {
    const auto count = number<size_t>(input);
    if (count > turns.size()) throw std::invalid_argument("invalid action count");
    std::vector<PolicyOrder> actions;
    actions.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        const int id = number<int>(input), move = number<int>(input);
        const int second = number<int>(input), attack = number<int>(input);
        if (move < 0 || move > 4 || second < 0 || second > 4 || attack < 0 || attack > 5)
            throw std::invalid_argument("invalid action encoding");
        for (const auto& order : actions)
            if (order.id == id) throw std::invalid_argument("duplicate agent id");
        const auto& o = turnById(turns, id).observation;
        if ((second && o.self.kind != Kind::Ram) || !o.attackMask[attack])
            throw std::invalid_argument("invalid action for unit");
        const Pos firstTarget = o.self.pos + MoveOffsets[move];
        PolicyAction action{firstTarget, {}, static_cast<AttackIntent>(attack)};
        if (second) action.secondMoveTarget = firstTarget + MoveOffsets[second];
        actions.push_back({id, action});
    }
    std::string extra;
    if (input >> extra) throw std::invalid_argument("trailing action data");
    return actions;
}

// Training-only data for a centralized critic. Never attach it to PolicyObservation.
void globalState(const Snapshot& state) {
    std::cout << ",\"global_state\":{\"bases\":";
    array(state.bases, [](const Base& b) { base({b.pos, b.hp}); });
    std::cout << ",\"units\":";
    array(state.units, [](const Drone& unit) {
        std::cout << '[' << static_cast<int>(unit.team) << ',' << static_cast<int>(unit.kind) << ',';
        pos(unit.pos);
        std::cout << ',' << unit.hp << ',' << (unit.kind == Kind::Bomber && !unit.bombSpent) << ']';
    });
    std::cout << '}';
}

void response(const std::vector<PolicyTurn>& turns, const training::StepResult& result,
              const Snapshot& state, const MapDefinition& map, bool includeGlobal) {
    std::cout << "{\"policy_version\":" << PolicyVersion
              << ",\"environment_version\":" << training::EnvironmentVersion
              << ",\"tick\":" << result.tick << ",\"outcome\":" << static_cast<int>(result.outcome)
              << ",\"reward\":" << result.reward << ",\"terminated\":" << result.terminated
              << ",\"truncated\":" << result.truncated
              << ",\"enemy_hits\":" << result.enemyHits
              << ",\"terrain_collisions\":" << result.terrainCollisions
              << ",\"ally_blast_hits\":" << result.allyBlastHits
              << ",\"base_hp_swing\":" << result.baseHpSwing;
    if (result.tick == 0) {
        std::cout << ",\"map\":\"" << map.englishName << "\",\"team_limit\":" << TeamLimit
                  << ",\"board_size\":[" << W << ',' << H << "],\"max_ticks\":" << MaxTicks
                  << ",\"base_max_hp\":" << Base::MaxHp << ",\"unit_max_hp\":["
                  << stats(Kind::Ram).hp << ',' << stats(Kind::Laser).hp << ','
                  << stats(Kind::Bomber).hp << ']';
        if (includeGlobal) {
            std::cout << ",\"terrain\":";
            array(map.blocked, [](bool blocked) { std::cout << blocked; });
        }
    }
    std::cout << ",\"decision_tick\":";
    if (state.outcome == Outcome::Running) {
        std::cout << state.tick;
        if (includeGlobal) globalState(state);
    } else {
        std::cout << "null";
    }
    std::cout << ",\"observations\":";
    observations(turns);
    std::cout << '}' << std::endl;
}
}

int main() {
    using namespace sky;
    training::Environment env;
    std::vector<PolicyTurn> turns;
    const MapDefinition* map = &defaultMap();
    bool includeGlobal = false;
    std::ios::sync_with_stdio(false);
    std::cout << std::setprecision(16);
    for (std::string line; std::getline(std::cin, line);) {
        std::istringstream input(line);
        std::string command;
        input >> command;
        try {
            if (command == "reset") {
                const auto seed = number<unsigned>(input);
                std::string side, opponent, mapName, mode, extra;
                if (!(input >> side >> opponent) || (side != "A" && side != "B"))
                    throw std::invalid_argument("invalid reset arguments");
                const auto& nextMap = input >> mapName ? lookupMap(mapName) : defaultMap();
                if (input >> mode && ((mode != "global" && mode != "local") || (input >> extra)))
                    throw std::invalid_argument("invalid observation mode");
                turns = env.reset(seed, side == "A" ? Team::A : Team::B, opponent, nextMap.blocked);
                map = &nextMap;
                includeGlobal = mode == "global";
                response(turns, {}, env.snapshot(), *map, includeGlobal);
            } else if (command == "step") {
                auto result = env.step(readActions(input, turns));
                turns = std::move(result.observations);
                response(turns, result, env.snapshot(), *map, includeGlobal);
            } else {
                throw std::invalid_argument("unknown command");
            }
        } catch (const std::logic_error& error) {
            // Protocol errors are fixed strings defined by this executable and its environment.
            std::cout << "{\"error\":\"" << error.what() << "\"}" << std::endl;
        }
    }
}
