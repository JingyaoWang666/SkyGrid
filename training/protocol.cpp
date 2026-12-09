#include "environment.hpp"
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
    bool first = true;
    for (const auto& value : values) {
        if (!first) std::cout << ',';
        first = false;
        write(value);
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

std::vector<PolicyOrder> readActions(std::istream& input, const std::vector<PolicyTurn>& turns) {
    size_t count = 0;
    if (!(input >> count) || count > turns.size()) throw std::invalid_argument("invalid action count");
    std::vector<PolicyOrder> actions;
    for (size_t i = 0; i < count; ++i) {
        int id, move, second, attack;
        if (!(input >> id >> move >> second >> attack) || move < 0 || move > 4 ||
            second < 0 || second > 4 || attack < 0 || attack > 5)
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

void response(const std::vector<PolicyTurn>& turns, const training::StepResult& result) {
    std::cout << "{\"policy_version\":" << PolicyVersion
              << ",\"environment_version\":" << training::EnvironmentVersion
              << ",\"tick\":" << result.tick << ",\"outcome\":" << static_cast<int>(result.outcome)
              << ",\"reward\":" << result.reward << ",\"terminated\":" << result.terminated
              << ",\"truncated\":" << result.truncated
              << ",\"enemy_hits\":" << result.enemyHits
              << ",\"terrain_collisions\":" << result.terrainCollisions
              << ",\"ally_blast_hits\":" << result.allyBlastHits
              << ",\"base_hp_swing\":" << result.baseHpSwing << ",\"observations\":";
    observations(turns);
    std::cout << '}' << std::endl;
}
}

int main() {
    using namespace sky;
    training::Environment env;
    std::vector<PolicyTurn> turns;
    std::cout << std::setprecision(16);
    for (std::string line; std::getline(std::cin, line);) {
        std::istringstream input(line);
        std::string command;
        input >> command;
        try {
            if (command == "reset") {
                long long seed;
                char side;
                std::string opponent, extra;
                if (!(input >> seed >> side >> opponent) || seed < 0 || seed > 0xffffffffLL ||
                    (side != 'A' && side != 'B') ||
                    (input >> extra)) throw std::invalid_argument("invalid reset arguments");
                turns = env.reset(static_cast<unsigned>(seed), side == 'A' ? Team::A : Team::B, opponent);
                response(turns, {});
            } else if (command == "step") {
                auto result = env.step(readActions(input, turns));
                turns = std::move(result.observations);
                response(turns, result);
            } else {
                throw std::invalid_argument("unknown command");
            }
        } catch (const std::logic_error& error) {
            // Protocol errors are fixed strings defined by this executable and its environment.
            std::cout << "{\"error\":\"" << error.what() << "\"}" << std::endl;
        }
    }
}
