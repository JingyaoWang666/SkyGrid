#include "actor_encoding.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <tuple>
#include <type_traits>

namespace sky::neural {
namespace {
// Keep the V2 training layout independent of the simulation implementation.
static_assert(PolicyVersion == 1 && W == 24 && H == 14);
constexpr int MaxTicks = 1200, BaseHp = 100, Radius = 7, Diameter = 2 * Radius + 1;
constexpr int UnitHp[] = {4, 10, 12};
constexpr int Slots = 20, Obstacles = 14, Allies = Obstacles + Diameter * Diameter;
constexpr int Enemies = Allies + Slots * 8, Radio = Enemies + Slots * 6;
static_assert(Radio + Slots * 6 == Input{}.features.size());

void checkTeam(Team team) {
    if (team != Team::A && team != Team::B) throw std::invalid_argument("invalid actor team");
}

// The x reflection is its own inverse for both movement and attack codes.
int direction(int code, Team team) {
    constexpr int Mirror[] = {0, 1, 4, 3, 2, 5};
    return team == Team::B ? Mirror[code] : code;
}

Pos position(Pos p, Team team) {
    if (!insideBoard(p)) throw std::invalid_argument("actor position outside board");
    return {team == Team::B ? W - 1 - p.x : p.x, p.y};
}

Pos relative(Pos p, Team team, Pos origin) {
    const Pos local = position(p, team);
    return {local.x - origin.x, local.y - origin.y};
}

void writePosition(Input& input, int index, Pos p) {
    input.features[index] = static_cast<float>(p.x) / (W - 1);
    input.features[index + 1] = static_cast<float>(p.y) / (H - 1);
}

int writeKind(Input& input, int index, Kind kind) {
    const int k = static_cast<int>(kind);
    if (k < 0 || k >= 3) throw std::invalid_argument("unknown actor unit kind");
    input.features[index + k] = 1.0f;
    return UnitHp[k];
}

void writeStatus(Input& input, int index, Kind kind, int hp, int maxHp, bool bomb) {
    if (hp <= 0 || hp > maxHp || (bomb && kind != Kind::Bomber))
        throw std::invalid_argument("invalid actor unit status");
    input.features[index] = static_cast<float>(hp) / maxHp;
    input.features[index + 1] = bomb ? 1.0f : 0.0f;
}

template <class Contact>
void writeContacts(Input& input, int index, const std::vector<Contact>& contacts,
                   Team team, Pos origin) {
    if (contacts.empty()) return;
    if (contacts.size() > Slots) throw std::invalid_argument("actor contact capacity exceeded");
    constexpr bool Ally = std::is_same_v<Contact, AllyContact>;
    // Match Python's tuple order after reflection. HP and bomb break exact ally ties.
    using Entry = std::tuple<int, int, int, Kind, int, bool>;
    std::array<Entry, Slots> entries;
    auto end = entries.begin();
    for (const auto& contact : contacts) {
        const Pos d = relative(contact.pos, team, origin);
        Entry entry{std::abs(d.x) + std::abs(d.y), d.x, d.y, contact.kind, 0, false};
        if constexpr (Ally) {
            std::get<4>(entry) = contact.hp;
            std::get<5>(entry) = contact.bombAvailable;
        }
        *end++ = entry;
    }
    std::sort(entries.begin(), end);
    for (auto it = entries.begin(); it != end; ++it) {
        const auto& [distance, dx, dy, kind, hp, bomb] = *it;
        input.features[index] = 1.0f;
        const int maxHp = writeKind(input, index + 1, kind);
        writePosition(input, index + 4, {dx, dy});
        if constexpr (Ally) writeStatus(input, index + 6, kind, hp, maxHp, bomb);
        index += Ally ? 8 : 6;
    }
}

void writeMasks(Input& input, const PolicyObservation& o, Team team) {
    const bool laser = o.self.kind == Kind::Laser;
    const std::array<bool, 6> attacks{true, laser, laser, laser, laser, o.self.bombAvailable};
    if (!o.moveMask[0] || o.attackMask != attacks)
        throw std::invalid_argument("invalid actor move or attack mask");
    for (int first = 0; first < 5; ++first) {
        const int worldFirst = direction(first, team);
        const bool legal = o.moveMask[worldFirst];
        input.masks[first] = legal;
        const auto& row = o.secondMoveMask[worldFirst];
        if (row[0] != legal || ((!legal || o.self.kind != Kind::Ram) &&
            std::any_of(row.begin() + 1, row.end(), [](bool v) { return v; })))
            throw std::invalid_argument("invalid actor second move mask");
        for (int second = 0; second < 5; ++second)
            input.masks[5 + first * 5 + second] = row[direction(second, team)];
    }
    for (int attack = 0; attack < 6; ++attack)
        input.masks[30 + attack] = o.attackMask[direction(attack, team)];
}
}

Input encode(const PolicyObservation& o, Team team) {
    checkTeam(team);
    Input input; // Zeroes include unused contact slots and unobserved terrain.
    const Pos origin = position(o.self.pos, team);
    const int maxHp = writeKind(input, 0, o.self.kind);
    if (o.self.maxHp != maxHp || o.maxTicks != MaxTicks || o.tick < 1 || o.tick > MaxTicks)
        throw std::invalid_argument("actor observation incompatible with encoding V2");
    writePosition(input, 3, origin);
    writeStatus(input, 5, o.self.kind, o.self.hp, maxHp, o.self.bombAvailable);
    input.features[7] = static_cast<float>(o.tick) / MaxTicks;
    const auto writeBase = [&](int index, const PolicyBase& base) {
        if (base.hp <= 0 || base.hp > BaseHp) throw std::invalid_argument("invalid actor base HP");
        writePosition(input, index, relative(base.pos, team, origin));
        input.features[index + 2] = static_cast<float>(base.hp) / BaseHp;
    };
    writeBase(8, o.ownBase);
    writeBase(11, o.enemyBase);
    for (Pos p : o.obstacles) {
        const Pos d = relative(p, team, origin);
        if (std::abs(d.x) + std::abs(d.y) > Radius)
            throw std::invalid_argument("actor obstacle outside local grid");
        input.features[Obstacles + (d.y + Radius) * Diameter + d.x + Radius] = 1.0f;
    }
    writeContacts(input, Allies, o.visibleAllies, team, origin);
    writeContacts(input, Enemies, o.visibleEnemies, team, origin);
    writeContacts(input, Radio, o.radioContacts, team, origin);
    writeMasks(input, o, team);
    return input;
}

Choice choose(const Logits& logits, const Input& input) {
    const auto argmax = [&](int start, int count) {
        int best = -1;
        for (int i = 0; i < count; ++i) {
            if (!input.masks[start + i]) continue;
            const float score = logits[start + i];
            if (!std::isfinite(score)) throw std::invalid_argument("non-finite actor logit");
            // Strict comparison keeps the first maximum, as in torch.argmax.
            if (best < 0 || score > logits[start + best]) best = i;
        }
        if (best < 0) throw std::invalid_argument("empty actor action mask");
        return best;
    };
    const int first = argmax(0, 5);
    return {first, argmax(5 + 5 * first, 5), argmax(30, 6)};
}

PolicyAction decode(const PolicyObservation& o, Team team, const Choice& choice) {
    checkTeam(team);
    const auto [first, second, attack] = choice;
    if (!insideBoard(o.self.pos) || first < 0 || first > 4 || second < 0 || second > 4 ||
        attack < 0 || attack > 5)
        throw std::invalid_argument("invalid actor action encoding");
    const int worldAttack = direction(attack, team);
    if ((second && o.self.kind != Kind::Ram) || !o.attackMask[worldAttack])
        throw std::invalid_argument("invalid actor action for unit");
    const Pos target = o.self.pos + MoveOffsets[direction(first, team)];
    PolicyAction action{target, {}, static_cast<AttackIntent>(worldAttack)};
    if (second) action.secondMoveTarget = target + MoveOffsets[direction(second, team)];
    return action;
}
}
