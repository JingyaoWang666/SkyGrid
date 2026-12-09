#pragma once
#include "skygrid/game_types.hpp"
#include <array>
#include <optional>
#include <random>
#include <vector>

namespace sky {
inline constexpr int PolicyVersion = 1;
// In world coordinates. Model adapters may transform both observations and actions.
inline constexpr std::array<Pos, 5> MoveOffsets{{{0,0}, {0,-1}, {1,0}, {0,1}, {-1,0}}};
enum class AttackIntent { None = 0, Up = 1, Right = 2, Down = 3, Left = 4, DropBomb = 5 };

struct PolicySelf { Kind kind; Pos pos; int hp, maxHp; bool bombAvailable; };
struct AllyContact { Kind kind; Pos pos; int hp; bool bombAvailable; };
struct EnemyContact { Kind kind; Pos pos; };
struct PolicyBase { Pos pos; int hp; };

struct PolicyObservation {
    int tick, maxTicks;
    PolicySelf self;
    PolicyBase ownBase, enemyBase;
    std::vector<Pos> obstacles;
    std::vector<AllyContact> visibleAllies;
    std::vector<EnemyContact> visibleEnemies, radioContacts;
    std::array<bool, 5> moveMask{};
    // Indexed by first direction, then second direction. Zero means stop.
    std::array<std::array<bool, 5>, 5> secondMoveMask{};
    std::array<bool, 6> attackMask{};
};

struct PolicyAction {
    Pos moveTarget;
    std::optional<Pos> secondMoveTarget;
    AttackIntent attack = AttackIntent::None;
};

class IPolicy {
public:
    virtual ~IPolicy() = default;
    virtual PolicyAction decide(const PolicyObservation&, std::mt19937& policyRng) const = 0;
};
}
