#pragma once
#include "skygrid/game_types.hpp"
#include <optional>
#include <variant>

namespace sky {
inline constexpr char CollaborativePolicyId[] = "collaborative";
inline constexpr int EnemyBaseTargetId = 0;

enum class TeamOrder { AllOutAttack, DefendBase, SwarmAttack, Rally, Hold };
enum class OrderSelection { None, EnemyTarget, Area };

struct CommandArea {
    Pos first, last; // Inclusive board coordinates.
    bool contains(Pos p) const {
        return first.x <= p.x && p.x <= last.x && first.y <= p.y && p.y <= last.y;
    }
};

struct EnemySelection { int id; }; // EnemyBaseTargetId selects the opposing base.
using TeamDirective = std::variant<TeamOrder, EnemySelection, CommandArea>;

struct TeamCommandStatus {
    TeamOrder order = TeamOrder::Hold;
    OrderSelection awaiting = OrderSelection::None;
    std::optional<int> target; // Unit ID or EnemyBaseTargetId.
    std::optional<CommandArea> area;
};
}
