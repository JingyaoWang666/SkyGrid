#pragma once
#include "skygrid/game_types.hpp"
#include "skygrid/team_command.hpp"
#include <array>
#include <chrono>
#include <optional>
#include <string>
#include <vector>

namespace sky {
constexpr int EventHistoryLimit = 512;

struct PolicyOption { std::string id, label; };
enum class MatchSpeed { Slow, Normal, Fast };
inline constexpr std::array<std::chrono::milliseconds, 3> TickIntervals{
    std::chrono::milliseconds{450}, std::chrono::milliseconds{220}, std::chrono::milliseconds{80}};
enum class Outcome { Running, A, B, Draw };
enum class EventType { Spotted, Spawned, Rammed, LaserFired, Exploded, Removed };

struct Base {
    static constexpr int MaxHp = 100;
    Team team;
    Pos pos;
    int hp = MaxHp;
};
struct Drone { int id; Team team; Kind kind; Pos pos; int hp; bool bombSpent = false; };
struct Event {
    int tick;
    EventType type;
    Team team;
    int sender, subject; // Zero means there is no target unit ID.
    Pos pos, origin{};
    int blastRadius = 0; // Chebyshev radius for Exploded events.
};

struct Snapshot {
    int tick = 0;
    std::array<Base, 2> bases;
    std::vector<Drone> units;
    Outcome outcome = Outcome::Running;
};

enum class Action { Move, Fire, DropBomb, ToggleRam };
struct Command { int id; Pos delta; Action action = Action::Move; };

struct PlayerControl {
    int id = 0; // Zero when no unit is controlled.
    bool ramEngaged = false;
    std::optional<Pos> ramTarget;
};

const char* name(Kind kind);
const char* name(Outcome outcome);
const char* eventName(EventType event);

// A caller owns the update loop. Calls on one instance must be serialized.
// Borrowed state and event data should be consumed before the next mutation.
class IPlayerSimulation {
public:
    virtual ~IPlayerSimulation() = default;

    virtual const Snapshot& snapshot() const = 0;
    virtual bool passable(Pos cell) const = 0;
    virtual int maxUnitHp(Kind kind) const = 0;
    // Latest committed events and retained history, both in chronological order.
    virtual const std::vector<Event>& latestEvents() const = 0;
    virtual const std::vector<Event>& eventHistory() const = 0;
    virtual int controlledId() const = 0; // Zero when no unit is controlled.
    virtual bool ramEngaged() const = 0;
    // Target preview, or the locked target when pursuit is engaged.
    virtual std::optional<Pos> ramTarget() const = 0;

    virtual bool takeControl(int id) = 0;
    virtual void releaseControl() = 0;
    virtual bool submit(Command command) = 0;
};

class ISimulation : public IPlayerSimulation {
public:
    virtual void step() = 0;
    // Rebuild the initial state and event log for the seed.
    virtual void reset(unsigned seed) = 0;
    virtual std::vector<PolicyOption> availablePolicies() const { return {}; }
    virtual std::string selectedPolicy(Team) const { return {}; }
    virtual bool selectPolicy(Team, const std::string&) { return false; }
    virtual std::optional<TeamCommandStatus> teamCommandStatus(Team) const { return std::nullopt; }
    virtual bool submitTeamDirective(Team, const TeamDirective&) { return false; }
};

// The server chooses the team from the connection, independent of the command.
class ITeamSimulation : public ISimulation {
public:
    virtual PlayerControl control(Team team) const = 0;
    virtual bool takeControlFor(Team team, int id) = 0;
    virtual void releaseControlFor(Team team) = 0;
    virtual bool submitFor(Team team, Command command) = 0;

    int controlledId() const override { return control(Team::A).id; }
    bool ramEngaged() const override { return control(Team::A).ramEngaged; }
    std::optional<Pos> ramTarget() const override { return control(Team::A).ramTarget; }
    bool takeControl(int id) override { return takeControlFor(Team::A, id); }
    void releaseControl() override { releaseControlFor(Team::A); }
    bool submit(Command command) override { return submitFor(Team::A, command); }
};
}
