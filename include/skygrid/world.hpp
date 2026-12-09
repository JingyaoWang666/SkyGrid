#pragma once
#include "skygrid/map_catalog.hpp"
#include "skygrid/policy.hpp"
#include "skygrid/simulation.hpp"
#include <memory>
#include <ostream>
#include <random>

namespace sky {
constexpr int MaxTicks = 1200, SpawnEvery = 12, TeamLimit = 16;
constexpr int LaserRange = 3;
int distance(Pos a, Pos b);

struct Stats { int hp, vision, speed; };
Stats stats(Kind kind);

class Board {
    MapTerrain blocked_;
    std::array<std::array<int, W * H>, 2> baseDistances_{};
public:
    explicit Board(const MapTerrain& terrain = defaultMap().blocked);
    bool inside(Pos p) const;
    bool passable(Pos p) const;
    int distanceToEnemyBase(Pos p, Team team) const;
};

struct PolicyTurn { int id; PolicyObservation observation; };
struct PolicyOrder { int id; PolicyAction action; };
struct TickMetrics {
    std::array<int, 2> enemyHits{}, allyBlastHits{}, terrainCollisions{};
};
class DroneFactory {
public:
    static Drone create(int id, Team team, Kind kind, Pos pos);
};

class MessageBus {
    std::vector<Event> previous_, pending_, history_;
public:
    void publish(Event event);
    std::vector<Event> inbox(Team team) const;
    void commit();
    const std::vector<Event>& latest() const { return previous_; }
    const std::vector<Event>& history() const { return history_; }
};

class World {
    struct LaserHit { Pos end; std::optional<size_t> target; bool hitsEnemyBase = false; };
    Board board_;
    Snapshot state_;
    MessageBus bus_;
    std::array<std::unique_ptr<IPolicy>, 2> policies_;
    std::array<std::mt19937, 2> policyRng_;
    std::mt19937 rng_, controlRng_;
    struct Sighting { int sender, subject; EnemyContact contact; };
    std::array<std::vector<Sighting>, 2> radio_;
    TickMetrics metrics_;
    bool prepared_ = false;
    int nextId_ = 1;
    struct Control {
        int id = 0;
        std::optional<Command> move, fire;
        bool dropBomb = false;
        std::optional<int> ramTargetId; // Zero identifies the enemy base.
    };
    std::array<Control, 2> controls_{};

    std::optional<size_t> unitAt(Pos p) const;
    std::optional<size_t> nearestEnemy(const Drone& drone) const;
    std::optional<Pos> ramTargetPosition(const Drone& drone, int targetId) const;
    LaserHit traceLaser(const Drone& drone, Pos direction) const;
    bool canEnter(const Drone& drone, Pos target) const;
    void spawn(Team team, Kind kind);
    PolicyObservation observe(const Drone& drone) const;
    void moveUnits(int stride, const std::vector<PolicyOrder>& orders);
    void fireLasers(const std::vector<PolicyOrder>& orders);
    void applyDamage(const std::vector<int>& loss,
                     const std::vector<size_t>& releasedBombs = {});
    void broadcastSightings();
    void resolveTick(const std::vector<PolicyOrder>& external, std::optional<Team> team);

public:
    explicit World(unsigned seed = 42, const MapTerrain& terrain = defaultMap().blocked);
    void setPolicy(Team team, std::unique_ptr<IPolicy> policy);
    // Opens one decision frame, including this Tick's arrivals. Repeated calls are harmless.
    void prepareTick();
    std::vector<PolicyTurn> policyTurns(Team team) const;
    // External actions replace this side's automatic actions. Missing entries hold.
    void stepWithActions(Team team, const std::vector<PolicyOrder>& actions);
    const TickMetrics& lastMetrics() const { return metrics_; }
    const Snapshot& snapshot() const { return state_; }
    const Board& board() const { return board_; }
    const MessageBus& messages() const { return bus_; }
    int controlledId(Team team = Team::A) const;
    bool ramEngaged(Team team = Team::A) const;
    std::optional<Pos> ramTarget(Team team = Team::A) const;
    bool takeControl(int id, Team team = Team::A);
    void releaseControl(Team team = Team::A);
    bool submit(Command command, Team team = Team::A);
    void step();
    void print(std::ostream& out) const;
};
}
