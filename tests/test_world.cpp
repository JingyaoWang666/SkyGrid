#include "skygrid/world.hpp"
#include "skygrid/builtin_policies.hpp"
#include "skygrid/world_simulation.hpp"
#include <algorithm>
#include <iostream>
#include <sstream>
#include <set>
#include <utility>
#include <stdexcept>
using namespace sky;
void check(bool b,const char* msg){if(!b)throw std::runtime_error(msg);}
class HoldPolicy final : public IPolicy {
public:
    PolicyAction decide(const PolicyObservation& o, std::mt19937&) const override {
        return {o.self.pos, {}};
    }
};

World scenario(std::initializer_list<Drone> units) {
    World world(42);
    world.setPolicy(Team::A, std::make_unique<HoldPolicy>());
    world.setPolicy(Team::B, std::make_unique<HoldPolicy>());
    // Arrange a combat position while keeping production state access read-only.
    auto& setup = const_cast<Snapshot&>(world.snapshot());
    setup.units.assign(units);
    return world;
}

bool hasEvent(const World& world, EventType type, int sender, Pos end, int subject = 0) {
    const auto& events = world.messages().latest();
    return std::any_of(events.begin(), events.end(), [&](const Event& event) {
        return event.type == type && event.sender == sender && event.pos == end && event.subject == subject;
    });
}

void testSimulationInterface() {
    auto simulation = makeWorldSimulation(42);
    const auto& units = simulation->snapshot().units;
    const auto ally = std::find_if(units.begin(), units.end(), [](const Drone& unit) {
        return unit.team == Team::A && unit.kind == Kind::Ram;
    });
    check(ally != units.end(), "simulation exposes an initial allied ram");
    const int id = ally->id;
    check(simulation->maxUnitHp(ally->kind) == ally->hp, "simulation exposes max unit HP");
    check(simulation->passable(ally->pos) && !simulation->passable({9,3}),
          "simulation exposes terrain");
    const auto initialEvents = simulation->latestEvents().size();
    const auto initialHistory = simulation->eventHistory().size();
    check(initialEvents > 0 && initialHistory == initialEvents, "simulation exposes spawn events");

    check(simulation->takeControl(id) && simulation->controlledId() == id,
          "simulation forwards control");
    check(simulation->submit({id,{},Action::ToggleRam}) && simulation->ramEngaged() &&
          simulation->ramTarget().has_value(), "simulation exposes pursuit");
    simulation->step();
    check(simulation->snapshot().tick == 1, "simulation advances one tick");
    simulation->releaseControl();
    check(simulation->controlledId() == 0 && !simulation->ramEngaged(),
          "simulation releases control and clears pursuit");
    check(simulation->takeControl(id), "take control before resetting");
    check(simulation->submit({id,{},Action::ToggleRam}), "set pursuit before resetting");

    simulation->reset(71);
    check(simulation->snapshot().tick == 0 && simulation->snapshot().outcome == Outcome::Running &&
          simulation->controlledId() == 0 && !simulation->ramEngaged() && !simulation->ramTarget(),
          "reset restores the initial state and clears control");
    check(simulation->latestEvents().size() == initialEvents &&
          simulation->eventHistory().size() == initialHistory &&
          std::all_of(simulation->eventHistory().begin(), simulation->eventHistory().end(),
                      [](const Event& event) { return event.tick == 0; }),
          "reset restores the initial event log");
}

void testRegisteredMaps() {
    for (const auto& map : mapCatalog()) {
        const Board board(map.blocked);
        auto simulation = makeWorldSimulation(42, map.blocked);
        simulation->step();
        simulation->reset(71);
        check(simulation->snapshot().tick == 0 && simulation->snapshot().units.size() == 6,
              "restart on the selected map restores the starting units");
        for (const auto& unit : simulation->snapshot().units)
            check(simulation->passable(unit.pos), "units spawn on passable cells");
        for (const auto& base : simulation->snapshot().bases)
            check(board.passable(base.pos), "base cells are passable");

        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const Pos cell{x, y};
                check(simulation->passable(cell) == !map.blocked[y * W + x],
                      "simulation retains the selected terrain on reset");
                if (!board.passable(cell)) continue;
                for (Team team : {Team::A, Team::B})
                    check(board.distanceToEnemyBase(cell, team) < W * H,
                          "passable cells have paths to both bases");
            }
        }
    }
}

void testControlAndCombat() {
    auto manual = scenario({
        DroneFactory::create(1, Team::A, Kind::Laser, {2,7}),
        DroneFactory::create(2, Team::B, Kind::Ram, {5,7})
    });
    check(!manual.takeControl(2) && manual.takeControl(1), "only take control of Team A");
    manual.step();
    manual.step();
    check(manual.snapshot().units[1].hp == stats(Kind::Ram).hp, "manual laser does not auto-fire");
    check(hasEvent(manual, EventType::Spotted, 1, {5,7}, 2), "broadcast during takeover");
    check(manual.submit({1,{1,0},Action::Fire}), "queue cardinal laser");
    manual.releaseControl();
    manual.setPolicy(Team::A, std::make_unique<RulePolicy>());
    manual.step();
    check(manual.snapshot().units.size() == 2, "release clears queued laser");
    manual.step();
    check(manual.snapshot().units.size() == 1, "release resumes automatic laser fire");

    auto moving = scenario({
        DroneFactory::create(1, Team::A, Kind::Laser, {2,7}),
        DroneFactory::create(2, Team::B, Kind::Ram, {6,7})
    });
    check(moving.submit({1,{1,0},Action::Fire}), "queue manual fire");
    moving.step();
    check(hasEvent(moving, EventType::LaserFired, 1, {5,7}), "laser stops after three cells");
    check(moving.snapshot().units.size() == 2, "laser cannot hit the fourth cell");
    check(moving.submit({1,{1,0}}) && moving.submit({1,{1,0},Action::Fire}), "can move and fire");
    moving.step();
    check(hasEvent(moving, EventType::LaserFired, 1, {6,7}, 2), "laser fires after moving");
    check(moving.snapshot().units.size() == 1, "laser can hit the third cell");

    auto ram = scenario({DroneFactory::create(1, Team::A, Kind::Ram, {W-3,H/2})});
    check(ram.takeControl(1) && !ram.submit({1,{1,0},Action::Fire}), "ram attacks by moving");
    ram.step();
    check(ram.snapshot().units[0].pos == Pos{W-3,H/2}, "idle manual ram stays in place");
    check(ram.submit({1,{1,0}}), "queue ram move");
    ram.step();
    check(ram.snapshot().units.empty() && ram.controlledId() == 0, "ram destroys itself and releases control");
    check(ram.snapshot().bases[1].hp < 100, "ram can reach and damage base in two cells");

    auto blast = scenario({
        DroneFactory::create(1, Team::A, Kind::Ram, {W-3,H/2}),
        DroneFactory::create(2, Team::B, Kind::Bomber, {W-2,H/2}),
        DroneFactory::create(3, Team::A, Kind::Bomber, {W-3,H/2+1}),
        DroneFactory::create(4, Team::A, Kind::Laser, {W-4,H/2+2}),
        DroneFactory::create(5, Team::B, Kind::Laser, {W-5,H/2+2})
    });
    check(blast.submit({1,{1,0}}), "ram into enemy bomber");
    blast.step();
    check(hasEvent(blast, EventType::Exploded, 2, {W-2,H/2}), "destroyed bomber explodes");
    check(hasEvent(blast, EventType::Exploded, 3, {W-3,H/2+1}), "diagonal ally triggers chain reaction");
    check(blast.snapshot().units.size() == 1 && blast.snapshot().units.front().id == 5,
          "blast kills both sides inside the 3x3 and spares units outside it");
    check(blast.snapshot().bases[1].hp < 100 && blast.snapshot().bases[0].hp == 100,
          "blast damages a base inside its footprint");

    World autopilot(42);
    const Drone unit = autopilot.snapshot().units.front();
    check(autopilot.takeControl(unit.id), "take over an automatic mover");
    autopilot.step();
    check(autopilot.snapshot().units.front().pos == unit.pos, "takeover suspends automatic movement");
    autopilot.releaseControl();
    autopilot.step();
    check(!(autopilot.snapshot().units.front().pos == unit.pos), "release resumes automatic movement");
}

void testTwoPlayerControl() {
    auto world = scenario({
        DroneFactory::create(1, Team::A, Kind::Laser, {2, 2}),
        DroneFactory::create(2, Team::B, Kind::Laser, {21, 11})
    });
    check(!world.takeControl(1, Team::B) && !world.submit({2, {0, -1}}),
          "neither player can take over an opposing unit");
    check(world.submit({1, {0, 1}}) && world.submit({2, {0, -1}}, Team::B),
          "both players can queue movement for the same tick");
    world.step();
    check(world.snapshot().units[0].pos == Pos{2, 3} &&
          world.snapshot().units[1].pos == Pos{21, 10}, "both commands execute");
    world.releaseControl(Team::A);
    check(world.controlledId() == 0 && world.controlledId(Team::B) == 2,
          "releasing one unit preserves the other team's control");

    auto bombers = scenario({
        DroneFactory::create(1, Team::A, Kind::Bomber, {4, 7}),
        DroneFactory::create(2, Team::B, Kind::Bomber, {5, 7})
    });
    check(bombers.submit({1, {}, Action::DropBomb}) &&
          bombers.submit({2, {}, Action::DropBomb}, Team::B), "both players can release bombs");
    bombers.step();
    check(hasEvent(bombers, EventType::Exploded, 1, {4, 7}) &&
          hasEvent(bombers, EventType::Exploded, 2, {5, 7}), "both releases resolve in the same phase");
    check(bombers.snapshot().units.empty() && bombers.controlledId() == 0 &&
          bombers.controlledId(Team::B) == 0, "destroyed units lose control on both sides");
}

int main(){
    testSimulationInterface();
    testRegisteredMaps();
    testControlAndCombat();
    testTwoPlayerControl();
    auto baseShot = scenario({DroneFactory::create(1, Team::A, Kind::Laser, {W-4,H/2})});
    check(baseShot.submit({1,{1,0},Action::Fire}), "queue base shot");
    baseShot.step();
    check(baseShot.snapshot().bases[1].hp == 96, "laser damages enemy base");

    auto drop = scenario({DroneFactory::create(1, Team::A, Kind::Bomber, {W-2,H/2})});
    check(drop.submit({1,{},Action::DropBomb}), "queue bomb drop");
    drop.step();
    check(drop.snapshot().bases[1].hp == 60 && drop.snapshot().units.size() == 1,
          "manual bomb damages base and leaves its carrier alive");
    const auto& dropEvents = drop.messages().latest();
    check(std::any_of(dropEvents.begin(), dropEvents.end(), [](const Event& event) {
        return event.type == EventType::Exploded && event.blastRadius == 1;
    }), "explosion publishes the radius used by the simulation");
    check(!drop.submit({1,{},Action::DropBomb}), "bomb supply is limited to one");

    auto pursuit = scenario({DroneFactory::create(1, Team::A, Kind::Ram, {W-3,H/2})});
    check(pursuit.submit({1,{},Action::ToggleRam}) && pursuit.ramEngaged(), "engage pursuit");
    check(pursuit.submit({1,{},Action::ToggleRam}) && !pursuit.ramEngaged(), "cancel pursuit");
    pursuit.step();
    check(pursuit.snapshot().bases[1].hp == 100, "cancelled pursuit leaves base intact");
    check(pursuit.submit({1,{},Action::ToggleRam}), "reengage pursuit");
    pursuit.step();
    check(pursuit.snapshot().bases[1].hp == 72, "ram destroys itself against locked base");

    World radio;
    const_cast<Snapshot&>(radio.snapshot()).units = {
        DroneFactory::create(1, Team::A, Kind::Ram, {3,7}),
        DroneFactory::create(2, Team::A, Kind::Bomber, {8,7}),
        DroneFactory::create(3, Team::B, Kind::Laser, {2,7})
    };
    check(radio.takeControl(1), "hold allied spotter in place");
    radio.step();
    check(radio.snapshot().units[1].pos == Pos{9,7}, "advance toward base before radio arrives");
    check(hasEvent(radio, EventType::Spotted, 1, {2,7}, 3), "spotter reports an out-of-vision enemy");
    radio.prepareTick();
    const auto report = radio.policyTurns(Team::A).front().observation.radioContacts;
    check(report.size() == 1 && report.front().pos == Pos{2,7} &&
          report.front().kind == Kind::Laser, "teammate receives typed previous-tick contact");
    radio.step();
    const auto& units = radio.snapshot().units;
    const auto receiver = std::find_if(units.begin(), units.end(), [](const Drone& d) { return d.id == 2; });
    check(receiver != units.end() && receiver->pos == Pos{8,7}, "teammate report reverses receiver's movement");
    Board b;
    check(!b.passable({-1,0}) && !b.passable({0,H}), "bounds");
    check(!b.passable({9,3}) && !b.passable({11,5}), "obstacles");
    check(b.passable({11,6}) && b.passable({12,7}), "crossing");
    check(distance({2,3},{5,7}) == 7, "planar Manhattan distance");
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            if (!b.passable({x,y})) continue;
            check(b.distanceToEnemyBase({x,y},Team::A) < W*H, "reachable from A");
            check(b.distanceToEnemyBase({x,y},Team::B) < W*H, "reachable from B");
        }
    }
    auto detour = scenario({DroneFactory::create(1, Team::A, Kind::Ram, {10,6}),
                            DroneFactory::create(2, Team::B, Kind::Laser, {12,7})});
    detour.prepareTick();
    const auto observation = detour.policyTurns(Team::A).front().observation;
    std::mt19937 rng(1);
    const auto route = RulePolicy{}.decide(observation, rng);
    check(route.moveTarget == Pos{11,6} || route.moveTarget == Pos{10,7},
          "routes toward visible enemy");
    MessageBus bus;bus.publish({1,EventType::Spotted,Team::A,1,2,{2,3}});
    check(bus.inbox(Team::A).empty(),"buffer");bus.commit();
    check(bus.inbox(Team::A).size()==1&&bus.inbox(Team::B).empty(),"team separation");
    bus.commit();check(bus.inbox(Team::A).empty(),"expiry");
    for(auto k:{Kind::Ram,Kind::Laser,Kind::Bomber})check(DroneFactory::create(1,Team::A,k,{1,1}).hp==stats(k).hp,"factory");
    World a(42),c(42);
    check(!a.submit({9999,{1,0}}),"unknown id");
    check(!a.submit({a.snapshot().units.front().id,{2,0}}),"invalid delta");
    check(a.submit({a.snapshot().units.front().id,{0,0}}),"valid command");
    check(c.submit({c.snapshot().units.front().id,{0,0}}),"valid command");
    
    World manual(71);
    auto unit=manual.snapshot().units.front();
    const Pos delta{-1,0};
    check(!manual.submit({unit.id,{1,1}}), "reject diagonal move");
    check(manual.submit({unit.id,delta}), "manual submit");
    manual.step();
    bool moved = false;
    for (const auto& d : manual.snapshot().units)
        if (d.id == unit.id) moved = d.pos == unit.pos + delta;
    check(moved, "manual execution");
    int completed=0,draws=0;
    for(unsigned seed=0;seed<20;++seed){
        World w(seed);
        while(w.snapshot().outcome==Outcome::Running){
            w.step();std::set<std::pair<int,int>> cells;int count[2]={0,0};
            for(auto& d:w.snapshot().units){
                check(w.board().passable(d.pos),"obstacle or bounds");
                check(cells.emplace(d.pos.x,d.pos.y).second,"overlap");
                check(d.hp>0&&d.hp<=stats(d.kind).hp,"hp");
                ++count[d.team==Team::A?0:1];
            }
            check(count[0]<=TeamLimit&&count[1]<=TeamLimit,"team cap");
            for(auto& base:w.snapshot().bases)check(base.hp>=0&&base.hp<=100,"base hp");
        }
        auto end=w.snapshot();w.step();check(w.snapshot().tick==end.tick,"terminal freeze");
        if(end.outcome==Outcome::Draw)++draws;else ++completed;
    }
    for(int i=0;i<150;++i){a.step();c.step();}
    std::ostringstream x,y;a.print(x);c.print(y);check(x.str()==y.str(),"repeatability");
    std::ostringstream boardOutput;
    manual.print(boardOutput);
    std::istringstream lines(boardOutput.str());
    std::string row;
    std::getline(lines, row);
    for (int i = 0; i < H; ++i)
        check(static_cast<bool>(std::getline(lines, row)) && row.size() == W, "CLI row size");
    check(!std::getline(lines, row), "single CLI board");
    std::cout<<"PASS: board, bus, factory, commands, invariants, terminal freeze, reproducibility.\n";
    std::cout<<"20 seeds: "<<completed<<" wins, "<<draws<<" draws.\n";
}
