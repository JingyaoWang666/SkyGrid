#include "skygrid/online_match.hpp"
#include "skygrid/world_simulation.hpp"
#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <thread>

namespace {
using namespace sky;
using namespace std::chrono_literals;

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

template<class Condition>
void waitFor(IOnlineMatch& host, IOnlineMatch& guest, Condition condition, const char* message) {
    const auto deadline = std::chrono::steady_clock::now() + 5s;
    while (std::chrono::steady_clock::now() < deadline) {
        guest.poll();
        host.poll();
        guest.poll();
        if (condition()) return;
        if (host.status().phase == MatchPhase::Closed || guest.status().phase == MatchPhase::Closed)
            break;
        std::this_thread::sleep_for(2ms);
    }
    throw std::runtime_error(message);
}

int ramId(const Snapshot& state, Team team) {
    const auto ram = std::find_if(state.units.begin(), state.units.end(),
        [team](const Drone& unit) { return unit.team == team && unit.kind == Kind::Ram; });
    check(ram != state.units.end(), "room exposes both starting rams");
    return ram->id;
}
}

int main() {
    constexpr unsigned seed = 73;
    const auto& map = mapCatalog().at(1);
    auto host = hostMatch(makeTeamWorldSimulation(seed, map.blocked), seed);
    check(host->status().phase == MatchPhase::Waiting, "host opens a room");
    const auto& addresses = host->status().addresses;
    const auto loopback = std::find_if(addresses.begin(), addresses.end(), [](const std::string& address) {
        return address.compare(0, 10, "127.0.0.1:") == 0;
    });
    check(loopback != addresses.end(), "room advertises a loopback address");
    auto guest = joinMatch(*loopback);
    waitFor(*host, *guest, [&] {
        return host->status().phase == MatchPhase::Playing && guest->status().phase == MatchPhase::Playing;
    }, "room handshake and first snapshot");
    check(guest->seed() == seed && guest->localTeam() == Team::B && host->localTeam() == Team::A,
          "room seed and player assignments");
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x)
            check(guest->passable({x, y}) == !map.blocked[y * W + x],
                  "guest receives the host's selected terrain");
    }
    check(guest->maxUnitHp(Kind::Ram) == host->maxUnitHp(Kind::Ram) &&
          !guest->latestEvents().empty() && !guest->eventHistory().empty(), "unit HP and events arrive");
    const auto hostPolicies = host->availablePolicies();
    const auto guestPolicies = guest->availablePolicies();
    check(std::equal(hostPolicies.begin(), hostPolicies.end(), guestPolicies.begin(), guestPolicies.end(),
              [](const PolicyOption& first, const PolicyOption& second) {
                  return first.id == second.id && first.label == second.label;
              }), "guest receives the host policy catalog");
    const PolicyOption expected[]{{"rule", "Rule"}, {"random", "Random"},
                                  {CollaborativePolicyId, "Collaborative"},
                                  {"ippo", "IPPO"}, {"mappo", "MAPPO"}};
    for (const auto& option : expected) {
        check(std::count_if(hostPolicies.begin(), hostPolicies.end(), [&](const PolicyOption& entry) {
            return entry.id == option.id && entry.label == option.label;
        }) == 1, "each built-in and learned policy is advertised once");
    }
    check(host->selectedPolicy() == "rule" && guest->selectedPolicy() == "rule" &&
          !guest->selectPolicy("missing"), "both sides default to Rule");
    for (const auto speed : {MatchSpeed::Slow, MatchSpeed::Fast, MatchSpeed::Normal}) {
        check(!guest->setSpeed(speed) && host->setSpeed(speed), "only host can change speed");
        waitFor(*host, *guest, [&] { return guest->speed() == speed; }, "guest sees match speed");
    }

    const int a = ramId(host->snapshot(), Team::A);
    const int b = ramId(guest->snapshot(), Team::B);
    check(!host->takeControl(b) && !guest->takeControl(a), "enemy units stay read-only");
    check(host->takeControl(a) && guest->takeControl(b), "each player selects their starting ram");
    waitFor(*host, *guest, [&] { return guest->controlledId() == b; }, "host confirms guest control");
    check(guest->submit({b, {}, Action::ToggleRam}), "guest sends pursuit command");
    waitFor(*host, *guest, [&] { return guest->ramEngaged(); }, "guest sees host's pursuit state");
    check(host->controlledId() == a, "guest commands preserve host control");
    guest->releaseControl();
    const int tick = guest->snapshot().tick;
    waitFor(*host, *guest, [&] {
        return guest->controlledId() == 0 && guest->snapshot().tick > tick;
    }, "guest release and subsequent host tick reach the guest");

    check(host->selectPolicy("random") && guest->selectPolicy(CollaborativePolicyId),
          "players choose their own policy");
    waitFor(*host, *guest, [&] {
        return guest->selectedPolicy() == CollaborativePolicyId && guest->teamCommandStatus();
    }, "guest sees its collaborative policy from the host");
    check(host->selectedPolicy() == "random" && !host->teamCommandStatus(),
          "guest policy change leaves host policy alone");
    check(guest->submitTeamDirective(TeamOrder::SwarmAttack), "guest sends a swarm order");
    const auto waitForDirective = [&](bool expected) {
        std::optional<bool> result;
        waitFor(*host, *guest, [&] {
            result = guest->takeDirectiveResult();
            return result.has_value();
        }, "host acknowledges the guest directive");
        check(*result == expected, "directive acknowledgment reports acceptance");
    };
    waitForDirective(true);
    check(guest->teamCommandStatus()->awaiting == OrderSelection::EnemyTarget,
          "guest sees the host waiting for a target");
    check(guest->submitTeamDirective(EnemySelection{EnemyBaseTargetId}), "guest selects the enemy base");
    waitForDirective(true);
    check(guest->teamCommandStatus()->target == EnemyBaseTargetId &&
          guest->teamCommandStatus()->awaiting == OrderSelection::None,
          "base target and selection state are synchronized");
    check(guest->submitTeamDirective(EnemySelection{b}), "guest queues a selection for validation");
    waitForDirective(false);
    check(guest->teamCommandStatus()->target == EnemyBaseTargetId,
          "rejected selection preserves the previous target");
    check(guest->submitTeamDirective(TeamOrder::Rally), "guest sends a rally order");
    waitForDirective(true);
    check(!guest->submitTeamDirective(CommandArea{{-1,0},{W-1,H-1}}),
          "guest keeps coordinates outside the wire bounds local");
    const CommandArea area{{0,0},{W-1,H-1}};
    check(guest->submitTeamDirective(area), "guest sends a rally rectangle");
    waitForDirective(true);
    const auto rally = guest->teamCommandStatus();
    check(rally && rally->area && rally->area->first == area.first && rally->area->last == area.last,
          "guest sees the accepted rally rectangle");
    check(host->selectPolicy(CollaborativePolicyId) && host->controlledId() == 0 &&
          host->submitTeamDirective(TeamOrder::DefendBase), "host commands its own side");
    check(guest->selectPolicy("random"), "guest switches out of collaborative policy");
    waitFor(*host, *guest, [&] { return guest->selectedPolicy() == "random" && !guest->teamCommandStatus(); },
            "guest leaves collaborative policy");
    check(host->teamCommandStatus()->order == TeamOrder::DefendBase, "host order remains active");

    check(guest->selectPolicy("mappo"), "guest selects MAPPO by catalog index");
    waitFor(*host, *guest, [&] { return guest->selectedPolicy() == "mappo"; },
            "host confirms the guest MAPPO selection");
    check(host->selectedPolicy() == CollaborativePolicyId && host->teamCommandStatus() &&
          host->teamCommandStatus()->order == TeamOrder::DefendBase,
          "guest MAPPO selection preserves the host's collaborative order");
    check(host->selectPolicy("ippo") && !host->teamCommandStatus(), "host switches to IPPO");
    const int neuralTick = guest->snapshot().tick;
    waitFor(*host, *guest, [&] { return guest->snapshot().tick > neuralTick; },
            "a tick with both learned policies reaches the guest");
    check(host->selectedPolicy() == "ippo" && guest->selectedPolicy() == "mappo" &&
          !guest->teamCommandStatus() && host->speed() == MatchSpeed::Normal &&
          guest->speed() == host->speed(), "learned policies preserve per-side choices and room speed");

    host.reset();
    const auto deadline = std::chrono::steady_clock::now() + 5s;
    while (guest->status().phase != MatchPhase::Closed && std::chrono::steady_clock::now() < deadline) {
        guest->poll();
        std::this_thread::sleep_for(2ms);
    }
    check(guest->status().phase == MatchPhase::Closed, "guest sees the host disconnect");
}
