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

    host.reset();
    const auto deadline = std::chrono::steady_clock::now() + 5s;
    while (guest->status().phase != MatchPhase::Closed && std::chrono::steady_clock::now() < deadline) {
        guest->poll();
        std::this_thread::sleep_for(2ms);
    }
    check(guest->status().phase == MatchPhase::Closed, "guest sees the host disconnect");
}
