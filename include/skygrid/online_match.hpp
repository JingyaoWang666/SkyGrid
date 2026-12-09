#pragma once
#include "skygrid/map_catalog.hpp"
#include "skygrid/simulation.hpp"
#include <functional>
#include <memory>
#include <string>

namespace sky {
enum class MatchPhase { Waiting, Connecting, Playing, Closed };

struct MatchStatus {
    MatchPhase phase = MatchPhase::Connecting;
    std::string message;
    std::vector<std::string> addresses;
};

// A GUI or a headless caller polls the match and uses the local player's view.
// As with ISimulation, all calls on an instance are serialized by its caller.
class IOnlineMatch : public IPlayerSimulation {
public:
    virtual void poll() = 0;
    virtual const MatchStatus& status() const = 0;
    virtual Team localTeam() const = 0;
    virtual unsigned seed() const = 0;
    virtual MatchSpeed speed() const { return MatchSpeed::Normal; }
    virtual bool setSpeed(MatchSpeed) { return false; }
    virtual std::vector<PolicyOption> availablePolicies() const { return {}; }
    virtual std::string selectedPolicy() const { return {}; }
    virtual bool selectPolicy(const std::string&) { return false; }
    virtual std::optional<TeamCommandStatus> teamCommandStatus() const { return std::nullopt; }
    virtual bool submitTeamDirective(const TeamDirective&) { return false; }
    // A remote directive is queued locally, then accepted or rejected by the host.
    virtual std::optional<bool> takeDirectiveResult() { return std::nullopt; }
};

// The GUI receives these callbacks from the executable, so it can also use
// a mock match or be built on its own without any socket dependencies.
struct OnlineMatchFactory {
    std::function<std::unique_ptr<IOnlineMatch>(unsigned, const MapTerrain&)> host;
    std::function<std::unique_ptr<IOnlineMatch>(const std::string&)> join;
};

inline constexpr unsigned DefaultMatchPort = 47624;

std::unique_ptr<IOnlineMatch> hostMatch(std::unique_ptr<ITeamSimulation> simulation, unsigned seed);
std::unique_ptr<IOnlineMatch> joinMatch(const std::string& address);
}
