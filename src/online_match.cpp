#include "skygrid/online_match.hpp"
#include "online_protocol.hpp"
#include "online_transport.hpp"
#include <algorithm>
#include <chrono>
#include <deque>
#include <utility>

namespace sky {
namespace {
using net::Fields;
using Clock = std::chrono::steady_clock;
using Time = Clock::time_point;
using namespace std::chrono_literals;
constexpr auto HandshakeTimeout = 5s;
constexpr auto HeartbeatInterval = 2s;
constexpr auto PeerTimeout = 10s;

class OnlineMatch : public IOnlineMatch {
protected:
    net::Channel peer_;
    MatchStatus status_;
    Time lastHeard_{}, lastSent_{};

    void close(const char* message) {
        peer_.close();
        status_.phase = MatchPhase::Closed;
        status_.message = message;
    }
    bool playing() const { return status_.phase == MatchPhase::Playing; }
    bool send(const std::string& message) {
        if (!peer_.queue(message)) {
            close("Connection too slow.");
            return false;
        }
        lastSent_ = Clock::now();
        return true;
    }
    void finishPoll() {
        if (playing() && Clock::now() - lastSent_ >= HeartbeatInterval && !send(net::Ping))
            return;
        if (!peer_.flush()) close("Opponent disconnected.");
    }

public:
    const MatchStatus& status() const override { return status_; }
};

class HostMatch final : public OnlineMatch {
    std::unique_ptr<ITeamSimulation> simulation_;
    unsigned seed_;
    net::Socket listener_;
    Time handshakeDeadline_{}, nextTick_{};
    MatchSpeed speed_ = MatchSpeed::Normal;
    std::vector<PolicyOption> policies_;
    bool settingsChanged_ = false;

    auto tickInterval() const { return TickIntervals[static_cast<size_t>(speed_)]; }
    int guestPolicyIndex() const {
        const auto selected = simulation_->selectedPolicy(Team::B);
        const auto option = std::find_if(policies_.begin(), policies_.end(),
            [&](const PolicyOption& policy) { return policy.id == selected; });
        return option == policies_.end() ? -1 : static_cast<int>(option - policies_.begin());
    }

    void dropPeer(const char* message) {
        if (playing()) {
            close(message);
        } else {
            peer_.close();
            status_.message = "Waiting for a player to join.";
        }
    }
    bool applyGuestInput(const std::string& message, bool& update, std::vector<bool>& directiveResults) {
        const char type = net::messageType(message);
        Fields in(message);
        if (type == 'P') return message == net::Ping;
        if (type == 'R' && message == "R") {
            simulation_->releaseControlFor(Team::B);
            update = true;
            return true;
        }
        if (type == 'T') {
            const int id = in.integer(1);
            if (!in.done()) return false;
            update |= simulation_->takeControlFor(Team::B, id);
            return true;
        }
        if (type == 'C') {
            const Command command{in.integer(1), {in.integer(-1, 1), in.integer(-1, 1)},
                static_cast<Action>(in.integer(0, static_cast<int>(Action::ToggleRam)))};
            if (!in.done()) return false;
            if (simulation_->control(Team::B).id == command.id)
                update |= simulation_->submitFor(Team::B, command);
            return true;
        }
        if (type == 'K') {
            const int index = in.integer(0, static_cast<int>(policies_.size()) - 1);
            if (!in.done()) return false;
            const auto& id = policies_[index].id;
            if (snapshot().outcome == Outcome::Running && simulation_->selectedPolicy(Team::B) != id)
                update |= simulation_->selectPolicy(Team::B, id);
            return true;
        }
        if (type == 'O') {
            const auto directive = net::decodeDirective(in);
            if (!directive) return false;
            const bool accepted = simulation_->submitTeamDirective(Team::B, *directive);
            directiveResults.push_back(accepted);
            update |= accepted;
            return true;
        }
        return false;
    }

public:
    HostMatch(std::unique_ptr<ITeamSimulation> simulation, unsigned seed)
        : simulation_(std::move(simulation)), seed_(seed) {
        if (!simulation_) {
            close("Could not create the game.");
            return;
        }
        policies_ = simulation_->availablePolicies();
        unsigned port = DefaultMatchPort;
        listener_ = net::listen(port);
        if (!listener_) {
            port = 0;
            listener_ = net::listen(port);
        }
        if (!listener_) {
            close("Could not open a room on this computer.");
            return;
        }
        status_ = {MatchPhase::Waiting, "Waiting for a player to join.", net::localAddresses(port)};
    }

    void poll() override {
        if (status_.phase == MatchPhase::Closed) return;
        const Time now = Clock::now();
        if (!peer_) {
            bool failed = false;
            auto guest = net::accept(listener_, failed);
            if (failed) {
                listener_.close();
                close("Could not accept connections.");
            }
            if (!guest) return;
            peer_.open(std::move(guest));
            handshakeDeadline_ = now + HandshakeTimeout;
            status_.message = "Checking the connection...";
        }
        if (!playing() && now >= handshakeDeadline_) {
            dropPeer("Connection timed out.");
            return;
        }
        std::vector<std::string> messages;
        if (!peer_.receive(messages)) {
            dropPeer("Opponent disconnected.");
            return;
        }
        bool update = settingsChanged_;
        settingsChanged_ = false;
        std::vector<bool> directiveResults;
        for (const auto& message : messages) {
            if (!playing()) {
                if (message != net::Hello) {
                    dropPeer("Incompatible game version.");
                    return;
                }
                listener_.close();
                status_.phase = MatchPhase::Playing;
                status_.message.clear();
                nextTick_ = now + tickInterval();
                if (!send(net::encodeSetup(*simulation_, seed_, policies_))) return;
                update = true;
            } else if (!applyGuestInput(message, update, directiveResults)) {
                close("Received an invalid game message.");
                return;
            }
            lastHeard_ = now;
        }
        if (!playing()) return;
        if (now - lastHeard_ >= PeerTimeout) {
            close("Connection timed out.");
            return;
        }
        if (now >= nextTick_ && snapshot().outcome == Outcome::Running) {
            simulation_->step();
            nextTick_ += tickInterval();
            if (nextTick_ <= now) nextTick_ = now + tickInterval();
            update = true;
        }
        if (update && !send(net::encodeFrame(*simulation_, Team::B, speed_, guestPolicyIndex()))) return;
        for (bool accepted : directiveResults)
            if (!send(accepted ? "D 1" : "D 0")) return;
        finishPoll();
    }

    Team localTeam() const override { return Team::A; }
    unsigned seed() const override { return seed_; }
    const Snapshot& snapshot() const override { return simulation_->snapshot(); }
    bool passable(Pos cell) const override { return simulation_->passable(cell); }
    int maxUnitHp(Kind kind) const override { return simulation_->maxUnitHp(kind); }
    const std::vector<Event>& latestEvents() const override { return simulation_->latestEvents(); }
    const std::vector<Event>& eventHistory() const override { return simulation_->eventHistory(); }
    int controlledId() const override { return simulation_->controlledId(); }
    bool ramEngaged() const override { return simulation_->ramEngaged(); }
    std::optional<Pos> ramTarget() const override { return simulation_->ramTarget(); }
    bool takeControl(int id) override { return playing() && simulation_->takeControl(id); }
    void releaseControl() override { if (playing()) simulation_->releaseControl(); }
    bool submit(Command command) override { return playing() && simulation_->submit(command); }
    MatchSpeed speed() const override { return speed_; }
    bool setSpeed(MatchSpeed speed) override {
        if (!playing() || snapshot().outcome != Outcome::Running ||
            static_cast<size_t>(speed) >= TickIntervals.size()) return false;
        if (speed_ != speed) {
            speed_ = speed;
            nextTick_ = Clock::now() + tickInterval();
            settingsChanged_ = true;
        }
        return true;
    }
    std::vector<PolicyOption> availablePolicies() const override { return policies_; }
    std::string selectedPolicy() const override { return simulation_->selectedPolicy(Team::A); }
    bool selectPolicy(const std::string& id) override {
        return playing() && snapshot().outcome == Outcome::Running &&
               simulation_->selectPolicy(Team::A, id);
    }
    std::optional<TeamCommandStatus> teamCommandStatus() const override {
        return simulation_->teamCommandStatus(Team::A);
    }
    bool submitTeamDirective(const TeamDirective& directive) override {
        return playing() && simulation_->submitTeamDirective(Team::A, directive);
    }
};

class GuestMatch final : public OnlineMatch {
    net::ConnectResult connection_ = net::ConnectResult::Failed;
    const Time handshakeDeadline_ = Clock::now() + HandshakeTimeout;
    bool helloSent_ = false, hasSetup_ = false;
    net::BoardInfo board_;
    net::MatchFrame frame_;
    std::deque<bool> directiveResults_;
    int requestedId_ = 0;

    const Drone* ownedUnit(int id) const {
        const auto& units = snapshot().units;
        const auto found = std::find_if(units.begin(), units.end(), [&](const Drone& unit) {
            return unit.id == id && unit.team == Team::B;
        });
        return found == units.end() ? nullptr : &*found;
    }
    bool receiveMessage(const std::string& message) {
        const char type = net::messageType(message);
        if (!hasSetup_) {
            if (type != 'S' || !net::decodeSetup(Fields(message), board_)) return false;
            hasSetup_ = true;
            return true;
        }
        if (playing() && message == net::Ping) return true;
        if (playing() && type == 'D') {
            Fields in(message);
            const bool accepted = in.integer(0, 1) != 0;
            if (!in.done()) return false;
            directiveResults_.push_back(accepted);
            return true;
        }
        if (type != 'F') return false;
        net::MatchFrame next;
        if (!net::decodeFrame(Fields(message), next, static_cast<int>(board_.policies.size())) ||
            next.state.tick < frame_.state.tick) return false;
        frame_ = std::move(next);
        if (snapshot().outcome != Outcome::Running || frame_.commandStatus || !ownedUnit(requestedId_))
            requestedId_ = 0;
        status_.phase = MatchPhase::Playing;
        status_.message.clear();
        return true;
    }

public:
    explicit GuestMatch(const std::string& address) {
        sockaddr_in endpoint{};
        if (!net::parseAddress(address, DefaultMatchPort, endpoint)) {
            close("Enter a valid IPv4 address and port.");
            return;
        }
        auto socket = net::connect(endpoint, connection_);
        if (!socket) {
            close("Could not connect to the room.");
            return;
        }
        peer_.open(std::move(socket));
        status_.message = "Connecting to " + address + "...";
    }

    void poll() override {
        if (status_.phase == MatchPhase::Closed) return;
        const Time now = Clock::now();
        if (!playing() && now >= handshakeDeadline_) {
            close("Connection timed out. Check the room address.");
            return;
        }
        if (connection_ == net::ConnectResult::Pending) {
            connection_ = net::connectionResult(peer_.socket());
            if (connection_ == net::ConnectResult::Pending) return;
            if (connection_ == net::ConnectResult::Failed) {
                close("Could not connect to the room.");
                return;
            }
        }
        if (!helloSent_) {
            if (!send(net::Hello)) return;
            helloSent_ = true;
        }
        std::vector<std::string> messages;
        if (!peer_.receive(messages)) {
            close(playing() ? "Host disconnected." : "Room closed or game version differs.");
            return;
        }
        for (const auto& message : messages) {
            if (!receiveMessage(message)) {
                close("Received an invalid game message.");
                return;
            }
            lastHeard_ = now;
        }
        if (playing() && now - lastHeard_ >= PeerTimeout) {
            close("Connection timed out.");
            return;
        }
        finishPoll();
    }

    Team localTeam() const override { return Team::B; }
    unsigned seed() const override { return board_.seed; }
    const Snapshot& snapshot() const override { return frame_.state; }
    bool passable(Pos cell) const override {
        return insideBoard(cell) && board_.terrain[cell.y * W + cell.x];
    }
    int maxUnitHp(Kind kind) const override { return board_.maxHp[static_cast<int>(kind)]; }
    const std::vector<Event>& latestEvents() const override { return frame_.latest; }
    const std::vector<Event>& eventHistory() const override { return frame_.history; }
    int controlledId() const override { return frame_.control.id; }
    bool ramEngaged() const override { return frame_.control.ramEngaged; }
    std::optional<Pos> ramTarget() const override { return frame_.control.ramTarget; }

    bool takeControl(int id) override {
        if (!playing() || snapshot().outcome != Outcome::Running || frame_.commandStatus || !ownedUnit(id))
            return false;
        if (!send("T " + std::to_string(id))) return false;
        requestedId_ = id;
        return true;
    }
    void releaseControl() override {
        if (playing() && requestedId_ != 0) send("R");
        requestedId_ = 0;
    }
    bool submit(Command command) override {
        if (!playing() || snapshot().outcome != Outcome::Running || command.id != requestedId_)
            return false;
        const auto* unit = ownedUnit(command.id);
        if (!unit) return false;
        const auto [x, y] = command.delta;
        const bool idle = command.delta == Pos{};
        const bool cardinal = (x == 0 && (y == -1 || y == 1)) || (y == 0 && (x == -1 || x == 1));
        switch (command.action) {
        case Action::Move: if (!idle && !cardinal) return false; break;
        case Action::Fire: if (unit->kind != Kind::Laser || !cardinal) return false; break;
        case Action::DropBomb: if (unit->kind != Kind::Bomber || unit->bombSpent || !idle) return false; break;
        case Action::ToggleRam: if (unit->kind != Kind::Ram || !idle) return false; break;
        default: return false;
        }
        return send("C " + std::to_string(command.id) + " " + std::to_string(x) + " "
                    + std::to_string(y) + " " + std::to_string(static_cast<int>(command.action)));
    }
    MatchSpeed speed() const override { return frame_.speed; }
    std::vector<PolicyOption> availablePolicies() const override { return board_.policies; }
    std::string selectedPolicy() const override {
        return frame_.policyIndex < 0 ? std::string{} : board_.policies[frame_.policyIndex].id;
    }
    bool selectPolicy(const std::string& id) override {
        if (!playing() || snapshot().outcome != Outcome::Running) return false;
        const auto& options = board_.policies;
        const auto option = std::find_if(options.begin(), options.end(),
            [&](const PolicyOption& policy) { return policy.id == id; });
        return option != options.end() && send("K " + std::to_string(option - options.begin()));
    }
    std::optional<TeamCommandStatus> teamCommandStatus() const override { return frame_.commandStatus; }
    bool submitTeamDirective(const TeamDirective& directive) override {
        if (!playing() || snapshot().outcome != Outcome::Running || !frame_.commandStatus)
            return false;
        const auto message = net::encodeDirective(directive);
        return !message.empty() && send(message);
    }
    std::optional<bool> takeDirectiveResult() override {
        if (directiveResults_.empty()) return std::nullopt;
        const bool accepted = directiveResults_.front();
        directiveResults_.pop_front();
        return accepted;
    }
};
}

std::unique_ptr<IOnlineMatch> hostMatch(std::unique_ptr<ITeamSimulation> simulation, unsigned seed) {
    return std::make_unique<HostMatch>(std::move(simulation), seed);
}

std::unique_ptr<IOnlineMatch> joinMatch(const std::string& address) {
    return std::make_unique<GuestMatch>(address);
}
}
