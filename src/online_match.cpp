#include "skygrid/online_match.hpp"
#include "online_protocol.hpp"
#include "online_transport.hpp"
#include <algorithm>
#include <chrono>
#include <utility>

namespace sky {
namespace {
using net::Fields;
using Clock = std::chrono::steady_clock;
using Time = Clock::time_point;
using namespace std::chrono_literals;
constexpr auto TickInterval = 220ms;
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

    void dropPeer(const char* message) {
        if (playing()) {
            close(message);
        } else {
            peer_.close();
            status_.message = "Waiting for a player to join.";
        }
    }
    bool applyGuestInput(const std::string& message, bool& update) {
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
        return false;
    }

public:
    HostMatch(std::unique_ptr<ITeamSimulation> simulation, unsigned seed)
        : simulation_(std::move(simulation)), seed_(seed) {
        if (!simulation_) {
            close("Could not create the game.");
            return;
        }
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
        bool update = false;
        for (const auto& message : messages) {
            if (!playing()) {
                if (message != net::Hello) {
                    dropPeer("Incompatible game version.");
                    return;
                }
                listener_.close();
                status_.phase = MatchPhase::Playing;
                status_.message.clear();
                nextTick_ = now + TickInterval;
                if (!send(net::encodeSetup(*simulation_, seed_))) return;
                update = true;
            } else if (!applyGuestInput(message, update)) {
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
            nextTick_ += TickInterval;
            if (nextTick_ <= now) nextTick_ = now + TickInterval;
            update = true;
        }
        if (update && !send(net::encodeFrame(*simulation_, Team::B))) return;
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
};

class GuestMatch final : public OnlineMatch {
    net::ConnectResult connection_ = net::ConnectResult::Failed;
    const Time handshakeDeadline_ = Clock::now() + HandshakeTimeout;
    bool helloSent_ = false, hasSetup_ = false;
    net::BoardInfo board_;
    net::MatchFrame frame_;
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
        if (type != 'F') return false;
        net::MatchFrame next;
        if (!net::decodeFrame(Fields(message), next) || next.state.tick < frame_.state.tick) return false;
        frame_ = std::move(next);
        if (snapshot().outcome != Outcome::Running || !ownedUnit(requestedId_)) requestedId_ = 0;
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
        if (!playing() || snapshot().outcome != Outcome::Running || !ownedUnit(id)) return false;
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
};
}

std::unique_ptr<IOnlineMatch> hostMatch(std::unique_ptr<ITeamSimulation> simulation, unsigned seed) {
    return std::make_unique<HostMatch>(std::move(simulation), seed);
}

std::unique_ptr<IOnlineMatch> joinMatch(const std::string& address) {
    return std::make_unique<GuestMatch>(address);
}
}
