#pragma once
#include "skygrid/simulation.hpp"
#include <charconv>
#include <limits>
#include <string>
#include <string_view>

namespace sky::net {
inline constexpr char Hello[] = "H 2"; // Protocol version.
inline constexpr char Ping[] = "P";

char messageType(std::string_view message);

class Fields {
    std::string_view remaining_;
    bool valid_ = true;
    std::string_view next();
public:
    // The caller has already checked the type and its separator.
    explicit Fields(std::string_view message) {
        if (message.size() > 1) remaining_ = message.substr(2);
    }

    template<class T>
    T number(T min, T max) {
        T value{};
        const auto token = next();
        if (token.empty()) return value;
        const auto end = token.data() + token.size();
        const auto parsed = std::from_chars(token.data(), end, value);
        valid_ = parsed.ec == std::errc{} && parsed.ptr == end && value >= min && value <= max;
        return valid_ ? value : T{};
    }

    int integer(int min = 0, int max = std::numeric_limits<int>::max()) {
        return number(min, max);
    }
    Pos cell() { return {integer(0, W - 1), integer(0, H - 1)}; }
    std::string text();
    bool done() const { return valid_ && remaining_.empty(); }
};

struct BoardInfo {
    unsigned seed = 0;
    std::array<bool, W * H> terrain{};
    std::array<int, 3> maxHp{1, 1, 1};
    std::vector<PolicyOption> policies;
};

struct MatchFrame {
    Snapshot state{};
    PlayerControl control;
    std::vector<Event> latest, history;
    MatchSpeed speed = MatchSpeed::Normal;
    int policyIndex = -1;
    std::optional<TeamCommandStatus> commandStatus;
};

std::string encodeSetup(const IPlayerSimulation& simulation, unsigned seed,
                        const std::vector<PolicyOption>& policies);
bool decodeSetup(Fields fields, BoardInfo& board);
std::string encodeFrame(const ITeamSimulation& simulation, Team team, MatchSpeed speed, int policyIndex);
bool decodeFrame(Fields fields, MatchFrame& frame, int policyCount);
std::string encodeDirective(const TeamDirective& directive);
std::optional<TeamDirective> decodeDirective(Fields fields);
}
