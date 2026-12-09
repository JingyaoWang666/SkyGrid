#pragma once
#include "skygrid/simulation.hpp"
#include <charconv>
#include <limits>
#include <string>
#include <string_view>

namespace sky::net {
inline constexpr char Hello[] = "H 1"; // Protocol version.
inline constexpr char Ping[] = "P";

char messageType(std::string_view message);

class Fields {
    std::string_view remaining_;
    bool valid_ = true;
public:
    // The caller has already checked the type and its separator.
    explicit Fields(std::string_view message) {
        if (message.size() > 1) remaining_ = message.substr(2);
    }

    template<class T>
    T number(T min, T max) {
        T value{};
        if (!valid_ || remaining_.empty()) {
            valid_ = false;
            return value;
        }
        const auto token = remaining_.substr(0, remaining_.find(' '));
        const auto end = token.data() + token.size();
        const auto parsed = std::from_chars(token.data(), end, value);
        valid_ = parsed.ec == std::errc{} && parsed.ptr == end && value >= min && value <= max;
        remaining_ = token.size() == remaining_.size()
            ? std::string_view{} : remaining_.substr(token.size() + 1);
        return valid_ ? value : T{};
    }

    int integer(int min = 0, int max = std::numeric_limits<int>::max()) {
        return number(min, max);
    }
    Pos cell() { return {integer(0, W - 1), integer(0, H - 1)}; }
    bool done() const { return valid_ && remaining_.empty(); }
};

struct BoardInfo {
    unsigned seed = 0;
    std::array<bool, W * H> terrain{};
    std::array<int, 3> maxHp{1, 1, 1};
};

struct MatchFrame {
    Snapshot state{};
    PlayerControl control;
    std::vector<Event> latest, history;
};

std::string encodeSetup(const IPlayerSimulation& simulation, unsigned seed);
bool decodeSetup(Fields fields, BoardInfo& board);
std::string encodeFrame(const ITeamSimulation& simulation, Team team);
bool decodeFrame(Fields fields, MatchFrame& frame);
}
