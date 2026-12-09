#include "online_protocol.hpp"
#include <locale>
#include <sstream>
#include <utility>

namespace sky::net {
namespace {
constexpr int MaxWireHp = 65535;
constexpr int MaxPolicies = 64;
constexpr size_t MaxPolicyText = 128;

template<class... T>
void write(std::ostream& out, T... values) {
    ((out << ' ' << values), ...);
}

void writeEvents(std::ostream& out, const std::vector<Event>& events) {
    write(out, events.size());
    for (const auto& event : events) {
        write(out, event.tick, static_cast<int>(event.type), static_cast<int>(event.team),
              event.sender, event.subject, event.pos.x, event.pos.y,
              event.origin.x, event.origin.y, event.blastRadius);
    }
}

void readEvents(Fields& in, int tick, std::vector<Event>& events) {
    const int count = in.integer(0, EventHistoryLimit);
    events.reserve(count);
    for (int i = 0; i < count; ++i) {
        events.push_back({in.integer(0, tick),
            static_cast<EventType>(in.integer(0, static_cast<int>(EventType::Removed))),
            static_cast<Team>(in.integer(0, 1)), in.integer(), in.integer(),
            in.cell(), in.cell(), in.integer(0, W)});
    }
}

std::string hexText(const std::string& value) {
    constexpr char digits[] = "0123456789abcdef";
    std::string encoded;
    for (unsigned char byte : value) {
        encoded += digits[byte >> 4];
        encoded += digits[byte & 15];
    }
    return encoded.empty() ? "-" : encoded;
}

int hexDigit(char value) {
    if (value >= '0' && value <= '9') return value - '0';
    if (value >= 'a' && value <= 'f') return value - 'a' + 10;
    return -1;
}
}

std::string_view Fields::next() {
    if (!valid_ || remaining_.empty()) {
        valid_ = false;
        return {};
    }
    const auto token = remaining_.substr(0, remaining_.find(' '));
    remaining_ = token.size() == remaining_.size()
        ? std::string_view{} : remaining_.substr(token.size() + 1);
    valid_ = !token.empty();
    return token;
}

std::string Fields::text() {
    const auto token = next();
    if (token == "-") return {};
    if (token.size() % 2 != 0 || token.size() > 2 * MaxPolicyText) {
        valid_ = false;
        return {};
    }
    std::string decoded;
    for (size_t i = 0; i < token.size(); i += 2) {
        const int high = hexDigit(token[i]), low = hexDigit(token[i + 1]);
        if (high < 0 || low < 0) {
            valid_ = false;
            return {};
        }
        decoded += static_cast<char>(16 * high + low);
    }
    return decoded;
}

char messageType(std::string_view message) {
    if (message.empty() || (message.size() > 1 && message[1] != ' ')) return 0;
    return message.front();
}

std::string encodeSetup(const IPlayerSimulation& simulation, unsigned seed,
                        const std::vector<PolicyOption>& policies) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << 'S';
    write(out, seed);
    for (Kind kind : {Kind::Ram, Kind::Laser, Kind::Bomber}) write(out, simulation.maxUnitHp(kind));
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            write(out, simulation.passable({x, y}));
    write(out, policies.size());
    for (const auto& policy : policies) write(out, hexText(policy.id), hexText(policy.label));
    return out.str();
}

bool decodeSetup(Fields in, BoardInfo& board) {
    board.seed = in.number(0u, std::numeric_limits<unsigned>::max());
    for (auto& hp : board.maxHp) hp = in.integer(1, MaxWireHp);
    for (auto& passable : board.terrain) passable = in.integer(0, 1) != 0;
    const int count = in.integer(0, MaxPolicies);
    for (int i = 0; i < count; ++i) {
        PolicyOption option{in.text(), in.text()};
        if (option.id.empty()) return false;
        board.policies.push_back(std::move(option));
    }
    return in.done();
}

std::string encodeFrame(const ITeamSimulation& simulation, Team team, MatchSpeed speed, int policyIndex) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << 'F';
    const auto& state = simulation.snapshot();
    const auto control = simulation.control(team);
    write(out, state.tick, static_cast<int>(state.outcome), control.id, control.ramEngaged,
          control.ramTarget.has_value());
    if (control.ramTarget) write(out, control.ramTarget->x, control.ramTarget->y);
    for (const auto& base : state.bases) write(out, base.pos.x, base.pos.y, base.hp);
    write(out, state.units.size());
    for (const auto& unit : state.units) {
        write(out, unit.id, static_cast<int>(unit.team), static_cast<int>(unit.kind),
              unit.pos.x, unit.pos.y, unit.hp, unit.bombSpent);
    }
    writeEvents(out, simulation.latestEvents());
    writeEvents(out, simulation.eventHistory());
    const auto status = simulation.teamCommandStatus(team);
    write(out, static_cast<int>(speed), policyIndex, status.has_value());
    if (status) {
        write(out, static_cast<int>(status->order), static_cast<int>(status->awaiting),
              status->target.value_or(-1), status->area.has_value());
        if (status->area)
            write(out, status->area->first.x, status->area->first.y,
                  status->area->last.x, status->area->last.y);
    }
    return out.str();
}

bool decodeFrame(Fields in, MatchFrame& frame, int policyCount) {
    auto& state = frame.state;
    state.tick = in.integer();
    state.outcome = static_cast<Outcome>(in.integer(0, static_cast<int>(Outcome::Draw)));
    frame.control.id = in.integer();
    frame.control.ramEngaged = in.integer(0, 1) != 0;
    if (in.integer(0, 1)) frame.control.ramTarget = in.cell();
    state.bases[0] = {Team::A, in.cell(), in.integer(0, Base::MaxHp)};
    state.bases[1] = {Team::B, in.cell(), in.integer(0, Base::MaxHp)};
    const int count = in.integer(0, W * H);
    state.units.reserve(count);
    for (int i = 0; i < count; ++i) {
        state.units.push_back({in.integer(1), static_cast<Team>(in.integer(0, 1)),
            static_cast<Kind>(in.integer(0, 2)), in.cell(), in.integer(1, MaxWireHp),
            in.integer(0, 1) != 0});
    }
    readEvents(in, state.tick, frame.latest);
    readEvents(in, state.tick, frame.history);
    frame.speed = static_cast<MatchSpeed>(in.integer(0, static_cast<int>(TickIntervals.size()) - 1));
    frame.policyIndex = in.integer(-1, policyCount - 1);
    if (in.integer(0, 1)) {
        TeamCommandStatus status;
        status.order = static_cast<TeamOrder>(in.integer(0, static_cast<int>(TeamOrder::Hold)));
        status.awaiting = static_cast<OrderSelection>(in.integer(0, static_cast<int>(OrderSelection::Area)));
        const int target = in.integer(-1);
        if (target >= 0) status.target = target;
        if (in.integer(0, 1)) {
            const CommandArea area{in.cell(), in.cell()};
            if (area.first.x > area.last.x || area.first.y > area.last.y) return false;
            status.area = area;
        }
        frame.commandStatus = status;
    }
    return in.done();
}

std::string encodeDirective(const TeamDirective& directive) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << 'O';
    if (const auto* order = std::get_if<TeamOrder>(&directive)) {
        const auto index = static_cast<int>(*order);
        if (index < 0 || index > static_cast<int>(TeamOrder::Hold)) return {};
        write(out, 0, index);
    } else if (const auto* target = std::get_if<EnemySelection>(&directive)) {
        if (target->id < EnemyBaseTargetId) return {};
        write(out, 1, target->id);
    } else {
        const auto& area = std::get<CommandArea>(directive);
        if (!insideBoard(area.first) || !insideBoard(area.last)) return {};
        write(out, 2, area.first.x, area.first.y, area.last.x, area.last.y);
    }
    return out.str();
}

std::optional<TeamDirective> decodeDirective(Fields in) {
    TeamDirective directive;
    switch (in.integer(0, 2)) {
    case 0:
        directive = static_cast<TeamOrder>(in.integer(0, static_cast<int>(TeamOrder::Hold)));
        break;
    case 1:
        directive = EnemySelection{in.integer(EnemyBaseTargetId)};
        break;
    case 2:
        directive = CommandArea{in.cell(), in.cell()};
        break;
    }
    if (!in.done()) return std::nullopt;
    return directive;
}
}
