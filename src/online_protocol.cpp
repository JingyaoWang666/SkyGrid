#include "online_protocol.hpp"
#include <locale>
#include <sstream>

namespace sky::net {
namespace {
constexpr int MaxWireHp = 65535;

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
}

char messageType(std::string_view message) {
    if (message.empty() || (message.size() > 1 && message[1] != ' ')) return 0;
    return message.front();
}

std::string encodeSetup(const IPlayerSimulation& simulation, unsigned seed) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << 'S';
    write(out, seed);
    for (Kind kind : {Kind::Ram, Kind::Laser, Kind::Bomber}) write(out, simulation.maxUnitHp(kind));
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            write(out, simulation.passable({x, y}));
    return out.str();
}

bool decodeSetup(Fields in, BoardInfo& board) {
    board.seed = in.number(0u, std::numeric_limits<unsigned>::max());
    for (auto& hp : board.maxHp) hp = in.integer(1, MaxWireHp);
    for (auto& passable : board.terrain) passable = in.integer(0, 1) != 0;
    return in.done();
}

std::string encodeFrame(const ITeamSimulation& simulation, Team team) {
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
    return out.str();
}

bool decodeFrame(Fields in, MatchFrame& frame) {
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
    return in.done();
}
}
