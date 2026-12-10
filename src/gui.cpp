#include "skygrid/gui.hpp"
#include "skygrid/online_match.hpp"
#include "skygrid/simulation.hpp"
#include "map_font_data.hpp"
#include "raylib.h"
#include "sound_effects.hpp"
#include "voice_commands.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <initializer_list>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace sky;

// ---------------------------------------------------------------------------
// Palette. Light, warm paper for the interface; a deep field for the arena.
// ---------------------------------------------------------------------------
constexpr Color Paper{242,241,235,255};
constexpr Color PaperDeep{233,235,228,255};
constexpr Color Surface{251,251,247,255};
constexpr Color Border{211,217,208,255};
constexpr Color Hairline{226,230,222,255};
constexpr Color Ink{20,29,27,255};
constexpr Color Secondary{82,98,91,255};
constexpr Color Muted{126,139,132,255};
constexpr Color Lime{200,238,112,255};
constexpr Color LimeDeep{76,109,30,255};
constexpr Color Field{16,26,25,255};
constexpr Color FieldText{148,170,162,255};
constexpr Color Mist{234,240,235,255};
constexpr Color Cyan{108,226,216,255};
constexpr Color Coral{255,150,120,255};
constexpr Color Gold{244,198,105,255};
constexpr Color CyanDark{21,111,102,255};
constexpr Color CoralDark{160,69,51,255};
constexpr Color BrandGreen{38,88,76,255};

float tickSeconds(int speed) {
    return std::chrono::duration<float>(TickIntervals[speed]).count();
}

constexpr char CollaborativeLabel[] = u8"人机协同指挥";

// A single responsive type scale. Everything grows a little on larger windows,
// but never shrinks below the 1440x900 baseline.
constexpr float BrandSize = 46.f;
constexpr float SectionSize = 26.f;
constexpr float MetricSize = 30.f;
constexpr float BodySize = 19.f;
constexpr float SmallSize = 17.f;

float ui = 1.f;

// Two rasterization sizes per face: a large atlas for headings and a small one
// for labels. Drawing 12 px text from an 84 px atlas blurs the strokes away, so
// small copy gets its own texture instead.
Font regular{}, bold{}, mono{}, regularSmall{}, boldSmall{}, monoSmall{};
Font mapFace{};
std::vector<Font> ownedFonts;
constexpr char InDevelopment[] = u8"正在开发...";

// ---------------------------------------------------------------------------
// Type
// ---------------------------------------------------------------------------
Font loadFace(std::initializer_list<const char*> paths, int size) {
    for (const char* path : paths) {
        if (!FileExists(path)) continue;
        Font loaded = LoadFontEx(path, size, nullptr, 0);
        if (loaded.texture.id == 0) continue;
        SetTextureFilter(loaded.texture, TEXTURE_FILTER_BILINEAR);
        ownedFonts.push_back(loaded);
        return loaded;
    }
    return GetFontDefault();
}

void loadFonts() {
    const std::initializer_list<const char*> sans{
        "C:/Windows/Fonts/segoeui.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf"};
    const std::initializer_list<const char*> sansBold{
        "C:/Windows/Fonts/segoeuib.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf"};
    const std::initializer_list<const char*> monoPaths{
        "C:/Windows/Fonts/consola.ttf",
        "C:/Windows/Fonts/cascadiamono.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/System/Library/Fonts/Supplemental/Menlo.ttf"};

    regular = loadFace(sans, 64);
    bold = loadFace(sansBold, 64);
    mono = loadFace(monoPaths, 56);
    regularSmall = loadFace(sans, 32);
    boldSmall = loadFace(sansBold, 32);
    monoSmall = loadFace(monoPaths, 30);
}

void loadMapFont(const std::vector<MapDefinition>& maps) {
    std::string titles = InDevelopment;
    titles += " AB";
    titles += CollaborativeLabel;
    for (const auto& order : MacroOrders) titles += order.label;
    for (const auto& map : maps) titles += map.name;
    std::vector<int> glyphs;
    for (const char* next = titles.c_str(); *next;) {
        int length = 0;
        const int point = GetCodepointNext(next, &length);
        if (std::find(glyphs.begin(), glyphs.end(), point) == glyphs.end())
            glyphs.push_back(point);
        next += length;
    }
    mapFace = LoadFontFromMemory(".ttf", MapFontData, static_cast<int>(sizeof(MapFontData)), 40,
                                 glyphs.data(), static_cast<int>(glyphs.size()));
    if (mapFace.texture.id && mapFace.texture.id != GetFontDefault().texture.id) {
        SetTextureFilter(mapFace.texture, TEXTURE_FILTER_BILINEAR);
        ownedFonts.push_back(mapFace);
    }
}

Font& face(bool strong, float size) {
    if (size < 22.f) return strong ? boldSmall : regularSmall;
    return strong ? bold : regular;
}

Font& monoFace(float size) { return size < 22.f ? monoSmall : mono; }

void label(const std::string& text, float x, float y, float size, Color color = Ink,
           bool strong = false, float track = .015f) {
    DrawTextEx(face(strong, size), text.c_str(), Vector2{x, y}, size, size * track, color);
}

float textWidth(const std::string& text, float size, bool strong = false, float track = .015f) {
    return MeasureTextEx(face(strong, size), text.c_str(), size, size * track).x;
}

void right(const std::string& text, float x, float y, float size, Color color = Ink,
           bool strong = false, float track = .015f) {
    label(text, x - textWidth(text, size, strong, track), y, size, color, strong, track);
}

void centerIn(Rectangle box, const std::string& text, float size, Color color,
              bool strong = false, float track = .015f) {
    label(text,
          box.x + (box.width - textWidth(text, size, strong, track)) * .5f,
          box.y + (box.height - size) * .5f - ui,
          size, color, strong, track);
}

void centerCjkLabel(Rectangle box, const char* name, const char* fallback, float size, Color color) {
    if (!mapFace.texture.id) {
        centerIn(box, fallback, size, color, true);
        return;
    }
    for (const char* next = name; *next;) {
        int length = 0;
        const int point = GetCodepointNext(next, &length);
        const auto glyph = GetGlyphInfo(mapFace, point);
        if (glyph.value != point || glyph.advanceX <= 0) {
            centerIn(box, fallback, size, color, true);
            return;
        }
        next += length;
    }
    const Vector2 text = MeasureTextEx(mapFace, name, size, .8f * ui);
    DrawTextEx(mapFace, name, {box.x + (box.width - text.x) * .5f,
                              box.y + (box.height - text.y) * .5f},
               size, .8f * ui, color);
}

void micro(const std::string& text, float x, float y, float size,
           Color color = Secondary, bool strong = true) {
    label(text, x, y, size, color, strong, .10f);
}

void monoLabel(const std::string& text, float x, float y, float size, Color color = FieldText) {
    DrawTextEx(monoFace(size), text.c_str(), Vector2{x, y}, size, size * .01f, color);
}

float monoWidth(const std::string& text, float size) {
    return MeasureTextEx(monoFace(size), text.c_str(), size, size * .01f).x;
}

void monoRight(const std::string& text, float x, float y, float size, Color color = FieldText) {
    monoLabel(text, x - monoWidth(text, size), y, size, color);
}

// ---------------------------------------------------------------------------
// Shapes and small controls
// ---------------------------------------------------------------------------
Vector2 mouse{};
bool over(Rectangle b) { return CheckCollisionPointRec(mouse, b); }
bool leftClickAvailable = false, selectionClicked = false;

bool selectionPressed(bool hovered) {
    if (!hovered || !leftClickAvailable) return false;
    selectionClicked = true;
    return true;
}

Rectangle inset(Rectangle b, float n) { return {b.x + n, b.y + n, b.width - 2 * n, b.height - 2 * n}; }

Rectangle grow(Rectangle b, float n) {
    return {b.x - n, b.y - n, b.width + 2 * n, b.height + 2 * n};
}

float roundness(Rectangle b, float radius) {
    const float d = std::max(1.f, std::min(b.width, b.height));
    return std::min(1.f, 2.f * radius / d);
}

void rounded(Rectangle box, float radius, Color fill) {
    if (box.width <= 0 || box.height <= 0) return;
    DrawRectangleRounded(box, roundness(box, radius), 12, fill);
}

void outline(Rectangle box, float radius, float thick, Color color) {
    if (box.width <= 0 || box.height <= 0) return;
    DrawRectangleRoundedLinesEx(box, roundness(box, radius), 12, thick, color);
}

void card(Rectangle box, float radius = 16.f) {
    const float r = radius * ui;
    rounded({box.x, box.y + 2.f * ui, box.width, box.height}, r, Fade(Ink, .05f));
    rounded(box, r, Border);
    rounded(inset(box, 1.f), r - 1.f, Surface);
}

void meter(Rectangle box, float value, Color track, Color color) {
    value = std::clamp(value, 0.f, 1.f);
    rounded(box, box.height * .5f, track);
    if (value > .002f) {
        const float w = std::min(box.width, std::max(box.height, box.width * value));
        rounded({box.x, box.y, w, box.height}, box.height * .5f, color);
    }
}

void dashedLine(Vector2 a, Vector2 b, float dash, float gap, float thick, Color color) {
    const float dx = b.x - a.x, dy = b.y - a.y;
    const float len = std::sqrt(dx * dx + dy * dy);
    if (len <= .01f) return;
    const float nx = dx / len, ny = dy / len;
    for (float t = 0; t < len; t += dash + gap) {
        const float e = std::min(t + dash, len);
        DrawLineEx({a.x + nx * t, a.y + ny * t}, {a.x + nx * e, a.y + ny * e}, thick, color);
    }
}

void dashedRect(Rectangle r, float dash, float gap, float thick, Color color) {
    dashedLine({r.x, r.y}, {r.x + r.width, r.y}, dash, gap, thick, color);
    dashedLine({r.x + r.width, r.y}, {r.x + r.width, r.y + r.height}, dash, gap, thick, color);
    dashedLine({r.x + r.width, r.y + r.height}, {r.x, r.y + r.height}, dash, gap, thick, color);
    dashedLine({r.x, r.y + r.height}, {r.x, r.y}, dash, gap, thick, color);
}

void cornerTicks(Rectangle r, float len, float thick, Color color) {
    DrawLineEx({r.x, r.y}, {r.x + len, r.y}, thick, color);
    DrawLineEx({r.x, r.y}, {r.x, r.y + len}, thick, color);
    DrawLineEx({r.x + r.width, r.y}, {r.x + r.width - len, r.y}, thick, color);
    DrawLineEx({r.x + r.width, r.y}, {r.x + r.width, r.y + len}, thick, color);
    DrawLineEx({r.x, r.y + r.height}, {r.x + len, r.y + r.height}, thick, color);
    DrawLineEx({r.x, r.y + r.height}, {r.x, r.y + r.height - len}, thick, color);
    DrawLineEx({r.x + r.width, r.y + r.height}, {r.x + r.width - len, r.y + r.height}, thick, color);
    DrawLineEx({r.x + r.width, r.y + r.height}, {r.x + r.width, r.y + r.height - len}, thick, color);
}

bool buttonFrame(Rectangle box, bool primary, bool enabled) {
    const bool hover = enabled && over(box);
    const Color fill = !enabled ? Color{238,240,234,255}
                     : primary ? (hover ? Color{214,246,140,255} : Lime)
                     : (hover ? Color{255,255,251,255} : Surface);
    rounded(box, 9.f * ui, fill);
    outline(box, 9.f * ui, 1.f, primary ? Fade(Ink, .10f) : Border);
    return selectionPressed(hover);
}

bool button(Rectangle box, const std::string& text, bool primary = false, bool enabled = true) {
    const bool pressed = buttonFrame(box, primary, enabled);
    centerIn(box, text, 18.f * ui, enabled ? Ink : Fade(Secondary, .55f), true);
    return pressed;
}

void drawSoundToggle(Rectangle box, float s, bool hovered, const SoundEffects& sound) {
    rounded(box, 9.f * s, hovered && sound.available() ? RAYWHITE : Surface);
    outline(box, 9.f * s, 1.f, Border);
    const float x = box.x + box.width * .5f;
    const float y = box.y + box.height * .5f;
    const bool silent = sound.muted() || !sound.available();
    const Color color = silent ? Muted : Ink;
    DrawRectangleRec({x - 10.f * s, y - 4.f * s, 5.f * s, 8.f * s}, color);
    const Vector2 a{x - 5.f * s, y - 4.f * s}, b{x - 5.f * s, y + 4.f * s};
    const Vector2 c{x + 1.f * s, y + 8.f * s}, d{x + 1.f * s, y - 8.f * s};
    DrawTriangle(a, b, c, color);
    DrawTriangle(a, c, d, color);
    if (silent) {
        DrawLineEx({x + 5.f * s, y - 3.f * s}, {x + 11.f * s, y + 3.f * s}, 1.6f * s, color);
        DrawLineEx({x + 11.f * s, y - 3.f * s}, {x + 5.f * s, y + 3.f * s}, 1.6f * s, color);
    } else {
        DrawRing({x + s, y}, 4.f * s, 5.5f * s, -55.f, 55.f, 12, color);
        DrawRing({x + s, y}, 8.f * s, 9.5f * s, -55.f, 55.f, 12, color);
    }
    if (hovered) {
        const char* tip = !sound.available() ? "Audio unavailable" : sound.muted() ? "Unmute" : "Mute";
        const float size = 15.f * s;
        const float w = textWidth(tip, size, true) + 16.f * s;
        const Rectangle tooltip{box.x + box.width - w, box.y + box.height + 4.f * s, w, 25.f * s};
        rounded(tooltip, 6.f * s, Ink);
        centerIn(tooltip, tip, size, Mist, true);
    }
}

void keyHint(const std::string& key, const std::string& text, float rightX, float y,
             float size, bool active) {
    const float keyW = std::max(25.f * ui, textWidth(key, size, true) + 14.f * ui);
    const float gap = 9.f * ui;
    const float textW = textWidth(text, size, true);
    const float x = rightX - (keyW + gap + textW);
    const Rectangle keyBox{x, y, keyW, 24.f * ui};
    rounded(keyBox, 6.f * ui, active ? Ink : Surface);
    outline(keyBox, 6.f * ui, 1.f, active ? Ink : Border);
    centerIn(keyBox, key, size * .92f, active ? Lime : Secondary, true);
    label(text, x + keyW + gap, y + (24.f * ui - size) * .5f - ui, size,
          active ? Ink : Secondary, true);
}

// ---------------------------------------------------------------------------
// Game visuals
// ---------------------------------------------------------------------------
Color teamColor(Team side) { return side == Team::A ? Cyan : Coral; }
Color teamText(Team side) { return side == Team::A ? CyanDark : CoralDark; }
std::string coords(Pos p) { return std::to_string(p.x) + ", " + std::to_string(p.y); }

void glyph(Kind kind, Vector2 p, float r, Color color) {
    switch (kind) {
    case Kind::Ram:
        DrawCircleV(p, r, color);
        break;
    case Kind::Laser:
        DrawTriangle({p.x, p.y - r - 1}, {p.x - r, p.y + r * .72f},
                     {p.x + r, p.y + r * .72f}, color);
        break;
    case Kind::Bomber:
        rounded({p.x - r, p.y - r, r * 2, r * 2}, r * .24f, color);
        break;
    }
}

// ---------------------------------------------------------------------------
// Layout
// ---------------------------------------------------------------------------
struct Layout {
    Rectangle a, b, status, board, field, controls, unit, events, teamCommands;
    float cell;
    size_t ordersPerRow = 0, orderRows = 0;
};

Layout arrange(float width, float height, bool showPolicies, bool online, size_t commandTeams) {
    ui = std::clamp(height / 900.f, 1.f, 1.22f);
    const float s = ui;
    const float side = std::clamp(width * .315f, 368.f * s, 520.f * s);
    const float sidebarX = width - side - 22.f;
    const float boardX = 22.f;
    const float boardW = std::max(520.f, sidebarX - boardX - 40.f);
    const float cardY = 78.f * s;
    const float cardH = 78.f * s;
    const float boardY = cardY + cardH + 16.f * s;
    Layout l{};
    float boardH = std::max(420.f, height - boardY - 60.f * s);
    if (commandTeams != 0) {
        l.ordersPerRow = std::min(MacroOrders.size(),
            std::max(size_t{1}, static_cast<size_t>((boardW - 64.f * s) / (88.f * s))));
        l.orderRows = (MacroOrders.size() + l.ordersPerRow - 1) / l.ordersPerRow;
        const float commandHeight = (16.f + commandTeams * l.orderRows * 42.f) * s;
        boardH -= commandHeight + 12.f * s;
        l.teamCommands = {boardX, boardY + boardH + 12.f * s, boardW, commandHeight};
    }
    l.a = {boardX, cardY, (boardW - 12.f * s) * .5f, cardH};
    l.b = {l.a.x + l.a.width + 12.f * s, cardY, l.a.width, cardH};
    l.status = {sidebarX, cardY, side, cardH};
    l.board = {boardX, boardY, boardW, boardH};

    const float controlsHeight = online ? (showPolicies ? 190.f : 148.f)
                                        : (showPolicies ? 184.f : 144.f);
    l.controls = {sidebarX, boardY, side, controlsHeight * s};
    l.unit = {sidebarX, l.controls.y + l.controls.height + 12.f * s, side, 168.f * s};
    const float eventsY = l.unit.y + l.unit.height + 12.f * s;
    l.events = {sidebarX, eventsY, side,
                std::max(120.f * s, height - 62.f * s - eventsY)};

    const float header = 62.f * s;
    const float footer = 36.f * s;
    // Reserve a left gutter for the row labels so they never spill off the
    // dark board when the field is nearly as wide as its container.
    const float gutter = 30.f * s;
    const float innerW = boardW - gutter - 18.f * s;
    const float innerH = boardH - header - footer - 22.f * s;
    l.cell = std::floor(std::min(innerW / W, innerH / H));
    l.field = {std::floor(boardX + gutter + (innerW - l.cell * W) * .5f),
               std::floor(boardY + header + (innerH - l.cell * H) * .5f),
               l.cell * W, l.cell * H};
    return l;
}

Rectangle cellBox(const Layout& l, Pos p) {
    return {l.field.x + p.x * l.cell, l.field.y + p.y * l.cell, l.cell, l.cell};
}

Vector2 center(const Layout& l, Pos p) {
    const Rectangle r = cellBox(l, p);
    return {r.x + r.width * .5f, r.y + r.height * .5f};
}

// ---------------------------------------------------------------------------
// Session and selection
// ---------------------------------------------------------------------------
struct BoxSelect {
    bool active = false;
    bool moved = false;
    Vector2 start{};
    Vector2 current{};
    int locked = 0;   // First unit caught by the current box.
    int pressed = 0;  // Unit under the initial click.
    bool command = false;
};

struct Session {
    IPlayerSimulation& simulation;
    ISimulation* local = nullptr;
    IOnlineMatch* online = nullptr;
    unsigned seed;
    bool paused = false, radioOnly = true;
    int speed = 1, selected = 0;
    float timer = 0, sinceTick = 1;
    std::vector<Drone> previous;
    std::string feedback;
    std::optional<Team> commandTeam;
    std::string commandFeedback;
    std::optional<std::string> pendingDirectiveError;
    BoxSelect box;

    Session(ISimulation& simulation, unsigned seed)
        : simulation(simulation), local(&simulation), seed(seed) {}
    explicit Session(IOnlineMatch& match)
        : simulation(match), online(&match), seed(match.seed()), speed(static_cast<int>(match.speed())) {}

    Team localTeam() const { return online ? online->localTeam() : Team::A; }

    std::optional<TeamCommandStatus> commandStatus(Team team) const {
        if (local) return local->teamCommandStatus(team);
        return team == localTeam() ? online->teamCommandStatus() : std::nullopt;
    }

    std::vector<PolicyOption> policyOptions() const {
        return local ? local->availablePolicies() : online->availablePolicies();
    }

    void changeSpeed(int next) {
        if (next == speed) return;
        if (local || online->setSpeed(static_cast<MatchSpeed>(next))) speed = next;
    }

    void forgetCommand(Team team) {
        if (commandTeam != team) return;
        commandTeam.reset();
        commandFeedback.clear();
        if (box.command) box = {};
    }

    OrderSelection awaitingSelection() const {
        if (!commandTeam || !running() || pendingDirectiveError) return OrderSelection::None;
        const auto status = commandStatus(*commandTeam);
        return status ? status->awaiting : OrderSelection::None;
    }

    void focusPendingCommand() {
        if (pendingDirectiveError || awaitingSelection() != OrderSelection::None) return;
        for (Team team : {Team::A, Team::B}) {
            const auto status = commandStatus(team);
            if (status && status->awaiting != OrderSelection::None) {
                commandTeam = team;
                commandFeedback.clear();
                return;
            }
        }
    }

    bool sendDirective(Team team, const TeamDirective& directive,
                       const char* rejection = "Order unavailable. Try again.") {
        if (pendingDirectiveError) return false;
        const bool sent = local ? local->submitTeamDirective(team, directive)
                                : team == localTeam() && online->submitTeamDirective(directive);
        if (!sent) return false;
        commandTeam = team;
        commandFeedback.clear();
        if (online && localTeam() == Team::B) pendingDirectiveError = rejection;
        return true;
    }

    void restart() {
        local->reset(++seed);
        paused = false;
        selected = 0;
        timer = 0;
        sinceTick = 1;
        previous.clear();
        feedback.clear();
        commandTeam.reset();
        commandFeedback.clear();
        box = BoxSelect{};
    }

    bool running() const { return simulation.snapshot().outcome == Outcome::Running; }

    const Drone* inspected() const {
        const auto& units = simulation.snapshot().units;
        const auto found = std::find_if(units.begin(), units.end(),
            [&](const Drone& d) { return d.id == selected; });
        return found == units.end() ? nullptr : &*found;
    }

    void select(int id) {
        simulation.releaseControl();
        selected = 0;
        if (id) {
            const auto& units = simulation.snapshot().units;
            const bool exists = std::any_of(units.begin(), units.end(),
                [&](const Drone& d) { return d.id == id; });
            if (exists) selected = id;
        }
        feedback.clear();
        if (selected) simulation.takeControl(selected);
    }

    void tickArrived() {
        sinceTick = 0;
        if (!inspected()) select(0);
        feedback.clear();
    }

    void step() {
        if (!running()) return;
        previous = simulation.snapshot().units;
        local->step();
        tickArrived();
    }

    void pollMatch() {
        const int before = simulation.snapshot().tick;
        auto units = simulation.snapshot().units;
        online->poll();
        speed = static_cast<int>(online->speed());
        if (const auto result = online->takeDirectiveResult()) {
            if (!*result && pendingDirectiveError) commandFeedback = *pendingDirectiveError;
            pendingDirectiveError.reset();
        }
        if (!online->teamCommandStatus()) forgetCommand(localTeam());
        if (simulation.snapshot().tick != before) {
            previous = std::move(units);
            tickArrived();
        }
    }

    Vector2 pieceCenter(const Layout& l, const Drone& unit) const {
        const auto found = std::find_if(previous.begin(), previous.end(),
            [&](const Drone& d) { return d.id == unit.id; });
        const Vector2 end = center(l, unit.pos);
        if (found == previous.end()) return end;
        const Vector2 start = center(l, found->pos);
        const float t = std::min(1.f, sinceTick / std::min(.15f, tickSeconds(speed)));
        const float eased = 1 - (1 - t) * (1 - t);
        return {start.x + (end.x - start.x) * eased, start.y + (end.y - start.y) * eased};
    }
};

const Drone* findDrone(const Session& app, int id) {
    if (!id) return nullptr;
    const auto& units = app.simulation.snapshot().units;
    const auto found = std::find_if(units.begin(), units.end(),
        [&](const Drone& d) { return d.id == id; });
    return found == units.end() ? nullptr : &*found;
}

int pickUnit(const Layout& l, const Session& app, Vector2 point, float radius) {
    if (!over(l.field)) return 0;
    int best = 0;
    float bestSq = radius * radius;
    for (const auto& unit : app.simulation.snapshot().units) {
        const Vector2 p = app.pieceCenter(l, unit);
        const float dx = p.x - point.x, dy = p.y - point.y;
        const float d2 = dx * dx + dy * dy;
        if (d2 <= bestSq) {
            bestSq = d2;
            best = unit.id;
        }
    }
    return best;
}

int firstCaught(const Layout& l, const Session& app, Rectangle box,
                std::optional<Team> excluded = std::nullopt) {
    for (const auto& unit : app.simulation.snapshot().units) {
        if (excluded && unit.team == *excluded) continue;
        const Vector2 p = app.pieceCenter(l, unit);
        if (CheckCollisionPointRec(p, box)) return unit.id;
    }
    return 0;
}

Rectangle between(Vector2 a, Vector2 b) {
    return {std::min(a.x, b.x), std::min(a.y, b.y),
            std::fabs(a.x - b.x), std::fabs(a.y - b.y)};
}

Rectangle clampTo(Rectangle r, Rectangle bounds) {
    const float x1 = std::max(r.x, bounds.x);
    const float y1 = std::max(r.y, bounds.y);
    const float x2 = std::min(r.x + r.width, bounds.x + bounds.width);
    const float y2 = std::min(r.y + r.height, bounds.y + bounds.height);
    return {x1, y1, std::max(0.f, x2 - x1), std::max(0.f, y2 - y1)};
}

// ---------------------------------------------------------------------------
// Reading mode
// ---------------------------------------------------------------------------
struct ReadingView {
    static constexpr float Zoom = 15;
    Vector2 offset{};
    bool active = false;

    void update(float width, float height) {
        const Vector2 pointer = GetMousePosition();
        if (IsKeyPressed(KEY_F)) {
            active = !active;
            offset = active ? Vector2{pointer.x * (1 - Zoom), pointer.y * (1 - Zoom)} : Vector2{};
        }
        if (active) {
            if (IsMouseButtonDown(MOUSE_BUTTON_MIDDLE)) {
                const auto drag = GetMouseDelta();
                // offset lives in world units; the camera is 15x, so divide to
                // make the content track the pointer one-to-one on screen.
                offset.x += drag.x / Zoom;
                offset.y += drag.y / Zoom;
            }
            const float pan = 1600 * GetFrameTime() / Zoom;
            if (IsKeyDown(KEY_A)) offset.x += pan;
            if (IsKeyDown(KEY_D)) offset.x -= pan;
            if (IsKeyDown(KEY_W)) offset.y += pan;
            if (IsKeyDown(KEY_S)) offset.y -= pan;
            offset.x = std::clamp(offset.x, width * (1 - Zoom), 0.f);
            offset.y = std::clamp(offset.y, height * (1 - Zoom), 0.f);
        }
        const float scale = active ? Zoom : 1;
        mouse = {(pointer.x - offset.x) / scale, (pointer.y - offset.y) / scale};
    }

    Camera2D camera() const { return {offset, {0, 0}, 0, active ? Zoom : 1}; }
};

// ---------------------------------------------------------------------------
// Header
// ---------------------------------------------------------------------------
void drawBackdrop(float width, float height) {
    DrawRectangleGradientV(0, 0, static_cast<int>(width), static_cast<int>(height),
                           Color{246, 245, 239, 255}, PaperDeep);
    for (float y = 16; y < height; y += 28.f) {
        for (float x = 16; x < width; x += 28.f) {
            DrawRectangle(static_cast<int>(x), static_cast<int>(y), 1, 1,
                          Color{20, 30, 28, 12});
        }
    }
}

void teamCard(Rectangle box, const Base& base, int count) {
    card(box);
    const float s = ui;
    const float x = box.x + 18.f * s;
    const float y = box.y + 12.f * s;
    const Color accent = teamColor(base.team);
    const Color text = teamText(base.team);

    DrawCircleV({x + 4.f * s, y + 8.f * s}, 3.f * s, accent);
    label(base.team == Team::A ? "TEAM A" : "TEAM B", x + 13.f * s, y,
          15.f * s, text, true, .09f);
    right(std::to_string(count) + (count == 1 ? " UNIT" : " UNITS"),
          box.x + box.width - 18.f * s, y + s, 14.f * s, Secondary, true, .09f);

    const std::string hp = std::to_string(base.hp);
    label(hp, x, y + 22.f * s, MetricSize * s, Ink, true, .005f);
    const float hpW = textWidth(hp, MetricSize * s, true, .005f);
    label("/" + std::to_string(Base::MaxHp), x + hpW + 3.f * s, y + 36.f * s,
          14.5f * s, Secondary, true, .01f);
    right("HP", box.x + box.width - 18.f * s, y + 36.f * s, 12.f * s,
          Secondary, true, .12f);

    meter({x, box.y + box.height - 10.f * s, box.width - 36.f * s, 4.f * s},
          static_cast<float>(base.hp) / Base::MaxHp, Color{230, 234, 226, 255}, accent);
}

void drawHeader(const Layout& l, const Session& app, bool zoom) {
    const auto& state = app.simulation.snapshot();
    const float s = ui;

    const float titleSize = BrandSize * s;
    label("Sky", 22.f, 6.f * s, titleSize, Ink, true, .005f);
    const float skyW = textWidth("Sky", titleSize, true, .005f);
    label("Grid", 22.f + skyW, 6.f * s, titleSize, BrandGreen, true, .005f);
    keyHint("F", zoom ? "Exit reading mode  /  WASD pans" : "Reading mode 15x",
            l.status.x + l.status.width - 48.f * s, 17.f * s, 15.5f * s, zoom);

    const int a = static_cast<int>(std::count_if(state.units.begin(), state.units.end(),
        [](const Drone& d) { return d.team == Team::A; }));
    teamCard(l.a, state.bases[0], a);
    teamCard(l.b, state.bases[1], static_cast<int>(state.units.size()) - a);

    rounded(l.status, 16.f * s, Ink);
    outline(inset(l.status, 1.f), 15.f * s, 1.f, Fade(RAYWHITE, .06f));
    const float x = l.status.x + 18.f * s;
    micro("TICK", x, l.status.y + 9.f * s, 11.f * s, Fade(Lime, .85f));
    label(std::to_string(state.tick), x, l.status.y + 20.f * s, 34.f * s, Mist, true, .005f);
    monoLabel("SEED " + std::to_string(app.seed), x, l.status.y + 57.f * s,
              13.5f * s, Fade(FieldText, .9f));

    std::string status;
    Color tone = Lime;
    if (!app.running()) {
        status = name(state.outcome);
        tone = state.outcome == Outcome::A ? Cyan
             : state.outcome == Outcome::B ? Coral : Gold;
    } else if (app.paused) {
        status = "Paused";
        tone = Gold;
    } else {
        status = "Running";
        tone = Lime;
    }
    const float pillText = 15.f * s;
    const float pillW = textWidth(status, pillText, true, .02f) + 34.f * s;
    const Rectangle pill{l.status.x + l.status.width - 18.f * s - pillW,
                         l.status.y + 12.f * s, pillW, 28.f * s};
    rounded(pill, 14.f * s, Fade(tone, .14f));
    const float pulse = .5f + .5f * std::sin(static_cast<float>(GetTime()) * 5.f);
    DrawCircleV({pill.x + 12.f * s, pill.y + pill.height * .5f}, 3.f * s,
                Fade(tone, .45f + .55f * pulse));
    label(status, pill.x + 20.f * s, pill.y + (pill.height - pillText) * .5f - s,
          pillText, tone, true, .02f);
    const std::string mode = app.online ? "ONLINE" : "SIM " + std::to_string(app.speed + 1);
    right(mode, l.status.x + l.status.width - 18.f * s,
          l.status.y + 57.f * s, 13.f * s, Fade(FieldText, .9f));
}

// ---------------------------------------------------------------------------
// Arena
// ---------------------------------------------------------------------------
void drawTerrain(const Layout& l, const IPlayerSimulation& simulation, Pos hovered, bool showHover) {
    DrawRectangleRec(l.field, Field);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const Pos p{x, y};
            const Rectangle r = cellBox(l, p);
            const bool blocked = !simulation.passable(p);
            Color fill = (x + y) % 2 ? Color{26, 38, 36, 255} : Color{23, 34, 32, 255};
            if (blocked) fill = {45, 59, 56, 255};
            DrawRectangleRec({r.x + .5f, r.y + .5f, r.width - 1.f, r.height - 1.f}, fill);
            if (blocked) {
                const float d = l.cell * .18f;
                DrawLineEx({r.x + d, r.y + r.height - d}, {r.x + r.width - d, r.y + d},
                           1.f, Fade(FieldText, .42f));
                DrawLineEx({r.x + d, r.y + d}, {r.x + r.width - d, r.y + r.height - d},
                           1.f, Fade(FieldText, .16f));
            }
        }
    }

    // A slight vignette keeps the lower rows quiet without flattening the grid.
    DrawRectangleGradientV(static_cast<int>(l.field.x), static_cast<int>(l.field.y),
                           static_cast<int>(l.field.width), static_cast<int>(l.field.height),
                           Color{0, 0, 0, 0}, Color{0, 0, 0, 38});

    if (showHover && insideBoard(hovered)) {
        const Rectangle r = cellBox(l, hovered);
        DrawRectangleRec({l.field.x, r.y, l.field.width, l.cell}, Fade(FieldText, .035f));
        DrawRectangleRec({r.x, l.field.y, l.cell, l.field.height}, Fade(FieldText, .035f));
        DrawRectangleLinesEx(inset(r, 1.5f), 1.2f, Fade(FieldText, .55f));
    }

    for (int x = 0; x < W; ++x) {
        const std::string number = std::to_string(x);
        const float cx = center(l, {x, 0}).x;
        monoLabel(number, cx - monoWidth(number, 14.f * ui) * .5f,
                  l.field.y - 21.f * ui, 14.f * ui, Fade(FieldText, .8f));
    }
    for (int y = 0; y < H; ++y) {
        monoRight(std::to_string(y), l.field.x - 8.f * ui,
                  center(l, {0, y}).y - 7.5f * ui, 14.f * ui, Fade(FieldText, .8f));
    }
}

void drawPieces(const Layout& l, const Session& app, int hoverId) {
    const auto& state = app.simulation.snapshot();
    const float s = ui;
    const float t = static_cast<float>(GetTime());

    for (const Base& base : state.bases) {
        const Rectangle cell = cellBox(l, base.pos);
        const Vector2 p = center(l, base.pos);
        const Color accent = teamColor(base.team);
        DrawCircleGradient(static_cast<int>(p.x), static_cast<int>(p.y), l.cell * 2.1f,
                           Fade(accent, .13f), Fade(accent, 0));
        rounded(inset(cell, 1.2f), 4.f * s, accent);
        outline(inset(cell, 1.2f), 4.f * s, 1.f, Fade(RAYWHITE, .28f));
        const char* side = base.team == Team::A ? "A" : "B";
        const float letterSize = l.cell * .55f;
        label(side, p.x - textWidth(side, letterSize, true) * .5f,
              p.y - letterSize * .64f, letterSize, Ink, true);
        meter({cell.x + cell.width * .15f, cell.y + cell.height - cell.height * .18f,
               cell.width * .7f, 2.8f * s},
              static_cast<float>(base.hp) / Base::MaxHp, Fade(Ink, .32f), RAYWHITE);
    }

    for (const Drone& unit : state.units) {
        const Vector2 p = app.pieceCenter(l, unit);
        const Color accent = teamColor(unit.team);
        const float radius = l.cell * .31f;
        DrawCircleV(p, radius * 2.0f, Fade(accent, .05f));
        DrawCircleV(p, radius * 1.42f, Fade(accent, .09f));
        DrawCircleV(p, radius, Ink);
        DrawRing(p, radius - 1.1f, radius + .2f, 0, 360, 28, accent);
        glyph(unit.kind, p, l.cell * .17f, accent);

        const float barWidth = l.cell * .46f;
        meter({p.x - barWidth * .5f, p.y + radius + 2.2f * s, barWidth, 2.4f * s},
              static_cast<float>(unit.hp) / app.simulation.maxUnitHp(unit.kind),
              Fade(FieldText, .20f), accent);

        if (unit.id == hoverId && unit.id != app.selected) {
            DrawRing(p, radius + 2.6f, radius + 3.6f, 0, 360, 28, Fade(RAYWHITE, .55f));
        }

        if (unit.id == app.selected) {
            const bool manual = unit.id == app.simulation.controlledId();
            const Color selection = manual ? Lime : accent;
            const float pulse = .5f + .5f * std::sin(t * 4.f);
            DrawRing(p, radius + 3.6f, radius + 4.6f + pulse * 1.4f,
                     0, 360, 32, selection);
            const Rectangle moving{p.x - l.cell * .5f, p.y - l.cell * .5f, l.cell, l.cell};
            cornerTicks(inset(moving, 2.5f), l.cell * .20f, 1.8f, selection);
            if (manual) {
                DrawCircleV({p.x + radius * .9f, p.y - radius * 1.25f}, 2.2f * s, Lime);
            }
        }
    }
}

void drawCombat(const Layout& l, const Session& app) {
    if (app.sinceTick >= .34f) return;
    const float opacity = 1.f - app.sinceTick / .34f;
    const float s = ui;
    for (const auto& event : app.simulation.latestEvents()) {
        if (event.type == EventType::LaserFired || event.type == EventType::Rammed) {
            const Vector2 end = center(l, event.pos);
            const Vector2 start = center(l, event.origin);
            DrawLineEx(start, end, 8.f * s, Fade(Gold, opacity * .12f));
            DrawLineEx(start, end, 2.f * s, Fade(Gold, opacity * .9f));
            DrawCircleV(end, l.cell * .18f, Fade(Gold, opacity));
        }
        if (event.type == EventType::Exploded) {
            const int radius = std::max(0, event.blastRadius);
            for (int y = -radius; y <= radius; ++y) {
                for (int x = -radius; x <= radius; ++x) {
                    const Pos tile = event.pos + Pos{x, y};
                    if (insideBoard(tile)) {
                        DrawRectangleRec(inset(cellBox(l, tile), 1.f),
                                         Fade(Coral, opacity * .38f));
                    }
                }
            }
            const Vector2 p = center(l, event.pos);
            const float progress = 1.f - opacity;
            const float ring = l.cell * (.4f + progress * (radius + .8f));
            DrawRing(p, ring, ring + 2.f * s, 0, 360, 32, Fade(Coral, opacity * .8f));
        }
        if (event.type == EventType::Spawned) {
            const Vector2 p = center(l, event.pos);
            const float progress = 1.f - opacity;
            const float ring = l.cell * (.3f + progress * .55f);
            DrawRing(p, ring, ring + 1.6f * s, 0, 360, 28, Fade(Lime, opacity * .65f));
        }
    }
}

void drawRadio(const Layout& l, const Session& app) {
    const auto& messages = app.simulation.latestEvents();
    const Drone* picked = app.inspected();
    const float s = ui;
    const float life = std::max(.10f, tickSeconds(app.speed));
    const float progress = std::min(1.f, app.sinceTick / (life * .95f));
    const float fade = 1.f - progress;

    for (const auto& event : messages) {
        if (event.type != EventType::Spotted) continue;
        const Vector2 a = center(l, event.origin);
        const Vector2 b = center(l, event.pos);
        const Color color = teamColor(event.team);
        const bool focus = picked && event.sender == picked->id;

        if (focus || app.sinceTick < .28f) {
            DrawLineEx(a, b, focus ? 2.f : 1.f,
                       Fade(color, focus ? .55f : .10f));
        }
        if (focus) {
            const float phase = std::fmod(static_cast<float>(GetTime()) * .9f, 1.f);
            const Vector2 dot{a.x + (b.x - a.x) * phase, a.y + (b.y - a.y) * phase};
            DrawCircleV(dot, 5.5f * s, Fade(color, .16f));
            DrawCircleV(dot, 2.4f * s, Fade(color, .9f));
        }

        const float ring = l.cell * (.30f + .62f * progress);
        DrawRing(a, ring, ring + 1.4f * s, 0, 360, 28, Fade(color, fade * .42f));
        DrawRing(a, ring * .80f, ring * .80f + 1.2f * s, 0, 360, 28,
                 Fade(color, fade * .22f));
    }
}

void drawRamTarget(const Layout& l, const Session& app) {
    const auto target = app.simulation.ramTarget();
    if (!target) return;
    const Color color = app.simulation.ramEngaged() ? Gold : Lime;
    const Rectangle cell = cellBox(l, *target);
    const float pulse = .5f + .5f * std::sin(static_cast<float>(GetTime()) * 6.f);
    outline(inset(cell, 2.f), 2.f, 1.4f + pulse, color);
    cornerTicks(inset(cell, 2.f), l.cell * .18f, 1.6f, Fade(color, .9f));
}

const Base& enemyBase(const Session& app, Team team) {
    return app.simulation.snapshot().bases[team == Team::A ? 1 : 0];
}

void drawMarquee(const Layout& l, const Session& app) {
    if (!app.box.active || !app.box.moved) return;
    const float s = ui;
    const Rectangle r = clampTo(between(app.box.start, app.box.current), l.field);
    if (r.width < 2.f || r.height < 2.f) return;

    DrawRectangleRec(r, Fade(Lime, .08f));
    dashedRect(r, 7.f * s, 5.f * s, 1.3f * s, Fade(Lime, .95f));
    cornerTicks(r, std::min(10.f * s, std::min(r.width, r.height) * .28f),
                2.2f * s, Lime);

    const bool baseSelected = app.box.command && app.awaitingSelection() == OrderSelection::EnemyTarget &&
        CheckCollisionPointRec(center(l, enemyBase(app, *app.commandTeam).pos), r);
    const std::string tag = baseSelected ? "ENEMY BASE"
        : app.box.locked ? "LOCK  #" + std::to_string(app.box.locked)
        : app.box.command
            ? (app.awaitingSelection() == OrderSelection::Area ? "RALLY AREA" : "SWARM TARGET")
            : "BOX SELECT";
    const float tagSize = 12.5f * s;
    const float tagW = textWidth(tag, tagSize, true, .06f) + 18.f * s;
    const float tagH = 22.f * s;
    const float tx = std::clamp(r.x, l.field.x, l.field.x + l.field.width - tagW);
    float ty = r.y - tagH - 6.f * s;
    if (ty < l.field.y) ty = r.y + 6.f * s;
    ty = std::clamp(ty, l.field.y, l.field.y + l.field.height - tagH);
    const Rectangle tagBox{tx, ty, tagW, tagH};
    rounded(tagBox, 6.f * s, Fade(Ink, .9f));
    label(tag, tx + 9.f * s, ty + (tagH - tagSize) * .5f - s, tagSize, Lime, true, .06f);
}

void drawCommandMarkers(const Layout& l, const Session& app) {
    for (Team team : {Team::A, Team::B}) {
        const auto status = app.commandStatus(team);
        if (!status) continue;
        const Color color = teamColor(team);
        if (status->area) {
            const Rectangle first = cellBox(l, status->area->first);
            const Rectangle last = cellBox(l, status->area->last);
            const Rectangle region{first.x, first.y, last.x - first.x + l.cell,
                                   last.y - first.y + l.cell};
            DrawRectangleRec(region, Fade(color, .10f));
            dashedRect(region, 7.f * ui, 5.f * ui, 1.5f * ui, color);
        }
        if (status->target) {
            Vector2 p;
            if (*status->target == EnemyBaseTargetId) {
                p = center(l, enemyBase(app, team).pos);
            } else {
                const auto* target = findDrone(app, *status->target);
                if (!target) continue;
                p = app.pieceCenter(l, *target);
            }
            const Rectangle marker{p.x - l.cell * .45f, p.y - l.cell * .45f,
                                   l.cell * .9f, l.cell * .9f};
            cornerTicks(marker, l.cell * .22f, 2.f * ui, color);
        }
    }
}

void drawBoard(const Layout& l, const Session& app, Pos hovered) {
    const float s = ui;
    rounded(l.board, 18.f * s, Field);
    outline(l.board, 18.f * s, 1.f, Fade(RAYWHITE, .05f));

    DrawCircleV({l.board.x + 24.f * s, l.board.y + 23.f * s}, 3.f * s,
                Fade(Lime, .8f));
    label("Arena", l.board.x + 34.f * s, l.board.y + 10.f * s,
          SectionSize * s, Mist, true, .005f);

    const int hoverId = (!app.box.active && over(l.field))
        ? pickUnit(l, app, mouse, l.cell * .95f)
        : 0;
    // While the left button is held but the pointer has not moved far enough
    // to start a marquee, keep the press candidate lit for feedback.
    const int focusId = (app.box.active && !app.box.moved) ? app.box.pressed : hoverId;
    const Drone* hoveredUnit = findDrone(app, focusId);

    std::string info = "Drag to select  /  Click to inspect";
    Color infoColor = Fade(FieldText, .72f);
    if (app.awaitingSelection() != OrderSelection::None) {
        info = app.awaitingSelection() == OrderSelection::Area
            ? "Drag to mark a rally area" : "Drag around enemy units or base";
        infoColor = Lime;
    } else if (app.box.active && app.box.moved) {
        info = app.box.locked ? "First caught  #" + std::to_string(app.box.locked)
                              : "Box-select";
        infoColor = Lime;
    } else if (hoveredUnit) {
        info = std::string(name(hoveredUnit->kind)) + " #" + std::to_string(hoveredUnit->id)
             + "   " + std::to_string(hoveredUnit->hp) + "/"
             + std::to_string(app.simulation.maxUnitHp(hoveredUnit->kind)) + " HP";
        infoColor = teamColor(hoveredUnit->team);
    } else if (insideBoard(hovered)) {
        info = "Cell " + coords(hovered);
        infoColor = FieldText;
    }
    right(info, l.board.x + l.board.width - 20.f * s, l.board.y + 16.f * s,
          15.5f * s, infoColor, false, .02f);

    drawTerrain(l, app.simulation, hovered, !app.box.active);
    drawRadio(l, app);
    drawPieces(l, app, focusId);
    drawCombat(l, app);
    drawRamTarget(l, app);
    drawCommandMarkers(l, app);
    drawMarquee(l, app);

    float x = l.board.x + 20.f * s;
    const float y = l.board.y + l.board.height - 26.f * s;
    for (Kind kind : {Kind::Ram, Kind::Laser, Kind::Bomber}) {
        glyph(kind, {x + 7.f * s, y + s}, 5.f * s, FieldText);
        label(name(kind), x + 18.f * s, y - 9.5f * s, 15.f * s, FieldText);
        x += 32.f * s + textWidth(name(kind), 15.f * s);
    }
    right("Arcs show radio senders", l.board.x + l.board.width - 20.f * s,
          y - 9.5f * s, 15.f * s, Fade(FieldText, .8f));
}

// ---------------------------------------------------------------------------
// Side panels
// ---------------------------------------------------------------------------
void drawInspector(Rectangle box, const Session& app) {
    card(box);
    const float s = ui;
    const float x = box.x + 18.f * s;
    micro("INSPECTOR", x, box.y + 12.f * s, 11.f * s, Secondary);
    const Drone* drone = app.inspected();

    if (!drone) {
        label("Take control", x, box.y + 34.f * s, 25.f * s, Ink, true, .005f);
        label("Drag a box over the arena.", x, box.y + 70.f * s, BodySize * s, Secondary);
        label("The first caught is selected.", x, box.y + 94.f * s, BodySize * s, Secondary);
        label("Click to inspect. Esc releases.", x, box.y + 122.f * s,
              13.5f * s, Muted);
        label("Box-select works while units move.", x, box.y + 146.f * s,
              12.5f * s, Muted);
        return;
    }

    const bool manual = drone->id == app.simulation.controlledId();
    const bool running = app.running();
    const Color accent = teamColor(drone->team);
    const Color accentText = teamText(drone->team);

    label(std::string(name(drone->kind)) + " #" + std::to_string(drone->id),
          x, box.y + 32.f * s, 24.f * s, Ink, true, .005f);

    const std::string tag = manual ? "YOU CONTROL" : (drone->team == Team::A ? "TEAM A" : "TEAM B");
    const Color tagColor = manual ? LimeDeep : accentText;
    const float tagSize = 10.5f * s;
    const float tagW = textWidth(tag, tagSize, true, .09f) + 24.f * s;
    const Rectangle tagBox{box.x + box.width - 18.f * s - tagW, box.y + 35.f * s,
                           tagW, 21.f * s};
    rounded(tagBox, 10.5f * s,
            Fade(manual ? Lime : accent, manual ? .32f : .14f));
    DrawCircleV({tagBox.x + 10.f * s, tagBox.y + 10.5f * s}, 2.4f * s,
                manual ? LimeDeep : accent);
    label(tag, tagBox.x + 16.f * s, tagBox.y + (21.f * s - tagSize) * .5f - s,
          tagSize, tagColor, true, .09f);

    micro("CELL", x, box.y + 68.f * s, 10.f * s, Secondary);
    monoLabel(coords(drone->pos), x + 38.f * s, box.y + 65.f * s, 14.5f * s, Ink);
    right("HP " + std::to_string(drone->hp) + " / "
              + std::to_string(app.simulation.maxUnitHp(drone->kind)),
          box.x + box.width - 18.f * s, box.y + 65.f * s, 14.f * s, Secondary, true, .01f);

    meter({x, box.y + 84.f * s, box.width - 36.f * s, 5.f * s},
          static_cast<float>(drone->hp) / app.simulation.maxUnitHp(drone->kind),
          Color{230, 234, 226, 255}, accent);
    DrawLineEx({x, box.y + 100.f * s}, {box.x + box.width - 18.f * s, box.y + 100.f * s},
               1.f, Hairline);

    std::string first;
    std::string second;
    if (!running) {
        first = "The match has ended.";
        second = app.online ? "Return to the menu to play again." : "Select another seed to play again.";
    } else if (!manual) {
        first = "Observed unit - viewing only.";
        second = app.commandStatus(drone->team) ? "Use the team commands below the arena."
            : drone->team != app.localTeam()
            ? (app.online ? "You control units on your team." : "No direct control for Team B.")
            : "This unit is not under your control.";
    } else if (drone->kind == Kind::Ram) {
        first = app.simulation.ramEngaged() ? "Pursuit locked. E cancels."
                                            : "Arrows steer. E marks a target.";
        second = "Arrows also break pursuit.";
    } else if (drone->kind == Kind::Laser) {
        first = "Arrows move. Shift + arrows fire.";
        second = "One shot can be queued per tick.";
    } else {
        first = drone->bombSpent ? "Arrows move. Bomb already spent."
                                 : "Arrows move. E drops a bomb.";
        second = "The blast covers a 3x3 area.";
    }
    label(app.feedback.empty() ? first : app.feedback, x, box.y + 112.f * s,
          SmallSize * s, app.feedback.empty() ? Secondary : LimeDeep, true, .01f);
    label(second, x, box.y + 136.f * s, 14.f * s, Muted);
}

struct Actions {
    bool toggle, step, restart;
    int speed;
    std::array<std::string, 2> policyIds{};
};

int drawSpeedTrack(Rectangle track, int speed, bool enabled) {
    const float s = ui;
    rounded(track, 10.f * s, Color{235, 238, 231, 255});
    const float segW = (track.width - 6.f * s) / 3.f;
    constexpr const char* names[] = {"SLOW", "NORMAL", "FAST"};
    int selected = speed;
    for (int i = 0; i < 3; ++i) {
        const Rectangle seg{track.x + 3.f * s + i * segW, track.y + 3.f * s,
                            segW, track.height - 6.f * s};
        const bool hover = enabled && over(seg);
        if (speed == i) rounded(seg, 7.f * s, Ink);
        else if (hover) rounded(seg, 7.f * s, Fade(Surface, .92f));
        centerIn(seg, names[i], 15.f * s, speed == i ? Lime : Secondary, true, .08f);
        if (selectionPressed(hover)) selected = i;
    }
    return selected;
}

std::string drawPolicyPicker(Rectangle box, const std::vector<PolicyOption>& options,
                             const std::string& selected, Team team, bool enabled) {
    const auto entry = std::find_if(options.begin(), options.end(),
        [&](const PolicyOption& option) { return option.id == selected; });
    const size_t index = entry - options.begin();
    const std::string prefix = team == Team::A ? "A  " : "B  ";
    const std::string title = prefix + (entry == options.end() ? selected : entry->label);
    enabled = enabled && options.size() > 1;
    bool pressed;
    if (selected == CollaborativePolicyId) {
        pressed = buttonFrame(box, false, enabled);
        const auto caption = prefix + CollaborativeLabel;
        centerCjkLabel(box, caption.c_str(), title.c_str(), 17.f * ui, enabled ? Ink : Muted);
    } else {
        pressed = button(box, title, false, enabled);
    }
    if (!pressed) return {};
    return options[index == options.size() ? 0 : (index + 1) % options.size()].id;
}

Actions drawControls(Rectangle box, const Session& app, const std::vector<PolicyOption>& options) {
    card(box);
    const float s = ui;
    const float x = box.x + 18.f * s;
    const float w = box.width - 36.f * s;
    const float pulse = .5f + .5f * std::sin(static_cast<float>(GetTime()) * 4.f);
    DrawCircleV({x + 3.f * s, box.y + 18.f * s}, 2.6f * s,
                app.running() ? (app.paused ? Gold : Fade(Lime, .55f + .45f * pulse))
                              : Coral);
    micro("SIMULATION", x + 11.f * s, box.y + 12.f * s, 11.f * s, Secondary);

    const float gap = 8.f * s;
    const float bw = (w - gap * 2.f) / 3.f;
    const float by = box.y + 34.f * s;
    Actions actions{
        button({x, by, bw, 44.f * s}, app.paused ? "Resume" : "Pause", true, app.running()),
        button({x + bw + gap, by, bw, 44.f * s}, "Step", false, app.running() && app.paused),
        button({x + (bw + gap) * 2.f, by, bw, 44.f * s}, "New seed", false, true),
        app.speed
    };

    actions.speed = drawSpeedTrack({x, by + 52.f * s, w, 38.f * s}, app.speed, true);
    if (!options.empty()) {
        const float policyWidth = (w - gap) * .5f;
        for (size_t side = 0; side < 2; ++side) {
            const Team team = side == 0 ? Team::A : Team::B;
            const Rectangle pick{x + side * (policyWidth + gap), by + 98.f * s, policyWidth, 38.f * s};
            actions.policyIds[side] = drawPolicyPicker(pick, options, app.local->selectedPolicy(team),
                                                       team, true);
        }
    }
    return actions;
}

std::optional<MacroCommand> drawTeamCommands(const Layout& l, const Session& app) {
    if (l.ordersPerRow == 0) return std::nullopt;
    card(l.teamCommands);
    const float s = ui;
    const float gap = 6.f * s;
    const float width = (l.teamCommands.width - 64.f * s - (l.ordersPerRow - 1) * gap)
                        / l.ordersPerRow;
    float y = l.teamCommands.y + 12.f * s;
    std::optional<MacroCommand> pressed;
    for (Team team : {Team::A, Team::B}) {
        const auto status = app.commandStatus(team);
        if (!status) continue;
        const float x = l.teamCommands.x + 12.f * s;
        centerIn({x, y, 28.f * s, 34.f * s}, team == Team::A ? "A" : "B",
                 18.f * s, teamText(team), true);
        for (size_t i = 0; i < MacroOrders.size(); ++i) {
            const auto& option = MacroOrders[i];
            const Rectangle box{x + 40.f * s + (i % l.ordersPerRow) * (width + gap),
                                y + (i / l.ordersPerRow) * 42.f * s, width, 34.f * s};
            if (buttonFrame(box, option.order == status->order, app.running() && !app.pendingDirectiveError))
                pressed = MacroCommand{team, option.order};
            centerCjkLabel(box, option.label, option.fallback, 17.f * s,
                           app.running() ? Ink : Muted);
        }
        y += l.orderRows * 42.f * s;
    }
    return pressed;
}

bool drawOnlineControls(Rectangle box, const Session& app, const std::vector<PolicyOption>& options,
                        Actions& actions) {
    card(box);
    const float s = ui;
    const float x = box.x + 18.f * s;
    const float w = box.width - 36.f * s;
    const auto team = app.localTeam();
    const bool host = team == Team::A;
    const bool playing = app.online->status().phase == MatchPhase::Playing && app.running();
    label(host ? "You are Team A" : "You are Team B",
          x, box.y + 12.f * s, 22.f * s, teamText(team), true);
    const Rectangle back{x + w - 138.f * s, box.y + 10.f * s, 138.f * s, 34.f * s};
    const bool leave = button(back, "Back to menu");
    label(app.online->status().phase == MatchPhase::Closed ? app.online->status().message
              : host ? "Match speed" : "Match speed set by the host",
          x, box.y + 54.f * s, 15.f * s, Secondary);
    actions.speed = drawSpeedTrack({x, box.y + 78.f * s, w, 38.f * s}, app.speed, host && playing);
    if (!options.empty()) {
        const size_t side = team == Team::A ? 0 : 1;
        actions.policyIds[side] = drawPolicyPicker({x, box.y + 130.f * s, w, 38.f * s},
            options, app.online->selectedPolicy(), team, playing);
    }
    return leave;
}

std::string eventDetail(const Event& event) {
    if (event.type == EventType::Spotted) {
        return "spotted #" + std::to_string(event.subject);
    }
    std::string detail = eventName(event.type);
    if (event.subject && event.subject != event.sender) {
        detail += " #" + std::to_string(event.subject);
    }
    return detail;
}

int drawEvents(Rectangle box, const Session& app) {
    card(box);
    const float s = ui;
    const float x = box.x + 18.f * s;
    const float pulse = .5f + .5f * std::sin(static_cast<float>(GetTime()) * 3.f);
    DrawCircleV({x + 3.f * s, box.y + 19.f * s}, 3.f * s,
                Fade(Lime, .25f + .55f * pulse));
    label(app.radioOnly ? "Broadcasts" : "Activity", x + 12.f * s, box.y + 9.f * s,
          SectionSize * s, Ink, true, .005f);

    int mode = app.radioOnly ? 0 : 1;
    const Rectangle track{box.x + box.width - 18.f * s - 108.f * s,
                          box.y + 11.f * s, 108.f * s, 26.f * s};
    rounded(track, 8.f * s, Color{235, 238, 231, 255});
    constexpr const char* modes[] = {"RADIO", "ALL"};
    const float segW = (track.width - 6.f * s) / 2.f;
    for (int i = 0; i < 2; ++i) {
        const Rectangle seg{track.x + 3.f * s + i * segW, track.y + 3.f * s,
                            segW, track.height - 6.f * s};
        const bool on = mode == i;
        if (on) rounded(seg, 6.f * s, Ink);
        centerIn(seg, modes[i], 13.f * s, on ? Lime : Secondary, true, .08f);
        if (selectionPressed(over(seg))) mode = i;
    }

    const auto& events = app.simulation.eventHistory();
    const float rowH = 30.5f * s;
    float y = box.y + 48.f * s;
    int shown = 0;
    for (auto it = events.rbegin(); it != events.rend() && y + rowH <= box.y + box.height - 3.f * s;
         ++it) {
        const Event& event = *it;
        if (app.radioOnly && event.type != EventType::Spotted) continue;

        if (event.sender == app.selected) {
            rounded({x - 8.f * s, y - 2.f * s, box.width - 20.f * s, rowH - 2.f * s},
                    6.f * s, Fade(Lime, .20f));
        }
        DrawCircleV({x + 2.5f * s, y + rowH * .46f}, 2.4f * s, teamColor(event.team));
        const std::string sender = std::string(event.team == Team::A ? "A " : "B ")
                                 + std::to_string(event.sender);
        label(sender, x + 10.f * s, y + (rowH - 17.f * s) * .5f - s,
              17.f * s, teamText(event.team), true, .01f);
        label(eventDetail(event), x + 98.f * s, y + (rowH - 17.f * s) * .5f - s,
              17.f * s, Ink);
        monoRight("T" + std::to_string(event.tick),
                  box.x + box.width - 18.f * s, y + (rowH - 14.f * s) * .5f,
                  14.f * s, Muted);
        y += rowH;
        ++shown;
    }
    if (!shown) {
        label(app.radioOnly ? "Awaiting radio contact" : "No recent events",
              x, box.y + 52.f * s, 15.f * s, Muted);
    }

    return mode == (app.radioOnly ? 0 : 1) ? -1 : mode;
}

void drawFooter(const Session& app, float width, float height) {
    const float s = ui;
    const float y = height - 32.f * s;
    std::string hint = "Click a unit  /  Drag to box-select  /  Esc releases";
    Color hintColor = Secondary;
    const auto awaiting = app.awaitingSelection();
    if (app.pendingDirectiveError) {
        hint = "Waiting for host confirmation";
    } else if (awaiting != OrderSelection::None ||
               (app.commandTeam && !app.commandFeedback.empty())) {
        hint = *app.commandTeam == Team::A ? "A  /  " : "B  /  ";
        if (!app.commandFeedback.empty()) hint += app.commandFeedback;
        else hint += awaiting == OrderSelection::Area
            ? "Drag to select a rally area  /  Esc cancels"
            : "Drag around enemies  /  Base takes priority  /  Esc cancels";
        hintColor = LimeDeep;
    } else if (app.box.active && app.box.moved) {
        hint = app.box.locked
            ? "Release to keep unit #" + std::to_string(app.box.locked)
            : "Drag over a unit to catch it";
        hintColor = LimeDeep;
    }
    label(hint, 22.f, y, 17.f * s, hintColor, false, .01f);
    std::string keys = app.online ? "F  15x" : "Space  Pause   N  Step   R  New seed   F  15x";
    keys += "   M  Menu";
    right(keys,
          width - 22.f, y, 17.f * s, Secondary, false, .01f);
}

void drawVoiceStatus(const VoiceCommands& voice, double now, float width) {
    const char* message = voice.message(now);
    const float size = 15.f * ui;
    if (!message) {
        const std::string hint = "Hold Space to speak";
        label(hint, (width - textWidth(hint, size, true)) * .5f, 22.f * ui, size, Secondary, true);
        return;
    }
    const float bars = voice.capturing() ? 64.f * ui : 0.f;
    const float padding = 12.f * ui;
    const float w = textWidth(message, size, true) + 2.f * padding + bars;
    const Rectangle box{(width - w) * .5f, 12.f * ui, w, 34.f * ui};
    rounded(box, 10.f * ui, Ink);
    if (voice.capturing()) {
        float x = box.x + padding;
        for (float level : voice.levels()) {
            const float h = (2.f + 20.f * level) * ui;
            rounded({x, box.y + (box.height - h) * .5f, 3.f * ui, h}, 1.5f * ui, Lime);
            x += 5.f * ui;
        }
    }
    label(message, box.x + padding + bars, box.y + (box.height - size) * .5f - ui,
          size, Mist, true);
}

// ---------------------------------------------------------------------------
// Input
// ---------------------------------------------------------------------------
Pos hoveredCell(const Layout& l) {
    if (!over(l.field)) return {-1, -1};
    return {static_cast<int>((mouse.x - l.field.x) / l.cell),
            static_cast<int>((mouse.y - l.field.y) / l.cell)};
}

void commandBoxInput(const Layout& l, Session& app, OrderSelection awaiting, float viewScale) {
    if (!app.box.command) app.box = {};
    if (selectionPressed(over(l.field))) {
        app.box.active = true;
        app.box.command = true;
        app.box.start = mouse;
        app.box.current = mouse;
        app.commandFeedback.clear();
    }
    if (!app.box.active) return;
    app.box.current = mouse;
    const auto bounds = between(app.box.start, mouse);
    app.box.moved |= std::hypot(bounds.width, bounds.height) >= 8.f / viewScale;
    const Team team = *app.commandTeam;
    const auto box = clampTo(bounds, l.field);
    if (app.box.moved && awaiting == OrderSelection::EnemyTarget) {
        if (app.box.locked && !findDrone(app, app.box.locked)) app.box.locked = 0;
        if (!app.box.locked) app.box.locked = firstCaught(l, app, box, team);
    }
    if (IsMouseButtonDown(MOUSE_BUTTON_LEFT)) return;
    const bool dragged = app.box.moved;
    const int locked = app.box.locked;
    app.box = {};
    if (!IsMouseButtonReleased(MOUSE_BUTTON_LEFT) || !dragged) return;

    if (awaiting == OrderSelection::EnemyTarget) {
        constexpr char rejection[] = "No available enemy target. Drag again.";
        const bool baseSelected = CheckCollisionPointRec(center(l, enemyBase(app, team).pos), box);
        if ((baseSelected || locked) &&
            app.sendDirective(team, EnemySelection{baseSelected ? EnemyBaseTargetId : locked}, rejection))
            return;
        app.commandFeedback = rejection;
        return;
    }

    const auto cell = [&](float x, float y) -> Pos {
        return {std::clamp(static_cast<int>((x - l.field.x) / l.cell), 0, W - 1),
                std::clamp(static_cast<int>((y - l.field.y) / l.cell), 0, H - 1)};
    };
    if (box.width == 0.f || box.height == 0.f) {
        app.commandFeedback = "Drag a rectangle to select a rally area.";
        return;
    }
    const CommandArea area{cell(box.x, box.y),
                           cell(std::nextafter(box.x + box.width, box.x),
                                std::nextafter(box.y + box.height, box.y))};
    constexpr char rejection[] = "Choose a reachable area with room for the team.";
    if (!app.sendDirective(team, area, rejection)) app.commandFeedback = rejection;
}

void boardInput(const Layout& l, Session& app, float viewScale) {
    const auto awaiting = app.awaitingSelection();
    if (awaiting != OrderSelection::None) {
        if (IsKeyPressed(KEY_ESCAPE)) {
            app.sendDirective(*app.commandTeam, TeamOrder::Hold);
            app.box = {};
        } else {
            commandBoxInput(l, app, awaiting, viewScale);
        }
        return;
    }
    if (app.box.command) app.box = {};
    if (IsKeyPressed(KEY_ESCAPE)) {
        app.box = BoxSelect{};
        app.select(0);
    }

    if (selectionPressed(over(l.field))) {
        app.box.active = true;
        app.box.moved = false;
        app.box.start = mouse;
        app.box.current = mouse;
        app.box.locked = 0;
        app.box.pressed = pickUnit(l, app, mouse, l.cell * .95f);
    }

    if (app.box.active) {
        if (IsMouseButtonDown(MOUSE_BUTTON_LEFT)) {
            app.box.current = mouse;
            const float dx = mouse.x - app.box.start.x;
            const float dy = mouse.y - app.box.start.y;
            const float threshold = 8.f / viewScale;
            if (!app.box.moved && dx * dx + dy * dy >= threshold * threshold) {
                app.box.moved = true;
            }

            if (app.box.moved) {
                if (app.box.locked && !findDrone(app, app.box.locked)) app.box.locked = 0;
                if (!app.box.locked) {
                    const Rectangle r = clampTo(between(app.box.start, app.box.current), l.field);
                    const int caught = firstCaught(l, app, r);
                    if (caught) {
                        app.box.locked = caught;
                        if (caught != app.selected) app.select(caught);
                    }
                }
            }
        } else if (IsMouseButtonReleased(MOUSE_BUTTON_LEFT)) {
            // A click that shook a few pixels still selects the unit under the
            // press. A real drag keeps the first unit it caught.
            if (!app.box.moved && !app.box.locked) {
                const int id = app.box.pressed;
                app.select(id == app.selected ? 0 : id);
            } else if (!app.box.locked && app.box.pressed
                       && app.box.pressed != app.selected) {
                app.select(app.box.pressed);
            }
            app.box = BoxSelect{};
        } else {
            // Focus loss or a cancelled release: never leave a ghost marquee.
            app.box = BoxSelect{};
        }
    }

    const Drone* drone = app.inspected();
    if (!drone || app.simulation.controlledId() != drone->id) return;
    const int id = drone->id;
    const Kind kind = drone->kind;
    if (IsKeyPressed(KEY_E)) {
        if (kind == Kind::Bomber) {
            app.feedback = app.simulation.submit({id, {}, Action::DropBomb})
                ? "Bomb queued" : "Bomb spent";
        } else if (kind == Kind::Ram) {
            app.simulation.submit({id, {}, Action::ToggleRam});
            app.feedback.clear();
        }
        return;
    }
    Pos delta{};
    if (IsKeyPressed(KEY_LEFT)) delta = {-1, 0};
    else if (IsKeyPressed(KEY_RIGHT)) delta = {1, 0};
    else if (IsKeyPressed(KEY_UP)) delta = {0, -1};
    else if (IsKeyPressed(KEY_DOWN)) delta = {0, 1};
    else return;
    const auto action = IsKeyDown(KEY_LEFT_SHIFT) || IsKeyDown(KEY_RIGHT_SHIFT)
        ? Action::Fire : Action::Move;
    if (app.simulation.submit({id, delta, action})) {
        app.feedback = action == Action::Fire ? "Laser queued" : "Move queued";
    } else if (action == Action::Fire) {
        app.feedback = kind == Kind::Ram ? "E pursues the marked target" : "E drops bomb";
    }
}

enum class MenuScreen { Modes, Maps, Host, Join };
enum class MenuAction { None, Local, Host, SelectMap, OpenJoin, Connect, Back };

constexpr std::size_t MaxAddressLength = 21;
constexpr std::size_t MapCardsPerPage = 4;
constexpr float MenuCardHeight = 516.f;

struct Menu {
    MenuScreen screen = MenuScreen::Modes;
    std::size_t mapPage = 0, mapIndex = 0;
    std::array<float, MapCardsPerPage> mapHover{};
    bool hosting = false;
    std::string address, notice;
    std::size_t caret = 0, addressIndex = 0;
    bool focus = false, selectAll = false;
    double copiedAt = -10.;
};

bool addressChar(int ch) { return (ch >= '0' && ch <= '9') || ch == '.' || ch == ':'; }

// raylib routes printable input through GetCharPressed(), which stays silent
// while an IME owns the keyboard (a common case on a Chinese Windows desktop).
// These key codes still arrive, so the address field can rebuild the character.
int addressKeyChar(int key, bool shift) {
    if (key >= KEY_ZERO && key <= KEY_NINE) return key;
    if (key >= KEY_KP_0 && key <= KEY_KP_9) return '0' + (key - KEY_KP_0);
    if (key == KEY_PERIOD || key == KEY_KP_DECIMAL) return '.';
    if (key == KEY_SEMICOLON) return shift ? ':' : ';';
    return 0;
}

void insertAddress(Menu& menu, int ch) {
    if (!addressChar(ch)) return;
    if (menu.selectAll) {
        menu.address.clear();
        menu.caret = 0;
        menu.selectAll = false;
    }
    if (menu.address.size() >= MaxAddressLength) return;
    menu.caret = std::min(menu.caret, menu.address.size());
    menu.address.insert(menu.caret, 1, static_cast<char>(ch));
    ++menu.caret;
}

void setAddress(Menu& menu, const std::string& text) {
    std::string clean;
    for (char ch : text) {
        if (addressChar(static_cast<unsigned char>(ch)) && clean.size() < MaxAddressLength)
            clean.push_back(ch);
    }
    if (clean.empty()) return;   // Ignore clipboards that hold no address text.
    menu.address = std::move(clean);
    menu.caret = menu.address.size();
    menu.selectAll = false;
}

void editAddress(Menu& menu) {
    const bool shortcut = IsKeyDown(KEY_LEFT_CONTROL) || IsKeyDown(KEY_RIGHT_CONTROL)
        || IsKeyDown(KEY_LEFT_SUPER) || IsKeyDown(KEY_RIGHT_SUPER);
    const bool shift = IsKeyDown(KEY_LEFT_SHIFT) || IsKeyDown(KEY_RIGHT_SHIFT);

    if (shortcut && IsKeyPressed(KEY_A)) {
        menu.selectAll = !menu.address.empty();
        menu.caret = menu.address.size();
    }
    if (shortcut && IsKeyPressed(KEY_V)) {
        if (const char* clipboard = GetClipboardText()) setAddress(menu, clipboard);
    }
    if (IsKeyPressed(KEY_BACKSPACE) || IsKeyPressedRepeat(KEY_BACKSPACE)) {
        if (menu.selectAll) {
            menu.address.clear();
            menu.caret = 0;
            menu.selectAll = false;
        } else if (menu.caret > 0) {
            menu.address.erase(menu.caret - 1, 1);
            --menu.caret;
        }
    }
    if (IsKeyPressed(KEY_DELETE) || IsKeyPressedRepeat(KEY_DELETE)) {
        if (menu.selectAll) {
            menu.address.clear();
            menu.caret = 0;
            menu.selectAll = false;
        } else if (menu.caret < menu.address.size()) {
            menu.address.erase(menu.caret, 1);
        }
    }
    const bool left = IsKeyPressed(KEY_LEFT) || IsKeyPressedRepeat(KEY_LEFT);
    const bool rightKey = IsKeyPressed(KEY_RIGHT) || IsKeyPressedRepeat(KEY_RIGHT);
    if (left || rightKey) {
        menu.selectAll = false;
        if (left && menu.caret > 0) --menu.caret;
        if (rightKey && menu.caret < menu.address.size()) ++menu.caret;
    }
    if (IsKeyPressed(KEY_HOME)) {
        menu.caret = 0;
        menu.selectAll = false;
    }
    if (IsKeyPressed(KEY_END)) {
        menu.caret = menu.address.size();
        menu.selectAll = false;
    }

    int typed = 0;
    for (int ch = GetCharPressed(); ch; ch = GetCharPressed()) {
        if (shortcut || !addressChar(ch)) continue;
        insertAddress(menu, ch);
        ++typed;
    }
    // An empty character queue usually means the platform is composing text.
    // Digits and dots still arrive as key codes, so read them as a fallback
    // instead of losing the keystroke.
    if (!typed) {
        for (int key = GetKeyPressed(); key; key = GetKeyPressed()) {
            if (shortcut) continue;
            insertAddress(menu, addressKeyChar(key, shift));
        }
    }
}

// Text input runs before the frame is drawn, so a keystroke is never lost
// between polling and rendering.
void updateMenu(Menu& menu, const IOnlineMatch* match) {
    const bool editing = menu.screen == MenuScreen::Join && !match;
    if (!editing) {
        menu.focus = false;
        return;
    }
    if (IsKeyPressed(KEY_TAB)) {
        menu.focus = !menu.focus;
        menu.selectAll = false;
    }
    if (menu.focus) editAddress(menu);
}

// ---------------------------------------------------------------------------
// Menu layout and chrome
// ---------------------------------------------------------------------------
struct MenuFrame {
    float s;
    Rectangle form, art;
};

MenuFrame menuFrame(float width, float height) {
    MenuFrame f{};
    f.s = std::clamp(height / 900.f, 1.f, 1.22f);
    const float margin = std::max(40.f * f.s, (width - 1320.f * f.s) * .5f);
    const float contentW = width - margin * 2.f;
    const float gap = 24.f * f.s;
    const float artW = std::clamp(contentW * .38f, 340.f * f.s, 480.f * f.s);
    const float formW = contentW - artW - gap;
    const float cardH = MenuCardHeight * f.s;
    const float top = 104.f * f.s;
    const float bottom = height - 76.f * f.s;
    const float y = top + std::max(0.f, (bottom - top - cardH) * .5f);
    f.form = {margin, y, formW, cardH};
    f.art = {margin + formW + gap, y, artW, cardH};
    return f;
}

// ---------------------------------------------------------------------------
// Menu swarm. A small school of dots drifts over the paper backdrop. The
// pointer pulls nearby dots into a loose orbit and drags a wake behind it, so
// moving the mouse feels like disturbing a shoal of drones. Links only join
// close neighbours, which keeps the whole effect a few hundred primitives.
// ---------------------------------------------------------------------------
constexpr int SwarmCount = 84;
constexpr float SwarmInfluence = 500.f;
constexpr float SwarmLink = 78.f;

struct SwarmDot {
    Vector2 pos{}, prev{}, vel{}, home{};
    float size = 2.f;
    float phase = 0.f;
    float tint = 0.f;
};

struct MenuSwarm {
    std::array<SwarmDot, SwarmCount> dots{};
    Vector2 pointer{}, anchor{};
    float width = 0.f, height = 0.f;
    Rectangle keepOutA{}, keepOutB{};
    int active = SwarmCount;
    bool ready = false;

    bool covered(Vector2 p) const {
        return CheckCollisionPointRec(p, keepOutA) || CheckCollisionPointRec(p, keepOutB);
    }

    void seed(float w, float h) {
        std::mt19937 rng(0x5C9D1u);
        std::uniform_real_distribution<float> unit(0.f, 1.f);
        width = std::max(1.f, w);
        height = std::max(1.f, h);
        for (SwarmDot& dot : dots) {
            // Homes sit in the open paper around the cards, so the school is
            // visible instead of being hidden behind the two panels.
            Vector2 home{};
            for (int attempt = 0; attempt < 48; ++attempt) {
                home = {unit(rng) * width, unit(rng) * height};
                if (!covered(home)) break;
            }
            dot.home = home;
            dot.pos = dot.home;
            dot.prev = dot.pos;
            dot.vel = {(unit(rng) - .5f) * 20.f, (unit(rng) - .5f) * 20.f};
            dot.size = 1.3f + unit(rng) * 1.4f;
            dot.phase = unit(rng) * 6.2831853f;
            dot.tint = unit(rng);
        }
        pointer = GetMousePosition();
        anchor = pointer;
        ready = true;
    }

    void fit(float w, float h) {
        if (!ready) {
            seed(w, h);
            return;
        }
        if (std::fabs(w - width) < .5f && std::fabs(h - height) < .5f) return;
        const float sx = width > 0.f ? w / width : 1.f;
        const float sy = height > 0.f ? h / height : 1.f;
        for (SwarmDot& dot : dots) {
            dot.pos = {dot.pos.x * sx, dot.pos.y * sy};
            dot.prev = dot.pos;
            dot.home = {dot.home.x * sx, dot.home.y * sy};
        }
        width = std::max(1.f, w);
        height = std::max(1.f, h);
    }

    void update(float w, float h, float dt, Rectangle keepA, Rectangle keepB) {
        keepOutA = keepA;
        keepOutB = keepB;
        fit(w, h);
        // Keep the school sparse: only as many dots as the open paper can hold
        // without turning the backdrop into noise.
        const float open = std::max(0.f, w * h - keepA.width * keepA.height
                                            - keepB.width * keepB.height);
        active = static_cast<int>(std::clamp(open / 7800.f, 40.f,
                                             static_cast<float>(SwarmCount)));
        dt = std::clamp(dt, 0.f, .05f);
        if (dt <= 0.f) return;

        const float now = static_cast<float>(GetTime());
        const Vector2 raw = GetMousePosition();
        const float ease = 1.f - std::exp(-14.f * dt);
        pointer.x += (raw.x - pointer.x) * ease;
        pointer.y += (raw.y - pointer.y) * ease;
        Vector2 flow{(pointer.x - anchor.x) / dt, (pointer.y - anchor.y) / dt};
        anchor = pointer;
        float flowLen = std::sqrt(flow.x * flow.x + flow.y * flow.y);
        if (flowLen > 2400.f) {
            flow.x *= 2400.f / flowLen;
            flow.y *= 2400.f / flowLen;
            flowLen = 2400.f;
        }
        const float rush = flowLen / 2400.f;
        const float damping = std::exp(-2.6f * dt);

        for (SwarmDot& dot : dots) {
            dot.prev = dot.pos;
            Vector2 acc{};
            // Loose home anchor, so the school returns once the pointer leaves.
            acc.x += (dot.home.x - dot.pos.x) * 2.4f;
            acc.y += (dot.home.y - dot.pos.y) * 2.4f;
            // Slow idle wander keeps the backdrop alive when the mouse is still.
            acc.x += std::cos(now * .65f + dot.phase) * 10.f;
            acc.y += std::sin(now * .85f + dot.phase * 1.6f) * 10.f;

            const float dx = pointer.x - dot.pos.x;
            const float dy = pointer.y - dot.pos.y;
            const float dist = std::sqrt(dx * dx + dy * dy);
            if (dist > .01f && dist < SwarmInfluence) {
                const float reach = 1.f - dist / SwarmInfluence;
                const Vector2 dir{dx / dist, dy / dist};
                // Spring towards a ring around the pointer: too near is pushed
                // out firmly, too far is pulled back in gently.
                const float ring = 42.f + dot.size * 15.f;
                const float err = dist - ring;
                const float spring = err > 0.f ? 15.f : 46.f;
                acc.x += dir.x * err * spring * reach;
                acc.y += dir.y * err * spring * reach;
                // A shared tangential push turns the crowd into a vortex.
                const float swirl = (120.f + 300.f * rush) * reach;
                acc.x += -dir.y * swirl;
                acc.y += dir.x * swirl;
                // The pointer drags its wake along with it.
                acc.x += flow.x * .16f * reach;
                acc.y += flow.y * .16f * reach;
            }

            dot.vel.x = (dot.vel.x + acc.x * dt) * damping;
            dot.vel.y = (dot.vel.y + acc.y * dt) * damping;
            const float speed = std::sqrt(dot.vel.x * dot.vel.x + dot.vel.y * dot.vel.y);
            const float cap = 190.f + dot.size * 30.f;
            if (speed > cap) {
                dot.vel.x *= cap / speed;
                dot.vel.y *= cap / speed;
            }
            dot.pos.x += dot.vel.x * dt;
            dot.pos.y += dot.vel.y * dt;
            if (dot.pos.x < -12.f) {
                dot.pos.x = -12.f;
                dot.vel.x = std::fabs(dot.vel.x) * .4f;
            } else if (dot.pos.x > width + 12.f) {
                dot.pos.x = width + 12.f;
                dot.vel.x = -std::fabs(dot.vel.x) * .4f;
            }
            if (dot.pos.y < -12.f) {
                dot.pos.y = -12.f;
                dot.vel.y = std::fabs(dot.vel.y) * .4f;
            } else if (dot.pos.y > height + 12.f) {
                dot.pos.y = height + 12.f;
                dot.vel.y = -std::fabs(dot.vel.y) * .4f;
            }
        }
    }

    void draw() const {
        if (!ready) return;
        DrawCircleGradient(static_cast<int>(pointer.x), static_cast<int>(pointer.y), 150.f,
                           Fade(Cyan, .05f), Fade(Cyan, 0.f));
        for (int i = 0; i < active; ++i) {
            int linked = 0;
            for (int j = i + 1; j < active; ++j) {
                const float dx = dots[i].pos.x - dots[j].pos.x;
                const float dy = dots[i].pos.y - dots[j].pos.y;
                const float d2 = dx * dx + dy * dy;
                if (d2 > SwarmLink * SwarmLink) continue;
                const float alpha = (1.f - std::sqrt(d2) / SwarmLink) * .12f;
                DrawLineEx(dots[i].pos, dots[j].pos, 1.f,
                           Color{58, 92, 80, static_cast<unsigned char>(alpha * 255.f)});
                if (++linked >= 3) break;
            }
        }
        for (int i = 0; i < active; ++i) {
            const SwarmDot& dot = dots[i];
            const Color tone = dot.tint < .58f ? BrandGreen
                             : dot.tint < .84f ? CyanDark : LimeDeep;
            DrawCircleV({dot.pos.x, dot.pos.y + 1.4f}, dot.size * 2.5f, Fade(Ink, .035f));
            DrawCircleV(dot.pos, dot.size * 2.4f, Fade(tone, .10f));
            DrawLineEx(dot.prev, dot.pos, std::max(1.f, dot.size * .8f), Fade(tone, .30f));
            DrawCircleV(dot.pos, dot.size, Fade(tone, .80f));
        }
    }
};

MenuSwarm swarm;

void drawMenuBackdrop(float width, float height) {
    DrawRectangleGradientV(0, 0, static_cast<int>(width), static_cast<int>(height),
                           Color{247, 246, 240, 255}, Color{231, 234, 226, 255});
    const float step = 30.f * ui;
    for (float y = 14.f; y < height; y += step) {
        for (float x = 14.f; x < width; x += step) {
            DrawRectangle(static_cast<int>(x), static_cast<int>(y), 1, 1,
                          Color{20, 30, 28, 11});
        }
    }
    DrawCircleGradient(static_cast<int>(width * .74f), static_cast<int>(height * .24f),
                       std::min(width, height) * .52f, Fade(Lime, .18f), Fade(Lime, 0));
    DrawCircleGradient(static_cast<int>(width * .16f), static_cast<int>(height * .88f),
                       std::min(width, height) * .46f, Fade(Cyan, .08f), Fade(Cyan, 0));
}

void drawMenuChrome(float height, const MenuFrame& f, bool network, bool choosingMap) {
    const float s = f.s;
    const float left = f.form.x;
    const float top = 32.f * s;
    const float markSize = 46.f * s;

    // Wordmark mark: a dark tile holding a 3x3 grid of lime nodes.
    const Rectangle mark{left, top, markSize, markSize};
    rounded(mark, 12.f * s, Ink);
    outline(inset(mark, 1.f), 11.f * s, 1.f, Fade(RAYWHITE, .08f));
    const float nodePad = markSize * .27f;
    const float nodeStep = (markSize - nodePad * 2.f) / 2.f;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            const bool core = i == 1 && j == 1;
            DrawCircleV({mark.x + nodePad + i * nodeStep, mark.y + nodePad + j * nodeStep},
                        std::max(1.3f, markSize * .05f), core ? Lime : Fade(Lime, .5f));
        }
    }

    const float wordSize = 40.f * s;
    const float wordX = mark.x + markSize + 16.f * s;
    const float wordY = mark.y + (markSize - wordSize) * .5f - 2.f * s;
    label("Sky", wordX, wordY, wordSize, Ink, true, .005f);
    label("Grid", wordX + textWidth("Sky", wordSize, true, .005f), wordY, wordSize,
          BrandGreen, true, .005f);

    const std::string scope = network ? "LOCAL & LAN" : "LOCAL ONLY";
    const float chipSize = 13.5f * s;
    const float chipW = textWidth(scope, chipSize, true, .12f) + 44.f * s;
    const Rectangle chip{f.art.x + f.art.width - chipW - 40.f * s,
                         top + (markSize - 30.f * s) * .5f, chipW, 30.f * s};
    rounded(chip, 15.f * s, Fade(Surface, .8f));
    outline(chip, 15.f * s, 1.f, Border);
    DrawCircleV({chip.x + 14.f * s, chip.y + chip.height * .5f}, 3.5f * s,
                network ? LimeDeep : Muted);
    label(scope, chip.x + 24.f * s, chip.y + (chip.height - chipSize) * .5f - s, chipSize,
          Secondary, true, .12f);

    const float hintSize = 17.f * s;
    const float y = height - 38.f * s;
    label(choosingMap ? "Click a map    ESC back" : "ENTER select    ESC back",
          left, y, hintSize, Secondary, false, .02f);
    right("SkyGrid V1.0   24 x 14 arena   220 ms tick", f.art.x + f.art.width, y, hintSize,
          Muted, false, .02f);
}

bool menuButton(Rectangle box, const std::string& title, const std::string& caption,
                const char* key, bool primary, bool enabled = true) {
    const float s = ui;
    const bool hover = enabled && over(box);
    Color fill = Surface;
    if (!enabled) fill = Color{236, 239, 232, 255};
    else if (primary) fill = hover ? Color{212, 245, 134, 255} : Lime;
    else fill = hover ? Color{243, 248, 232, 255} : Surface;
    // A soft drop shadow lifts the primary action off the card.
    if (primary && enabled)
        rounded({box.x, box.y + 4.f * s, box.width, box.height}, 14.f * s, Fade(LimeDeep, .18f));
    rounded(box, 14.f * s, fill);
    outline(box, 14.f * s, 1.f, primary ? Fade(Ink, .14f) : Border);

    const float x = box.x + 24.f * s;
    const float titleSize = 26.f * s;
    const float captionSize = 17.f * s;
    const float block = caption.empty() ? titleSize : titleSize + 6.f * s + captionSize;
    const float y = box.y + (box.height - block) * .5f - 1.5f * s;
    label(title, x, y, titleSize, enabled ? Ink : Fade(Secondary, .65f), true, .005f);
    if (!caption.empty())
        label(caption, x, y + titleSize + 6.f * s, captionSize,
              enabled ? (primary ? Fade(Ink, .74f) : Secondary) : Fade(Secondary, .5f),
              false, .01f);

    if (key) {
        const float keySize = 14.f * s;
        const float keyW = std::max(46.f * s, textWidth(key, keySize, true, .10f) + 18.f * s);
        const Rectangle tag{box.x + box.width - 14.f * s - keyW,
                            box.y + (box.height - 28.f * s) * .5f, keyW, 28.f * s};
        rounded(tag, 8.f * s, primary ? Fade(Ink, .12f) : Fade(Ink, .04f));
        centerIn(tag, key, keySize, primary ? Fade(Ink, .78f) : Secondary, true, .10f);
    }
    return selectionPressed(hover);
}

bool ghostButton(Rectangle box, const std::string& text) {
    const float s = ui;
    const bool hover = over(box);
    if (hover) rounded(box, 10.f * s, Fade(Ink, .05f));
    const float size = 19.f * s;
    label(text, box.x + (box.width - textWidth(text, size, true, .02f)) * .5f,
          box.y + (box.height - size) * .5f - s, size, hover ? Ink : Secondary, true, .02f);
    return selectionPressed(hover);
}

// Draws the eyebrow, headline, subtitle and rule; returns the top of the body.
float formHeading(const MenuFrame& f, const char* eyebrow, const std::string& title,
                  const std::string& subtitle) {
    const float s = f.s;
    const float x = f.form.x + 38.f * s;
    const float rightEdge = f.form.x + f.form.width - 38.f * s;
    float y = f.form.y + 36.f * s;
    micro(eyebrow, x, y, 14.f * s, Secondary);
    y += 22.f * s;
    label(title, x, y, 44.f * s, Ink, true, .005f);
    y += 58.f * s;
    if (!subtitle.empty()) {
        label(subtitle, x, y, 20.f * s, Secondary, false, .005f);
        y += 32.f * s;
    }
    DrawLineEx({x, y}, {rightEdge, y}, 1.f, Hairline);
    return y + 24.f * s;
}

std::size_t caretAt(const std::string& text, float x, float textX, float size) {
    std::size_t best = 0;
    float bestDistance = 1e9f;
    for (std::size_t i = 0; i <= text.size(); ++i) {
        const float distance = std::fabs(textX + monoWidth(text.substr(0, i), size) - x);
        if (distance < bestDistance) {
            bestDistance = distance;
            best = i;
        }
    }
    return best;
}

void drawAddressField(Rectangle box, Menu& menu, bool enabled) {
    const float s = ui;
    const float textSize = 26.f * s;
    const float textX = box.x + 20.f * s;
    const float textY = box.y + (box.height - textSize) * .5f - s;
    const bool focused = enabled && menu.focus;

    rounded(box, 12.f * s, enabled ? Color{255, 255, 253, 255} : Color{238, 241, 234, 255});
    outline(box, 12.f * s, focused ? 2.f : 1.f, focused ? BrandGreen : Border);

    const Rectangle paste{box.x + box.width - 82.f * s, box.y + 11.f * s, 68.f * s,
                          box.height - 22.f * s};
    const bool pasteHover = enabled && over(paste);
    if (selectionPressed(enabled && over(box))) {
        menu.focus = true;
        if (pasteHover) {
            if (const char* clipboard = GetClipboardText()) setAddress(menu, clipboard);
        } else {
            menu.selectAll = false;
            menu.caret = caretAt(menu.address, mouse.x, textX, textSize);
        }
    }
    rounded(paste, 9.f * s, pasteHover ? Fade(Lime, .65f) : Fade(Ink, .05f));
    centerIn(paste, "Paste", 14.5f * s, pasteHover ? Ink : Secondary, true, .02f);

    const bool placeholder = menu.address.empty();
    const std::string shown = placeholder ? "192.168.1.20:47624" : menu.address;
    if (menu.selectAll && !placeholder) {
        rounded({textX - 4.f * s, box.y + 10.f * s,
                 monoWidth(shown, textSize) + 8.f * s, box.height - 20.f * s},
                6.f * s, Fade(Lime, .45f));
    }
    monoLabel(shown, textX, textY, textSize, placeholder ? Muted : Ink);

    if (focused) {
        const float caretX = textX + (placeholder
            ? 0.f : monoWidth(menu.address.substr(0, menu.caret), textSize));
        const bool blinking = menu.selectAll || std::fmod(GetTime(), 1.0) < .55;
        if (blinking)
            DrawRectangleRec({caretX + s, box.y + 14.f * s, 2.5f * s,
                              box.height - 28.f * s}, BrandGreen);
    }
}

MenuAction drawModesForm(const MenuFrame& f, const Menu& menu, bool network) {
    const float s = f.s;
    const float x = f.form.x + 38.f * s;
    const float inner = f.form.width - 76.f * s;
    float y = formHeading(f, "START A MATCH", "Choose a game mode",
                          "Local simulation, or a room on your network.");

    MenuAction action = MenuAction::None;
    if (menuButton({x, y, inner, 80.f * s}, "Single player",
                   "Simulate both teams on this computer", "ENTER", true))
        action = MenuAction::Local;
    y += 80.f * s + 14.f * s;
    const float half = (inner - 14.f * s) * .5f;
    if (menuButton({x, y, half, 72.f * s}, "Host match",
                   network ? "Share an address" : "Not in this build",
                   network ? "H" : nullptr, false, network))
        action = MenuAction::Host;
    if (menuButton({x + half + 14.f * s, y, half, 72.f * s}, "Join match",
                   network ? "Enter an address" : "Not in this build",
                   network ? "J" : nullptr, false, network))
        action = MenuAction::OpenJoin;
    y += 72.f * s + 18.f * s;
    label(menu.notice.empty()
              ? (network ? "Play together on a reachable network."
                         : "Multiplayer is disabled in this build.")
              : menu.notice,
          x, y, 17.f * s, menu.notice.empty() ? Muted : CoralDark, false, .01f);

    const float metaTop = f.form.y + f.form.height - 78.f * s;
    DrawLineEx({x, metaTop}, {x + inner, metaTop}, 1.f, Hairline);
    const float column = inner / 3.f;
    const char* values[3] = {"24 x 14", "3", "220 ms"};
    const char* captions[3] = {"GRID", "UNIT CLASSES", "TICK"};
    for (int i = 0; i < 3; ++i) {
        monoLabel(values[i], x + column * i, metaTop + 16.f * s, 19.f * s, Ink);
        label(captions[i], x + column * i, metaTop + 46.f * s, 12.5f * s, Muted, true, .14f);
    }
    return action;
}

void drawMapPreview(Rectangle box, const MapTerrain& terrain) {
    const float cell = box.width / W;
    DrawRectangleRec(box, Field);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const bool blocked = terrain[y * W + x];
            const Color ground = (x + y) % 2 ? Color{40, 58, 53, 255} : Color{36, 53, 49, 255};
            DrawRectangleRec({box.x + x * cell, box.y + y * cell, cell - .65f, cell - .65f},
                             blocked ? FieldText : ground);
        }
    }
    const float baseY = box.y + (H / 2 + .5f) * cell;
    DrawCircleV({box.x + .5f * cell, baseY}, cell * .36f, Cyan);
    DrawCircleV({box.x + (W - .5f) * cell, baseY}, cell * .36f, Coral);
}

void drawMapCard(Rectangle box, const MapDefinition& map, bool hover) {
    const float s = ui;
    rounded({box.x, box.y + 4.f * s, box.width, box.height}, 14.f * s, Fade(Ink, .08f));
    rounded(box, 14.f * s, hover ? Color{243, 248, 232, 255} : Paper);
    outline(box, 14.f * s, hover ? 2.f * s : 1.f, hover ? LimeDeep : Border);

    const float cell = box.width * .84f / W;
    drawMapPreview({box.x + box.width * .08f, box.y + box.height * .12f,
                    cell * W, cell * H}, map.blocked);
    centerCjkLabel({box.x, box.y + box.height * .65f, box.width, box.height * .16f},
                  map.name, map.englishName, std::min(28.f * s, box.height * .16f), Ink);
    const auto blocked = std::count(map.blocked.begin(), map.blocked.end(), true);
    centerIn({box.x, box.y + box.height * .81f, box.width, box.height * .13f},
             std::to_string(blocked) + " blocked cells", 15.f * s, Secondary);
}

MenuAction drawMapDialog(Menu& menu, const std::vector<MapDefinition>& maps,
                         float width, float height) {
    const float s = ui;
    const float gap = 20.f * s;
    const float padding = 32.f * s;
    const float panelWidth = std::min(width - 72.f * s, 1112.f * s);
    const float side = (panelWidth - 2.f * padding - (MapCardsPerPage - 1) * gap) / MapCardsPerPage;
    const float panelHeight = side + 174.f * s;
    const Rectangle panel{(width - panelWidth) * .5f, (height - panelHeight) * .5f,
                          panelWidth, panelHeight};
    const float left = panel.x + padding;
    const float top = panel.y + 24.f * s;

    DrawRectangleRec({0, 0, width, height}, Fade(Ink, .58f));
    card(panel, 20.f);
    label(menu.hosting ? "Host match" : "Single player", left, top, 17.f * s, Secondary);
    label("Choose a map", left, top + 24.f * s, 38.f * s, Ink, true);
    if (ghostButton({panel.x + panel.width - padding - 120.f * s, top,
                     120.f * s, 42.f * s}, "Back   ESC") || IsKeyPressed(KEY_ESCAPE))
        return MenuAction::Back;

    const std::size_t pages = maps.size() / MapCardsPerPage + 1; // Includes the placeholder.
    if (pages > 1) {
        const float y = panel.y + panel.height - 50.f * s;
        const bool previous = button({left, y, 100.f * s, 34.f * s}, "Previous",
                                     false, menu.mapPage > 0);
        const bool next = button({panel.x + panel.width - padding - 100.f * s, y,
                                  100.f * s, 34.f * s}, "Next",
                                 false, menu.mapPage + 1 < pages);
        if (previous || next) {
            menu.mapPage = previous ? menu.mapPage - 1 : menu.mapPage + 1;
            menu.mapHover = {};
        }
        centerIn({left, y, panel.width - 2.f * padding, 34.f * s},
                 std::to_string(menu.mapPage + 1) + " / " + std::to_string(pages),
                 16.f * s, Secondary);
    }

    const std::size_t first = menu.mapPage * MapCardsPerPage;
    const float blend = std::min(1.f, 16.f * GetFrameTime());
    MenuAction action = MenuAction::None;
    for (std::size_t slot = 0; slot < MapCardsPerPage && first + slot <= maps.size(); ++slot) {
        const std::size_t index = first + slot;
        const Rectangle box{left + slot * (side + gap), panel.y + 100.f * s, side, side};
        if (index == maps.size()) {
            rounded(box, 14.f * s, PaperDeep);
            dashedRect(inset(box, 12.f * s), 6.f * s, 5.f * s, 1.f, Border);
            centerCjkLabel(box, InDevelopment, "In development...", 21.f * s, Secondary);
            continue;
        }

        float& lift = menu.mapHover[slot];
        const bool hover = over(grow(box, lift * 8.f * s));
        lift += ((hover ? 1.f : 0.f) - lift) * blend;
        drawMapCard(grow(box, lift * 8.f * s), maps[index], hover);
        if (selectionPressed(hover)) {
            menu.mapIndex = index;
            action = MenuAction::SelectMap;
        }
    }
    return action;
}

MenuAction drawHostForm(const MenuFrame& f, Menu& menu, const IOnlineMatch& match) {
    const float s = f.s;
    const float x = f.form.x + 38.f * s;
    const float inner = f.form.width - 76.f * s;
    const auto& status = match.status();
    float y = formHeading(f, "MULTIPLAYER", "Host a room", status.message);

    const auto& addresses = status.addresses;
    if (!addresses.empty()) {
        const std::size_t index = std::min(menu.addressIndex, addresses.size() - 1);
        const std::string& address = addresses[index];
        micro("ROOM ADDRESS", x, y, 14.f * s, Secondary);
        y += 22.f * s;
        const Rectangle plate{x, y, inner, 66.f * s};
        rounded(plate, 14.f * s, Ink);
        outline(inset(plate, 1.f), 13.f * s, 1.f, Fade(RAYWHITE, .08f));
        monoLabel(address, plate.x + 20.f * s, plate.y + (66.f * s - 26.f * s) * .5f - s,
                  26.f * s, Lime);
        right("SHARE THIS", plate.x + plate.width - 20.f * s,
              plate.y + (66.f * s - 11.f * s) * .5f - s, 11.f * s, Fade(FieldText, .8f),
              true, .14f);
        y += 66.f * s + 16.f * s;

        const bool copied = GetTime() - menu.copiedAt < 1.8;
        if (menuButton({x, y, 220.f * s, 52.f * s}, copied ? "Copied" : "Copy address", "",
                       nullptr, true)) {
            SetClipboardText(address.c_str());
            menu.copiedAt = GetTime();
        }
        if (addresses.size() > 1 &&
            menuButton({x + 234.f * s, y, 210.f * s, 52.f * s}, "Next address", "", nullptr,
                       false)) {
            menu.addressIndex = (index + 1) % addresses.size();
        }
        y += 52.f * s + 20.f * s;

        const bool loopback = address.compare(0, 10, "127.0.0.1:") == 0;
        label(loopback ? "Both windows on this computer can use this address."
                       : "Keep this window open. Allow the game through your firewall.",
              x, y, 16.5f * s, Muted, false, .01f);
    } else {
        label("No network address is available yet.", x, y, 16.5f * s, Muted);
    }

    if (ghostButton({x, f.form.y + f.form.height - 64.f * s, 132.f * s, 44.f * s},
                    "Back   ESC"))
        return MenuAction::Back;
    return MenuAction::None;
}

MenuAction drawJoinForm(const MenuFrame& f, Menu& menu, const IOnlineMatch* match) {
    const float s = f.s;
    const float x = f.form.x + 38.f * s;
    const float inner = f.form.width - 76.f * s;
    float y = formHeading(f, "MULTIPLAYER", "Join a room",
                          "Use the address the host copied to you.");

    micro("ROOM ADDRESS", x, y, 14.f * s, Secondary);
    y += 22.f * s;
    const Rectangle field{x, y, inner, 66.f * s};
    drawAddressField(field, menu, match == nullptr);
    y += 66.f * s + 20.f * s;

    const bool ready = !match && !menu.address.empty();
    MenuAction action = MenuAction::None;
    if (menuButton({x, y, 210.f * s, 52.f * s}, match ? "Connecting" : "Connect", "",
                   "ENTER", true, ready) ||
        (ready && IsKeyPressed(KEY_ENTER)))
        action = MenuAction::Connect;
    label(match ? "Waiting for the host to answer." : "Or press Enter to connect.",
          x + 228.f * s, y + (52.f * s - 17.f * s) * .5f - s, 17.f * s, Muted);
    y += 52.f * s + 20.f * s;

    const std::string& note = match ? match->status().message : menu.notice;
    label(note.empty() ? "The address looks like 192.168.1.20:47624." : note, x, y,
          16.5f * s, !match && !note.empty() ? CoralDark : Secondary, false, .01f);

    if (ghostButton({x, f.form.y + f.form.height - 64.f * s, 132.f * s, 44.f * s},
                    match ? "Cancel   ESC" : "Back   ESC"))
        return MenuAction::Back;
    return action;
}

// The preview is drawn from fixed sample data. It only has to sell the idea of
// the arena, so the menu does not depend on a simulation instance.
void drawMenuArt(const MenuFrame& f, const Menu& menu) {
    const Rectangle box = f.art;
    const float s = f.s;
    const float pad = 24.f * s;
    rounded(box, 20.f * s, Field);
    outline(inset(box, 1.f), 19.f * s, 1.f, Fade(RAYWHITE, .07f));

    DrawCircleV({box.x + pad + 3.5f * s, box.y + pad + 8.f * s}, 3.5f * s, Lime);
    micro("ARENA PREVIEW", box.x + pad + 15.f * s, box.y + pad, 14.f * s, Fade(Lime, .9f));
    monoRight("24 x 14", box.x + box.width - pad, box.y + pad - 2.f * s, 14.f * s,
              Fade(FieldText, .9f));

    const int cols = 12, rows = 8;
    const float legendY = box.y + box.height - 80.f * s;
    const float gridTop = box.y + pad + 40.f * s;
    const float space = std::max(60.f * s, legendY - 16.f * s - gridTop);
    const float cell = std::floor(std::min((box.width - pad * 2.f) / cols, space / rows));
    const float gridW = cell * cols;
    const float gridH = cell * rows;
    const float gx = std::floor(box.x + (box.width - gridW) * .5f);
    const float gy = std::floor(gridTop + (space - gridH) * .5f);

    for (int y = 0; y < rows; ++y) {
        for (int x = 0; x < cols; ++x) {
            const Rectangle r{gx + x * cell, gy + y * cell, cell, cell};
            Color tone = (x + y) % 2 ? Color{25, 37, 35, 255} : Color{22, 33, 31, 255};
            const bool blocked = (x == 4 && (y == 2 || y == 3)) || (x == 8 && y == 5)
                || (x == 3 && y == 6);
            if (blocked) tone = {45, 60, 56, 255};
            DrawRectangleRec({r.x + 1.f, r.y + 1.f, r.width - 2.f, r.height - 2.f}, tone);
            if (blocked) {
                const float d = cell * .22f;
                DrawLineEx({r.x + d, r.y + r.height - d}, {r.x + r.width - d, r.y + d}, 1.f,
                           Fade(FieldText, .42f));
                DrawLineEx({r.x + d, r.y + d}, {r.x + r.width - d, r.y + r.height - d}, 1.f,
                           Fade(FieldText, .16f));
            }
        }
    }

    const auto cellCenter = [&](int x, int y) {
        return Vector2{gx + (x + .5f) * cell, gy + (y + .5f) * cell};
    };

    for (int i = 0; i < 2; ++i) {
        const int cx = i == 0 ? 0 : cols - 1;
        const int cy = i == 0 ? rows - 1 : 0;
        const Rectangle r{gx + cx * cell, gy + cy * cell, cell, cell};
        const Color accent = i == 0 ? Cyan : Coral;
        DrawCircleGradient(static_cast<int>(r.x + r.width * .5f),
                           static_cast<int>(r.y + r.height * .5f), cell * 1.6f,
                           Fade(accent, .16f), Fade(accent, 0));
        rounded(inset(r, 1.5f), 4.f * s, accent);
        const char* letter = i == 0 ? "A" : "B";
        const float letterSize = cell * .5f;
        label(letter, r.x + (r.width - textWidth(letter, letterSize, true)) * .5f,
              r.y + (r.height - letterSize) * .5f - s, letterSize, Ink, true);
    }

    // One laser shot and a handful of drones read as a live board at a glance.
    DrawLineEx(cellCenter(7, 4), cellCenter(5, 4), 1.6f * s, Fade(Gold, .55f));
    DrawCircleV(cellCenter(5, 4), cell * .13f, Fade(Gold, .9f));

    struct Preview { int x, y; Team team; Kind kind; bool selected; };
    const Preview previews[] = {
        {2, 5, Team::A, Kind::Ram, false},
        {6, 6, Team::A, Kind::Laser, true},
        {1, 3, Team::A, Kind::Bomber, false},
        {9, 2, Team::B, Kind::Ram, false},
        {7, 4, Team::B, Kind::Laser, false},
        {9, 6, Team::B, Kind::Bomber, false},
    };
    const float pulse = .5f + .5f * std::sin(static_cast<float>(GetTime()) * 2.6f);
    for (const Preview& item : previews) {
        const Vector2 p = cellCenter(item.x, item.y);
        const Color accent = teamColor(item.team);
        const float radius = cell * .30f;
        DrawCircleV(p, radius * 1.9f, Fade(accent, .06f));
        DrawCircleV(p, radius, Ink);
        DrawRing(p, radius - 1.f, radius + .2f, 0, 360, 24, accent);
        glyph(item.kind, p, cell * .16f, accent);
        if (item.selected) {
            DrawRing(p, radius + 3.f * s, radius + 3.6f * s + pulse, 0, 360, 28, Lime);
            cornerTicks(inset({p.x - cell * .5f, p.y - cell * .5f, cell, cell}, 2.f),
                        cell * .18f, 1.4f, Lime);
        }
    }

    // A slow scan line keeps the panel alive without stealing attention.
    const float scan = std::fmod(static_cast<float>(GetTime()) * .16f, 1.f);
    const float scanY = gy + scan * gridH;
    DrawRectangleRec({gx, scanY - cell * .5f, gridW, cell}, Fade(Lime, .035f));
    DrawRectangleRec({gx, scanY, gridW, 1.f}, Fade(Lime, .16f));

    float lx = gx;
    for (Kind kind : {Kind::Ram, Kind::Laser, Kind::Bomber}) {
        glyph(kind, {lx + cell * .16f, legendY + 6.f * s}, cell * .14f, Fade(FieldText, .85f));
        label(name(kind), lx + cell * .40f, legendY, 15.5f * s, Fade(Mist, .88f), false, .01f);
        lx += cell * .40f + textWidth(name(kind), 15.5f * s) + 24.f * s;
    }

    std::string caption = "Drag to select. Arrows command. E triggers.";
    if (menu.screen == MenuScreen::Host) caption = "Waiting for the other player to connect.";
    else if (menu.screen == MenuScreen::Join) caption = "Use the address the host copied to you.";
    label(caption, gx, box.y + box.height - 48.f * s, 15.5f * s, Fade(FieldText, .9f), false,
          .01f);
}

MenuAction drawMenu(Menu& menu, const std::vector<MapDefinition>& maps, const IOnlineMatch* match,
                    bool network, float width, float height) {
    const MenuFrame f = menuFrame(width, height);
    ui = f.s;
    mouse = GetMousePosition();
    const float keep = 22.f * f.s;
    swarm.update(width, height, GetFrameTime(), grow(f.form, keep), grow(f.art, keep));
    drawMenuBackdrop(width, height);
    swarm.draw();
    drawMenuChrome(height, f, network, menu.screen == MenuScreen::Maps);
    drawMenuArt(f, menu);

    MenuAction action = MenuAction::None;
    card(f.form, 18.f);
    if (menu.screen == MenuScreen::Maps) {
        const Vector2 pointer = mouse;
        mouse = {-1.f, -1.f};
        drawModesForm(f, menu, network);
        mouse = pointer;
        return drawMapDialog(menu, maps, width, height);
    } else if (menu.screen == MenuScreen::Modes) {
        action = drawModesForm(f, menu, network);
        if (action == MenuAction::None) {
            if (IsKeyPressed(KEY_ENTER)) action = MenuAction::Local;
            else if (network && IsKeyPressed(KEY_H)) action = MenuAction::Host;
            else if (network && IsKeyPressed(KEY_J)) action = MenuAction::OpenJoin;
        }
    } else if (menu.screen == MenuScreen::Host && match) {
        action = drawHostForm(f, menu, *match);
    } else {
        action = drawJoinForm(f, menu, match);
    }
    if (menu.screen != MenuScreen::Modes && IsKeyPressed(KEY_ESCAPE))
        action = MenuAction::Back;
    return action;
}
}

void sky::runGui(const LocalSimulationFactory& createLocal, const std::vector<MapDefinition>& maps,
                 unsigned seed, const OnlineMatchFactory* matches) {
    SetConfigFlags(FLAG_WINDOW_RESIZABLE | FLAG_MSAA_4X_HINT);
    InitWindow(1500, 940, "SkyGrid");
    SetWindowMinSize(1050, 720);
    SetExitKey(KEY_NULL);
    const int monitor = GetCurrentMonitor();
    const int width = std::min(1500, std::max(1050, GetMonitorWidth(monitor) - 64));
    const int height = std::min(940, std::max(720, GetMonitorHeight(monitor) - 104));
    SetWindowSize(width, height);
    const Vector2 monitorPos = GetMonitorPosition(monitor);
    SetWindowPosition(static_cast<int>(monitorPos.x) + (GetMonitorWidth(monitor) - width) / 2,
                      static_cast<int>(monitorPos.y)
                          + std::max(0, (GetMonitorHeight(monitor) - height) / 2 - 12));
    SetTargetFPS(60);
    loadFonts();
    loadMapFont(maps);

    std::unique_ptr<ISimulation> local;
    std::unique_ptr<IOnlineMatch> match;
    const auto closeRoom = [&] {
        match.reset();
        ClearWindowState(FLAG_WINDOW_ALWAYS_RUN);
    };
    std::optional<Session> session;
    Menu menu;
    ReadingView view;
    VoiceCommands voice;
    SoundEffects sound;
    while (!WindowShouldClose()) {
        const float width = static_cast<float>(GetScreenWidth());
        const float height = static_cast<float>(GetScreenHeight());
        const float s = std::clamp(height / 900.f, 1.f, 1.22f);
        const auto toggleBox = [&](bool inMatch) {
            return Rectangle{width - 22.f - 38.f * s, (inMatch ? 10.f : 36.f) * s,
                             38.f * s, 38.f * s};
        };
        const Vector2 pointer = GetMousePosition();
        leftClickAvailable = IsMouseButtonPressed(MOUSE_BUTTON_LEFT);
        selectionClicked = false;
        const auto handleSoundToggle = [&](Rectangle box) {
            const bool hovered = CheckCollisionPointRec(pointer, box);
            if (hovered && leftClickAvailable) {
                leftClickAvailable = false;
                sound.toggleMuted();
            }
            return hovered;
        };
        if (session && session->online) {
            session->pollMatch();
            if (match->status().phase == MatchPhase::Closed && session->running()) {
                menu = Menu{};
                menu.notice = match->status().message;
                voice.cancel();
                sound.resetMatch();
                session.reset();
                closeRoom();
            }
        }
        if (!session) {
            if (match) {
                match->poll();
                const auto& status = match->status();
                if (status.phase == MatchPhase::Playing) {
                    session.emplace(*match);
                    view = ReadingView{};
                } else if (status.phase == MatchPhase::Closed) {
                    menu.notice = status.message;
                    if (menu.screen == MenuScreen::Host) menu.screen = MenuScreen::Modes;
                    // A failed join returns to the same field so the address can
                    // be corrected without clicking it again.
                    else if (menu.screen == MenuScreen::Join) menu.focus = true;
                    closeRoom();
                }
            }
            if (!session) {
                const Rectangle toggle = toggleBox(false);
                const bool soundHovered = handleSoundToggle(toggle);
                // Text input is consumed before the frame is drawn, so typing
                // never depends on where drawing happens in the loop.
                updateMenu(menu, match.get());
                BeginDrawing();
                ClearBackground(Paper);
                const auto action = drawMenu(menu, maps, match.get(), matches != nullptr,
                                             width, height);
                drawSoundToggle(toggle, s, soundHovered, sound);
                if (selectionClicked) sound.playSelection();
                EndDrawing();
                switch (action) {
                case MenuAction::Local:
                case MenuAction::Host:
                    if (action == MenuAction::Host && !matches) break;
                    menu.hosting = action == MenuAction::Host;
                    menu.screen = MenuScreen::Maps;
                    menu.mapPage = 0;
                    menu.mapHover = {};
                    break;
                case MenuAction::SelectMap: {
                    const MapTerrain& terrain = maps[menu.mapIndex].blocked;
                    if (menu.hosting) {
                        menu.screen = MenuScreen::Host;
                        menu.notice.clear();
                        menu.addressIndex = 0;
                        menu.copiedAt = -10.;
                        match = matches->host(seed, terrain);
                        SetWindowState(FLAG_WINDOW_ALWAYS_RUN);
                    } else {
                        auto simulation = createLocal(seed, terrain);
                        if (local) {
                            for (Team team : {Team::A, Team::B}) {
                                const auto policy = local->selectedPolicy(team);
                                if (!policy.empty()) simulation->selectPolicy(team, policy);
                            }
                        }
                        local = std::move(simulation);
                        session.emplace(*local, seed);
                        view = ReadingView{};
                    }
                    break;
                }
                case MenuAction::OpenJoin:
                    if (!matches) break;
                    menu.screen = MenuScreen::Join;
                    menu.notice.clear();
                    menu.selectAll = false;
                    menu.caret = menu.address.size();
                    // Enter the screen ready to type: the field already has focus.
                    menu.focus = true;
                    break;
                case MenuAction::Connect:
                    if (!matches) break;
                    menu.notice.clear();
                    menu.focus = false;
                    match = matches->join(menu.address);
                    SetWindowState(FLAG_WINDOW_ALWAYS_RUN);
                    break;
                case MenuAction::Back: {
                    closeRoom();
                    if (menu.screen == MenuScreen::Host) {
                        menu.screen = MenuScreen::Maps;
                        menu.mapHover = {};
                        break;
                    }
                    // Keep whatever was typed so re-entering the screen does
                    // not force the address to be typed again.
                    const std::string typed = menu.address;
                    menu = Menu{};
                    menu.address = typed;
                    menu.caret = typed.size();
                    break;
                }
                case MenuAction::None: break;
                }
                continue;
            }
        }
        Session& app = *session;
        const Rectangle toggle = toggleBox(true);
        const bool soundHovered = handleSoundToggle(toggle);
        view.update(width, height);
        const std::array<bool, 2> commandTeams{app.commandStatus(Team::A).has_value(),
                                               app.commandStatus(Team::B).has_value()};
        const auto options = app.policyOptions();
        const Layout l = arrange(width, height, !options.empty(), app.online != nullptr,
                                 commandTeams[0] + commandTeams[1]);
        const float dt = std::min(GetFrameTime(), .25f);
        if (!app.paused || app.sinceTick < .15f) app.sinceTick += dt;
        const bool restart = app.local && IsKeyPressed(KEY_R);
        if (restart) {
            app.restart();
            sound.resetMatch();
        }
        const bool canCommand = app.running() &&
            (!app.online || app.online->status().phase == MatchPhase::Playing);
        const bool voiceAvailable = canCommand && voice.supported() && (commandTeams[0] || commandTeams[1]);
        const double now = GetTime();
        VoiceCommands::Action voiceAction;
        if (!canCommand || !IsWindowFocused() || IsWindowMinimized() || restart ||
            IsKeyPressed(KEY_M) || IsKeyPressed(KEY_ESCAPE)) {
            voice.cancel();
        } else {
            voiceAction = voice.update({IsKeyPressed(KEY_SPACE), IsKeyDown(KEY_SPACE),
                                         IsKeyReleased(KEY_SPACE), now}, commandTeams, app.online != nullptr);
            if (voiceAction.pause) app.paused = !app.paused;
        }
        // Keep polling focus events while a local voice request is active.
        const bool keepPolling = voice.active() || voiceAction.command.has_value();
        if (app.local && keepPolling != IsWindowState(FLAG_WINDOW_ALWAYS_RUN)) {
            if (keepPolling) SetWindowState(FLAG_WINDOW_ALWAYS_RUN);
            else ClearWindowState(FLAG_WINDOW_ALWAYS_RUN);
        }
        if (app.local || app.localTeam() == Team::A) {
            if (IsKeyPressed(KEY_ONE)) app.changeSpeed(0);
            if (IsKeyPressed(KEY_TWO)) app.changeSpeed(1);
            if (IsKeyPressed(KEY_THREE)) app.changeSpeed(2);
        }
        if (app.running()) app.focusPendingCommand();
        boardInput(l, app, view.active ? ReadingView::Zoom : 1.f);
        if (app.local && app.paused && IsKeyPressed(KEY_N)) app.step();
        if (app.local && !app.paused && app.running()) {
            app.timer += dt;
            while (app.timer >= tickSeconds(app.speed) && app.running()) {
                app.timer -= tickSeconds(app.speed);
                app.step();
            }
        }

        BeginDrawing();
        ClearBackground(Paper);
        drawBackdrop(width, height);
        BeginMode2D(view.camera());
        drawHeader(l, app, view.active);
        drawBoard(l, app, hoveredCell(l));
        Actions actions{false, false, false, app.speed};
        bool back = IsKeyPressed(KEY_M);
        if (app.online) back |= drawOnlineControls(l.controls, app, options, actions);
        else actions = drawControls(l.controls, app, options);
        const auto clickedCommand = drawTeamCommands(l, app);
        const int eventMode = drawEvents(l.events, app);
        drawInspector(l.unit, app);
        drawFooter(app, width, height);
        EndMode2D();
        if (voiceAvailable) drawVoiceStatus(voice, now, width);
        drawSoundToggle(toggle, s, soundHovered, sound);
        if (selectionClicked) sound.playSelection();
        EndDrawing();

        if (back) {
            voice.cancel();
            sound.resetMatch();
            session.reset();
            closeRoom();
            menu = Menu{};
            continue;
        }
        if (actions.restart) {
            app.restart();
            sound.resetMatch();
            voice.cancel();
            voiceAction.command.reset();
        }
        if (actions.toggle) app.paused = !app.paused;
        for (size_t side = 0; side < actions.policyIds.size(); ++side) {
            const auto& id = actions.policyIds[side];
            if (id.empty()) continue;
            const Team team = side == 0 ? Team::A : Team::B;
            const bool selected = app.local ? app.local->selectPolicy(team, id)
                                            : team == app.localTeam() && app.online->selectPolicy(id);
            if (selected) {
                app.forgetCommand(team);
                voice.cancel();
                voiceAction.command.reset();
            }
        }
        if (clickedCommand) voice.cancel();
        if (!app.running() || !IsWindowFocused() || IsWindowMinimized()) {
            voice.cancel();
            voiceAction.command.reset();
        }
        const auto command = clickedCommand ? clickedCommand : voiceAction.command;
        if (command) {
            if (app.sendDirective(command->team, command->order)) app.box = {};
            else if (!clickedCommand) voice.rejected(now);
        }
        if (actions.step) app.step();
        if (eventMode >= 0) app.radioOnly = eventMode == 0;
        app.changeSpeed(actions.speed);
        sound.updateMatch(app.simulation, app.online ? std::optional<Team>{app.localTeam()} : std::nullopt);
    }

    voice.cancel();
    for (Font& font : ownedFonts) UnloadFont(font);
    ownedFonts.clear();
    session.reset();
    closeRoom();
    sound.shutdown();
    CloseWindow();
}
