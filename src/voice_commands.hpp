#pragma once
#include "skygrid/team_command.hpp"
#include "speech_input.hpp"
#include <array>
#include <string>
#include <utility>

namespace sky {
struct MacroOrderOption {
    TeamOrder order;
    const char* label;
    const char* fallback;
    const char* spokenWords;
    const char* spokenAlias;
};

inline constexpr std::array<MacroOrderOption, 5> MacroOrders{{
    {TeamOrder::AllOutAttack, u8"全面进攻", "All-out", u8"全面 进攻", u8"全力 进攻"},
    {TeamOrder::DefendBase, u8"基地防守", "Defend", u8"基地 防守", u8"防守 基地"},
    {TeamOrder::SwarmAttack, u8"蜂群进攻", "Swarm", u8"蜂 群 进攻", u8"蜂 群 攻击"},
    {TeamOrder::Rally, u8"区域集结", "Rally", u8"区域 集结", u8"区域 集合"},
    {TeamOrder::Hold, u8"原地待命", "Hold", u8"原地 待命", u8"原地 等待"},
}};

struct MacroCommand { Team team; TeamOrder order; };

class VoiceCommands {
public:
    explicit VoiceCommands(std::unique_ptr<SpeechInput> speech = makeSpeechInput())
        : speech_(std::move(speech)) {}

    struct Input {
        bool pressed, down, released;
        double now;
    };
    struct Action {
        bool pause = false;
        std::optional<MacroCommand> command;
    };

    bool supported() const { return speech_ != nullptr; }
    bool capturing() const { return phase_ == Phase::Recording; }
    bool active() const { return capturing() || phase_ == Phase::Recognizing; }
    const std::array<float, 12>& levels() const { return levels_; }
    const char* message(double now) const;
    void rejected(double now);
    void cancel();
    Action update(Input input, std::array<bool, 2> eligible, bool online);

private:
    enum class Phase { Idle, Holding, Recording, Recognizing };
    struct PhraseOrder { std::optional<Team> team; TeamOrder order; };

    void finish(bool online);
    Action accept(SpeechResult result, double now);
    void notice(const char* text, double now);

    std::unique_ptr<SpeechInput> speech_;
    Phase phase_ = Phase::Idle;
    std::array<bool, 2> eligible_{};
    std::array<float, 12> levels_{};
    std::vector<PhraseOrder> orders_;
    double pressedAt_ = 0, noticeUntil_ = 0;
    std::string notice_;
};
}
