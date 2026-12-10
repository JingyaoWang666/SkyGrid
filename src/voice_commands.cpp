#include "voice_commands.hpp"
#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <utility>

namespace sky {
namespace {
constexpr double HoldSeconds = .25;
constexpr double MaxRecordingSeconds = 8.;
}

const char* VoiceCommands::message(double now) const {
    if (phase_ == Phase::Recording) return "Listening - release Space to send";
    if (phase_ == Phase::Recognizing) return "Recognizing voice command...";
    return now < noticeUntil_ ? notice_.c_str() : nullptr;
}

void VoiceCommands::notice(const char* text, double now) {
    notice_ = text;
    noticeUntil_ = now + 3.5;
}

void VoiceCommands::rejected(double now) {
    notice("Order unavailable. Try again.", now);
}

void VoiceCommands::cancel() {
    if (active()) speech_->cancel();
    phase_ = Phase::Idle;
    orders_.clear();
    noticeUntil_ = 0;
}

void VoiceCommands::finish(bool online) {
    orders_.clear();
    std::vector<std::string> phrases;
    for (const auto& option : MacroOrders) {
        const auto add = [&](const char* prefix, std::optional<Team> team) {
            for (const char* words : {option.spokenWords, option.spokenAlias}) {
                phrases.push_back(std::string(prefix) + words);
                orders_.push_back({team, option.order});
            }
        };
        add("", std::nullopt);
        if (!online) {
            for (const char* prefix : {u8"A 队 ", u8"诶 队 ", u8"艾 队 "}) add(prefix, Team::A);
            for (const char* prefix : {u8"B 队 ", u8"比 队 ", u8"哔 队 "}) add(prefix, Team::B);
        }
    }
    speech_->finish(std::move(phrases));
    phase_ = Phase::Recognizing;
}

VoiceCommands::Action VoiceCommands::accept(SpeechResult result, double now) {
    phase_ = Phase::Idle;
    switch (result.status) {
    case SpeechStatus::Matched:
        if (result.phrase < orders_.size()) {
            const auto& match = orders_[result.phrase];
            if (!match.team && eligible_[0] && eligible_[1]) {
                notice("Say Team A or B before the order.", now);
                return {};
            }
            const Team team = match.team.value_or(eligible_[0] ? Team::A : Team::B);
            if (eligible_[team == Team::A ? 0 : 1]) return {false, MacroCommand{team, match.order}};
            notice("That team is not in collaborative mode.", now);
            return {};
        }
        break;
    case SpeechStatus::Unrecognized:
        notice("Command not recognized. Try again.", now);
        return {};
    case SpeechStatus::NoRecognizer: {
        char message[128];
        std::snprintf(message, sizeof(message),
                      "Chinese speech unavailable (OneCore 0x%08" PRIX32 ", desktop 0x%08" PRIX32 ").",
                      result.oneCoreError, result.desktopError);
        notice(message, now);
        return {};
    }
    case SpeechStatus::MicrophoneError:
        notice("Microphone unavailable. Check the default input and permissions.", now);
        return {};
    case SpeechStatus::Busy:
        notice("Speech recognizer is busy. Try again.", now);
        return {};
    case SpeechStatus::Failed:
        break;
    }
    notice("Voice recognition failed. Try again.", now);
    return {};
}

VoiceCommands::Action VoiceCommands::update(Input input, std::array<bool, 2> eligible, bool online) {
    if (eligible != eligible_) cancel();
    eligible_ = eligible;
    if (!supported() || (!eligible[0] && !eligible[1])) return {!online && input.pressed, {}};

    if (phase_ == Phase::Recognizing) {
        const auto result = speech_->poll();
        if (result) return accept(*result, input.now);
        return {};
    }
    if (phase_ == Phase::Idle && input.pressed) {
        pressedAt_ = input.now;
        phase_ = Phase::Holding;
        noticeUntil_ = 0;
    }
    if (phase_ == Phase::Holding) {
        if (input.released) {
            phase_ = Phase::Idle;
            return {!online && input.now - pressedAt_ < HoldSeconds, {}};
        }
        if (!input.down) cancel();
        else if (input.now - pressedAt_ >= HoldSeconds) {
            if (!speech_->start()) {
                accept({SpeechStatus::MicrophoneError}, input.now);
                return {};
            }
            levels_.fill(0.f);
            phase_ = Phase::Recording;
        }
    }
    if (phase_ == Phase::Recording) {
        if (input.now - pressedAt_ >= HoldSeconds + MaxRecordingSeconds) {
            cancel();
            notice("Recording timed out. Hold Space and try again.", input.now);
        } else if (input.released) {
            finish(online);
        } else if (!input.down) {
            cancel();
        } else if (const auto level = speech_->level()) {
            std::rotate(levels_.begin(), levels_.begin() + 1, levels_.end());
            levels_.back() = *level;
        }
    }
    return {};
}
}
