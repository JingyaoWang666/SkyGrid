#pragma once

#include "skygrid/simulation.hpp"
#include "raylib.h"
#include <array>

namespace sky {
class SoundEffects {
public:
    SoundEffects();
    ~SoundEffects();
    SoundEffects(const SoundEffects&) = delete;
    SoundEffects& operator=(const SoundEffects&) = delete;

    bool available() const { return available_; }
    bool muted() const { return muted_; }
    void toggleMuted();
    void playSelection();
    void shutdown();

    void resetMatch();
    // A local match celebrates either team. Online cues use the player's team.
    void updateMatch(const IPlayerSimulation& simulation, std::optional<Team> playerTeam);

private:
    enum Cue { Selection, Laser, Explosion, Ram, Victory, Defeat, Draw, CueCount };
    void play(Cue cue);

    std::array<Sound, CueCount> sounds_{};
    bool available_ = false;
    bool muted_ = false;
    int lastTick_ = 0;
    Outcome lastOutcome_ = Outcome::Running;
};
}
