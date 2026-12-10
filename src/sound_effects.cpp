#include "sound_effects.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace {
constexpr unsigned SampleRate = 22050;
constexpr float TwoPi = 6.283185307f;

template <typename Signal>
Sound synthesize(float duration, Signal signal) {
    std::vector<std::int16_t> samples(static_cast<unsigned>(duration * SampleRate));
    for (std::size_t i = 0; i < samples.size(); ++i) {
        const float t = static_cast<float>(i) / SampleRate;
        const float fade = std::min({1.f, t / .004f, (duration - t) / .012f});
        const float value = std::clamp(fade * signal(t), -1.f, 1.f);
        samples[i] = static_cast<std::int16_t>(32767.f * value);
    }
    // raylib copies the PCM into its own buffer.
    return LoadSoundFromWave({static_cast<unsigned>(samples.size()), SampleRate, 16, 1, samples.data()});
}

float sweep(float t, float duration, float startHz, float endHz) {
    const float cycles = t * (startHz + .5f * (endHz - startHz) * t / duration);
    return std::sin(TwoPi * cycles);
}

Sound impact(float duration, float pitch, float level) {
    return synthesize(duration, [=](float t) {
        const float noise = std::sin(TwoPi * (173.f * t + 97.f * t * t))
                          * std::sin(TwoPi * 337.f * t);
        const float rumble = .12f * std::sin(TwoPi * 47.f * t) + .06f * noise;
        const float envelope = std::exp(-3.5f * t / duration);
        const float thump = sweep(t, duration, pitch, pitch * .4f);
        const float crack = .35f * noise * std::exp(-40.f * t);
        return level * envelope * (.55f * thump + rumble + crack);
    });
}

template <std::size_t N>
Sound chime(const std::array<float, N>& notes, float interval) {
    const float noteLength = 1.8f * interval;
    return synthesize((N - 1) * interval + noteLength, [=](float t) {
        float value = 0.f;
        for (std::size_t i = 0; i < N; ++i) {
            const float age = t - i * interval;
            if (age < 0.f || age >= noteLength) continue;
            const float envelope = std::min(1.f, age / .009f) * (1.f - age / noteLength);
            const float phase = TwoPi * notes[i] * age;
            value += .17f * envelope * (std::sin(phase) + .22f * std::sin(2.f * phase));
        }
        return value;
    });
}
}

namespace sky {
SoundEffects::SoundEffects() {
    InitAudioDevice();
    available_ = IsAudioDeviceReady();
    if (!available_) return;

    sounds_[Selection] = synthesize(.055f, [](float t) {
        return .22f * std::exp(-42.f * t) * sweep(t, .055f, 720.f, 1180.f);
    });
    sounds_[Laser] = synthesize(.076f, [](float t) {
        const float pitchBend = sweep(t, .076f, 2100.f, 330.f);
        const float modulation = .75f + .25f * std::sin(TwoPi * 88.f * t);
        return .20f * std::exp(-26.f * t) * modulation * pitchBend;
    });
    sounds_[Explosion] = impact(.32f, 105.f, .35f);
    sounds_[Ram] = impact(.12f, 230.f, .20f);
    sounds_[Victory] = chime(std::array{523.25f, 659.25f, 783.99f, 1046.50f}, .13f);
    sounds_[Defeat] = chime(std::array{392.f, 311.13f, 261.63f}, .18f);
    sounds_[Draw] = chime(std::array{349.23f, 440.f, 349.23f}, .15f);
}

SoundEffects::~SoundEffects() {
    shutdown();
}

void SoundEffects::shutdown() {
    if (!available_) return;
    for (Sound sound : sounds_) {
        if (sound.stream.buffer) UnloadSound(sound);
    }
    CloseAudioDevice();
    sounds_ = {};
    available_ = false;
}

void SoundEffects::toggleMuted() {
    if (!available_) return;
    muted_ = !muted_;
    if (muted_) {
        for (Sound sound : sounds_) {
            if (IsSoundValid(sound)) StopSound(sound);
        }
    } else {
        playSelection();
    }
}

void SoundEffects::play(Cue cue) {
    const Sound sound = sounds_[cue];
    if (available_ && !muted_ && IsSoundValid(sound) && !IsSoundPlaying(sound)) PlaySound(sound);
}

void SoundEffects::playSelection() {
    play(Selection);
}

void SoundEffects::resetMatch() {
    lastTick_ = 0;
    lastOutcome_ = Outcome::Running;
    for (std::size_t i = Laser; i < sounds_.size(); ++i) {
        if (IsSoundValid(sounds_[i])) StopSound(sounds_[i]);
    }
}

void SoundEffects::updateMatch(const IPlayerSimulation& simulation, std::optional<Team> playerTeam) {
    const auto& state = simulation.snapshot();
    if (state.tick > lastTick_ && available_ && !muted_) {
        // One poll can deliver several online ticks. Use the retained history
        // to include events before the last tick and skip already consumed ticks.
        std::array<bool, CueCount> queued{};
        for (const auto& event : simulation.eventHistory()) {
            if (event.tick <= lastTick_ || event.tick > state.tick) continue;
            switch (event.type) {
            case EventType::LaserFired: queued[Laser] = true; break;
            case EventType::Exploded: queued[Explosion] = true; break;
            case EventType::Rammed: queued[Ram] = true; break;
            default: break;
            }
        }
        for (Cue cue : {Laser, Explosion, Ram}) {
            if (queued[cue]) play(cue);
        }
    }
    if (lastOutcome_ == Outcome::Running && state.outcome != Outcome::Running) {
        if (state.outcome == Outcome::Draw) play(Draw);
        else if (!playerTeam || state.outcome == (*playerTeam == Team::A ? Outcome::A : Outcome::B))
            play(Victory);
        else play(Defeat);
    }
    // Advance while muted so reenabling audio cannot replay earlier events.
    lastTick_ = state.tick;
    lastOutcome_ = state.outcome;
}
}
