#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace sky {
enum class SpeechStatus { Matched, Unrecognized, NoRecognizer, MicrophoneError, Failed, Busy };

struct SpeechResult {
    SpeechStatus status;
    std::size_t phrase = 0;
    // Keep the HRESULT from each Windows engine for NoRecognizer diagnostics.
    std::uint32_t oneCoreError = 0;
    std::uint32_t desktopError = 0;
};

// The backend receives a UTF-8 vocabulary and returns an index into it.
// Only the GUI thread calls this interface. Recognition completes asynchronously.
class SpeechInput {
public:
    virtual ~SpeechInput() = default;
    virtual bool start() = 0;
    virtual std::optional<float> level() = 0;
    virtual void finish(std::vector<std::string> phrases) = 0;
    virtual void cancel() = 0;
    virtual std::optional<SpeechResult> poll() = 0;
};

#ifdef _WIN32
std::unique_ptr<SpeechInput> makeSpeechInput();
#else
inline std::unique_ptr<SpeechInput> makeSpeechInput() { return nullptr; }
#endif
}
