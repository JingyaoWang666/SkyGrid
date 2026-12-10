#include "speech_input.hpp"

#define NOMINMAX
#include <windows.h>
#include <mmsystem.h>
#include <sapi.h>
#include <shlwapi.h>
#include <wrl/client.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <future>
#include <system_error>
#include <utility>

namespace sky {
namespace {
using Microsoft::WRL::ComPtr;
using Sample = std::int16_t;
constexpr DWORD SampleRate = 16000;
constexpr std::size_t MaxSamples = 9 * SampleRate;
constexpr LANGID Mandarin = MAKELANGID(LANG_CHINESE, SUBLANG_CHINESE_SIMPLIFIED);
// SPDFID_WaveFormatEx is missing from some MinGW SAPI libraries.
constexpr GUID WaveFormatId{0xc31adbae, 0x527f, 0x4ff5,
                            {0xa2, 0x30, 0xf6, 0x2b, 0xb6, 0x1f, 0xf7, 0x0c}};
constexpr wchar_t OneCoreRecognizers[] = L"HKEY_LOCAL_MACHINE\\SOFTWARE\\Microsoft\\Speech_OneCore\\Recognizers";
// Keep token enumeration, the recognizer and the stream in the same SAPI runtime.
constexpr CLSID OneCoreTokenCategory{0x461ded9e, 0x81d5, 0x494f,
                                     {0xbc, 0x96, 0x64, 0x32, 0xc8, 0x64, 0x57, 0x33}};
constexpr CLSID OneCoreRecognizer{0x8a44ffb7, 0x8140, 0x432f,
                                 {0xbe, 0xc5, 0x1b, 0x5f, 0xf7, 0x25, 0xba, 0xc8}};
constexpr CLSID OneCoreStream{0x0dd1b55e, 0x2eb8, 0x42e2,
                             {0xb8, 0xd0, 0xf1, 0x15, 0x94, 0xa2, 0x94, 0x77}};

constexpr WAVEFORMATEX PcmFormat{WAVE_FORMAT_PCM, 1, SampleRate,
    SampleRate * sizeof(Sample), sizeof(Sample), 16, 0};

struct ComApartment {
    const HRESULT status = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    ~ComApartment() { if (SUCCEEDED(status)) CoUninitialize(); }
};

// Record 20 ms per buffer. Only read a buffer after WinMM has returned it.
class Microphone {
public:
    ~Microphone() { close(); }

    bool open() {
        samples_.reserve(MaxSamples + SampleRate / 2);
        samples_.clear();
        next_ = 0;
        if (waveInOpen(&device_, WAVE_MAPPER, &PcmFormat, 0, 0, CALLBACK_NULL) != MMSYSERR_NOERROR) {
            device_ = nullptr;
            return false;
        }
        for (auto& buffer : buffers_) {
            buffer.header = {};
            buffer.header.lpData = reinterpret_cast<LPSTR>(buffer.samples.data());
            buffer.header.dwBufferLength = static_cast<DWORD>(sizeof(buffer.samples));
            if (waveInPrepareHeader(device_, &buffer.header, sizeof(WAVEHDR)) != MMSYSERR_NOERROR ||
                waveInAddBuffer(device_, &buffer.header, sizeof(WAVEHDR)) != MMSYSERR_NOERROR) {
                close();
                return false;
            }
        }
        if (waveInStart(device_) == MMSYSERR_NOERROR) return true;
        close();
        return false;
    }

    std::optional<float> level() {
        if (!device_) return std::nullopt;
        const auto before = samples_.size();
        if (!collect(true)) {
            close();
            return std::nullopt;
        }
        const auto count = samples_.size() - before;
        if (count == 0) return std::nullopt;
        double power = 0.;
        for (std::size_t i = before; i < samples_.size(); ++i) {
            const double normalized = samples_[i] / 32768.;
            power += normalized * normalized;
        }
        return std::min(1.f, static_cast<float>(4. * std::sqrt(power / count)));
    }

    std::optional<std::vector<Sample>> finish() {
        if (!releaseDevice(true)) return std::nullopt;
        return std::exchange(samples_, {});
    }

    void close() {
        releaseDevice(false);
        samples_.clear();
    }

private:
    struct Buffer {
        WAVEHDR header{};
        std::array<Sample, SampleRate / 50> samples{};
    };

    bool collect(bool requeue) {
        for (std::size_t i = 0; i < buffers_.size(); ++i) {
            auto& buffer = buffers_[next_];
            if (!(buffer.header.dwFlags & WHDR_DONE)) break;
            const auto count = std::min<std::size_t>(buffer.header.dwBytesRecorded / sizeof(Sample),
                                                     MaxSamples - samples_.size());
            samples_.insert(samples_.end(), buffer.samples.begin(), buffer.samples.begin() + count);
            if (requeue) {
                buffer.header.dwBytesRecorded = 0;
                if (waveInAddBuffer(device_, &buffer.header, sizeof(WAVEHDR)) != MMSYSERR_NOERROR)
                    return false;
            }
            next_ = (next_ + 1) % buffers_.size();
        }
        return true;
    }

    bool releaseDevice(bool keepAudio) {
        if (!device_) return false;
        const bool stopped = waveInReset(device_) == MMSYSERR_NOERROR;
        if (stopped && keepAudio) collect(false);
        for (auto& buffer : buffers_) {
            if (buffer.header.dwFlags & WHDR_PREPARED)
                waveInUnprepareHeader(device_, &buffer.header, sizeof(WAVEHDR));
        }
        waveInClose(device_);
        device_ = nullptr;
        return stopped;
    }

    HWAVEIN device_ = nullptr;
    std::array<Buffer, 16> buffers_{};
    std::size_t next_ = 0;
    std::vector<Sample> samples_;
};

HRESULT openRecognizer(bool oneCore, ComPtr<ISpRecognizer>& recognizer) {
    const CLSID& categoryClass = oneCore ? OneCoreTokenCategory : CLSID_SpObjectTokenCategory;
    const auto* categoryId = oneCore ? OneCoreRecognizers : SPCAT_RECOGNIZERS;
    const CLSID& recognizerClass = oneCore ? OneCoreRecognizer : CLSID_SpInprocRecognizer;
    ComPtr<ISpObjectTokenCategory> category;
    ComPtr<IEnumSpObjectTokens> tokens;
    HRESULT hr = CoCreateInstance(categoryClass, nullptr, CLSCTX_INPROC_SERVER,
                                  IID_PPV_ARGS(category.GetAddressOf()));
    if (SUCCEEDED(hr)) hr = category->SetId(categoryId, FALSE);
    if (SUCCEEDED(hr)) hr = category->EnumTokens(L"Language=804", nullptr, tokens.GetAddressOf());
    if (FAILED(hr)) return hr;

    HRESULT engineError = HRESULT_FROM_WIN32(ERROR_NOT_FOUND);
    ComPtr<ISpObjectToken> token;
    while ((hr = tokens->Next(1, token.ReleaseAndGetAddressOf(), nullptr)) == S_OK) {
        ComPtr<ISpRecognizer> candidate;
        hr = CoCreateInstance(recognizerClass, nullptr, CLSCTX_INPROC_SERVER,
                              IID_PPV_ARGS(candidate.GetAddressOf()));
        if (FAILED(hr)) return hr;
        engineError = candidate->SetRecognizer(token.Get());
        if (SUCCEEDED(engineError)) {
            recognizer = std::move(candidate);
            return S_OK;
        }
    }
    return FAILED(hr) ? hr : engineError;
}

SpeechResult recognize(std::vector<Sample> samples, const std::vector<std::string>& phrases,
                       const std::atomic_bool& cancelled) {
    constexpr SpeechResult failed{SpeechStatus::Failed};
    constexpr SpeechResult unrecognized{SpeechStatus::Unrecognized};
    if (samples.size() < SampleRate / 8 || phrases.empty() || cancelled) return unrecognized;

    ComApartment com;
    if (FAILED(com.status)) return failed;
    ComPtr<ISpRecognizer> recognizer;
    const HRESULT oneCoreStatus = openRecognizer(true, recognizer);
    const bool oneCore = SUCCEEDED(oneCoreStatus);
    if (cancelled) return unrecognized;
    if (!oneCore) {
        const HRESULT desktopStatus = openRecognizer(false, recognizer);
        if (cancelled) return unrecognized;
        if (FAILED(desktopStatus))
            return {SpeechStatus::NoRecognizer, 0, static_cast<std::uint32_t>(oneCoreStatus),
                    static_cast<std::uint32_t>(desktopStatus)};
    }

    // Give the engine time to detect speech onset and finalize the last syllable.
    samples.insert(samples.begin(), SampleRate / 5, 0);
    samples.resize(samples.size() + 3 * SampleRate / 4, 0);
    ComPtr<IStream> pcm;
    pcm.Attach(SHCreateMemStream(reinterpret_cast<const BYTE*>(samples.data()),
                                 static_cast<UINT>(samples.size() * sizeof(Sample))));
    ComPtr<ISpStream> stream;
    ComPtr<ISpRecoContext> context;
    ComPtr<ISpRecoGrammar> grammar;
    constexpr ULONGLONG events = SPFEI(SPEI_RECOGNITION) | SPFEI(SPEI_END_SR_STREAM);
    if (!pcm ||
        FAILED(CoCreateInstance(oneCore ? OneCoreStream : CLSID_SpStream, nullptr, CLSCTX_INPROC_SERVER,
                                IID_PPV_ARGS(stream.GetAddressOf()))) ||
        FAILED(stream->SetBaseStream(pcm.Get(), WaveFormatId, &PcmFormat)) ||
        FAILED(recognizer->SetRecoState(SPRST_INACTIVE)) ||
        FAILED(recognizer->SetInput(stream.Get(), TRUE)) ||
        FAILED(recognizer->CreateRecoContext(context.GetAddressOf())) ||
        FAILED(context->SetNotifyWin32Event()) || FAILED(context->SetInterest(events, events)) ||
        FAILED(context->CreateGrammar(1, grammar.GetAddressOf())) ||
        FAILED(grammar->ResetGrammar(Mandarin)))
        return failed;

    // Use the matched rule's ID to return the caller's phrase, independent of SAPI's text formatting.
    for (std::size_t i = 0; i < phrases.size(); ++i) {
        const auto& phrase = phrases[i];
        const int length = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, phrase.c_str(), -1,
                                               nullptr, 0);
        if (length <= 1) return failed;
        std::wstring words(static_cast<std::size_t>(length), L'\0');
        if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, phrase.c_str(), -1,
                                words.data(), length) != length)
            return failed;
        const auto rule = L"Command" + std::to_wstring(i);
        SPSTATEHANDLE state{};
        if (FAILED(grammar->GetRule(rule.c_str(), static_cast<DWORD>(i + 1),
                                    SPRAF_TopLevel | SPRAF_Active, TRUE, &state)) ||
            FAILED(grammar->AddWordTransition(state, nullptr, words.c_str(), L" ",
                                              SPWT_LEXICAL, 1.f, nullptr)))
            return failed;
    }
    if (cancelled || FAILED(grammar->Commit(0)) ||
        FAILED(grammar->SetRuleState(nullptr, nullptr, SPRS_ACTIVE)) ||
        FAILED(recognizer->SetRecoState(SPRST_ACTIVE)))
        return failed;

    std::optional<std::size_t> matched;
    using Clock = std::chrono::steady_clock;
    const auto deadline = Clock::now() + std::chrono::seconds(5);
    auto settleUntil = deadline;
    const HANDLE ready = context->GetNotifyEventHandle();
    while (!cancelled && Clock::now() < deadline) {
        if (WaitForSingleObject(ready, 50) == WAIT_FAILED) return failed;
        for (;;) {
            SPEVENT event{};
            ULONG fetched = 0;
            if (FAILED(context->GetEvents(1, &event, &fetched))) return failed;
            if (fetched == 0) break;
            if (event.eEventId == SPEI_END_SR_STREAM) {
                if (FAILED(static_cast<HRESULT>(event.lParam))) return failed;
                return matched && !cancelled ? SpeechResult{SpeechStatus::Matched, *matched} : unrecognized;
            }
            ComPtr<ISpRecoResult> result;
            result.Attach(reinterpret_cast<ISpRecoResult*>(event.lParam));
            SPPHRASE* phrase = nullptr;
            std::optional<std::size_t> candidate;
            if (result && SUCCEEDED(result->GetPhrase(&phrase)) && phrase &&
                phrase->Rule.Confidence >= SP_NORMAL_CONFIDENCE &&
                phrase->Rule.ulId > 0 && phrase->Rule.ulId <= phrases.size()) {
                candidate = phrase->Rule.ulId - 1;
            }
            CoTaskMemFree(phrase);
            if (!candidate) continue;
            if (matched) return unrecognized;
            matched = candidate;
            // OneCore can emit final results without an end-of-stream notification.
            if (oneCore) settleUntil = Clock::now() + std::chrono::milliseconds(300);
        }
        if (oneCore && matched && !cancelled && Clock::now() >= settleUntil)
            return {SpeechStatus::Matched, *matched};
    }
    if (oneCore && !cancelled)
        return matched ? SpeechResult{SpeechStatus::Matched, *matched} : unrecognized;
    return failed;
}

class WindowsSpeechInput final : public SpeechInput {
public:
    ~WindowsSpeechInput() override { cancel(); }

    bool start() override {
        result_.reset();
        return microphone_.open();
    }

    std::optional<float> level() override { return microphone_.level(); }

    void finish(std::vector<std::string> phrases) override {
        auto audio = microphone_.finish();
        if (!audio) {
            result_ = SpeechResult{SpeechStatus::MicrophoneError};
            return;
        }
        if (job_.valid()) {
            if (job_.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
                result_ = SpeechResult{SpeechStatus::Busy};
                return;
            }
            job_ = {};
        }
        cancelled_ = false;
        try {
            job_ = std::async(std::launch::async,
                [this, audio = std::move(*audio), phrases = std::move(phrases)]() mutable {
                    return recognize(std::move(audio), phrases, cancelled_);
                });
        } catch (const std::system_error&) {
            result_ = SpeechResult{SpeechStatus::Failed};
        }
    }

    void cancel() override {
        microphone_.close();
        cancelled_ = true;
        result_.reset();
    }

    std::optional<SpeechResult> poll() override {
        if (result_) return std::exchange(result_, std::nullopt);
        if (!job_.valid() || job_.wait_for(std::chrono::seconds(0)) != std::future_status::ready)
            return std::nullopt;
        try {
            return job_.get();
        } catch (const std::exception&) {
            return SpeechResult{SpeechStatus::Failed};
        }
    }

private:
    Microphone microphone_;
    std::optional<SpeechResult> result_;
    std::atomic_bool cancelled_{false};
    std::future<SpeechResult> job_; // Join before destroying the cancellation flag read by the worker.
};
}

std::unique_ptr<SpeechInput> makeSpeechInput() { return std::make_unique<WindowsSpeechInput>(); }
}
