#include "actor_network.hpp"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace sky::neural {
namespace {
constexpr unsigned char IppoData[] = {
#include "ippo_data.inc"
};
constexpr unsigned char MappoData[] = {
#include "mappo_data.inc"
};

constexpr std::size_t Inputs = std::tuple_size_v<decltype(Input::features)>;
constexpr std::size_t Hidden = 128;
constexpr std::size_t Outputs = std::tuple_size_v<Logits>;
constexpr std::size_t Parameters = (Inputs + 1) * Hidden + (Hidden + 1) * Hidden + (Hidden + 1) * Outputs;
constexpr std::size_t HeaderBytes = 48;
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
static_assert(sizeof(IppoData) == HeaderBytes + Parameters * 4 && sizeof(MappoData) == sizeof(IppoData));

std::uint32_t read32(const unsigned char* p) {
    return std::uint32_t(p[0]) | (std::uint32_t(p[1]) << 8) |
           (std::uint32_t(p[2]) << 16) | (std::uint32_t(p[3]) << 24);
}

// Inputs are sparse in the first layer. Input-major weights keep all
// contributions of an active feature contiguous. No allocations per decision.
template<std::size_t Out, std::size_t In>
std::array<float, Out> linear(const std::array<float, In>& x, const float* weights) {
    const float* bias = weights + In * Out;
    std::array<double, Out> sums;
    for (std::size_t j = 0; j < Out; ++j) sums[j] = bias[j];
    for (std::size_t i = 0; i < In; ++i) {
        if (x[i] == 0.f) continue;
        const float* row = weights + i * Out;
        for (std::size_t j = 0; j < Out; ++j) sums[j] += static_cast<double>(x[i]) * row[j];
    }
    std::array<float, Out> y;
    for (std::size_t j = 0; j < Out; ++j) y[j] = static_cast<float>(sums[j]);
    return y;
}

class Network {
    std::array<float, Parameters> weights_;

public:
    Network(const unsigned char* bytes, Algorithm algorithm) {
        // Export format, algorithm, model, policy, environment, encoding, layer sizes and count.
        const std::uint32_t expected[] = {1, static_cast<std::uint32_t>(algorithm), 1,
            PolicyVersion, 2, 2, Inputs, Hidden, Outputs, Parameters};
        if (std::memcmp(bytes, "SGACTOR", 8) != 0)
            throw std::runtime_error("invalid SkyGrid actor signature");
        const auto* p = bytes + 8;
        for (auto field : expected) {
            if (read32(p) != field) throw std::runtime_error("incompatible SkyGrid actor metadata");
            p += 4;
        }
        for (float& weight : weights_) {
            const auto bits = read32(p);
            std::memcpy(&weight, &bits, sizeof(weight));
            if (!std::isfinite(weight)) throw std::runtime_error("non-finite SkyGrid actor weight");
            p += 4;
        }
    }

    Logits forward(const Input& input) const {
        const float* layer = weights_.data();
        auto x = linear<Hidden>(input.features, layer);
        for (float& v : x) v = std::tanh(v);
        layer += (Inputs + 1) * Hidden;
        x = linear<Hidden>(x, layer);
        for (float& v : x) v = std::tanh(v);
        return linear<Outputs>(x, layer + (Hidden + 1) * Hidden);
    }
};

const Network& network(Algorithm algorithm) {
    switch (algorithm) {
    case Algorithm::IPPO: {
        static const Network actor(IppoData, Algorithm::IPPO);
        return actor;
    }
    case Algorithm::MAPPO: {
        static const Network actor(MappoData, Algorithm::MAPPO);
        return actor;
    }
    }
    throw std::invalid_argument("unknown neural policy");
}

class NeuralPolicy final : public IPolicy {
    const Network& actor_;
    Team team_;

public:
    NeuralPolicy(Algorithm algorithm, Team team) : actor_(network(algorithm)), team_(team) {}

    PolicyAction decide(const PolicyObservation& observation, std::mt19937&) const override {
        const auto input = encode(observation, team_);
        return decode(observation, team_, choose(actor_.forward(input), input));
    }
};
}

Logits infer(Algorithm algorithm, const Input& input) {
    return network(algorithm).forward(input);
}

std::unique_ptr<IPolicy> makePolicy(Algorithm algorithm, Team team) {
    return std::make_unique<NeuralPolicy>(algorithm, team);
}
}
