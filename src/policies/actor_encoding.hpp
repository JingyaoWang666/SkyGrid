#pragma once
#include "skygrid/policy.hpp"
#include <array>

namespace sky::neural {
// Local encoding V2 and flattened heads in the learner's coordinates.
struct Input {
    std::array<float, 639> features{};
    std::array<bool, 36> masks{};
};
using Logits = std::array<float, 36>;
using Choice = std::array<int, 3>; // first, second conditioned on first, attack

Input encode(const PolicyObservation&, Team);
Choice choose(const Logits&, const Input&);
PolicyAction decode(const PolicyObservation&, Team, const Choice&);
}
