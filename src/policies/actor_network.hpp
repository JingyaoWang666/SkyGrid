#pragma once
#include "actor_encoding.hpp"
#include <memory>

namespace sky::neural {
enum class Algorithm { IPPO = 1, MAPPO = 2 };

Logits infer(Algorithm algorithm, const Input& input);
std::unique_ptr<IPolicy> makePolicy(Algorithm algorithm, Team team);
}
