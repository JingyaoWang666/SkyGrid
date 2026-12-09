#include "skygrid/simulation.hpp"

namespace sky {
const char* name(Kind kind) {
    switch (kind) {
    case Kind::Ram: return "Ram";
    case Kind::Laser: return "Laser";
    case Kind::Bomber: return "Bomber";
    }
    return "";
}
const char* name(Outcome outcome) {
    switch (outcome) {
    case Outcome::A: return "Team A wins";
    case Outcome::B: return "Team B wins";
    case Outcome::Draw: return "Draw";
    case Outcome::Running: return "Running";
    }
    return "";
}
const char* eventName(EventType event) {
    switch (event) {
    case EventType::Spotted: return "Radio";
    case EventType::Spawned: return "Spawn";
    case EventType::Rammed: return "Ram";
    case EventType::LaserFired: return "Laser";
    case EventType::Exploded: return "Blast";
    case EventType::Removed: return "Lost";
    }
    return "";
}
}
