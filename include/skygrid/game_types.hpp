#pragma once

namespace sky {
inline constexpr int W = 24, H = 14;

struct Pos { int x = 0, y = 0; };
inline bool operator==(Pos a, Pos b) { return a.x == b.x && a.y == b.y; }
inline bool operator!=(Pos a, Pos b) { return !(a == b); }
inline Pos operator+(Pos a, Pos b) { return {a.x + b.x, a.y + b.y}; }
inline bool insideBoard(Pos p) { return p.x >= 0 && p.x < W && p.y >= 0 && p.y < H; }

enum class Team { A, B };
enum class Kind { Ram = 0, Laser = 1, Bomber = 2 };
}
