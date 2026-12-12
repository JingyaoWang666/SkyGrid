"""Greedy, paired validation. The final comparison seeds 1000–1019 stay untouched."""

import torch

from training.ippo.rollout import pack_observations
from training.skygrid_env import MAX_TICKS, SkyGridEnv


def _game(env, model, device, seed, side, map_name, opponent):
    observations, _ = env.reset(seed, side, opponent, map_name=map_name)
    total = 0.0
    counters = dict(enemy_hits=0, terrain_collisions=0, ally_blast_hits=0, base_hp_swing=0)
    for _ in range(MAX_TICKS):
        actions = {}
        if observations:
            ids, features, masks = pack_observations(observations)
            chosen, _ = model.choose_actions(features.to(device), masks.to(device), deterministic=True)
            actions = dict(zip(ids, chosen.tolist(), strict=True))
        observations, reward, terminated, truncated, info = env.step(actions)
        total += reward
        for key in counters:
            counters[key] += info[key]
        if terminated or truncated:
            break
    else:
        raise RuntimeError("validation game exceeded its time limit")
    if counters["terrain_collisions"]:
        raise RuntimeError("a masked validation action hit terrain")

    if truncated:
        result = "timeout"
    elif info["outcome"] == 3:
        result = "draw"
    else:
        result = "win" if info["outcome"] == (1 if side == "A" else 2) else "loss"
    return {
        "seed": seed, "side": side, "map": info["map"], "opponent": opponent,
        "ticks": info["tick"], "return": total, "result": result, **counters,
    }


@torch.no_grad()
def evaluate(model, executable, maps, opponents, pairs=3, *, start_seed=900):
    """Run both sides of each validation seed. Draws include timeouts."""
    if type(pairs) is not int or not 1 <= pairs <= 100:
        raise ValueError("validation pairs must be an integer from 1 to 100")
    if type(start_seed) is not int or start_seed < 900 or start_seed + pairs > 1000:
        raise ValueError("all validation seeds must be in 900..999")
    maps = (maps,) if isinstance(maps, str) else tuple(maps)
    opponents = (opponents,) if isinstance(opponents, str) else tuple(opponents)
    if not maps or not opponents:
        raise ValueError("validation requires at least one map and one opponent")

    games = []
    device = next(model.parameters()).device
    was_training = model.training
    try:
        model.eval()
        with SkyGridEnv(executable) as env:
            for i in range(pairs):
                # Rotate the opponent for each pass over the maps. This covers the
                # full product even when both lists have the same length.
                cycle, index = divmod(i, len(maps))
                opponent = opponents[(index + cycle) % len(opponents)]
                for side in ("A", "B"):
                    games.append(_game(env, model, device, start_seed + i, side, maps[index], opponent))
    finally:
        model.train(was_training)

    wins = sum(g["result"] == "win" for g in games)
    losses = sum(g["result"] == "loss" for g in games)
    n = len(games)
    return {
        "games": games, "n_games": n, "wins": wins, "losses": losses,
        "draws": n - wins - losses, "timeouts": sum(g["result"] == "timeout" for g in games),
        "win_rate": wins / n, "mean_return": sum(g["return"] for g in games) / n,
    }
