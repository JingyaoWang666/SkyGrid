"""Collect complete on-policy episodes with one batched decision per team tick."""

from itertools import product
import random

import torch

from training.skygrid_env import BOARD_HEIGHT, BOARD_WIDTH, FEATURE_COUNT, GLOBAL_STATE_COUNT, MAX_TICKS
from training.ippo.model import MASK_SIZE


def training_cases(seed, start, count, maps, opponents):
    """Pair A/B on the same scenario, including across odd-sized update boundaries."""
    scenarios = list(product(opponents, maps))
    for index in range(start, start + count):
        pair = index // 2
        opponent, name = scenarios[pair % len(scenarios)]
        # Independent of episode length and of the model's sampling RNG.
        world_seed = random.Random((seed << 32) + pair).randrange(900)
        yield dict(seed=world_seed, side="AB"[index % 2], opponent=opponent, map_name=name)


def pack_observations(observations):
    """Preserve the ID-to-row mapping. Neither IDs nor privileged data enter the actor."""
    ids = list(observations)
    if not ids:
        return ids, torch.empty(0, FEATURE_COUNT), torch.empty(0, MASK_SIZE, dtype=torch.bool)
    features, masks = [], []
    for item in observations.values():
        features.append(item["features"])
        masks.append(item["move_mask"] + [v for row in item["second_mask"] for v in row]
                     + item["attack_mask"])
    return ids, torch.tensor(features, dtype=torch.float32), torch.tensor(masks, dtype=torch.bool)


def compute_gae(frames, gamma, gae_lambda):
    """One complete episode of (ids, shared reward, local values) in decision order.

    Only an ID present on the very next tick can bootstrap. A death, a gap or
    either game boundary ends the trace. No slot padding or cross-episode IDs.
    """
    following = {}
    reversed_rows = []
    for ids, reward, values in reversed(frames):
        current = {}
        advantages = []
        for agent, value in zip(ids, values, strict=True):
            next_value, next_advantage = following.get(agent, (0.0, 0.0))
            delta = reward + gamma * next_value - value
            advantage = delta + gamma * gae_lambda * next_advantage
            current[agent] = value, advantage
            advantages.append(advantage)
        reversed_rows.append(advantages)
        following = current
    return torch.tensor([a for row in reversed(reversed_rows) for a in row], dtype=torch.float32)


def team_progress(before, after):
    """Net change toward the game objective for continuing IDs, in board cells.

    V2 entries 11 and 12 are relative coordinates of the opposing base. Both
    sides already use learner coordinates. Exclude arrivals and disappearances
    so a reset, an empty team or the terminal frame cannot create a bonus.
    """
    def distance(obs):
        dx, dy = obs["features"][11:13]
        return round(abs(dx) * (BOARD_WIDTH - 1)) + round(abs(dy) * (BOARD_HEIGHT - 1))

    return sum(distance(before[i]) - distance(after[i]) for i in before if i in after)


def _critic_state(info, tick, count):
    """Snapshot this decision frame once and share it across its active agents."""
    if info.get("global_state") is None:
        raise ValueError("MAPPO requires SkyGridEnv(include_global_state=True)")
    if info.get("decision_tick", tick) != tick:
        raise ValueError("global_state does not match the current decision tick")
    state = torch.tensor(info["global_state"], dtype=torch.float32)
    if state.shape != (GLOBAL_STATE_COUNT,) or not torch.isfinite(state).all():
        raise ValueError(f"global_state must have {GLOBAL_STATE_COUNT} finite features")
    return state.expand(count, -1)


@torch.no_grad()
def collect_episode(env, model, case, gamma, gae_lambda, progress_coef=0.0):
    """Collect a complete game with frozen weights. Each row is an actual decision."""
    device = next(model.parameters()).device
    observations, info = env.reset(**case)
    metrics = dict(seed=info["seed"], side=info["side"], opponent=info["opponent"],
                   map=info["map"], samples=0, empty_ticks=0, peak_agents=0, agents_seen=0,
                   enemy_hits=0, ally_blast_hits=0, terrain_collisions=0, base_hp_swing=0)
    parts = {key: [] for key in ("features", "masks", "actions", "old_log_probs", "old_values")}
    centralized = getattr(model, "centralized", False)
    if centralized:
        parts["global_states"] = []
    frames = []
    total_reward = 0.0
    total_bonus = 0.0
    for tick in range(1, MAX_TICKS + 1):
        ids, features, masks = pack_observations(observations)
        metrics["samples"] += len(ids)
        metrics["agents_seen"] += len(info["new_agent_ids"])
        metrics["peak_agents"] = max(metrics["peak_agents"], len(ids))
        if ids:
            if centralized:
                states = _critic_state(info, tick, len(ids))
                parts["global_states"].append(states)
                actions, logp, values = model.act(
                    features.to(device), masks.to(device), global_states=states.to(device))
            else:
                actions, logp, values = model.act(features.to(device), masks.to(device))
            actions, logp, values = actions.cpu(), logp.cpu(), values.cpu()
            parts["features"].append(features)
            parts["masks"].append(masks)
            parts["actions"].append(actions)
            parts["old_log_probs"].append(logp)
            parts["old_values"].append(values)
            orders = dict(zip(ids, actions.tolist(), strict=True))
            estimates = values.tolist()
        else:
            metrics["empty_ticks"] += 1
            orders, estimates = {}, []
        previous = observations
        observations, reward, terminated, truncated, info = env.step(orders)
        bonus = progress_coef * team_progress(previous, observations) if progress_coef else 0.0
        frames.append((ids, reward + bonus, estimates))
        total_bonus += bonus
        total_reward += reward
        for name in ("enemy_hits", "ally_blast_hits", "terrain_collisions", "base_hp_swing"):
            metrics[name] += info[name]
        if terminated or truncated:
            break
    else:
        raise RuntimeError("environment failed to terminate at its time limit")
    if metrics["terrain_collisions"]:
        raise RuntimeError("a masked training action hit terrain")
    if not metrics["samples"]:
        raise RuntimeError("episode produced no agent decisions")

    win = 1 if info["side"] == "A" else 2
    result = ("timeout" if truncated else "draw" if info["outcome"] == 3
              else "win" if info["outcome"] == win else "loss")
    metrics.update(ticks=tick, result=result)
    metrics["return"] = total_reward
    if progress_coef:
        metrics["training_bonus"] = total_bonus
    batch = {key: torch.cat(tensors) for key, tensors in parts.items()}
    batch["advantages"] = compute_gae(frames, gamma, gae_lambda)
    batch["returns"] = batch["advantages"] + batch["old_values"]
    return batch, metrics


def collect_batch(env, model, cases, gamma, gae_lambda, progress_coef=0.0):
    """One policy snapshot per update, no partial games left in the subprocess."""
    model.eval()
    games, batches = [], []
    for case in cases:
        batch, game = collect_episode(env, model, case, gamma, gae_lambda, progress_coef)
        batches.append(batch)
        games.append(game)
    device = next(model.parameters()).device
    data = {key: torch.cat([batch[key] for batch in batches]).to(device) for key in batches[0]}
    return data, games
