"""Replay a trained MAPPO policy in local-only and centralized environments."""

import argparse
import json
from pathlib import Path

import torch

from training.ippo.checkpoint import file_hash, load_policy
from training.ippo.rollout import pack_observations
from training.skygrid_env import MAX_TICKS, SkyGridEnv
from training.train_ppo import MAPS, default_executable, write_json


@torch.no_grad()
def compare_game(model, local, central, seed, side, map_name):
    """Verify matching observations, masked actions, probabilities and outcomes."""
    obs, info = local.reset(seed, side, "rule", map_name=map_name)
    other, extra = central.reset(seed, side, "rule", map_name=map_name)
    samples = changed = 0
    for tick in range(1, MAX_TICKS + 1):
        state = extra.pop("global_state")
        if "global_state" in info or info != extra or obs != other:
            raise AssertionError(f"observation or metadata mismatch at tick {tick}")
        orders = {}
        if obs:
            ids, features, masks = pack_observations(obs)
            chosen, score = model.choose_actions(features, masks, deterministic=True)
            team = torch.tensor(state, dtype=features.dtype).expand(len(ids), -1)
            actions, logp, values = model.act(features, masks, deterministic=True, global_states=team)
            if not torch.equal(chosen, actions) or not torch.equal(score, logp):
                raise AssertionError(f"local and centralized decisions diverged at tick {tick}")
            # Diagnostic intervention only. These values never affect the game.
            blank = model.value(features, global_states=torch.zeros_like(team))
            if not (torch.isfinite(values).all() and torch.isfinite(blank).all()):
                raise FloatingPointError("non-finite diagnostic value")
            changed += int(((values - blank).abs() > 1e-6).sum())
            samples += len(ids)
            orders = dict(zip(ids, chosen.tolist(), strict=True))
        obs, reward, end, timeout, info = local.step(orders)
        other, r, done, limit, extra = central.step(orders)
        if (reward, end, timeout) != (r, done, limit):
            raise AssertionError(f"transition mismatch at tick {tick}")
        if end or timeout:
            if obs != other or info != extra:
                raise AssertionError("terminal states differ")
            return dict(seed=seed, map=map_name, side=side, ticks=tick, decisions=samples,
                        values_changed_when_global_zeroed=changed, outcome=info["outcome"])
    raise RuntimeError("game exceeded the tick limit")


def verify(checkpoint, executable):
    model = load_policy(checkpoint)
    if not model.centralized:
        raise ValueError("expected a MAPPO checkpoint")
    with SkyGridEnv(executable) as local, SkyGridEnv(executable, include_global_state=True) as central:
        games = [compare_game(model, local, central, 990 + i, side, name)
                 for i, name in enumerate(MAPS) for side in "AB"]
    return {"checkpoint_sha256": file_hash(checkpoint), "env_sha256": file_hash(executable),
            "games": games, "matched_ticks": sum(g["ticks"] for g in games),
            "matched_decisions": sum(g["decisions"] for g in games),
            "values_changed_when_global_zeroed":
                sum(g["values_changed_when_global_zeroed"] for g in games)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--env", type=Path, default=default_executable())
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    report = verify(args.checkpoint, args.env.resolve())
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.report, report)
    print(json.dumps(report, indent=2))
