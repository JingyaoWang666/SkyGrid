"""Run deterministic, masked rollouts without any ML dependencies."""

import argparse
from itertools import product
import json
import math
from pathlib import Path
import random
import sys

from skygrid_env import (
    ENCODING_VERSION, ENVIRONMENT_VERSION, FEATURE_COUNT, GLOBAL_STATE_COUNT,
    MAX_TICKS, POLICY_VERSION, SkyGridEnv,
)


def draw(mask, rng):
    return rng.choice([i for i, legal in enumerate(mask) if legal])


def rollout(env, replay, seed, side, opponent, map_name):
    """Compare two independent processes at every step, including all observations."""
    rng = random.Random(seed)
    start = env.reset(seed, side, opponent, map_name=map_name)
    if start != replay.reset(seed, side, opponent, map_name=map_name):
        raise AssertionError("initial states differ")
    observations, info = start
    total = 0.0
    samples = peak = empty_ticks = 0
    for tick in range(1, MAX_TICKS + 1):
        samples += len(observations)
        peak = max(peak, len(observations))
        empty_ticks += int(not observations)
        actions = {}
        for agent_id, observation in observations.items():
            if len(observation["features"]) != FEATURE_COUNT:
                raise AssertionError("unexpected local observation size")
            first = draw(observation["move_mask"], rng)
            second = draw(observation["second_mask"][first], rng)
            attack = draw(observation["attack_mask"], rng)
            actions[agent_id] = first, second, attack
        if "global_state" in info and len(info["global_state"]) != GLOBAL_STATE_COUNT:
            raise AssertionError("unexpected global state size")
        result = env.step(actions)
        if result != replay.step(actions):
            raise AssertionError(f"replay diverged at tick {tick}")
        observations, reward, terminated, truncated, info = result
        if info["terrain_collisions"] != 0:
            raise AssertionError(f"masked move hit terrain at tick {tick}")
        bonus = 0
        if info["outcome"] in (1, 2):
            bonus = 25 if info["outcome"] == (1 if side == "A" else 2) else -25
        expected = (0.25 * (info["enemy_hits"] - info["ally_blast_hits"])
                    + 0.02 * info["base_hp_swing"] + bonus)
        if not math.isclose(reward, expected, abs_tol=1e-10):
            raise AssertionError(f"reward mismatch at tick {tick}")
        total += reward
        if terminated or truncated:
            return dict(seed=seed, side=side, opponent=opponent, map=map_name, ticks=tick,
                        outcome=info["outcome"], truncated=truncated, reward=round(total, 8),
                        samples=samples, peak_agents=peak, empty_ticks=empty_ticks)
    raise AssertionError("no episode boundary at the time limit")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--stress", action="store_true",
                        help="test the centralized state on all maps, both sides and two opponents")
    parser.add_argument("--report", type=Path, help="write a JSON report after all checks pass")
    args = parser.parse_args()
    cases = (product((0, 42, 999), "AB", ("rule", "random"), ("Canyon", "Plains", "Mountains"))
             if args.stress else product((42,), "AB", ("rule",), ("Canyon",)))
    results = []
    executable = args.executable.resolve()
    with SkyGridEnv(executable, include_global_state=args.stress) as env, \
            SkyGridEnv(executable, include_global_state=args.stress) as replay:
        for case in cases:
            try:
                result = rollout(env, replay, *case)
            except Exception as exc:
                raise RuntimeError(f"rollout failed for {case}") from exc
            results.append(result)
            print(*case, result["outcome"], result["ticks"], result["reward"], flush=True)
    summary = dict(cases=len(results), ticks=sum(r["ticks"] for r in results),
                   samples=sum(r["samples"] for r in results),
                   peak_agents=max(r["peak_agents"] for r in results),
                   empty_ticks=sum(r["empty_ticks"] for r in results))
    print("Matched two processes step by step (counts per process):", summary)
    if args.report:
        report = dict(environment_version=ENVIRONMENT_VERSION, policy_version=POLICY_VERSION,
                      encoding_version=ENCODING_VERSION, python=sys.version, features=FEATURE_COUNT,
                      global_state_size=GLOBAL_STATE_COUNT if args.stress else None,
                      matched_processes=2, counts_per_process=summary, results=results)
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
