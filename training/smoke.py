from pathlib import Path
import random
import sys

from skygrid_env import FEATURE_COUNT, SkyGridEnv


def draw(mask, rng):
    return rng.choice([i for i, legal in enumerate(mask) if legal])


def rollout(env, seed, side):
    rng = random.Random(seed)
    observations, _ = env.reset(seed, side)
    total = 0
    while True:
        actions = {}
        for agent_id, observation in observations.items():
            assert len(observation["features"]) == FEATURE_COUNT
            first = draw(observation["move_mask"], rng)
            second = draw(observation["second_mask"][first], rng)
            attack = draw(observation["attack_mask"], rng)
            actions[agent_id] = first, second, attack
        observations, reward, terminated, truncated, info = env.step(actions)
        total += reward
        if terminated or truncated:
            assert not observations
            return info["outcome"], info["tick"], total


if __name__ == "__main__":
    with SkyGridEnv(Path(sys.argv[1]).resolve()) as env:
        for side in ("A", "B"):
            result = rollout(env, 42, side)
            assert result == rollout(env, 42, side), "same seed/actions changed the result"
            print(side, result)
