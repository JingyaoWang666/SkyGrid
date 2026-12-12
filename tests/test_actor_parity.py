"""Compare two independent SkyGrid simulations, one driven by C++ and one by PyTorch."""

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from training.ippo.checkpoint import file_hash, load_policy
from training.ippo.rollout import pack_observations
from training.skygrid_env import SkyGridEnv


LOGIT_ATOL = 1e-5
ALGORITHMS = ("ippo", "mappo")
MAPS = ("Canyon", "Plains", "Mountains")


class ReferenceEnv(SkyGridEnv):
    def _decode(self, result, *, reset=False):
        # Keep the original absolute positions and legal moves for an independent
        # world-coordinate check. Normal reset/step still use the V2 Python encoder.
        self.raw = {item["id"]: item for item in result["observations"]}
        return super()._decode(result, reset=reset)


def expected_world(raw, side, choice):
    first, second, attack = choice
    if side == "B":
        first, second, attack = ({2: 4, 4: 2}.get(c, c) for c in choice)
    if not (raw["move_mask"][first] and raw["second_mask"][first][second]
            and raw["attack_mask"][attack]):
        raise AssertionError("selected action is illegal in the source observation")

    def move(pos, code):
        dx, dy = ((0, 0), (0, -1), (1, 0), (0, 1), (-1, 0))[code]
        return [pos[0] + dx, pos[1] + dy]

    target = move(raw["self"][1], first)
    return [target, move(target, second) if second else None, attack]


def compare_frame(model, env, observations, agents, stats):
    ids, features, masks = pack_observations(observations)
    if ids != [item["id"] for item in agents]:
        raise AssertionError("live agent IDs differ")
    if not ids:
        return {}
    if features.shape != (len(ids), 639) or masks.shape != (len(ids), 36):
        raise AssertionError("unexpected policy input dimensions")
    # The probe prints enough significant digits to recover every float32.
    native_features = torch.tensor([item["features"] for item in agents], dtype=torch.float32)
    native_masks = torch.tensor([item["masks"] for item in agents])
    torch.testing.assert_close(native_features, features, atol=0, rtol=0)
    torch.testing.assert_close(native_masks, masks.long(), atol=0, rtol=0)
    logits = model.actor(features)
    native_logits = torch.tensor([item["logits"] for item in agents], dtype=torch.float32)
    torch.testing.assert_close(native_logits, logits, atol=LOGIT_ATOL, rtol=0)
    error = (native_logits - logits).abs()
    stats["max_abs_logit_error"] = max(stats["max_abs_logit_error"], error.max().item())
    stats["sum_abs_logit_error"] += error.double().sum().item()

    actions, _ = model.choose_actions(features, masks, deterministic=True)
    orders = dict(zip(ids, actions.tolist(), strict=True))
    for agent in agents:
        unit = agent["id"]
        choice = orders[unit]
        if agent["choice"] != choice:
            raise AssertionError(f"agent {unit} chose {agent['choice']} instead of {choice}")
        raw = env.raw[unit]
        world = expected_world(raw, env.side, choice)
        if agent["world"] != world:
            raise AssertionError(f"agent {unit} decoded {agent['world']} instead of {world}")
        stats["second_moves"] += int(choice[1] != 0)
        stats["mirrored_second_moves"] += int(env.side == "B" and choice[1] in (2, 4))
        stats["mirrored_attacks"] += int(env.side == "B" and choice[2] in (2, 4))
        stats["with_radio"] += int(bool(raw["radio"]))
        stats["with_enemies"] += int(bool(raw["enemies"]))
        stats["with_obstacles"] += int(bool(raw["obstacles"]))
    return orders


def compare_game(frames, model, env, algorithm, seed, side, map_name, stats):
    observations, _ = env.reset(seed, side, "rule", map_name=map_name)
    decisions = 0
    for tick in range(1, 37):
        frame = next(frames, None)
        expected = dict(algorithm=algorithm, map=map_name, seed=seed, side=side, tick=tick)
        if frame is None or any(frame[key] != value for key, value in expected.items()):
            raise AssertionError(f"missing or out-of-order native frame, expected {expected}")
        try:
            orders = compare_frame(model, env, observations, frame["agents"], stats)
        except AssertionError as exc:
            raise AssertionError(f"{expected} {exc}") from exc
        decisions += len(orders)
        observations, reward, end, timeout, info = env.step(orders)
        if info["outcome"] != frame["outcome"] or not math.isclose(
                reward, frame["reward"], abs_tol=1e-7):
            raise AssertionError(f"transition differs at {expected}")
        if end or timeout:
            break
    stats["matched_ticks"] += tick
    stats["matched_decisions"] += decisions
    return dict(algorithm=algorithm, map=map_name, seed=seed, side=side, ticks=tick, decisions=decisions)


@torch.no_grad()
def verify(probe, executable):
    models, stats = {}, {}
    for name in ALGORITHMS:
        checkpoint = ROOT / "training" / "results" / f"{name}-v1" / f"{name}.pt"
        models[name] = load_policy(checkpoint)
        if models[name].centralized != (name == "mappo"):
            raise AssertionError(f"wrong policy checkpoint for {name}")
        stats[name] = dict(checkpoint_sha256=file_hash(checkpoint), matched_ticks=0,
                           matched_decisions=0, second_moves=0, mirrored_second_moves=0,
                           mirrored_attacks=0, with_radio=0, with_enemies=0, with_obstacles=0,
                           max_abs_logit_error=0., sum_abs_logit_error=0.)

    native = subprocess.run([str(probe)], stdout=subprocess.PIPE, text=True,
                            encoding="utf-8", timeout=120, check=True)
    frames = map(json.loads, native.stdout.splitlines())
    with ReferenceEnv(executable) as env:
        games = [compare_game(frames, models[name], env, name, 990 + i, side, map_name, stats[name])
                 for i, map_name in enumerate(MAPS) for side in "AB" for name in ALGORITHMS]
    if next(frames, None) is not None:
        raise AssertionError("unexpected native frames")
    for name, row in stats.items():
        for field in ("mirrored_second_moves", "mirrored_attacks", "with_radio",
                      "with_enemies", "with_obstacles"):
            if not row[field]:
                raise AssertionError(f"{name} did not exercise {field}")
        n = row["matched_decisions"]
        row.update(matched_features=n * 639, matched_masks=n * 36, checked_logits=n * 36,
                   mean_abs_logit_error=row.pop("sum_abs_logit_error") / (n * 36))
    return dict(probe_sha256=file_hash(probe), env_sha256=file_hash(executable),
                logit_atol=LOGIT_ATOL, logit_rtol=0, opponent="rule", max_ticks_per_case=36,
                matched_ticks=sum(row["matched_ticks"] for row in stats.values()),
                matched_decisions=sum(row["matched_decisions"] for row in stats.values()),
                algorithms=stats, cases=games)


def compare_holdout(probe):
    """The archived full-game reference is specific to the training toolchain."""
    run = subprocess.run([str(probe), "--holdout"], stdout=subprocess.PIPE, text=True,
                         encoding="utf-8", timeout=300, check=True)
    games = [json.loads(line) for line in run.stdout.splitlines()]
    checks = {}
    if len(games) != 240:
        raise AssertionError("expected 120 native games per model")
    for name in ALGORITHMS:
        path = ROOT / "training" / "results" / f"{name}-v1" / f"holdout-{name}.json"
        expected = json.loads(path.read_text(encoding="utf-8"))
        actual = [game for game in games if game["algorithm"] == name]
        differences = []
        for native, ref in zip(actual, expected, strict=True):
            if any(native[key] != ref[key] for key in ("seed", "map", "side")):
                raise AssertionError("wrong native replay scenario")
            if any(native[key] != ref[key] for key in ("ticks", "result", "base_hp_swing")):
                differences.append(dict(native=native, reference=ref))
        checks[name] = dict(reference_sha256=file_hash(path), games=len(expected),
                            matched=len(expected)-len(differences), differences=differences,
                            native_wins=sum(g["result"] == "win" for g in actual))
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", type=Path)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--holdout", action="store_true", help="also replay the archived MSVC games")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    result = verify(args.probe.resolve(), args.executable.resolve())
    if args.holdout:
        result["holdout"] = compare_holdout(args.probe.resolve())
        for name, data in result["holdout"].items():
            print(f"{name} full replay: {data['matched']}/{data['games']} games matched")
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result["algorithms"], indent=2))
    if args.holdout and any(d["differences"] for d in result["holdout"].values()):
        raise SystemExit("Full-game results differ, see report for details")
