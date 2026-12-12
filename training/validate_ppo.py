"""Select a frozen IPPO or MAPPO checkpoint, then evaluate on disjoint paired games.

Run from the project root with python -m training.validate_ppo. No optimizer
updates, training-only rewards or final comparison seeds enter this program.
"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from shutil import copyfile
from statistics import mean

import torch

from training.ippo.checkpoint import CONTRACTS, file_hash, load_policy, read_checkpoint
from training.ippo.evaluate import evaluate
from training.ippo.rollout import training_cases
from training.train_ppo import MAPS, default_executable, write_json


# During training each run picks its checkpoint on 900..905. The second
# competition uses 8 new pairs per map. Only the winner sees the final window.
SELECTION = (906, 24)
HOLDOUT = (930, 60)


def summarize(games):
    counts = Counter(g["result"] for g in games)
    n = len(games)
    if not n or n != sum(counts[k] for k in ("win", "loss", "draw", "timeout")):
        raise ValueError("expected completed games")
    return {
        "n_games": n, "wins": counts["win"], "losses": counts["loss"],
        "draws": counts["draw"] + counts["timeout"], "timeouts": counts["timeout"],
        "win_rate": counts["win"] / n, "mean_return": mean(g["return"] for g in games),
        "mean_ticks": mean(g["ticks"] for g in games),
        "mean_base_hp_swing": mean(g["base_hp_swing"] for g in games),
        "terrain_collisions": sum(g["terrain_collisions"] for g in games),
    }


def breakdown(games):
    return {
        "overall": summarize(games),
        "maps": {m: summarize([g for g in games if g["map"] == m]) for m in MAPS},
        "sides": {s: summarize([g for g in games if g["side"] == s]) for s in "AB"},
    }


def rank(entry):
    stats = entry["selection"]["overall"]
    return stats["win_rate"], -stats["losses"], stats["mean_return"]


def play(checkpoint, executable, start, pairs):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    model = load_policy(checkpoint)
    return evaluate(model, executable, MAPS, ("rule",), pairs, start_seed=start)["games"]


def check_games(games, window):
    start, pairs = window
    expected = [(start + i, side, MAPS[i % len(MAPS)], "rule")
                for i in range(pairs) for side in "AB"]
    if [(g["seed"], g["side"], g["map"], g["opponent"]) for g in games] != expected:
        raise ValueError("incorrect validation split, map, opponent or side pairing")


def inspect_run(folder, env_hash, algorithm="ippo"):
    """Reject partial runs or any overlap with selection or holdout seeds."""
    checkpoint = folder / "best.pt"
    state = read_checkpoint(checkpoint)
    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    if (state["contract"]["algorithm"] != algorithm
            or json.loads(json.dumps(state["contract"])) != run["contract"]):
        raise ValueError(f"unexpected algorithm or contract in {folder}, expected {algorithm}")
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    best = json.loads((folder / "best.json").read_text(encoding="utf-8"))
    if (state["env_sha256"] != env_hash or run["env_sha256"] != env_hash
            or state["progress"]["update"] != best["update"]
            or json.loads(json.dumps(state["config"])) != run["config"]):
        raise ValueError(f"stale model or inconsistent simulator in {folder}")
    reports = [json.loads(line) for line in (folder / "validation.jsonl").read_text(encoding="utf-8").splitlines()]
    expected = [i for i in range(1, run["target_updates"] + 1)
                if i % run["eval_every"] == 0 or i == run["target_updates"]]
    if (not reports or [r["update"] for r in reports] != expected
            or best != max(reports, key=lambda r: (r["win_rate"], r["mean_return"]))):
        raise ValueError(f"inconsistent screening history in {folder}")
    for report in reports:
        check_games(report["games"], (900, 6))
        actual = summarize(report["games"])
        if any(report[key] != actual[key] for key in ("wins", "losses", "draws", "timeouts", "win_rate")):
            raise ValueError(f"screening outcome mismatch in {folder}")
        if report["mean_return"] != sum(g["return"] for g in report["games"]) / actual["n_games"]:
            raise ValueError(f"screening return mismatch in {folder}")
    rows = [json.loads(line) for line in (folder / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    games = [g for r in rows for g in r["games"]]
    if not all(0 <= g["seed"] < 900 and g["opponent"] == "rule" for g in games):
        raise ValueError(f"incorrect training split or opponent in {folder}")
    cfg = run["config"]
    expected_cases = training_cases(cfg["seed"], 0, len(games), cfg["maps"], cfg["opponents"])
    for game, case in zip(games, expected_cases, strict=True):
        if (game["map"] != case["map_name"]
                or any(game[k] != case[k] for k in ("side", "opponent", "seed"))):
            raise ValueError(f"training scenario mismatch in {folder}")
    if (summary["update"] != run["target_updates"]
            or any(row["update"] != i or len(row["games"]) != run["config"]["episodes_per_update"]
                   for i, row in enumerate(rows, 1))
            or summary["episodes"] != len(games) or summary["ticks"] != sum(g["ticks"] for g in games)
            or summary["samples"] != sum(g["samples"] for g in games)
            or summary["update"] != len(rows)):
        raise ValueError(f"incomplete training log in {folder}")
    return {"run": folder.name, "checkpoint_update": best["update"],
            "sha256": file_hash(checkpoint), "config": state["config"],
            "training": summary, "sampled_games": summarize(games),
            "screening": summarize(best["games"])}


def validate(executable, folders, output, baseline=None, workers=2, *, algorithm="ippo"):
    env_hash = file_hash(executable)
    if baseline is not None:
        state = read_checkpoint(baseline)
        if state["env_sha256"] != env_hash or state["contract"]["algorithm"] != "ippo":
            raise ValueError("baseline requires an IPPO checkpoint from the same simulator")
    entries = [inspect_run(folder, env_hash, algorithm) for folder in folders]
    if workers < 1 or not entries or len(set(e["run"] for e in entries)) != len(entries):
        raise ValueError("supply distinct candidate runs and a positive worker count")
    if output.exists() and any(output.iterdir()):
        raise ValueError("validation requires an empty output directory")
    output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(play, f / "best.pt", executable, *SELECTION) for f in folders]
        for entry, job in zip(entries, jobs, strict=True):
            games = job.result()
            check_games(games, SELECTION)
            entry["selection"] = breakdown(games)
            write_json(output / (entry["run"] + ".json"), games)
            print(entry["run"], entry["selection"]["overall"], flush=True)

        winner = max(entries, key=rank)
        folder = folders[entries.index(winner)]
        frozen = output / f"{algorithm}.pt"
        copyfile(folder / "best.pt", frozen)
        if file_hash(frozen) != winner["sha256"]:
            raise RuntimeError("candidate changed while validating")
        selection = {"algorithm": algorithm, "selected_run": winner["run"], "sha256": winner["sha256"],
                     "checkpoint_update": winner["checkpoint_update"], "env_sha256": env_hash,
                     "selection": SELECTION, "holdout": HOLDOUT, "candidates": entries}
        write_json(output / "selection.json", selection)
        print("Frozen before holdout:", winner["run"], winner["checkpoint_update"], flush=True)

        # Shards span a multiple of three pairs to keep the map order unchanged.
        models = {algorithm: frozen}
        if baseline is not None:
            models["ippo" if algorithm == "mappo" else "task2"] = baseline
        start, pairs = HOLDOUT
        parts = {key: [pool.submit(play, path, executable, start + offset, 15)
                       for offset in range(0, pairs, 15)] for key, path in models.items()}
        results = {}
        for key, jobs in parts.items():
            games = [g for job in jobs for g in job.result()]
            check_games(games, HOLDOUT)
            results[key] = {**breakdown(games), "sha256": file_hash(models[key])}
            write_json(output / f"holdout-{key}.json", games)
            print(key, results[key]["overall"], flush=True)
        write_json(output / "holdout.json", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=tuple(CONTRACTS), default="ippo")
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--env", type=Path, default=default_executable())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, help="optional IPPO checkpoint for paired comparison")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    validate(args.env.resolve(), args.runs, args.output, args.baseline, args.workers,
             algorithm=args.algorithm)


if __name__ == "__main__":
    main()
