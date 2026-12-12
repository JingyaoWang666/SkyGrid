"""Audit the paired IPPO/MAPPO runs without importing PyTorch or loading models.

elapsed_seconds is the run's summary timer, including checkpointing and screening.
best_update_elapsed_seconds is the cumulative metrics timer after that PPO update,
before that update's saves and screening, but including those of earlier updates.
Runs can overlap. Their durations do not add up to the experiment's wall time.
"""

from collections import Counter
import json
import math
from pathlib import Path
import random
from statistics import fmean
from zipfile import BadZipFile, ZipFile


GROUPS = ("reference", "tuned", "credit", "progress", "dense")
MAPS = ["Canyon", "Plains", "Mountains"]
PPO_FIELDS = {"policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction", "grad_norm",
              "optimizer_steps", "samples_processed", "early_stop", "explained_variance"}


def _finite(token):
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("non-finite log value")
    return value


def _json(data):
    return json.loads(data, parse_float=_finite, parse_constant=_finite)


def _check_games(games, seeds):
    """Check both sides of each seed, and reconstruct the unshaped V1 return."""
    expected = [(seed, side, MAPS[i % len(MAPS)], "rule")
                for i, seed in enumerate(seeds) for side in "AB"]
    if [(g["seed"], g["side"], g["map"], g["opponent"]) for g in games] != expected:
        raise ValueError("inconsistent seed, side, map or opponent")
    for g in games:
        terminal = {"win": 25, "loss": -25, "timeout": 0, "draw": 0}[g["result"]]
        reward = (0.25 * (g["enemy_hits"] - g["ally_blast_hits"]) - 0.1 * g["terrain_collisions"]
                  + 0.02 * g["base_hp_swing"] + terminal)
        if not 1 <= g["ticks"] <= 1200 or not math.isclose(reward, g["return"], abs_tol=1e-9):
            raise ValueError("invalid game length or V1 return")


def _check_stats(report, games):
    counts = Counter(g["result"] for g in games)
    expected = dict(n_games=len(games), wins=counts["win"], losses=counts["loss"],
                    draws=counts["draw"] + counts["timeout"], timeouts=counts["timeout"],
                    win_rate=counts["win"] / len(games))
    if (any(report[k] != v for k, v in expected.items())
            or not math.isclose(report["mean_return"], fmean(g["return"] for g in games),
                                abs_tol=1e-9)):
        raise ValueError("outcomes or mean return disagree with games")


def _training(metrics, run, summary):
    cfg = run["config"]
    if len(metrics) != run["target_updates"] or len(metrics) < 20:
        raise ValueError("incomplete training history")
    games, kl_stops = [], []
    seconds = 0
    totals = dict(update=0, episodes=0, ticks=0, samples=0, optimizer_steps=0)
    for update, row in enumerate(metrics, 1):
        current, ppo = row["games"], row["ppo"]
        if len(current) != cfg["episodes_per_update"]:
            raise ValueError("incorrect episode count")
        if (not seconds < row["elapsed_seconds"] <= summary["elapsed_seconds"] or not PPO_FIELDS <= ppo.keys()
                or ppo["early_stop"] not in (0, 1) or ppo["optimizer_steps"] <= 0
                or ppo["optimizer_steps"] != int(ppo["optimizer_steps"])
                or any(type(x) not in (float, int) for x in ppo.values())):
            raise ValueError("invalid elapsed time or PPO statistics")
        seconds = row["elapsed_seconds"]
        if ppo["early_stop"]:
            kl_stops.append(update)
        totals["update"] = update
        totals["episodes"] += len(current)
        totals["ticks"] += sum(g["ticks"] for g in current)
        totals["samples"] += sum(g["samples"] for g in current)
        totals["optimizer_steps"] += int(ppo["optimizer_steps"])
        if (any(row[k] != v for k, v in totals.items())
                or any(not 0 < g["samples"] <= 20 * g["ticks"] for g in current)
                or not math.isclose(row["mean_return"], fmean(g["return"] for g in current),
                                    abs_tol=1e-9)):
            raise ValueError(f"inconsistent training totals at update {update}")
        games.extend(current)
    if any(summary[k] != v for k, v in totals.items()):
        raise ValueError("training summary disagrees with metrics")
    # Reconstruct the frozen V1 schedule independently of the current trainer.
    seeds = (random.Random((cfg["seed"] << 32) + i).randrange(900)
             for i in range(len(games) // 2))
    _check_games(games, seeds)
    return games, kl_stops


def _run(archive, algorithm, group, selection, candidate):
    name = candidate["run"]
    run = _json(archive.read(f"{name}/run.json"))
    summary = _json(archive.read(f"{name}/summary.json"))
    best = _json(archive.read(f"{name}/best.json"))
    metrics = [_json(line) for line in archive.read(f"{name}/metrics.jsonl").splitlines()]
    validation = [_json(line) for line in archive.read(f"{name}/validation.jsonl").splitlines()]
    cfg = dict(run["config"])
    if (run["contract"]["algorithm"] != algorithm or run["contract"]["reward_version"] != 1
            or run["env_sha256"] != selection["env_sha256"] or run["resume"] is not None
            or cfg != candidate["config"] or summary != candidate["training"]
            or cfg["maps"] != MAPS or cfg["opponents"] != ["rule"]
            or cfg.get("algorithm", "ippo") != algorithm):
        raise ValueError("run metadata disagrees with selection or training protocol")
    # Older IPPO runs predate the explicit zero-bonus configuration field.
    cfg.pop("algorithm", None)
    cfg.setdefault("progress_coef", 0.0)
    settings = {k: run[k] for k in ("device", "torch", "python", "target_updates", "save_every",
                                    "eval_every", "eval_pairs", "train_seeds", "validation_seeds",
                                    "env_sha256")}
    settings["config"] = cfg
    settings["local_contract"] = {k: run["contract"][k] for k in (
        "model_version", "policy_version", "environment_version", "encoding_version",
        "reward_version", "feature_count", "action_sizes")}
    games, kl_stops = _training(metrics, run, summary)
    _check_stats(candidate["sampled_games"], games)
    updates = [i for i in range(1, len(metrics) + 1) if i % run["eval_every"] == 0 or i == len(metrics)]
    if run["eval_pairs"] != 6 or [item["update"] for item in validation] != updates:
        raise ValueError("incomplete validation history")
    for item in validation:
        _check_games(item["games"], range(900, 906))
        _check_stats(item, item["games"])
    if (best != max(validation, key=lambda v: (v["win_rate"], v["mean_return"]))
            or candidate["checkpoint_update"] != best["update"]):
        raise ValueError("checkpoint disagrees with validation history")
    _check_stats(candidate["screening"], best["games"])

    window = 10 * cfg["episodes_per_update"]
    first, last = games[:window], games[-window:]
    result = dict(
        algorithm=algorithm, group=group, run=name, selected=name == selection["selected_run"],
        updates=len(metrics), episodes=len(games), ticks=summary["ticks"], samples=summary["samples"],
        optimizer_steps=summary["optimizer_steps"], elapsed_seconds=summary["elapsed_seconds"],
        best_update=best["update"],
        best_update_elapsed_seconds=metrics[best["update"] - 1]["elapsed_seconds"],
        first10_train_win_rate=fmean(g["result"] == "win" for g in first),
        last10_train_win_rate=fmean(g["result"] == "win" for g in last),
        first10_train_mean_return=fmean(g["return"] for g in first),
        last10_train_mean_return=fmean(g["return"] for g in last),
        best_validation_win_rate=best["win_rate"], last_validation_win_rate=validation[-1]["win_rate"],
        best_validation_mean_return=best["mean_return"],
        last_validation_mean_return=validation[-1]["mean_return"],
        validation_games=best["n_games"], validation_updates="|".join(map(str, updates)),
        validation_wins="|".join(str(v["wins"]) for v in validation),
        kl_stop_updates=len(kl_stops), kl_stop_indices="|".join(map(str, kl_stops)),
        selection_win_rate=candidate["selection"]["overall"]["win_rate"],
    )
    return result, settings


def _rank(candidate):
    scores = candidate["selection"]["overall"]
    if (scores["n_games"] != 48 or scores["wins"] + scores["losses"] + scores["draws"] != 48
            or scores["win_rate"] != scores["wins"] / 48):
        raise ValueError("invalid 48-game selection summary")
    return scores["win_rate"], -scores["losses"], scores["mean_return"]


def training_history(results: Path) -> list[dict]:
    """Return ten flat CSV records. Rates are fractions, sequences are pipe-delimited.

    Training windows use the first and last ten updates of exploratory play.
    Validation is the 12-game checkpoint screen, independent of 48-game selection.
    A KL stop ends the current update's minibatch loop, not the entire run.
    """
    rows, paired_settings = [], {}
    for algorithm, prefix in (("ippo", "task3"), ("mappo", "task4")):
        folder = results / f"{algorithm}-v1"
        context = folder.name
        try:
            selection = _json((folder / "selection.json").read_bytes())
            candidates = {c["run"]: c for c in selection["candidates"]}
            if (len(candidates) != len(GROUPS) or len(selection["candidates"]) != len(GROUPS)
                    or selection.get("algorithm", "ippo") != algorithm):
                raise ValueError("expected five distinct training groups")
            chosen = candidates[selection["selected_run"]]
            if (chosen != max(candidates.values(), key=_rank)
                    or any(chosen[k] != selection[k] for k in ("sha256", "checkpoint_update"))):
                raise ValueError("selected checkpoint mismatch")
            with ZipFile(folder / "logs.zip") as archive:
                if len(set(archive.namelist())) != len(archive.namelist()):
                    raise ValueError("duplicate archive entries")
                for group in GROUPS:
                    context = f"{prefix}-{group}"
                    row, settings = _run(archive, algorithm, group, selection, candidates[context])
                    if settings != paired_settings.setdefault(group, settings):
                        raise ValueError("IPPO and MAPPO settings differ")
                    rows.append(row)
        except (BadZipFile, OSError, KeyError, TypeError, ValueError, AttributeError, ArithmeticError) as exc:
            raise ValueError(f"invalid training history for {context}: {exc}") from exc
    return rows
