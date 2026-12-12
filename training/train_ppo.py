"""Train or validate SkyGrid's parameter-sharing IPPO or MAPPO policy."""

import argparse
from dataclasses import asdict, dataclass, fields
from datetime import datetime
import json
import math
import os
from pathlib import Path
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from training.ippo.checkpoint import (
    CONTRACTS, file_hash, load_policy, read_checkpoint, resume_training, save_checkpoint,
)
from training.ippo.evaluate import evaluate
from training.ippo.model import ActorCritic
from training.ippo.optimizer import PPOConfig, make_optimizer, update
from training.ippo.rollout import collect_batch, training_cases
from training.skygrid_env import SkyGridEnv


ROOT = Path(__file__).resolve().parents[1]
MAPS = ("Canyon", "Plains", "Mountains")
OPPONENTS = ("rule", "random")


@dataclass(frozen=True)
class TrainConfig:
    algorithm: str = "ippo"
    seed: int = 42
    hidden_size: int = 128
    episodes_per_update: int = 6
    gamma: float = 0.99
    gae_lambda: float = 0.95
    progress_coef: float = 0.0  # Optional training-only bonus. Validation always uses reward V1.
    maps: tuple = MAPS
    opponents: tuple = ("rule",)
    threads: int = 1
    ppo: PPOConfig = PPOConfig()

    def __post_init__(self):
        if self.algorithm not in CONTRACTS:
            raise ValueError("unknown PPO algorithm")
        if not 0 <= self.seed <= 0xffffffff:
            raise ValueError("seed must be an unsigned 32-bit integer")
        if min(self.hidden_size, self.episodes_per_update, self.threads) < 1:
            raise ValueError("hidden size, episodes per update and threads must be positive")
        if not (0 <= self.gamma <= 1 and 0 <= self.gae_lambda <= 1):
            raise ValueError("gamma and gae_lambda must be in [0, 1]")
        if not math.isfinite(self.progress_coef) or self.progress_coef < 0:
            raise ValueError("progress_coef must be finite and nonnegative")
        for names, choices in ((self.maps, MAPS), (self.opponents, OPPONENTS)):
            if not names or not set(names).issubset(choices):
                raise ValueError(f"invalid scenario selection: {names}")


def default_executable():
    filename = "skygrid_env.exe" if os.name == "nt" else "skygrid_env"
    candidates = [ROOT / tree / subdir / filename for tree in ("build-rl", "build-gui")
                  for subdir in ("Release", "")]
    return next((p for p in candidates if p.is_file()), candidates[0])


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--env", type=Path, default=default_executable(), help="skygrid_env executable")
    p.add_argument("--output", type=Path, help="new or empty directory for this run")
    p.add_argument("--algorithm", choices=tuple(CONTRACTS), help="default ippo, inferred on reload")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--resume", type=Path, help="resume from a complete update")
    mode.add_argument("--evaluate", type=Path, help="validate a saved policy without training")
    p.add_argument("--device", choices=("cpu", "cuda"), default=None)
    p.add_argument("--updates", type=int, help="total target update number, including resumed updates")
    p.add_argument("--save-every", type=int, default=10, help="keep a numbered snapshot every N updates")
    p.add_argument("--eval-every", type=int, default=10, help="also validate on the final update")
    p.add_argument("--eval-pairs", type=int, default=3, help="0 disables validation during training")
    p.add_argument("--eval-start-seed", type=int, default=900,
                   help="first seed for standalone --evaluate within 900..999")
    p.add_argument("--maps", nargs="+", choices=MAPS)
    p.add_argument("--opponents", nargs="+", choices=OPPONENTS)
    for cls in (TrainConfig, PPOConfig):
        for item in fields(cls):
            if item.type in (int, float):
                p.add_argument("--" + item.name.replace("_", "-"), type=item.type,
                               help=f"default: {item.default}")
    return p


def configuration(args, state):
    # Pre-existing IPPO checkpoints predate the optional progress signal.
    defaults = {**asdict(TrainConfig()), **(state["config"] if state else {})}
    settings = {**defaults, "ppo": dict(defaults["ppo"])}
    for group in (settings, settings["ppo"]):
        for key in group:
            value = getattr(args, key, None)
            if value is not None:
                group[key] = tuple(value) if isinstance(value, list) else value
    cfg = TrainConfig(**{**settings, "ppo": PPOConfig(**settings["ppo"])})
    if state and cfg.algorithm != defaults["algorithm"]:
        raise ValueError("algorithm must match the checkpoint")
    if args.resume and asdict(cfg) != defaults:
        raise ValueError("resume uses the original training configuration")
    return cfg


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def append_record(path, row):
    with path.open("a", encoding="utf-8") as log:
        log.write(json.dumps(row, allow_nan=False) + "\n")


def run(args):
    executable = args.env.resolve()
    if not executable.is_file():
        raise FileNotFoundError(f"build skygrid_env first or supply --env: {executable}")
    if min(args.eval_every, args.save_every) <= 0 or not 0 <= args.eval_pairs <= 100:
        raise ValueError("positive intervals and 0 to 100 evaluation pairs required")
    if not args.evaluate and args.eval_start_seed != 900:
        raise ValueError("--eval-start-seed is for standalone --evaluate only")
    state = read_checkpoint(args.resume or args.evaluate) if args.resume or args.evaluate else None
    cfg = configuration(args, state)
    device = args.device or (state["device"] if args.resume else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable with the current PyTorch installation")
    if device == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(cfg.threads)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(cfg.seed)
    output = args.output or ROOT / "training" / "runs" / datetime.now().strftime(
        cfg.algorithm + "-%Y%m%d-%H%M%S-%f")
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"output directory is not empty: {output}")
    if args.evaluate:
        policy = load_policy(args.evaluate, device)
        result = evaluate(policy, executable, cfg.maps, cfg.opponents, args.eval_pairs,
                          start_seed=args.eval_start_seed)
        output.mkdir(parents=True, exist_ok=True)
        write_json(output / "evaluation.json", result)
        print(f"Validation: {result['wins']} wins in {result['n_games']} games. Results: {output}")
        return result

    env_hash = file_hash(executable)
    model = ActorCritic(cfg.hidden_size, centralized=cfg.algorithm == "mappo").to(device)
    optimizer = make_optimizer(model, cfg.ppo)
    progress = {"update": 0, "episodes": 0, "ticks": 0, "samples": 0, "optimizer_steps": 0}
    if state:
        progress = resume_training(state, model, optimizer, env_hash)
    target = args.updates if args.updates is not None else progress["update"] + 4
    if target <= progress["update"]:
        raise ValueError("--updates must exceed the completed update number")
    output.mkdir(parents=True, exist_ok=True)
    config = asdict(cfg)
    sources = [Path(__file__), ROOT / "training" / "skygrid_env.py",
               *sorted((ROOT / "training" / "ippo").glob("*.py"))]
    write_json(output / "run.json", {
        "contract": CONTRACTS[cfg.algorithm], "config": config, "device": device, "target_updates": target,
        "eval_pairs": args.eval_pairs, "eval_every": args.eval_every, "save_every": args.save_every,
        "resume": str(args.resume.resolve()) if state else None, "start": progress,
        "python": sys.version, "torch": str(torch.__version__), "env_sha256": env_hash,
        "source_sha256": {f.name: file_hash(f) for f in sources},
        "train_seeds": [0, 899], "validation_seeds": [900, 999],
    })
    print(f"{cfg.algorithm.upper()} on {device}, {sum(p.numel() for p in model.parameters()):,} parameters. {output}",
          flush=True)
    start = time.monotonic()
    best = None
    with SkyGridEnv(executable, include_global_state=model.centralized) as env:
        for iteration in range(progress["update"] + 1, target + 1):
            cases = training_cases(cfg.seed, progress["episodes"], cfg.episodes_per_update,
                                   cfg.maps, cfg.opponents)
            batch, games = collect_batch(env, model, cases, cfg.gamma, cfg.gae_lambda,
                                         cfg.progress_coef)
            stats = update(model, optimizer, batch, cfg.ppo)
            if not all(math.isfinite(v) for v in stats.values()) or not stats["optimizer_steps"]:
                raise FloatingPointError("no usable PPO update")
            if not torch.stack([p.detach().isfinite().all() for p in model.parameters()]).all():
                raise FloatingPointError("non-finite parameters after update")
            progress["update"] = iteration
            progress["episodes"] += len(games)
            progress["samples"] += len(batch["actions"])
            progress["ticks"] += sum(g["ticks"] for g in games)
            progress["optimizer_steps"] += int(stats["optimizer_steps"])
            mean_return = sum(g["return"] for g in games) / len(games)
            row = {**progress, "mean_return": mean_return, "games": games, "ppo": stats}
            row["elapsed_seconds"] = round(time.monotonic() - start, 3)
            # Persist training independently of validation. A failed evaluation
            # must not leave a checkpoint with no matching training record.
            append_record(output / "metrics.jsonl", row)
            save_args = dict(model=model, optimizer=optimizer, config=config,
                             progress=progress, env_hash=env_hash)
            save_checkpoint(output / "latest.pt", **save_args)
            if iteration % args.save_every == 0 or iteration == target:
                save_checkpoint(output / f"update-{iteration:06}.pt", **save_args)
            if args.eval_pairs and (iteration % args.eval_every == 0 or iteration == target):
                report = evaluate(model, executable, cfg.maps, cfg.opponents, args.eval_pairs)
                append_record(output / "validation.jsonl", {"update": iteration, **report})
                score = (report["win_rate"], report["mean_return"])
                if best is None or score > best:
                    best = score
                    save_checkpoint(output / "best.pt", **save_args)
                    write_json(output / "best.json", {"update": iteration, **report})
            print(f"{iteration}/{target} episodes={progress['episodes']} samples={progress['samples']} "
                  f"return={mean_return:.3f} kl={stats['approx_kl']:.5f} "
                  f"entropy={stats['entropy']:.4f}", flush=True)
    write_json(output / "summary.json", {**progress, "elapsed_seconds": round(time.monotonic() - start, 3)})
    return progress


if __name__ == "__main__":
    cli = parser()
    try:
        run(cli.parse_args())
    except (ValueError, FileNotFoundError) as exc:
        cli.error(str(exc))
