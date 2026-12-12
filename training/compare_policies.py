"""Run the frozen, paired SkyGrid evaluation. Requires Python 3.10+, no ML packages."""
import argparse
import csv
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import platform
import random
from statistics import fmean
import subprocess

from .training_history import training_history


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "training/results"
MAPS = ("Canyon", "Plains", "Mountains")
SEEDS = range(1000, 1020)
GROUPS = {
    1: ("random", "rule", "autonomous"),
    2: ("rule", "rule", "autonomous"),
    3: ("ippo", "rule", "autonomous"),
    4: ("mappo", "rule", "autonomous"),
    5: ("mappo", "ippo", "autonomous"),
    6: ("collaborative", "rule", "hold"),
    7: ("collaborative", "rule", "scripted"),
}
EVENTS = dict(enemy_hits=0.25, terrain_collisions=-0.10, ally_blast_hits=-0.25, base_hp_swing=0.02)
BONUS = dict(win=25, loss=-25, draw=0, timeout=0)
FIELDS = ["group", "map", "seed", "side", "candidate", "opponent", "protocol", "result",
          "ticks", "return", *EVENTS, "own_hp", "opponent_hp"]
LEGACY = ["seed", "side", "candidate", "opponent", "result", "ticks", "return",
          "enemy_hits", "terrain_collisions"]
REPEATS = 10_000
BOOTSTRAP_SEED = 42


def _read(raw, fields):
    reader = csv.DictReader(io.StringIO(raw.decode("ascii")), strict=True)
    if reader.fieldnames != fields:
        raise ValueError(f"unexpected header: {reader.fieldnames}")
    for row in reader:
        if None in row or None in row.values():
            raise ValueError(f"malformed row at line {reader.line_num}")
        yield row


def parse_games(raw: bytes) -> list[dict]:
    """Require the full cross product. Check scores independently of the simulator."""
    expected = {(g, m, s, t) for g in GROUPS for m in MAPS for s in SEEDS for t in "AB"}
    games = {}
    for r in _read(raw, FIELDS):
        for k in ("group", "seed", "ticks", *EVENTS, "own_hp", "opponent_hp"):
            r[k] = int(r[k])
        r["return"] = float(r["return"])
        key = r["group"], r["map"], r["seed"], r["side"]
        if key not in expected or key in games:
            raise ValueError(f"unexpected or duplicate matchup {key}")
        if (r["candidate"], r["opponent"], r["protocol"]) != GROUPS[r["group"]]:
            raise ValueError(f"incorrect policies for {key}")
        a, b = r["own_hp"], r["opponent_hp"]
        if not (0 <= a <= 100 and 0 <= b <= 100 and a - b == r["base_hp_swing"]):
            raise ValueError(f"incorrect HP for {key}")
        if not 1 <= r["ticks"] <= 1200 or min(r["enemy_hits"], r["terrain_collisions"],
                                              r["ally_blast_hits"]) < 0:
            raise ValueError(f"invalid counters for {key}")
        status = {(True, False): "win", (False, True): "loss",
                  (False, False): "draw", (True, True): "timeout"}[a > 0, b > 0]
        if status != r["result"] or (status == "timeout" and r["ticks"] != 1200):
            raise ValueError(f"incorrect result for {key}")
        score = BONUS[status] + sum(r[k] * v for k, v in EVENTS.items())
        if not math.isclose(score, r["return"], abs_tol=1e-7, rel_tol=0):
            raise ValueError(f"reward mismatch for {key}")
        games[key] = r
    if len(games) != len(expected):
        raise ValueError(f"missing matchups, e.g. {min(expected - games.keys())}")
    for m in MAPS:
        for s in SEEDS:
            a, b = (games[2, m, s, side] for side in "AB")
            if (a["ticks"], a["own_hp"], a["opponent_hp"]) != (
                    b["ticks"], b["opponent_hp"], b["own_hp"]):
                raise ValueError(f"Rule mirror mismatch for {m} seed {s}")
    return list(games.values())


def summarize(games: list[dict], *, by_map=False, by_side=False) -> list[dict]:
    rows = []
    for g, (candidate, opponent, protocol) in GROUPS.items():
        for m in MAPS if by_map else ("All",):
            for t in "AB" if by_side else ("All",):
                group = [r for r in games if r["group"] == g and (m == "All" or r["map"] == m)
                         and (t == "All" or r["side"] == t)]
                n = len(group)
                wins, losses, draws, timeouts = (
                    sum(r["result"] == status for r in group) for status in BONUS)
                row = dict(group=g, candidate=candidate, opponent=opponent, protocol=protocol,
                           map=m, side=t, games=n, wins=wins, losses=losses, draws=draws + timeouts,
                           simultaneous_draws=draws, timeouts=timeouts, win_rate=wins/n,
                           loss_rate=losses/n, draw_rate=(draws+timeouts)/n)
                for field in ("ticks", "return", *EVENTS):
                    row["mean_" + field] = fmean(r[field] for r in group)
                rows.append(row)
    return rows


def _interval(differences, games_per_seed):
    # Re-sample the same seed blocks for each comparison. Keep both sides and
    # (for the overall estimate) all three maps together within each block.
    rng = random.Random(BOOTSTRAP_SEED)
    n = len(differences)
    samples = sorted(sum(rng.choices(differences, k=n)) for _ in range(REPEATS))
    return [100 * samples[math.ceil(q * REPEATS) - 1] / (n * games_per_seed)
            for q in (0.025, 0.975)]


def paired(games: list[dict]) -> list[dict]:
    """IPPO minus MAPPO in percentage points. Draws count as wins for neither."""
    result = {(r["group"], r["map"], r["seed"], r["side"]): r["result"] for r in games}
    rows = []
    for kind in ("vs_rule", "direct"):
        for name in ("All", *MAPS):
            maps = MAPS if name == "All" else (name,)
            ippo = mappo = 0
            differences = []
            for seed in SEEDS:
                i = j = 0
                for m in maps:
                    for side in "AB":
                        if kind == "vs_rule":
                            i += result[3, m, seed, side] == "win"
                            j += result[4, m, seed, side] == "win"
                        else:
                            i += result[5, m, seed, side] == "loss"
                            j += result[5, m, seed, side] == "win"
                ippo += i
                mappo += j
                differences.append(i - j)
            n = len(SEEDS) * len(maps) * 2
            lo, hi = _interval(differences, len(maps) * 2)
            rows.append(dict(comparison=kind, map=name, games_per_model=n,
                             ippo_rate=ippo/n, mappo_rate=mappo/n, delta_pp=100*(ippo-mappo)/n,
                             ippo_seeds=sum(x > 0 for x in differences),
                             tied_seeds=differences.count(0), mappo_seeds=sum(x < 0 for x in differences),
                             lower95_pp=lo, upper95_pp=hi))
    return rows


def _run(executable, *args):
    return subprocess.check_output([executable, *args], timeout=900).replace(b"\r\n", b"\n")


def compare_legacy(executable, games):
    """Cross-check all nine fields of the original Canyon evaluation."""
    count = 0
    for g in range(1, 6):
        expected = {(r["seed"], r["side"]): r for r in games
                    if r["group"] == g and r["map"] == "Canyon"}
        for old in _read(_run(executable, *GROUPS[g][:2]), LEGACY):
            key = int(old["seed"]), old["side"]
            new = expected.pop(key, None)
            if (not new or any(old[k] != str(new[k]) for k in LEGACY if k != "return")
                    or not math.isclose(float(old["return"]), new["return"], abs_tol=1e-6)):
                raise ValueError(f"skygrid_train mismatch: group {g}, {key}")
            count += 1
        if expected:
            raise ValueError(f"skygrid_train missing rows in group {g}")
    return count


def _hash(path):
    return sha256(path.read_bytes()).hexdigest()


def check_models(build):
    assets = ROOT / "assets/models"
    manifest = assets / "manifest.json"
    if (build["models_sha256"] != _hash(manifest) or build["max_ticks"] != 1200
            or (build["environment"], build["policy"]) != (2, 1)):
        raise ValueError("rebuild skygrid_benchmark with the current models and game contract")
    models = json.loads(manifest.read_bytes())
    for algorithm in ("ippo", "mappo"):
        folder = RESULTS / (algorithm + "-v1")
        selection = json.loads((folder / "selection.json").read_bytes())
        model = models[algorithm]
        if not (model["sha256"] == _hash(assets / (algorithm + ".sga"))
                and selection["sha256"] == model["checkpoint_sha256"] == _hash(folder / (algorithm + ".pt"))
                and selection["checkpoint_update"] == model["update"]):
            raise ValueError(f"{algorithm} differs from the frozen checkpoint")
    return models


def _csv(rows):
    f = io.StringIO(newline="")
    writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return f.getvalue().encode("utf-8")


def tables(raw):
    games = parse_games(raw)
    return {
        "games.csv": raw,
        "summary.csv": _csv(summarize(games)),
        "by_map.csv": _csv(summarize(games, by_map=True)),
        "by_side.csv": _csv(summarize(games, by_side=True)),
        "by_map_side.csv": _csv(summarize(games, by_map=True, by_side=True)),
        "paired.csv": _csv(paired(games)),
        "training.csv": _csv(training_history(RESULTS)),
    }


def source_files():
    paths = [ROOT / "CMakeLists.txt", ROOT / "src/policies/CMakeLists.txt"]
    for folder in ("include", "src", "training", "tests"):
        for suffix in ("*.cpp", "*.hpp", "*.py"):
            paths.extend((ROOT / folder).rglob(suffix) if folder != "training"
                         else (ROOT / folder).glob(suffix))
    paths.extend((ROOT / "training/ippo").glob("*.py"))
    return sorted(paths)


def evaluate(benchmark: Path, output: Path, reference: Path | None = None):
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"use a new or empty output directory: {output}")
    legacy = benchmark.with_name("skygrid_train" + benchmark.suffix)
    build = json.loads(_run(benchmark, "--metadata"))
    models = check_models(build)
    print(f'{build["build"]}, running fixed policies ...', flush=True)
    raw = _run(benchmark)
    games = parse_games(raw)
    print(f"{len(games)} rows, checking skygrid_train and GUI simulation ...", flush=True)
    checked = compare_legacy(legacy, games)
    if raw != _run(benchmark, "--verify-gui"):
        raise ValueError("second run differs from first run")
    data = tables(raw)
    if reference:
        for name, content in data.items():
            if (reference / name).read_bytes() != content:
                raise ValueError(f"results differ from {reference / name}")
    inputs = [RESULTS / f"{alg}-v1" / file for alg in ("ippo", "mappo")
              for file in ("logs.zip", "selection.json")]
    metadata = dict(
        schema=1, native=build, python=platform.python_version(), encoding=2, reward=1,
        event_weights=EVENTS, terminal_bonus=BONUS, models=models,
        maps=MAPS, seeds=list(SEEDS), sides=["A", "B"], groups=GROUPS,
        supplemental=dict(hold="no commands", scripted={"1": "DefendBase", "31": "AllOutAttack"}),
        comparison="IPPO minus MAPPO, percentage points, draws in denominator",
        bootstrap=dict(block="seed", repeats=REPEATS, rng_seed=BOOTSTRAP_SEED,
                       percentiles=[2.5, 97.5], method="nearest rank"),
        checks=dict(rows=len(games), ticks=sum(r["ticks"] for r in games),
                    legacy_canyon_rows=checked, gui_simulation_rows=len(games), identical_replay=True),
        executable_sha256={p.name: _hash(p) for p in (benchmark, legacy)},
        input_sha256={p.relative_to(ROOT).as_posix(): _hash(p) for p in inputs},
        source_sha256={p.relative_to(ROOT).as_posix(): _hash(p) for p in source_files()},
        csv_sha256={name: sha256(content).hexdigest() for name, content in data.items()},
    )
    output.mkdir(parents=True, exist_ok=True)
    for name, content in data.items():
        (output / name).write_bytes(content)
    (output / "manifest.json").write_bytes((json.dumps(metadata, indent=2) + "\n").encode())
    print(f"Verified {checked} original Canyon rows and {len(games)} replay rows. Wrote {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, required=True,
                        help="skygrid_benchmark executable, next to skygrid_train")
    parser.add_argument("--output", type=Path, required=True, help="new or empty output directory")
    parser.add_argument("--reference", type=Path, help="require byte-identical CSVs from this directory")
    args = parser.parse_args()
    evaluate(args.benchmark.resolve(), args.output, args.reference)
