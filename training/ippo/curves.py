"""Render a SkyGrid IPPO or MAPPO run as a standalone SVG using the standard library."""

import argparse
from html import escape
import json
import math
from pathlib import Path


INK, MUTED = "#142f49", "#526b80"
TRAIN, RAW, VALID = "#006e70", "#99bfc7", "#bb501a"
PANELS = (
    ("mean_return", "局均团队回报"), ("win_rate", "胜率"), ("timeout_rate", "超时占比"),
    ("value_loss", "价值损失"), ("entropy", "联合动作熵"), ("approx_kl", "近似 KL 散度"),
)


def read_rows(path, validation=False):
    rows = []
    with path.open(encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                update = record["update"]
                if type(update) is not int or (rows and update <= rows[-1]["update"]):
                    raise ValueError("update 必须为递增整数")
                if validation:
                    count, wins, timeouts = (record[k] for k in ("n_games", "wins", "timeouts"))
                else:
                    results = [g["result"] for g in record["games"]]
                    if not set(results) <= {"win", "loss", "draw", "timeout"}:
                        raise ValueError("未知比赛结果")
                    count, wins, timeouts = len(results), results.count("win"), results.count("timeout")
                if count <= 0 or min(wins, timeouts) < 0 or wins + timeouts > count:
                    raise ValueError("对局计数有误")
                row = dict(update=update, count=count, mean_return=record["mean_return"],
                           win_rate=wins / count, timeout_rate=timeouts / count)
                if not validation:
                    row.update({k: record["ppo"][k] for k, _ in PANELS[3:]})
                if not all(math.isfinite(v) for v in row.values()):
                    raise ValueError("指标包含非有限值")
                rows.append(row)
            except (TypeError, ValueError, KeyError) as exc:
                raise ValueError(f"{path.name} 第 {line_no} 行录入错误，{exc}") from exc
    return rows


def rolling(rows, key, window):
    # Weight game statistics by games and optimizer diagnostics by updates.
    per_game = key in ("mean_return", "win_rate", "timeout_rate")
    for i, row in enumerate(rows):
        group = rows[max(0, i + 1 - window):i + 1]
        if per_game:
            mean = sum(r[key] * r["count"] for r in group) / sum(r["count"] for r in group)
        else:
            mean = sum(r[key] for r in group) / len(group)
        yield row["update"], mean


def y_ticks(values, rate):
    if rate:
        return [0, 0.25, 0.5, 0.75, 1]
    lo, hi = min(values), max(values)
    if lo == hi:
        pad = abs(lo) * 0.1 or 1
        lo, hi = lo - pad, hi + pad
    target = (hi - lo) / 4
    scale = 10 ** math.floor(math.log10(target))
    step = next(m * scale for m in (1, 2, 2.5, 5, 10) if m * scale >= target)
    return [i * step for i in range(math.floor(lo / step), math.ceil(hi / step) + 1)]


def number(v, rate=False):
    if rate:
        if 0 < v < 0.001:
            return "<0.1%"
        return f"{v:.1%}".replace(".0%", "%")
    return f"{v:.4g}" if abs(v) >= 1000 or 0 < abs(v) < 0.1 else f"{v:.2f}"


def text(x, y, label, size=16, color=MUTED, bold=False, anchor="start"):
    return (f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
            f'font-weight="{700 if bold else 400}" text-anchor="{anchor}">'
            f'{escape(str(label))}</text>')


def line(x1, y1, x2, y2, stroke="#dce5ec", width=1):
    return (f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
            f'stroke="{stroke}" stroke-width="{width}"/>')


def dot(x, y, color, radius=5):
    return (f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius}" fill="{color}" '
            'stroke="white" stroke-width="1.8"/>')


def panel(index, rows, validation, window):
    key, title = PANELS[index]
    rate = key.endswith("_rate")
    raw = [(r["update"], r[key]) for r in rows]
    trend = list(rolling(rows, key, window))
    checks = [(r["update"], r[key]) for r in validation] if index < 3 else []
    ticks = y_ticks([v for _, v in raw + checks], rate)
    start, end = raw[0][0], raw[-1][0]

    def x(u):
        return 286 if start == end else 86 + 400 * (u - start) / (end - start)

    def y(v):
        return 268 - 158 * (v - ticks[0]) / (ticks[-1] - ticks[0])

    parts = [f'<g transform="translate({44 + 544 * (index % 3)} {195 + 352 * (index // 3)})">',
             '<rect width="520" height="330" rx="16" fill="white" stroke="#dce5ec"/>',
             text(26, 42, title, 24, INK, True),
             text(26, 76, f"近 {window} 轮   {number(trend[-1][1], rate)}", 17, TRAIN, True)]
    if checks:
        u, value = checks[-1]
        parts.append(text(493, 76, f"验证第 {u} 轮   {number(value, rate)}",
                          17, VALID, True, "end"))
    elif window > 1:
        parts.append(text(493, 76, f"末轮   {number(raw[-1][1], rate)}", 17, MUTED, False, "end"))

    for v in ticks:
        label = number(v, True) if rate else f"{v:.5g}"
        parts.append(line(86, y(v), 486, y(v), "#bdced9" if v == 0 else "#e4ebef"))
        parts.append(text(73, y(v) + 5, label, 14, MUTED, False, "end"))
    divisions = min(4, len(raw) - 1)
    for i in range(divisions + 1):
        u = start if i == 0 else raw[math.ceil(i * len(raw) / divisions) - 1][0]
        parts.append(text(x(u), 305, u, 15, MUTED, False, "middle"))
    for points, color, width in ((raw, RAW, 1.8), (trend, TRAIN, 3.0)):
        if color == RAW and window == 1:
            continue
        coords = " ".join(f"{x(u):.2f},{y(v):.2f}" for u, v in points)
        parts.append(f'<polyline points="{coords}" stroke="{color}" stroke-width="{width}" '
                     'stroke-linejoin="round" stroke-linecap="round" fill="none"/>')
    # Concentric markers keep both series visible even if their last values coincide.
    parts.append(dot(x(end), y(trend[-1][1]), TRAIN, 8 if checks and checks[-1] == trend[-1] else 5))
    for u, value in checks:
        parts.append(dot(x(u), y(value), VALID))
    return "\n".join(parts) + "\n</g>"


def algorithm_label(run_dir):
    # Early IPPO runs may have only metrics.jsonl and validation.jsonl.
    path = run_dir / "run.json"
    if not path.is_file():
        return "IPPO"
    metadata = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(metadata, dict) or not isinstance(metadata.get("contract", {}), dict):
        raise ValueError("run.json 中的训练契约格式有误")
    algorithm = metadata.get("contract", {}).get("algorithm", "ippo")
    if not isinstance(algorithm, str) or algorithm.lower() not in ("ippo", "mappo"):
        raise ValueError(f"run.json 中的训练算法不受支持，{algorithm!r}")
    return algorithm.upper()


def render(run_dir):
    rows = read_rows(run_dir / "metrics.jsonl")
    if not rows:
        raise ValueError("metrics.jsonl 缺少训练记录")
    path = run_dir / "validation.jsonl"
    validation = read_rows(path, True) if path.is_file() else []
    if not {v["update"] for v in validation} <= {r["update"] for r in rows}:
        raise ValueError("验证轮次与训练记录不匹配")
    window = min(10, max(1, len(rows) // 4))
    first, last = rows[0]["update"], rows[-1]["update"]
    run_name = run_dir.resolve().name
    algorithm = algorithm_label(run_dir)
    title = "共享参数 IPPO" if algorithm == "IPPO" else "集中式价值网络 MAPPO"
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1696" height="1024" viewBox="0 0 1696 1024">',
        f'<title>SkyGrid {title} 训练曲线</title>',
        '<rect width="1696" height="1024" fill="#f3f7fa"/>',
        '<g font-family="Segoe UI, Microsoft YaHei, Noto Sans CJK SC, sans-serif">',
        text(44, 65, f"{algorithm} 训练曲线", 36, INK, True),
        text(46, 102, "SkyGrid   /   " + (run_name if len(run_name) <= 24 else run_name[:23] + "…")),
    ]
    for i, (label, value) in enumerate((
        ("更新轮次", f"{first}–{last}" if first != last else first),
        ("训练局数", f'{sum(r["count"] for r in rows):,}'),
        ("验证次数", len(validation)), ("验证局数", f'{sum(r["count"] for r in validation):,}'),
    )):
        parts += [text(625 + i * 264, 52, label),
                  text(625 + i * 264, 96, value, 30, INK, True)]
    parts += [line(44, 126, 1652, 126),
              line(46, 161, 86, 161, TRAIN, 3),
              text(100, 167, f"按掩码采样训练 · 近 {window} 轮均值", 18, TRAIN, True),
              text(1650, 167, "横轴为策略更新轮次", 16, MUTED, False, "end")]
    if window > 1:
        parts += [line(441, 161, 481, 161, RAW, 2), text(495, 167, "训练逐轮值", 18)]
    if validation:
        parts += [dot(716, 161, VALID), text(735, 167, "确定性验证 · 逐次实测", 18, VALID, True)]
    parts.extend(panel(i, rows, validation, window) for i in range(len(PANELS)))
    if validation:
        best = max(validation, key=lambda r: (r["win_rate"], r["mean_return"]))
        summary = (f'验证最高胜率   {number(best["win_rate"], True)}    ·    第 {best["update"]} 轮'
                   f'    ·    {best["count"]} 局    ·    局均团队回报   {number(best["mean_return"])}'
                   f'    ·    超时占比   {number(best["timeout_rate"], True)}')
    else:
        summary = "本次运行暂无确定性验证记录"
    parts += [line(44, 909, 1652, 909), text(46, 950, summary, 21, INK, True),
              text(46, 988, "训练采样在更新前，验证在更新后。局均回报仅统计环境奖励 V1。"
                   "回报、胜率和超时占比按局数加权，超时计入平局。窗口不足时使用已有轮次。"),
              "</g></svg>"]
    return "\n".join(parts) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.suffix.lower() != ".svg":
        parser.error("输出路径应为 .svg 文件")
    try:
        document = render(args.run_dir)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(document, encoding="utf-8")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
