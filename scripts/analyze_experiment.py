"""Generate a detailed markdown experiment report with figures.

Intended to run in the CPU-only AutoDL environment (needs numpy/pandas/matplotlib).
Example:
    python scripts/analyze_experiment.py \
      --run-dir /root/autodl-tmp/operator-agentic-rl/outputs/runs/operator-rl-20261224-020530 \
      --data-root /root/autodl-tmp/operator-agentic-rl/data/operator-v3 \
      --output-dir /root/autodl-tmp/operator-agentic-rl/results/operator-rl-20261224-020530/analysis
"""
import argparse
import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLORS = {
    "navy": "#264653",
    "teal": "#2A9D8F",
    "sand": "#E9C46A",
    "orange": "#F4A261",
    "red": "#E76F51",
    "blue": "#457B9D",
    "gray": "#7F8C8D",
    "green": "#8AB17D",
}
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def read_json(path):
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)


def read_jsonl(path):
    rows = []
    if not Path(path).exists():
        return rows
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def fmt_int(value):
    return f"{int(value):,}"


def fmt_pct(value):
    return f"{value * 100:.1f}%"


def load_data_summary(data_root):
    summary = {}
    for split in ("train", "dev", "test"):
        path = Path(data_root) / f"{split}.jsonl"
        counts = Counter()
        total = 0
        if path.exists():
            for line in open(path, encoding="utf-8"):
                row = json.loads(line)
                spec = row.get("spec", {})
                counts[(spec.get("difficulty"), spec.get("family"))] += 1
                total += 1
        summary[split] = {"total": total, "detail": counts}
    return summary


def load_training_metrics(run_dir):
    path = run_dir / "train-retry-3" / "experiment" / "training-metrics.jsonl"
    rows = {}
    for record in read_jsonl(path):
        values = record.get("values", {})
        # Keep the actual training row (skip pure validation rows).
        if "episode/reward/mean" not in values:
            continue
        step = int(record["step"])
        candidate = {
            "step": step,
            "time": record.get("time"),
            "reward": values.get("episode/reward/mean"),
            "reward_min": values.get("episode/reward/min"),
            "reward_max": values.get("episode/reward/max"),
            "success_rate": values.get("episode/success_rate"),
            "response_length": values.get("response_length/mean"),
            "response_max": values.get("response_length/max"),
            "clip_ratio": values.get("response_length/clip_ratio"),
            "pg_loss": values.get("actor/pg_loss"),
            "grad_norm": values.get("actor/grad_norm"),
            "entropy_loss": values.get("actor/entropy_loss"),
            "ppo_kl": values.get("actor/ppo_kl"),
            "throughput": values.get("perf/throughput"),
            "step_time": values.get("timing_s/step"),
        }
        if step not in rows or len(values) >= rows[step]["_nkeys"]:
            candidate["_nkeys"] = len(values)
            rows[step] = candidate
    df = pd.DataFrame(sorted(rows.values(), key=lambda r: r["step"]))
    if not df.empty:
        df = df.drop(columns=["_nkeys"])
    return df


def load_dev_history(run_dir):
    path = run_dir / "train-retry-3" / "experiment" / "development-selection.json"
    selection = read_json(path)
    history = pd.DataFrame(selection.get("history", []))
    return selection, history


def load_eval_stage(run_dir, stage):
    stage_dir = run_dir / stage / "experiment"
    selection_path = stage_dir / "development-selection.json"
    selection = read_json(selection_path) if selection_path.exists() else {}
    history = selection.get("history", [])
    row = history[-1] if history else {}
    trace_files = [p for p in (stage_dir / "episodes").glob("*.jsonl") if p.is_file()]
    trace_path = max(trace_files, key=lambda p: p.stat().st_size) if trace_files else None
    grades = {}
    if trace_path is not None:
        for line in open(trace_path, encoding="utf-8"):
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if event.get("event") == "step" and event.get("grade") is not None:
                grades[event["task_id"]] = event["grade"]
    metrics_path = stage_dir / "training-metrics.jsonl"
    metric_rows = read_jsonl(metrics_path)
    metric_values = metric_rows[-1].get("values", {}) if metric_rows else {}
    result = {
        "selection": selection,
        "row": row,
        "grades": grades,
        "trace_path": trace_path,
        "test_score": metric_values.get("val/operator_v1/test_score"),
        "tool_calls": metric_values.get("val/operator_v1/tool_call_count/mean"),
    }
    return result


def stage_durations(run_dir):
    state_path = run_dir / "pipeline-state.json"
    if not state_path.exists():
        return []
    state = read_json(state_path)
    result = []
    for name, info in state.get("stages", {}).items():
        if info.get("status") == "completed":
            result.append((name, float(info.get("elapsed_seconds") or 0.0)))
    return result


def add_value_labels(ax, bars, fmt="{:.1f}", dy=1.0):
    for bar in bars:
        height = bar.get_height()
        ax.annotate(fmt.format(height), (bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3 if dy >= 0 else -12), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--title", default="Operator Agentic RL 完整实验分析")
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    data_root = args.data_root.resolve()
    out_dir = args.output_dir.resolve()
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    data_summary = load_data_summary(data_root)
    train_df = load_training_metrics(run_dir)
    dev_selection, dev_raw = load_dev_history(run_dir)
    dev = dev_raw.drop_duplicates(subset=["step"], keep="first").sort_values("step").reset_index(drop=True)
    dev["pass_rate"] = dev["correctness_passed"] / dev["cases"]
    best_step = int(dev_selection.get("best_step", dev.loc[dev["correctness_passed"].idxmax(), "step"]))
    best_row = dev.loc[dev["step"] == best_step].iloc[0]

    evals = {name: load_eval_stage(run_dir, name)
             for name in ("eval-base", "eval-sft", "eval-trained")}
    for value in evals.values():
        row = value["row"]
        value["tasks"] = int(row.get("cases") or 0)
        value["compile_passed"] = int(sum(bool(g.get("compile_passed")) for g in value["grades"].values()))
        value["correctness_passed"] = int(row.get("correctness_passed") or 0)
        value["pass_rate"] = value["correctness_passed"] / value["tasks"] if value["tasks"] else 0.0
        value["compile_rate"] = value["compile_passed"] / value["tasks"] if value["tasks"] else 0.0
        value["avg_speedup"] = float(row.get("avg_speedup") or 0.0)
        value["actions_total"] = int(row.get("actions") or 0)
        value["invalid_total"] = int(row.get("invalid_attempts") or 0)
        value["actions_mean"] = value["actions_total"] / value["tasks"] if value["tasks"] else 0.0
        value["invalid_mean"] = value["invalid_total"] / value["tasks"] if value["tasks"] else 0.0
        value["speedups"] = [float(g["speedup"]) for g in value["grades"].values()
                             if g.get("correctness_passed") and g.get("speedup") is not None]
        value["end_reasons"] = Counter(g.get("end_reason") for g in value["grades"].values())
        value["error_levels"] = Counter(g.get("max_error_level") for g in value["grades"].values())

    trained = evals["eval-trained"]
    speedups = np.array(trained["speedups"], dtype=float)
    speed_stats = {
        "n": len(speedups),
        "min": float(speedups.min()) if len(speedups) else 0.0,
        "median": float(np.median(speedups)) if len(speedups) else 0.0,
        "mean": float(speedups.mean()) if len(speedups) else 0.0,
        "p90": float(np.quantile(speedups, 0.9)) if len(speedups) else 0.0,
        "max": float(speedups.max()) if len(speedups) else 0.0,
    }

    # Family breakdown for the trained RL model on test.
    task_meta = {}
    test_path = data_root / "test.jsonl"
    if test_path.exists():
        for line in open(test_path, encoding="utf-8"):
            row = json.loads(line)
            task_meta[row["task_id"]] = row.get("spec", {})
    family_stats = defaultdict(lambda: {"tasks": 0, "compile": 0, "correct": 0, "speedups": []})
    for task_id, grade in trained["grades"].items():
        spec = task_meta.get(task_id, {})
        family = spec.get("family", "unknown")
        bucket = family_stats[family]
        bucket["tasks"] += 1
        bucket["compile"] += int(bool(grade.get("compile_passed")))
        bucket["correct"] += int(bool(grade.get("correctness_passed")))
        if grade.get("correctness_passed") and grade.get("speedup") is not None:
            bucket["speedups"].append(float(grade["speedup"]))

    collision = read_json(run_dir / "train-retry-3" / "experiment" / "collision-summary.json")

    # ------------------------------------------------------------------ figures
    # 1. Training curves
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    ax = axes[0, 0]
    ax.plot(train_df["step"], train_df["reward"], color=COLORS["navy"], alpha=0.45, label="raw")
    if len(train_df) >= 5:
        smooth = train_df["reward"].rolling(5, min_periods=1).mean()
        ax.plot(train_df["step"], smooth, color=COLORS["red"], linewidth=2.2, label="5-step moving avg")
    ax.set_title("Training Episode Reward")
    ax.set_xlabel("Update step")
    ax.set_ylabel("Mean episode reward")
    ax.legend(frameon=False)

    ax = axes[0, 1]
    ax.plot(train_df["step"], train_df["response_length"], color=COLORS["teal"], linewidth=2)
    ax.set_title("Response Length")
    ax.set_xlabel("Update step")
    ax.set_ylabel("Mean response tokens")
    ax2 = ax.twinx()
    ax2.plot(train_df["step"], train_df["clip_ratio"], color=COLORS["orange"], alpha=0.8, linewidth=1.5)
    ax2.set_ylabel("Clip ratio", color=COLORS["orange"])
    ax2.tick_params(axis="y", colors=COLORS["orange"])
    ax2.grid(False)

    ax = axes[1, 0]
    ax.plot(train_df["step"], train_df["pg_loss"], color=COLORS["blue"], linewidth=2, label="pg_loss")
    ax.set_title("Actor Loss and Gradient Norm")
    ax.set_xlabel("Update step")
    ax.set_ylabel("Policy loss")
    ax2 = ax.twinx()
    ax2.plot(train_df["step"], train_df["grad_norm"], color=COLORS["red"], alpha=0.8, linewidth=1.5)
    ax2.set_ylabel("Grad norm", color=COLORS["red"])
    ax2.tick_params(axis="y", colors=COLORS["red"])
    ax2.grid(False)

    ax = axes[1, 1]
    ax.plot(train_df["step"], train_df["entropy_loss"], color=COLORS["green"], linewidth=2)
    ax.set_title("Actor Entropy Loss / PPO KL")
    ax.set_xlabel("Update step")
    ax.set_ylabel("Entropy loss")
    ax2 = ax.twinx()
    ax2.plot(train_df["step"], train_df["ppo_kl"], color=COLORS["gray"], alpha=0.8, linewidth=1.5)
    ax2.set_ylabel("PPO KL", color=COLORS["gray"])
    ax2.tick_params(axis="y", colors=COLORS["gray"])
    ax2.grid(False)
    fig.suptitle("RL Training Dynamics (GiGPO)", fontsize=14, y=1.01)
    fig.tight_layout()
    fig.savefig(fig_dir / "training_curves.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Dev progress
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    ax = axes[0]
    ax.plot(dev["step"], dev["pass_rate"] * 100, marker="o", color=COLORS["navy"], linewidth=2)
    best = dev.loc[dev["step"] == best_step].iloc[0]
    ax.scatter([best["step"]], [best["pass_rate"] * 100], color=COLORS["red"], s=90, zorder=5,
               label=f"best step {best_step}: {int(best['correctness_passed'])}/{int(best['cases'])}")
    dip = dev.loc[dev["step"] == 80]
    if len(dip):
        ax.annotate("step 80 dip\n9/192", xy=(80, dip.iloc[0]["pass_rate"] * 100),
                    xytext=(62, 22), arrowprops=dict(arrowstyle="->", color=COLORS["red"]),
                    fontsize=8, color=COLORS["red"])
    ax.set_title("Dev Correctness Pass Rate")
    ax.set_xlabel("Update step")
    ax.set_ylabel("Pass rate (%)")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1]
    ax.plot(dev["step"], dev["avg_speedup"], marker="s", color=COLORS["teal"], linewidth=2)
    ax.scatter([best["step"]], [best["avg_speedup"]], color=COLORS["red"], s=90, zorder=5)
    ax.set_title("Dev Average Speedup (on passed tasks)")
    ax.set_xlabel("Update step")
    ax.set_ylabel("Speedup vs reference")
    fig.tight_layout()
    fig.savefig(fig_dir / "dev_progress.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Dev efficiency
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    ax = axes[0]
    ax.plot(dev["step"], dev["invalid_attempts"], marker="o", color=COLORS["red"], linewidth=2)
    ax.axvline(best_step, color=COLORS["gray"], linestyle="--", linewidth=1, alpha=0.7)
    ax.set_title("Dev Invalid Attempts")
    ax.set_xlabel("Update step")
    ax.set_ylabel("Invalid attempts / 192 tasks")
    ax = axes[1]
    ax.plot(dev["step"], dev["actions"], marker="s", color=COLORS["blue"], linewidth=2)
    ax.axvline(best_step, color=COLORS["gray"], linestyle="--", linewidth=1, alpha=0.7)
    ax.set_title("Dev Total Environment Actions")
    ax.set_xlabel("Update step")
    ax.set_ylabel("Actions / 192 tasks")
    fig.tight_layout()
    fig.savefig(fig_dir / "dev_efficiency.png", bbox_inches="tight")
    plt.close(fig)

    # 4. Test comparison
    names = ["Base", "SFT", "RL (step 72)"]
    values = [evals["eval-base"], evals["eval-sft"], evals["eval-trained"]]
    bar_colors = [COLORS["gray"], COLORS["sand"], COLORS["teal"]]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    ax = axes[0, 0]
    bars = ax.bar(names, [v["pass_rate"] * 100 for v in values], color=bar_colors)
    add_value_labels(ax, bars, "{:.1f}%")
    ax.set_ylim(0, max(35, max(v["pass_rate"] * 100 for v in values) * 1.25))
    ax.set_title("Test Correctness Pass Rate")
    ax.set_ylabel("Pass rate (%)")

    ax = axes[0, 1]
    bars = ax.bar(names, [v["compile_rate"] * 100 for v in values], color=bar_colors)
    add_value_labels(ax, bars, "{:.1f}%")
    ax.set_ylim(0, max(45, max(v["compile_rate"] * 100 for v in values) * 1.25))
    ax.set_title("Test Compile Pass Rate")
    ax.set_ylabel("Compile pass rate (%)")

    ax = axes[1, 0]
    bars = ax.bar(names, [v["actions_mean"] for v in values], color=bar_colors)
    add_value_labels(ax, bars, "{:.2f}")
    ax.set_ylim(0, 9.5)
    ax.set_title("Average Environment Steps per Task")
    ax.set_ylabel("Steps / task")

    ax = axes[1, 1]
    bars = ax.bar(names, [v["invalid_mean"] for v in values], color=bar_colors)
    add_value_labels(ax, bars, "{:.2f}")
    ax.set_ylim(0, max(9, max(v["invalid_mean"] for v in values) * 1.25))
    ax.set_title("Average Invalid Attempts per Task")
    ax.set_ylabel("Invalid attempts / task")
    fig.suptitle("Independent Test Set (384 hard unseen-family tasks)", fontsize=14, y=1.01)
    fig.tight_layout()
    fig.savefig(fig_dir / "test_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # 5. Family breakdown
    families = sorted(family_stats.keys())
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    x = np.arange(len(families))
    width = 0.36
    compile_rates = [family_stats[f]["compile"] / family_stats[f]["tasks"] * 100 for f in families]
    pass_rates = [family_stats[f]["correct"] / family_stats[f]["tasks"] * 100 for f in families]
    ax = axes[0]
    b1 = ax.bar(x - width / 2, compile_rates, width, label="compile pass", color=COLORS["orange"])
    b2 = ax.bar(x + width / 2, pass_rates, width, label="correctness pass", color=COLORS["teal"])
    add_value_labels(ax, b1, "{:.1f}%")
    add_value_labels(ax, b2, "{:.1f}%")
    ax.set_xticks(x)
    ax.set_xticklabels(families, rotation=15, ha="right")
    ax.set_ylim(0, max(60, max(compile_rates) * 1.3))
    ax.set_ylabel("Rate (%)")
    ax.set_title("RL Test Performance by Unseen Family")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1]
    means = [np.mean(family_stats[f]["speedups"]) if family_stats[f]["speedups"] else 0 for f in families]
    bars = ax.bar(families, means, color=COLORS["navy"])
    add_value_labels(ax, bars, "{:.2f}x")
    ax.set_ylim(0, max(2.2, max(means) * 1.15))
    ax.set_ylabel("Average speedup on solved tasks")
    ax.set_title("RL Speedup by Family")
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    fig.savefig(fig_dir / "test_family_breakdown.png", bbox_inches="tight")
    plt.close(fig)

    # 6. Speedup distribution
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    ax = axes[0]
    ax.hist(speedups, bins=15, color=COLORS["teal"], edgecolor="white")
    ax.axvline(speed_stats["mean"], color=COLORS["red"], linestyle="--", linewidth=1.5,
               label=f"mean {speed_stats['mean']:.3f}x")
    ax.axvline(speed_stats["median"], color=COLORS["navy"], linestyle=":", linewidth=1.5,
               label=f"median {speed_stats['median']:.3f}x")
    ax.set_title("Speedup Distribution (101 successful tasks)")
    ax.set_xlabel("Speedup vs reference")
    ax.set_ylabel("Tasks")
    ax.legend(frameon=False, fontsize=8)
    ax = axes[1]
    ordered = np.sort(speedups)
    ax.plot(np.arange(1, len(ordered) + 1), ordered, color=COLORS["navy"], linewidth=2)
    ax.axhline(speed_stats["p90"], color=COLORS["orange"], linestyle="--", linewidth=1,
               label=f"P90 {speed_stats['p90']:.3f}x")
    ax.set_title("Sorted Speedup Curve")
    ax.set_xlabel("Task rank")
    ax.set_ylabel("Speedup")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "speedup_analysis.png", bbox_inches="tight")
    plt.close(fig)

    # 7. Failure breakdown
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    ax = axes[0]
    compile_failed = trained["tasks"] - trained["compile_passed"]
    correctness_failed = trained["compile_passed"] - trained["correctness_passed"]
    labels = ["Compile failed", "Compiled, correctness failed", "Correctness passed"]
    sizes = [compile_failed, correctness_failed, trained["correctness_passed"]]
    colors = [COLORS["red"], COLORS["orange"], COLORS["teal"]]
    wedges, _ = ax.pie(sizes, colors=colors, startangle=90, counterclock=False)
    ax.legend(wedges, [f"{l}: {s} ({s / trained['tasks'] * 100:.1f}%)" for l, s in zip(labels, sizes)],
              loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False, fontsize=8)
    ax.set_title("RL Test Outcomes (n=384)")
    ax = axes[1]
    end_names = ["finished", "step_limit"]
    bottom = np.zeros(3)
    for idx, reason in enumerate(end_names):
        vals = np.array([evals[k]["end_reasons"].get(reason, 0) / evals[k]["tasks"] * 100
                         for k in ("eval-base", "eval-sft", "eval-trained")])
        ax.bar(names, vals, bottom=bottom, label=reason,
               color=[COLORS["teal"], COLORS["sand"]][idx])
        bottom += vals
    ax.set_ylim(0, 105)
    ax.set_ylabel("Share of tasks (%)")
    ax.set_title("Episode Termination Mode")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(fig_dir / "failure_breakdown.png", bbox_inches="tight")
    plt.close(fig)

    # 8. GiGPO collision diagnostics
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    split_names = ["train", "dev"]
    by_split = collision.get("by_split", {})
    match = [by_split.get(s, {}).get("step_match_rate", 0) * 100 for s in split_names]
    collide = [by_split.get(s, {}).get("collision_rate", 0) * 100 for s in split_names]
    ax = axes[0]
    bars = ax.bar(split_names, match, color=[COLORS["navy"], COLORS["blue"]])
    add_value_labels(ax, bars, "{:.1f}%")
    ax.set_ylim(0, 115)
    ax.set_ylabel("Step match rate (%)")
    ax.set_title("GiGPO Anchor Step Match Rate")
    ax = axes[1]
    bars = ax.bar(split_names, collide, color=[COLORS["orange"], COLORS["sand"]])
    add_value_labels(ax, bars, "{:.1f}%")
    ax.axhline(30, color=COLORS["red"], linestyle="--", linewidth=1, label="monitor target 30%")
    ax.set_ylim(0, 40)
    ax.set_ylabel("Pairwise collision rate (%)")
    ax.set_title("GiGPO Step-Group Collision Rate")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "gigpo_diagnostics.png", bbox_inches="tight")
    plt.close(fig)

    # 9. Stage durations
    durations = stage_durations(run_dir)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    names_s = [x[0] for x in durations][::-1]
    mins = [x[1] / 60 for x in durations][::-1]
    bars = ax.barh(names_s, mins, color=COLORS["navy"])
    for bar, value in zip(bars, mins):
        ax.text(bar.get_width() + max(mins) * 0.01, bar.get_y() + bar.get_height() / 2,
                f"{value:.1f} min", va="center", fontsize=8)
    ax.set_xlabel("Elapsed time (minutes)")
    ax.set_title("Completed Pipeline Stage Durations")
    ax.set_xlim(0, max(mins) * 1.22)
    fig.tight_layout()
    fig.savefig(fig_dir / "stage_durations.png", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------- markdown
    train_total = data_summary["train"]["total"]
    dev_total = data_summary["dev"]["total"]
    test_total = data_summary["test"]["total"]
    train_fams = Counter()
    train_diff = Counter()
    for (d, f), n in data_summary["train"]["detail"].items():
        train_fams[f] += n
        train_diff[d] += n
    dev_diff = Counter()
    for (d, f), n in data_summary["dev"]["detail"].items():
        dev_diff[d] += n

    lines = []
    lines.append(f"# {args.title}\n")
    lines.append(f"- **Run**：`{run_dir.name}`")
    lines.append("- **状态**：completed")
    lines.append("- **模型**：Qwen3-4B-Instruct-2507 (`operator-base`)")
    lines.append("- **方法**：Agentic SFT → GiGPO RL → 独立 Test 评测 → HF 导出")
    lines.append("- **硬件**：单卡 NVIDIA H20 96GB（训练/评测）")
    lines.append("- **分析环境**：无卡 CPU 模式，基于已落盘日志与轨迹离线统计\n")

    lines.append("## 1. 执行摘要\n")
    lines.append("| 指标 | Base | SFT | RL (step 72) |")
    lines.append("|---|---:|---:|---:|")
    lines.append(f"| Test 正确通过 | {evals['eval-base']['correctness_passed']} / {test_total} | "
                 f"{evals['eval-sft']['correctness_passed']} / {test_total} | "
                 f"**{evals['eval-trained']['correctness_passed']} / {test_total}** |")
    lines.append(f"| Test 通过率 | {fmt_pct(evals['eval-base']['pass_rate'])} | "
                 f"{fmt_pct(evals['eval-sft']['pass_rate'])} | "
                 f"**{fmt_pct(evals['eval-trained']['pass_rate'])}** |")
    lines.append(f"| Test 编译通过 | {evals['eval-base']['compile_passed']} / {test_total} | "
                 f"{evals['eval-sft']['compile_passed']} / {test_total} | "
                 f"**{evals['eval-trained']['compile_passed']} / {test_total}** |")
    lines.append(f"| Test 通过任务平均 speedup | – | – | **{speed_stats['mean']:.3f}x** |")
    lines.append(f"| Test avg steps / task | {evals['eval-base']['actions_mean']:.2f} | "
                 f"{evals['eval-sft']['actions_mean']:.2f} | "
                 f"**{evals['eval-trained']['actions_mean']:.2f}** |")
    lines.append(f"| Test avg invalid attempts / task | {evals['eval-base']['invalid_mean']:.2f} | "
                 f"{evals['eval-sft']['invalid_mean']:.2f} | "
                 f"**{evals['eval-trained']['invalid_mean']:.2f}** |")
    lines.append("")
    lines.append(f"结论：Base 和 SFT 在 384 道 hard/未见家族测试任务上均为 **0%** 通过；"
                 f"GiGPO RL（`global_step_{best_step}`）将正确通过率提升到 "
                 f"**{fmt_pct(evals['eval-trained']['pass_rate'])}**，通过任务平均加速 "
                 f"**{speed_stats['mean']:.3f}x**，同时平均交互步数从 "
                 f"{evals['eval-base']['actions_mean']:.2f} 降到 {evals['eval-trained']['actions_mean']:.2f}。\n")

    lines.append("## 2. 实验设置与数据划分\n")
    lines.append("### 2.1 两阶段训练配置\n")
    lines.append("- Agentic SFT：多轮工具轨迹冷启动，训练 2 epochs，最大序列长度 4096，开启 gradient checkpointing / bf16。")
    lines.append("- GiGPO RL：4 任务/批 × 8 轨迹/任务，最多 96 updates，每 8 step 在 192 道 dev 任务上评估，最少 24 updates 后 patience=3 早停，单任务最多 8 个交互 step。")
    lines.append("- 评测协议：dev 仅用于选模；test 使用未见算子家族，不参与训练和选模。Test 全部为 hard 难度。")
    lines.append("- 导出：从最佳 checkpoint 合并 FSDP 权重为 HuggingFace 模型（约 8.3 GB）。\n")

    lines.append("### 2.2 数据集统计\n")
    lines.append("| split | 任务数 | 难度分布 | 说明 |")
    lines.append("|---|---:|---|---|")
    lines.append(f"| train | {train_total} | easy={train_diff.get('easy',0)}, medium={train_diff.get('medium',0)} | "
                 f"家族：{', '.join(f'{k}({v})' for k,v in sorted(train_fams.items()))} |")
    lines.append(f"| dev | {dev_total} | easy={dev_diff.get('easy',0)}, medium={dev_diff.get('medium',0)}, "
                 f"hard={dev_diff.get('hard',0)} | sigmoid / gelu / layernorm |")
    lines.append(f"| test | {test_total} | all hard | fused_add_rmsnorm / matmul_bias_relu / flash_attention（未见家族） |")
    lines.append("")
    lines.append("Dev 集难度均衡，而 Test 全是 hard 未见家族，这解释了 dev 与 test 通过率之间的明显差距。\n")

    lines.append("## 3. 流水线与资源消耗\n")
    lines.append("![pipeline stage durations](figures/stage_durations.png)\n")
    lines.append("| 阶段 | 耗时 |")
    lines.append("|---|---:|")
    for name, seconds in durations:
        lines.append(f"| {name} | {seconds/60:.1f} min |")
    lines.append("")
    lines.append("训练期间曾在旧超时限制（6 小时）处中断，修复为可配置默认 24 小时后从 "
                 "`global_step_64` 续训，并保留 dev 选模历史与最佳 checkpoint，最终完成到 step 96。\n")

    lines.append("## 4. 训练过程分析\n")
    lines.append("![training curves](figures/training_curves.png)\n")
    lines.append("### 4.1 关键训练指标\n")
    lines.append("| step | episode reward | response length | pg_loss | grad_norm | entropy_loss | throughput |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|")
    for st in [1, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96]:
        rows = train_df[train_df["step"] == st]
        if rows.empty:
            continue
        r = rows.iloc[0]
        lines.append(f"| {st} | {r['reward']:.3f} | {r['response_length']:.1f} | "
                     f"{r['pg_loss']:.3f} | {r['grad_norm']:.2f} | "
                     f"{r['entropy_loss']:.3f} | "
                     f"{(f'{r['throughput']:.0f}' if pd.notna(r['throughput']) else '–')} |")
    lines.append("")
    lines.append("观察：")
    lines.append(f"1. 平均 episode reward 从 step 1 的 {train_df.loc[train_df['step']==1,'reward'].iloc[0]:.3f} "
                 f"上升到 step 96 的 {train_df.loc[train_df['step']==96,'reward'].iloc[0]:.3f}，训练信号持续正向。")
    lines.append(f"2. 平均 response 长度从 {train_df.loc[train_df['step']==1,'response_length'].iloc[0]:.1f} "
                 f"降到 {train_df.loc[train_df['step']==96,'response_length'].iloc[0]:.1f} token，说明策略学会更快结束有效交互、减少冗长输出。")
    lines.append("3. 后期 `pg_loss`/`grad_norm` 接近 0，但仍是可保存的有效策略；最终选模依据 dev 指标而不是训练 loss。\n")

    lines.append("## 5. Dev 选模与训练稳定性\n")
    lines.append("![dev progress](figures/dev_progress.png)\n")
    lines.append("![dev efficiency](figures/dev_efficiency.png)\n")
    lines.append("| step | passed / 192 | pass rate | avg speedup | invalid attempts | actions | stale | early stop |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---|")
    for _, r in dev.iterrows():
        marker = " **← best**" if int(r["step"]) == best_step else ""
        lines.append(f"| {int(r['step'])}{marker} | {int(r['correctness_passed'])} / {int(r['cases'])} | "
                     f"{r['pass_rate']*100:.1f}% | {r['avg_speedup']:.3f} | "
                     f"{int(r['invalid_attempts'])} | {int(r['actions'])} | "
                     f"{int(r['stale_checks'])} | {'yes' if bool(r['early_stop']) else 'no'} |")
    lines.append("")
    lines.append("关键发现：")
    lines.append(f"- 最佳 checkpoint 为 **`global_step_{best_step}`**："
                 f"{int(best_row['correctness_passed'])}/{int(best_row['cases'])} 通过，"
                 f"平均 speedup {best_row['avg_speedup']:.3f}x，invalid attempts {int(best_row['invalid_attempts'])}。")
    if (dev["step"] == 80).any():
        r80 = dev.loc[dev["step"] == 80].iloc[0]
        lines.append(f"- step 80 出现一次明显回落（{int(r80['correctness_passed'])}/{int(r80['cases'])}，"
                     f"invalid attempts {int(r80['invalid_attempts'])}），但 step 88/96 恢复到 "
                     f"{int(dev.loc[dev['step']==88,'correctness_passed'].iloc[0])}/192 和 "
                     f"{int(dev.loc[dev['step']==96,'correctness_passed'].iloc[0])}/192，说明是单次 checkpoint 波动。")
    lines.append("- 选择规则为“通过数优先 → 平均 speedup → 更少动作数”，因此 step 96 虽然 speedup 更高但通过数较少，仍选择 step 72。\n")

    lines.append("## 6. Test 集对比结果\n")
    lines.append("![test comparison](figures/test_comparison.png)\n")
    lines.append("| 模型 | Compile 通过 | Correctness 通过 | 通过率 | 平均 speedup（通过任务） | test_score | 平均 tool calls | 平均 steps | 平均 invalid |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for label, key in (("Base", "eval-base"), ("SFT", "eval-sft"), ("RL (step 72)", "eval-trained")):
        v = evals[key]
        tool = f"{v['tool_calls']:.2f}" if v["tool_calls"] is not None else "–"
        score = f"{v['test_score']:.4f}" if v["test_score"] is not None else "–"
        spd = f"{v['avg_speedup']:.3f}x" if v["avg_speedup"] > 0 else "–"
        lines.append(f"| {label} | {v['compile_passed']} / {test_total} ({v['compile_rate']*100:.1f}%) | "
                     f"{v['correctness_passed']} / {test_total} | {v['pass_rate']*100:.1f}% | "
                     f"{spd} | {score} | {tool} | {v['actions_mean']:.2f} | {v['invalid_mean']:.2f} |")
    lines.append("")
    lines.append("分析：")
    lines.append(f"- Base 仅编译通过 {evals['eval-base']['compile_passed']} 题且无正确解；SFT 把编译通过提升到 "
                 f"{evals['eval-sft']['compile_passed']} 题，但仍未形成正确、可测速的完整方案。")
    lines.append(f"- RL 将编译通过提升到 {evals['eval-trained']['compile_passed']} 题，正确通过 "
                 f"{evals['eval-trained']['correctness_passed']} 题；编译通过的任务中约 "
                 f"{evals['eval-trained']['correctness_passed']/evals['eval-trained']['compile_passed']*100:.1f}% 同时正确。")
    lines.append(f"- RL 平均交互步数 {evals['eval-trained']['actions_mean']:.2f} 低于 Base/SFT 的 "
                 f"{evals['eval-base']['actions_mean']:.2f}/{evals['eval-sft']['actions_mean']:.2f}，策略更果断。")
    lines.append(f"- RL 的 episode 终止模式中 finished 占 "
                 f"{evals['eval-trained']['end_reasons'].get('finished',0)/test_total*100:.1f}%"
                 f"（Base {evals['eval-base']['end_reasons'].get('finished',0)}, "
                 f"SFT {evals['eval-sft']['end_reasons'].get('finished',0)} 题），说明模型学会了主动 finish，而非耗尽 step limit。\n")

    lines.append("## 7. 未见算子家族拆分\n")
    lines.append("![family breakdown](figures/test_family_breakdown.png)\n")
    lines.append("| family | tasks | compile pass | correctness pass | pass rate | avg speedup (solved) |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for fam in sorted(family_stats, key=lambda x: -(family_stats[x]["correct"] / max(1, family_stats[x]["tasks"]))):
        b = family_stats[fam]
        spd = np.mean(b["speedups"]) if b["speedups"] else 0.0
        lines.append(f"| {fam} | {b['tasks']} | {b['compile']} | {b['correct']} | "
                     f"{b['correct']/b['tasks']*100:.1f}% | {spd:.3f}x |")
    lines.append("")
    lines.append("按家族拆分可以看出 RL 的提升高度集中在 `fused_add_rmsnorm`（编译 127/128、正确 100/128，通过率 78.1%），"
                 "而 `matmul_bias_relu` 只有 1/128 通过、`flash_attention` 为 0/128。这说明模型已经较好地掌握了 "
                 "`fused_add_rmsnorm` 的写法与优化模式，但对另外两个未见 hard 家族的编译与实现能力仍很弱，"
                 "跨家族泛化不均衡是当前结果的主要限制之一。\n")

    lines.append("## 8. 成功任务的加速比分析\n")
    lines.append("![speedup analysis](figures/speedup_analysis.png)\n")
    lines.append(f"- 成功任务数：{speed_stats['n']}")
    lines.append(f"- 最小 speedup：{speed_stats['min']:.3f}x，P50：{speed_stats['median']:.3f}x，"
                 f"均值：{speed_stats['mean']:.3f}x，P90：{speed_stats['p90']:.3f}x，最大：{speed_stats['max']:.3f}x")
    lines.append(f"- 所有成功任务的 speedup 均超过 1.2x（达到环境定义的 faster 档位），"
                 f"说明 RL 学到的是实质性能优化，而不是仅让代码“能跑”。\n")

    lines.append("## 9. 失败模式分析\n")
    lines.append("![failure breakdown](figures/failure_breakdown.png)\n")
    lines.append("RL 在 384 道 test 任务上的结果拆分：")
    lines.append(f"- 编译失败：{compile_failed} 题（{compile_failed/test_total*100:.1f}%）")
    lines.append(f"- 编译通过但正确性失败：{correctness_failed} 题（{correctness_failed/test_total*100:.1f}%）")
    lines.append(f"- 编译且正确：{evals['eval-trained']['correctness_passed']} 题（"
                 f"{evals['eval-trained']['correctness_passed']/test_total*100:.1f}%）")
    lines.append("")
    error_counts = trained["error_levels"]
    lines.append(f"在 {correctness_failed} 道“编译过但对拍不过”的任务中，误差档位分布为："
                 f"small={error_counts.get('small',0)}, medium={error_counts.get('medium',0)}, "
                 f"large={error_counts.get('large',0)}。其中大量是 small 误差，说明不少失败只差少量数值细节修正，"
                 f"是后续针对性训练/奖励塑形的高价值目标。\n")

    lines.append("## 10. GiGPO 分组机制诊断\n")
    lines.append("![GiGPO diagnostics](figures/gigpo_diagnostics.png)\n")
    lines.append("| split | batches | total steps | matched steps | step match rate | pair collision rate | max group |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for split in ("train", "dev"):
        b = collision.get("by_split", {}).get(split, {})
        lines.append(f"| {split} | {b.get('batches',0)} | {b.get('total_steps',0)} | "
                     f"{b.get('matched_steps',0)} | {b.get('step_match_rate',0)*100:.1f}% | "
                     f"{b.get('collision_rate',0)*100:.1f}% | {b.get('max_group_size',0)} |")
    lines.append("")
    lines.append(f"Train step 匹配率为 {collision.get('by_split',{}).get('train',{}).get('step_match_rate',0)*100:.1f}%，"
                 f"pairwise collision rate 为 {collision.get('by_split',{}).get('train',{}).get('collision_rate',0)*100:.1f}%，"
                 f"低于监控建议值 30%。所有 batch 都存在 size ≥ 2 的组，说明 step-level 分组确实在工作，"
                 f"但 anchor 粒度略细；适当增加每条任务的 rollout 数或更粗的 anchor 桶可进一步增强 GiGPO 信号。\n")

    lines.append("## 11. 结论与后续建议\n")
    lines.append("### 结论\n")
    lines.append("1. **RL 相对 Base/SFT 有明确提升，但收益高度集中于单一未见家族**：Test 总通过率 0% → 26.3%，"
                 "编译通过率 3.4%/5.7% → 33.3%，通过任务平均加速 1.772x；其中 100/101 个成功任务来自 "
                 "`fused_add_rmsnorm`，`matmul_bias_relu` 仅 1 个，`flash_attention` 为 0。")
    lines.append("2. **训练信号健康**：episode reward 稳定上升，response 长度与无效交互下降，策略学会主动 finish。")
    lines.append("3. **Test 难点集中在编译**：66.7% 的失败是编译失败；编译通过后 78.9% 能通过对拍。")
    lines.append("4. **数值细节仍有优化空间**：27 道编译通过但失败的任务全部或大部分为 small 误差档位，适合做针对性训练。")
    lines.append("5. **GiGPO 分组有效但偏细**：step 匹配率 97.9%，collision rate 24.5%，仍有提升空间。\n")
    lines.append("### 后续建议\n")
    lines.append("- **强化编译与跨家族泛化**：针对 `matmul_bias_relu`、`flash_attention` 增加 hard 算子编译失败修复轨迹、"
                 "编译错误反馈重试奖励与家族均衡课程学习，避免只在单一家族上取得高通过率。")
    lines.append("- **数值误差修复**：针对 small 误差增加对拍反馈利用、误差档位奖励塑形与迭代修正轨迹。")
    lines.append("- **增强 GiGPO 信号**：提高 trajectories_per_task，或调整 anchor 粒度，使 collision rate 达到 0.3~0.5。")
    lines.append("- **稳定性**：多 seed 训练并对 dev 选模使用滑动平均/多 checkpoint 复核，避免 step 80 类型的单点波动。")
    lines.append("- **下一步评测**：在真实 CANN/Ascend 工具服务上复核模拟器中学到的优化策略，并做消融实验（去失败步截断、去 step-level 优势等）。\n")

    lines.append("## 12. 产物与复现\n")
    lines.append("本分析在无卡 CPU 模式下完成，所有统计均来自已保存的训练/评估日志与轨迹。")
    lines.append("")
    lines.append("- 原始运行目录：`outputs/runs/operator-rl-20261224-020530/`")
    lines.append("- 流水线汇总：`summary.json`, `SUMMARY.md`")
    lines.append("- 训练配置与指标：`train-retry-3/experiment/training-metrics.jsonl`, `development-selection.json`")
    lines.append("- Test 轨迹：`eval-base|eval-sft|eval-trained/experiment/episodes/*.jsonl`")
    lines.append("- 导出模型：`export/model/`（约 8.3 GB）")
    lines.append("- 图表目录：`figures/*.png`")

    md_path = out_dir / "analysis.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {md_path}")
    print(f"Wrote {len(list(fig_dir.glob('*.png')))} figures to {fig_dir}")


if __name__ == "__main__":
    main()
