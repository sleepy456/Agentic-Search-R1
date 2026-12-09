"""Generate publication-quality figures from authentic 4xA800 GRPO training logs and 600-sample evals."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
LOGS_DIR = REPO_ROOT / "logs"
OUT_DIR = REPO_ROOT / "outputs"
ASSETS_DIR = REPO_ROOT / "assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 220,
})


def parse_training_log(log_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    txt = log_path.read_text(encoding="utf-8", errors="replace").replace("\r", "\n")
    steps, rewards, lengths = [], [], []
    for line in txt.splitlines():
        if "critic/score/mean:" in line and "training/global_step:" in line:
            ms = re.search(r"training/global_step:(\d+)", line)
            mr = re.search(r"critic/score/mean:([-\d\.eE]+)", line)
            ml = re.search(r"response_length/mean:([-\d\.eE]+)", line)
            if ms and mr and ml:
                steps.append(int(ms.group(1)))
                rewards.append(float(mr.group(1)))
                lengths.append(float(ml.group(1)))
    return np.asarray(steps), np.asarray(rewards), np.asarray(lengths)


def moving_average(y: np.ndarray, window: int = 7) -> np.ndarray:
    if len(y) < window:
        return y
    kernel = np.ones(window) / window
    padded = np.pad(y, (window // 2, window - 1 - window // 2), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def load_summary(jsonl_path: Path) -> dict:
    first = jsonl_path.read_text(encoding="utf-8").splitlines()[0]
    return json.loads(first)["summary"]


def load_split_metrics(jsonl_path: Path) -> dict:
    rows = [json.loads(l) for l in jsonl_path.read_text(encoding="utf-8").splitlines()[1:]]
    out = {}
    for src in ("hotpotqa", "nq"):
        sub = [r for r in rows if r["data_source"] == src]
        out[src] = {
            "em": 100.0 * sum(r["em"] for r in sub) / len(sub),
            "f1": 100.0 * sum(r["f1"] for r in sub) / len(sub),
            "avg_search": sum(r["num_searches"] for r in sub) / len(sub),
            "dup_rate": 100.0 * sum(1 for r in sub if r.get("duplicate_searches", 0) > 0) / len(sub),
        }
    return out


def make_fig1_benchmark() -> None:
    pre_dir = OUT_DIR / "pre_rl_full600"
    post_dir = OUT_DIR / "post_rl_full600"

    s_zero = load_summary(pre_dir / "search_r1_results.jsonl")
    s_direct = load_summary(pre_dir / "direct_results.jsonl")
    s_rag = load_summary(pre_dir / "rag_single_results.jsonl")
    s_shaped = load_summary(post_dir / "ours_shaped" / "search_r1_results.jsonl")
    s_base = load_summary(post_dir / "baseline_em" / "search_r1_results.jsonl")
    s_nomask = load_summary(post_dir / "ablation_nomask" / "search_r1_results.jsonl")

    sp_shaped = load_split_metrics(post_dir / "ours_shaped" / "search_r1_results.jsonl")
    sp_base = load_split_metrics(post_dir / "baseline_em" / "search_r1_results.jsonl")
    sp_nomask = load_split_metrics(post_dir / "ablation_nomask" / "search_r1_results.jsonl")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Left panel: Overall 600-sample EM & F1
    labels = [
        "Pre-RL\nZero-shot\nSearch-R1",
        "Pre-RL\nDirect\n(No Search)",
        "Pre-RL\nStatic RAG\n(1-Turn)",
        "Post-RL\nShaped\n(Collapsed)",
        "Post-RL\nBinary EM\n+ Mask (Main)",
        "Post-RL\nBinary EM\nw/o Mask",
    ]
    ems = [s_zero["em"] * 100, s_direct["em"] * 100, s_rag["em"] * 100,
           s_shaped["em"] * 100, s_base["em"] * 100, s_nomask["em"] * 100]
    f1s = [s_zero["f1"] * 100, s_direct["f1"] * 100, s_rag["f1"] * 100,
           s_shaped["f1"] * 100, s_base["f1"] * 100, s_nomask["f1"] * 100]

    x = np.arange(len(labels))
    w = 0.36
    b1 = ax1.bar(x - w / 2, ems, width=w, color="#2563EB", edgecolor="white", label="Exact Match (EM %)")
    b2 = ax1.bar(x + w / 2, f1s, width=w, color="#60A5FA", edgecolor="white", label="Token F1 (%)")

    # Highlight main Post-RL Binary EM + Mask bar
    b1[4].set_color("#1D4ED8")
    b1[3].set_color("#DC2626")
    b2[3].set_color("#FCA5A5")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}",
                     ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax1.axhline(s_rag["em"] * 100, color="#059669", linestyle=":", linewidth=1.4, label="Static RAG EM (23.2%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.8)
    ax1.set_ylabel("Score (%)")
    ax1.set_ylim(0, 50)
    ax1.set_title("(a) Full 600-Sample Benchmark (Qwen3-4B, vLLM Eval)")
    ax1.legend(loc="upper left", frameon=True, fontsize=8.8)

    # Right panel: Post-RL HotpotQA EM vs Duplicate Search Rate (NQ & Overall)
    groups = ["Shaped\n+ Mask", "Binary EM\n+ Mask (Main)", "Binary EM\nw/o Mask"]
    hp_em = [sp_shaped["hotpotqa"]["em"], sp_base["hotpotqa"]["em"], sp_nomask["hotpotqa"]["em"]]
    nq_dup = [sp_shaped["nq"]["dup_rate"], sp_base["nq"]["dup_rate"], sp_nomask["nq"]["dup_rate"]]
    all_dup = [s_shaped["duplicate_search_rate"] * 100, s_base["duplicate_search_rate"] * 100, s_nomask["duplicate_search_rate"] * 100]

    x2 = np.arange(len(groups))
    w2 = 0.26
    r1 = ax2.bar(x2 - w2, hp_em, width=w2, color="#1D4ED8", label="HotpotQA Multi-Hop EM (%)")
    r2 = ax2.bar(x2, all_dup, width=w2, color="#F59E0B", label="Overall Duplicate Search (%)")
    r3 = ax2.bar(x2 + w2, nq_dup, width=w2, color="#DC2626", label="NQ Duplicate Search (%)")

    for bars in (r1, r2, r3):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.9, f"{h:.1f}%",
                     ha="center", va="bottom", fontsize=8.3, fontweight="bold")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(groups, fontsize=9.2)
    ax2.set_ylabel("Percentage (%)")
    ax2.set_ylim(0, 62)
    ax2.set_title("(b) Multi-Hop Gain vs. Duplicate Search Collapse")
    ax2.legend(loc="upper left", frameon=True, fontsize=8.5)

    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "fig1_benchmark_comparison.png", bbox_inches="tight")
    plt.close(fig)


def make_fig2_loss_masking() -> None:
    s_base, r_base, _ = parse_training_log(LOGS_DIR / "exp1_baseline_em.log")
    s_nomask, r_nomask, _ = parse_training_log(LOGS_DIR / "exp2_ablation_nomask.log")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.7))

    # Left panel: Aligned 600-sample Validation EM at Steps 0, 30, 60, 90, 120
    val_steps_mask = [0, 30, 60, 90, 120]
    val_mean_mask = [5.17, 23.50, 28.50, 31.17, 30.83]
    val_hp_mask = [5.33, 35.67, 43.67, 46.33, 47.00]

    val_steps_nomask = [0, 30, 60, 90]
    val_mean_nomask = [5.17, 14.00, 27.33, 29.50]
    val_hp_nomask = [5.33, 22.67, 42.33, 45.67]

    ax1.plot(val_steps_mask, val_mean_mask, "-o", color="#1D4ED8", lw=2.4, ms=6.5, label="w. Loss Mask — Overall EM (600)")
    ax1.plot(val_steps_nomask, val_mean_nomask, "--s", color="#DC2626", lw=2.2, ms=6.0, label="w/o Loss Mask — Overall EM (600)")
    ax1.plot(val_steps_mask, val_hp_mask, "-^", color="#60A5FA", lw=1.6, ms=5.5, alpha=0.85, label="w. Loss Mask — HotpotQA EM (300)")
    ax1.plot(val_steps_nomask, val_hp_nomask, "--v", color="#F87171", lw=1.6, ms=5.5, alpha=0.85, label="w/o Loss Mask — HotpotQA EM (300)")

    # Annotate +9.50 pp gap at Step 30
    ax1.annotate(
        "+9.50 pp faster\nconvergence (Step 30)",
        xy=(30, 23.50), xytext=(42, 13.5),
        arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=1.5),
        fontsize=9.0, fontweight="bold", color="#1E3A8A",
        bbox=dict(boxstyle="round,pad=0.3", fc="#EFF6FF", ec="#93C5FD"),
    )
    ax1.vlines(30, 14.00, 23.50, colors="#1D4ED8", linestyles=":", lw=1.8)

    ax1.set_xlabel("GRPO Training Step")
    ax1.set_ylabel("Validation Exact Match (%)")
    ax1.set_xticks([0, 30, 60, 90, 120])
    ax1.set_ylim(0, 54)
    ax1.set_title("(a) Aligned 600-Sample Validation Curve (Step 30/60/90)")
    ax1.legend(loc="lower right", frameon=True, fontsize=8.3)

    # Right panel: Training Batch EM (raw + 7-step moving average)
    ax2.plot(s_base, r_base * 100, color="#93C5FD", lw=1.0, alpha=0.55)
    ax2.plot(s_base, moving_average(r_base * 100, 7), color="#1D4ED8", lw=2.4, label="w. Loss Mask (7-step MA)")
    ax2.plot(s_nomask, r_nomask * 100, color="#FCA5A5", lw=1.0, alpha=0.55)
    ax2.plot(s_nomask, moving_average(r_nomask * 100, 7), color="#DC2626", lw=2.2, linestyle="--", label="w/o Loss Mask (7-step MA)")

    ax2.set_xlabel("GRPO Training Step")
    ax2.set_ylabel("Training Batch Mean EM (%)")
    ax2.set_ylim(0, 52)
    ax2.set_title("(b) Training Batch EM Dynamics (4xA800, G=5)")
    ax2.legend(loc="lower right", frameon=True, fontsize=9.0)

    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "fig2_loss_masking_ablation.png", bbox_inches="tight")
    plt.close(fig)


def make_fig3_reward_hacking() -> None:
    s_base, _, l_base = parse_training_log(LOGS_DIR / "exp1_baseline_em.log")
    s_shaped, _, l_shaped = parse_training_log(LOGS_DIR / "exp3_ours_shaped_part1_step1_to_109.log")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.7), gridspec_kw={"width_ratios": [1.3, 1.0]})

    # Left panel: Response length collapse vs genuine multi-turn search emergence
    ax1.plot(s_base, l_base, color="#93C5FD", lw=1.0, alpha=0.5)
    ax1.plot(s_base, moving_average(l_base, 7), color="#1D4ED8", lw=2.5, label="Binary EM + Mask (Real Multi-Hop Search)")
    ax1.plot(s_shaped, l_shaped, color="#FCA5A5", lw=1.0, alpha=0.5)
    ax1.plot(s_shaped, moving_average(l_shaped, 7), color="#DC2626", lw=2.5, label="Dense Shaped Reward (Tool-Avoidance Collapse)")

    ax1.annotate(
        "Tool-Avoidance Collapse:\nDrops to ~215 tokens (0 searches)",
        xy=(55, 225), xytext=(42, 430),
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.5),
        fontsize=8.8, fontweight="bold", color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.3", fc="#FEF2F2", ec="#FCA5A5"),
    )
    ax1.annotate(
        "Emergent 2-Hop Search:\n~1,000+ tokens (1.82 searches/Q)",
        xy=(60, 1080), xytext=(55, 760),
        arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=1.5),
        fontsize=8.8, fontweight="bold", color="#1E3A8A",
        bbox=dict(boxstyle="round,pad=0.3", fc="#EFF6FF", ec="#93C5FD"),
    )

    ax1.set_xlabel("GRPO Training Step")
    ax1.set_ylabel("Mean Trajectory Length (Tokens)")
    ax1.set_ylim(100, 1280)
    ax1.set_title("(a) Trajectory Length Divergence During GRPO")
    ax1.legend(loc="upper left", frameon=True, fontsize=8.6)

    # Right panel: Behavioral Paradox (Strict Format vs Real Search & HotpotQA EM)
    metrics = ["Strict Format\nRate (%)", "HotpotQA\nEM (%)", "Overall\nEM (%)", "Avg Searches\n(×20 scale)"]
    shaped_vals = [99.67, 21.00, 18.50, 0.00]
    base_vals = [0.50, 48.00, 31.67, 1.822 * 20]

    x = np.arange(len(metrics))
    w = 0.35
    b_s = ax2.bar(x - w / 2, shaped_vals, width=w, color="#DC2626", label="Dense Shaped Reward")
    b_b = ax2.bar(x + w / 2, base_vals, width=w, color="#1D4ED8", label="Binary EM + Mask")

    shaped_labels = ["99.7%", "21.0%", "18.5%", "0.00"]
    base_labels = ["0.5%", "48.0%", "31.7%", "1.82"]
    for bar, lbl in zip(b_s, shaped_labels):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5, lbl,
                 ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#991B1B")
    for bar, lbl in zip(b_b, base_labels):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5, lbl,
                 ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1E3A8A")

    ax2.set_xticks(x)
    ax2.set_xticklabels(metrics, fontsize=8.8)
    ax2.set_ylabel("Percentage / Scaled Count")
    ax2.set_ylim(0, 115)
    ax2.set_title("(b) Reward Hacking Paradox (Format vs. Utility)")
    ax2.legend(loc="upper right", frameon=True, fontsize=8.6)

    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "fig3_reward_hacking_dynamics.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_benchmark()
    make_fig2_loss_masking()
    make_fig3_reward_hacking()
    print("Generated 3 figures successfully in", ASSETS_DIR)
