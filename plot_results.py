"""从 logs/<name>.csv 生成训练曲线四宫格图（奖励/损失/步数/耗时）。

用法: python plot_results.py ddqn_l1-1  → figures/ddqn_l1-1.png
布局参考 bazzal99/Super-Mario-DRL 的 figures/。
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    ap = argparse.ArgumentParser(description="CSV → 训练曲线图")
    ap.add_argument("name", help="CSV 名称（logs/<name>.csv）")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    csv_path = f"logs/{args.name}.csv"
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    ep = [int(r["episode"]) for r in rows]
    rew = [float(r["reward"]) for r in rows]
    loss = [float(r["loss"]) for r in rows]
    steps = [int(r["steps"]) for r in rows]
    t = [float(r["time_s"]) for r in rows]
    win = 20
    ma = np.convolve(rew, np.ones(win) / win, mode="valid") if len(rew) >= win else rew

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    a = axes[0, 0]
    a.plot(ep, rew, alpha=0.35, lw=1, label="per-episode")
    a.plot(ep[len(ep) - len(ma):], ma, lw=2, label=f"{win}-ep MA")
    a.set_title("Reward per Episode"); a.set_xlabel("Episode"); a.set_ylabel("Reward")
    a.legend()
    axes[0, 1].plot(ep, loss, lw=1)
    axes[0, 1].set_title("Average Loss per Episode"); axes[0, 1].set_xlabel("Episode")
    axes[1, 0].plot(ep, steps, lw=1)
    axes[1, 0].set_title("Steps per Episode"); axes[1, 0].set_xlabel("Episode")
    axes[1, 1].plot(ep, np.cumsum(t) / 60, lw=1)
    axes[1, 1].set_title("Cumulative Training Time (min)"); axes[1, 1].set_xlabel("Episode")
    plt.tight_layout()

    out = args.out or f"figures/{args.name}.png"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    plt.savefig(out, dpi=120)
    print(f"[OK] 图片已保存: {out}")


if __name__ == "__main__":
    main()
