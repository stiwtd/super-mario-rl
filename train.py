"""训练脚本（CLI，供终端和 Web 后端共用）。

用法:
    python train.py --algo ddqn --episodes 500            # 从头训练 DDQN
    python train.py --algo dqn  --episodes 500            # 从头训练 DQN
    python train.py --algo ddqn --resume checkpoints/xxx.pt   # 断点续训
    python train.py --algo ddqn --episodes 300 --level 1-2    # 换关卡

每集记录 CSV 日志到 logs/<name>.csv，每 --save-every 集保存 checkpoint。
"""
import argparse
import csv
import os
import sys
import time

import numpy as np

from agent import DQNAgent
from env import build_env


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Train DQN/DDQN on Super Mario Bros")
    ap.add_argument("--algo", choices=["dqn", "ddqn"], default="ddqn")
    ap.add_argument("--level", default="1-1")
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--resume", default=None, help="checkpoint 路径")
    ap.add_argument("--name", default=None, help="实验名，默认 {algo}_l{level}")
    ap.add_argument("--buffer-size", type=int, default=10000)
    ap.add_argument("--shaping", action="store_true",
                    help="奖励塑形：每前进 1px 额外 +0.02 奖励，直接激励前进（加速学习的经典技巧）")
    ap.add_argument("--eps-steps", type=int, default=100_000,
                    help="探索率线性衰减到下限所需的学习步数（越大探索越久）")
    ap.add_argument("--stop-file", default=None,
                    help="每集结束检查该文件，存在则优雅停止并保存 checkpoint（供 Web 停止按钮使用）")
    return ap.parse_args(argv)


def train(args):
    name = args.name or f"{args.algo}_l{args.level}"
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    csv_path = f"logs/{name}.csv"
    ckpt_path = f"checkpoints/{name}.pt"

    env = build_env(args.level)
    agent = DQNAgent(
        env.observation_space.shape, env.action_space.n,
        double_dqn=(args.algo == "ddqn"),
        buffer_size=args.buffer_size,
        eps_decay_steps=args.eps_steps)

    history, start_ep = [], 0
    resuming = args.resume is not None
    if resuming:
        start_ep, history = agent.load(args.resume)
        start_ep += 1
        print(f"[resume] 从第 {start_ep} 集继续，共 {len(history)} 条历史记录")

    # 续训用追加模式；同名重训则清空旧日志
    csv_exists = os.path.exists(csv_path)
    mode = "a" if (resuming or not csv_exists) else "w"
    fieldnames = ["episode", "reward", "steps", "loss", "x_pos", "cleared",
                  "time_s", "eps", "learn_steps"]
    with open(csv_path, mode, newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not csv_exists:
            writer.writeheader()

        try:
            for ep in range(start_ep, args.episodes):
                if args.stop_file and os.path.exists(args.stop_file):
                    print("\n[stop] 检测到停止标记，保存后退出")
                    break
                obs, info0 = env.reset()
                prev_x = int(info0.get("x_pos") or 0) if args.shaping else 0
                total_r, n_steps, losses = 0.0, 0, []
                x_max, cleared = 0, False
                t0 = time.time()
                while True:
                    a = agent.act(obs)
                    obs2, r, term, trunc, info = env.step(a)
                    if args.shaping:
                        x = int(info.get("x_pos") or 0)
                        r += 0.02 * (x - prev_x)  # 前进奖励塑形
                        prev_x = x
                    agent.buffer.push(obs, a, r, obs2, term or trunc)
                    loss = agent.update()
                    if loss is not None:
                        losses.append(loss)
                    obs = obs2
                    total_r += r
                    n_steps += 1
                    x_max = max(x_max, int(info.get("x_pos") or 0))
                    cleared = cleared or bool(info.get("flag_get"))
                    if term or trunc:
                        break
                row = {
                    "episode": ep + 1, "reward": round(total_r, 1),
                    "steps": n_steps,
                    "loss": round(float(np.mean(losses)), 5) if losses else 0,
                    "x_pos": x_max, "cleared": int(cleared),
                    "time_s": round(time.time() - t0, 1),
                    "eps": round(agent.eps, 3), "learn_steps": agent.steps,
                }
                history.append(row)
                writer.writerow(row)
                f.flush()
                print(f"[ep {ep + 1:>4}/{args.episodes}] reward={row['reward']:>8} "
                      f"steps={row['steps']:>5} x={row['x_pos']:>5} "
                      f"loss={row['loss']:.4f} eps={row['eps']:.2f} "
                      f"avg_r(最近50)={np.mean([h['reward'] for h in history[-50:]]):.1f}")
                if (ep + 1) % args.save_every == 0:
                    agent.save(ckpt_path, episode=ep, history=history)
                    print(f"  [checkpoint] {ckpt_path}")
        except KeyboardInterrupt:
            print("\n[interrupt] 正在保存 checkpoint ...")
        finally:
            agent.save(ckpt_path, episode=history[-1]["episode"] - 1
                       if history else -1, history=history)
            env.close()
            print(f"[done] 日志: {csv_path} | 模型: {ckpt_path}")


if __name__ == "__main__":
    train(parse_args())
