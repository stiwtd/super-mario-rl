"""评估脚本：统计通关率/死亡次数/平均奖励，并可选录制第一集的 GIF。

用法:
    python evaluate.py --model checkpoints/ddqn_l1-1.pt --episodes 20
    python evaluate.py --model checkpoints/ddqn_l1-1.pt --episodes 5 --gif figures/demo.gif
"""
import argparse
import os

import numpy as np
from PIL import Image
from tqdm import tqdm

from agent import DQNAgent
from env import build_env


def parse_args():
    ap = argparse.ArgumentParser(description="Evaluate a trained Mario agent")
    ap.add_argument("--model", required=True)
    ap.add_argument("--level", default="1-1")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--gif", default=None, help="保存第一集回放 GIF 的路径")
    return ap.parse_args()


def main():
    args = parse_args()
    env = build_env(args.level, render_mode="rgb_array")
    agent = DQNAgent(env.observation_space.shape, env.action_space.n,
                     double_dqn=True)
    agent.load(args.model)
    agent.eps = 0.0  # 评估时纯贪心

    rewards, dists, cleared_n, deaths, frames = [], [], 0, 0, []
    for ep in tqdm(range(args.episodes), desc="evaluating"):
        obs, _ = env.reset()
        total_r, x_max, step = 0.0, 0, 0
        while True:
            if ep == 0 and args.gif and len(frames) < 1500 and step % 3 == 0:
                frame = env.render()  # rgb_array
                frames.append(Image.fromarray(frame))
            step += 1
            a = agent.act(obs, greedy=True)
            obs, r, term, trunc, info = env.step(a)
            total_r += r
            x_max = max(x_max, int(info.get("x_pos") or 0))
            done = term or trunc
            if done:
                if bool(info.get("flag_get")):
                    cleared_n += 1
                else:
                    deaths += 1
                break
        rewards.append(total_r)
        dists.append(x_max)

    print("=" * 55)
    print(f"EVALUATION SUMMARY ({args.level}, {args.episodes} 集)")
    print(f"  通关率:    {cleared_n / args.episodes * 100:.1f}% ({cleared_n}/{args.episodes})")
    print(f"  死亡率:    {deaths / args.episodes * 100:.1f}%")
    print(f"  平均奖励:  {np.mean(rewards):.1f} (中位数 {np.median(rewards):.1f})")
    print(f"  平均距离:  {np.mean(dists):.1f} px (最大 {max(dists)})")
    print("=" * 55)

    if args.gif and frames:
        os.makedirs(os.path.dirname(args.gif) or ".", exist_ok=True)
        frames[0].save(args.gif, save_all=True, append_images=frames[1:],
                       loop=0, duration=40)
        print(f"[gif] 回放已保存: {args.gif} ({len(frames)} 帧)")
    env.close()


if __name__ == "__main__":
    main()
