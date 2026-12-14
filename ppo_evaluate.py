"""PPO 模型评估：通关率统计 + 第一集 GIF 回放（与 evaluate.py 同口径）。

用法: python ppo_evaluate.py --model checkpoints/ppo_l1-1.zip --episodes 20
"""
import argparse
import os

import numpy as np
from PIL import Image
from stable_baselines3 import PPO
from tqdm import tqdm

from env import build_env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--level", default="1-1")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--gif", default=None)
    args = ap.parse_args()

    model = PPO.load(args.model, device="cpu")
    env = build_env(args.level, render_mode="rgb_array")

    rewards, dists, cleared_n, deaths, frames = [], [], 0, 0, []
    for ep in tqdm(range(args.episodes), desc="evaluating"):
        obs, _ = env.reset()
        total_r, x_max, step = 0.0, 0, 0
        while True:
            if ep == 0 and args.gif and len(frames) < 1500 and step % 3 == 0:
                frames.append(Image.fromarray(env.render()))
            step += 1
            a, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(int(a))
            total_r += r
            x_max = max(x_max, int(info.get("x_pos") or 0))
            if term or trunc:
                if bool(info.get("flag_get")):
                    cleared_n += 1
                else:
                    deaths += 1
                break
        rewards.append(total_r)
        dists.append(x_max)

    print("=" * 55)
    print(f"PPO EVALUATION SUMMARY ({args.level}, {args.episodes} 集)")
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
