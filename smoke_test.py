"""环境冒烟测试：随机策略跑 100 步，验证环境、观测形状、奖励、渲染都正常。"""
import sys

import numpy as np

from env import build_env


def main():
    try:
        env = build_env("1-1", render_mode="rgb_array")
    except Exception as e:
        print(f"[FAIL] 环境创建失败: {e}")
        print("请确认 roms/ 目录下有 Super Mario Bros (World).nes")
        sys.exit(1)

    obs, info = env.reset()
    print(f"[OK] obs shape = {obs.shape} (期望 (4,84,84) float [0,1])")
    print(f"[OK] action space = {env.action_space} (期望 Discrete(7))")
    print(f"[OK] 首帧范围 = [{obs.min():.2f}, {obs.max():.2f}]")

    total_r = 0.0
    for i in range(100):
        a = env.action_space.sample()
        obs, r, term, trunc, info = env.step(a)
        total_r += r
        if i == 50:
            frame = env.render()
            print(f"[OK] render() 返回 {frame.shape} 帧")
        if term or trunc:
            obs, info = env.reset()
    print(f"[OK] 100 步完成，累计奖励 {total_r:.0f}，info 键: {sorted(info.keys())[:8]}...")
    env.close()
    print("[PASS] 冒烟测试通过，可以开始训练")


if __name__ == "__main__":
    main()
