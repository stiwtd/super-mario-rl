"""PPO 训练脚本（stable-baselines3，纯 CPU 预算版）。

结构参考 jusway/RL_SuperMario（无 License，仅参考思路后重写）:
- 观测管线复用本项目 env.py 的 build_env（与 DQN 一致，保证对比公平）
- 用官方 EvalCallback 自动保存最优模型，替代手写回调
- 规模从 GPU 版 40M 步缩到 CPU 可行的 30~50 万步

用法:
    python ppo_train.py --steps 500000 --level 1-1
"""
import argparse
import os

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.vec_env import DummyVecEnv

from env import build_env


def parse_args():
    ap = argparse.ArgumentParser(description="Train PPO on Super Mario Bros (CPU)")
    ap.add_argument("--level", default="1-1")
    ap.add_argument("--steps", type=int, default=500_000,
                    help="总训练步数（CPU 建议 30万~100万，约需数小时~过夜）")
    ap.add_argument("--eval-freq", type=int, default=20_000)
    ap.add_argument("--name", default=None)
    return ap.parse_args()


def main():
    args = parse_args()
    name = args.name or f"ppo_l{args.level}"
    os.makedirs("checkpoints", exist_ok=True)

    env = DummyVecEnv([lambda: build_env(args.level)])
    eval_env = DummyVecEnv([lambda: build_env(args.level)])

    model = PPO(
        "CnnPolicy", env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=512,
        n_epochs=10,
        gamma=0.95,
        gae_lambda=0.95,
        clip_range=0.1,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,
        device="cpu",
        verbose=1,
        tensorboard_log="logs/tb/",
    )

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=f"checkpoints/{name}_best",
        log_path=f"logs/{name}_eval",
        eval_freq=args.eval_freq,
        n_eval_episodes=3,
        deterministic=True,
    )

    model.learn(total_timesteps=args.steps, callback=eval_callback,
                tb_log_name=name)
    model.save(f"checkpoints/{name}.zip")
    print(f"[done] 模型已保存: checkpoints/{name}.zip")


if __name__ == "__main__":
    main()
