# 基于强化学习的超级马里奥游戏系统

用 DQN / Double DQN / PPO 训练智能体通关 NES《超级马里奥兄弟》1-1 的完整系统：
训练 CLI（日志/断点续训）→ 评估（通关率统计/GIF 回放）→ Flask Web 控制台
（选算法 → 训练 → 实时曲线 → 实时画面/回放）→ 真人试玩模式。

课程项目（实践课设），纯 CPU 可跑（约 14 秒/集）。

## 技术栈

- 环境: `gym-super-mario-bros 9.1.0` + `nes-py 9.0.1`（Gymnasium API，需 Python ≥3.13）
- 算法: 手写 DQN / DDQN（PyTorch，Nature CNN）+ PPO（stable-baselines3）
- 界面: Flask + ECharts（阶段 4）
- 平台: Windows 11，纯 CPU 训练

## 预处理管线

```
原始帧 (240×256×3)
 → MaxAndSkipEnv (跳 4 帧取后 2 帧最大)
 → 灰度 + 缩放 84×84
 → HWC→CHW, float
 → 归一化 [0,1]
 → 4 帧堆叠 → (4, 84, 84)
动作空间: SIMPLE_MOVEMENT (7 个动作)
```

## 快速开始

```bash
# 1. 安装（Python 3.13+；国内建议加清华镜像 -i https://pypi.tuna.tsinghua.edu.cn/simple）
python -m venv .venv && .venv/Scripts/activate
pip install -r requirements.txt
# 注: gym-super-mario-bros 9.x 的 wheel 自带游戏 ROM，无需额外下载

# 2. 冒烟测试（随机策略跑 100 步）
python smoke_test.py

# 3. 训练（CPU 建议 300~500 集起步）
python train.py --algo ddqn --episodes 500
python train.py --algo dqn  --episodes 500   # 对比实验
# 推荐：奖励塑形 + 更慢探索衰减（加速学会跳跃障碍，见下方"经验与诊断"）
python train.py --algo ddqn --episodes 800 --name ddqn_shaped --shaping --eps-steps 200000

# 4. 评估 + 录制回放
python evaluate.py --model checkpoints/ddqn_l1-1.pt --episodes 20 --gif figures/demo.gif

# 5. Web 界面（选算法 → 训练 → 实时曲线 → 回放）
python web/app.py   # 浏览器打开 http://127.0.0.1:8000
```

## 目录结构

```
super-mario-rl/
├── env.py         # 环境预处理管线
├── network.py     # Nature CNN
├── agent.py       # ReplayBuffer + DQN/DDQN 智能体
├── train.py       # DQN/DDQN 训练 CLI（CSV 日志 + checkpoint）
├── evaluate.py    # DQN/DDQN 评估 CLI（通关率统计 + GIF 回放）
├── ppo_train.py   # PPO 训练（stable-baselines3，CPU 预算版）
├── ppo_evaluate.py# PPO 评估
├── plot_results.py# CSV → 报告用曲线四宫格图
├── smoke_test.py  # 环境冒烟测试
├── web/           # Flask Web 界面
├── checkpoints/   # 模型权重
├── logs/          # 训练日志 CSV
└── figures/       # 曲线图 / 回放 GIF
```

## 设计要点（与参考实现的差异）

| 项 | 本实现 | 参考实现 (bazzal99/Super-Mario-DRL) |
|---|---|---|
| DQN 目标网络 | DQN/DDQN 均有独立目标网络 | 仅 DDQN 有 |
| 经验池存储 | uint8（~850MB @1万条） | float32 全量张量（~6.8GB @3万条） |
| 探索率衰减 | 线性衰减（10 万步） | 0.99/步（约 400 步后停止探索） |
| 环境 API | Gymnasium 9.x | gym 0.26（与代码实际所用 API 不一致） |

## 经验与诊断（实验记录）

- 纯 CPU 预算下，DQN/DDQN 300 集只能学会"持续前进 + 躲小怪"（x≈700px），
  因为**探索率衰减过快**（10 万步线性衰减，450 集时 ε≈0.06，探索提前耗尽）
  和**稀疏奖励**（死亡惩罚传不回"提前跳"这个动作）。
- 改进：`--shaping`（每前进 1px 额外 +0.02 奖励，把稀疏信号变密集）
  + `--eps-steps 200000`（探索预算翻倍）。改进后约 50 集即学会躲蘑菇怪。
- 高管障碍需要"连续多步按住跳跃"的多步协作技能，学习速度明显慢于单步反应技能。
- Web 实时画面可选"带探索观看"（勾选后按 checkpoint 当时的 ε 行动，可观察试错过程）。

## 参考资料

- bazzal99/Super-Mario-DRL（MIT License）—— DQN/DDQN 架构、超参数、预处理管线
- Mnih et al. (2015) Human-level control through deep reinforcement learning
- Van Hasselt et al. (2016) Deep Reinforcement Learning with Double Q-learning
- Schulman et al. (2017) Proximal Policy Optimization Algorithms
- jusway/RL_SuperMario —— stable-baselines3 PPO 训练马里奥的框架参考
- Mr-Abdulai/super_mario_ai —— 创意参考：实时 Q 值可视化、结构化状态 vs 视觉观测对比
