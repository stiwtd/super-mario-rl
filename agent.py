"""DQN / Double DQN 智能体。

与参考实现 (bazzal99/Super-Mario-DRL, MIT) 相比的三处修正:
1. DQN 也使用独立目标网络（标准 DQN 做法，参考实现中 DQN 用单网络）。
   DDQN 的差异仅在目标值的计算: 用 local 网络选动作、target 网络估值。
2. 经验池改为 uint8 存储（内存占用降为原实现的 1/4，原实现约 6.8GB）。
3. 探索率改为线性衰减（原实现 0.99/步 约 400 步后就完全不探索）。
"""
import random

import numpy as np
import torch
import torch.nn as nn

from network import NatureCNN


class ReplayBuffer:
    """环形经验池。观测以 uint8 存储（84×84×4 ≈ 28KB/条），采样时还原为浮点。"""

    def __init__(self, capacity, obs_shape):
        self.capacity = capacity
        self.pos = 0
        self.size = 0
        self.states = np.empty((capacity, *obs_shape), np.uint8)
        self.next_states = np.empty((capacity, *obs_shape), np.uint8)
        self.actions = np.empty(capacity, np.int64)
        self.rewards = np.empty(capacity, np.float32)
        self.dones = np.empty(capacity, np.float32)

    def push(self, state, action, reward, next_state, done):
        self.states[self.pos] = (np.clip(state, 0, 1) * 255).astype(np.uint8)
        self.next_states[self.pos] = (np.clip(next_state, 0, 1) * 255).astype(np.uint8)
        self.actions[self.pos] = action
        self.rewards[self.pos] = reward
        self.dones[self.pos] = float(done)
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch, device):
        idx = np.random.randint(0, self.size, batch)
        states = torch.from_numpy(self.states[idx]).float().div_(255.0).to(device)
        next_states = torch.from_numpy(self.next_states[idx]).float().div_(255.0).to(device)
        actions = torch.from_numpy(self.actions[idx]).long().to(device)
        rewards = torch.from_numpy(self.rewards[idx]).unsqueeze(1).to(device)
        dones = torch.from_numpy(self.dones[idx]).unsqueeze(1).to(device)
        return states, actions, rewards, next_states, dones


class DQNAgent:
    def __init__(self, obs_shape, n_actions, double_dqn=True,
                 lr=2.5e-4, gamma=0.90, batch=32, buffer_size=10000,
                 eps_max=1.0, eps_min=0.02, eps_decay_steps=100_000,
                 target_update=5000, device="cpu"):
        self.double_dqn = double_dqn
        self.n_actions = n_actions
        self.gamma = gamma
        self.batch = batch
        self.device = torch.device(device)
        self.eps_max, self.eps_min = eps_max, eps_min
        self.eps_decay_steps = eps_decay_steps
        self.target_update = target_update
        self.eps = eps_max
        self.steps = 0  # 学习步数

        self.local_net = NatureCNN(obs_shape, n_actions).to(self.device)
        self.target_net = NatureCNN(obs_shape, n_actions).to(self.device)
        self.target_net.load_state_dict(self.local_net.state_dict())
        self.opt = torch.optim.Adam(self.local_net.parameters(), lr=lr)
        self.buffer = ReplayBuffer(buffer_size, obs_shape)

    def act(self, state, greedy=False):
        """ε-greedy 动作选择。state: np.ndarray (C,H,W) float [0,1]。"""
        if not greedy and random.random() < self.eps:
            return random.randrange(self.n_actions)
        with torch.no_grad():
            t = torch.from_numpy(np.asarray(state)).float().unsqueeze(0).to(self.device)
            return int(self.local_net(t).argmax(dim=1).item())

    def update(self):
        """一次经验回放更新，返回 loss（经验不足时返回 None）。"""
        if self.buffer.size < self.batch * 4:
            return None
        s, a, r, s2, d = self.buffer.sample(self.batch, self.device)
        self.opt.zero_grad()

        if self.double_dqn:
            # Double DQN: y = r + γ·(1-d)·Q_target(s', argmax_a Q_local(s', a))
            a2 = self.local_net(s2).argmax(dim=1, keepdim=True)
            q2 = self.target_net(s2).gather(1, a2)
        else:
            # DQN:      y = r + γ·(1-d)·max_a Q_target(s', a)
            q2 = self.target_net(s2).max(dim=1, keepdim=True).values

        target = r + self.gamma * (1.0 - d) * q2
        current = self.local_net(s).gather(1, a.unsqueeze(1))
        loss = nn.functional.smooth_l1_loss(current, target.detach())  # Huber

        loss.backward()
        self.opt.step()

        self.steps += 1
        if self.steps % self.target_update == 0:
            self.target_net.load_state_dict(self.local_net.state_dict())

        # 线性衰减探索率
        self.eps = max(self.eps_min,
                       self.eps_max - (self.eps_max - self.eps_min)
                       * self.steps / self.eps_decay_steps)
        return float(loss.item())

    def save(self, path, episode=0, history=None):
        torch.save({
            "episode": episode,
            "steps": self.steps,
            "eps": self.eps,
            "double_dqn": self.double_dqn,
            "local_net": self.local_net.state_dict(),
            "target_net": self.target_net.state_dict(),
            "optimizer": self.opt.state_dict(),
            "history": history,
        }, path)

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device)
        self.double_dqn = ckpt["double_dqn"]
        self.local_net.load_state_dict(ckpt["local_net"])
        self.target_net.load_state_dict(ckpt["target_net"])
        self.opt.load_state_dict(ckpt["optimizer"])
        self.eps = ckpt["eps"]
        self.steps = ckpt["steps"]
        return ckpt.get("episode", 0), ckpt.get("history", [])
