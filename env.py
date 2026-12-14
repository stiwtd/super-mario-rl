"""超级马里奥环境的预处理管线（Gymnasium / gym-super-mario-bros 9.x）。

管线: 原始帧(240×256×3) → MaxAndSkip(跳4帧取后2帧最大) → 灰度+缩放84×84
      → HWC→CHW → 归一化[0,1] → 4 帧堆叠 → (4, 84, 84)
动作空间: JoypadSpace(SIMPLE_MOVEMENT) = 7 个离散动作

参考: bazzal99/Super-Mario-DRL (MIT License) 的 wrappers/，已适配 Gymnasium API。
"""
import collections

import cv2
import gymnasium as gym
import numpy as np
from nes_py.wrappers import JoypadSpace

import gym_super_mario_bros
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT


class MaxAndSkipEnv(gym.Wrapper):
    """每 4 帧执行一次动作，取最后 2 帧的最大值，消除闪烁并减少计算量。"""

    def __init__(self, env, skip=4):
        super().__init__(env)
        self._skip = skip
        self._buf = collections.deque(maxlen=2)

    def step(self, action):
        total_reward = 0.0
        terminated = truncated = False
        for _ in range(self._skip):
            obs, reward, term, trunc, info = self.env.step(action)
            total_reward += reward
            self._buf.append(obs)
            terminated, truncated = terminated or term, truncated or trunc
            if terminated or truncated:
                break
        max_frame = np.max(np.stack(self._buf), axis=0)
        return max_frame, total_reward, terminated, truncated, info

    def reset(self, **kwargs):
        self._buf.clear()
        obs, info = self.env.reset(**kwargs)
        self._buf.append(obs)
        return obs, info


class MarioRescale84x84(gym.ObservationWrapper):
    """转灰度并缩放到 84×84。"""

    def __init__(self, env):
        super().__init__(env)
        self.observation_space = gym.spaces.Box(
            low=0, high=255, shape=(84, 84, 1), dtype=np.uint8)

    def observation(self, obs):
        gray = cv2.cvtColor(obs, cv2.COLOR_RGB2GRAY)
        resized = cv2.resize(gray, (84, 84), interpolation=cv2.INTER_AREA)
        return resized[:, :, None]


class ImageToPyTorch(gym.ObservationWrapper):
    """HWC → CHW，uint8 → float32。"""

    def __init__(self, env):
        super().__init__(env)
        old = env.observation_space
        self.observation_space = gym.spaces.Box(
            low=0.0, high=255.0,
            shape=(old.shape[-1], old.shape[0], old.shape[1]), dtype=np.float32)

    def observation(self, obs):
        return obs.transpose(2, 0, 1).astype(np.float32)


class PixelNormalization(gym.ObservationWrapper):
    """像素归一化到 [0, 1]。"""

    def __init__(self, env):
        super().__init__(env)
        old = env.observation_space
        self.observation_space = gym.spaces.Box(
            low=0.0, high=1.0, shape=old.shape, dtype=np.float32)

    def observation(self, obs):
        return obs / 255.0


class BufferWrapper(gym.ObservationWrapper):
    """将连续 n 帧沿通道维堆叠，捕捉运动信息。"""

    def __init__(self, env, n_steps):
        super().__init__(env)
        old = env.observation_space
        self.observation_space = gym.spaces.Box(
            low=np.repeat(old.low, n_steps, axis=0),
            high=np.repeat(old.high, n_steps, axis=0),
            dtype=np.float32)

    def reset(self, **kwargs):
        self._buffer = np.zeros_like(self.observation_space.low)
        obs, info = self.env.reset(**kwargs)
        return self.observation(obs), info

    def observation(self, obs):
        self._buffer[:-1] = self._buffer[1:]
        self._buffer[-1] = obs
        return self._buffer


def build_env(level="1-1", render_mode=None, skip=4, stack=4):
    """构建训练/评估用的马里奥环境。

    level: "1-1" / "1-2" / "1-3" 等（SMB1 关卡）
    render_mode: None(训练，最快) 或 "rgb_array"(录像)
    """
    env = gym_super_mario_bros.make(
        f"SuperMarioBros-{level}-v0", render_mode=render_mode)
    env = JoypadSpace(env, SIMPLE_MOVEMENT)
    env = MaxAndSkipEnv(env, skip=skip)
    env = MarioRescale84x84(env)
    env = ImageToPyTorch(env)
    env = PixelNormalization(env)
    env = BufferWrapper(env, n_steps=stack)
    return env
