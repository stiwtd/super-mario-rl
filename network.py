"""Nature CNN: 3 层卷积 + 2 层全连接，输入 (4, 84, 84) 灰度帧堆叠。

参考: Mnih et al. (2015) "Human-level control through deep reinforcement learning"
架构沿用 bazzal99/Super-Mario-DRL (MIT License)。
"""
import numpy as np
import torch
import torch.nn as nn


class NatureCNN(nn.Module):
    def __init__(self, input_shape, n_actions):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(input_shape[0], 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
        )
        conv_out = self._conv_out(input_shape)
        self.fc = nn.Sequential(
            nn.Linear(conv_out, 512),
            nn.ReLU(),
            nn.Linear(512, n_actions),
        )

    def _conv_out(self, shape):
        with torch.no_grad():
            return int(np.prod(self.conv(torch.zeros(1, *shape)).size()))

    def forward(self, x):
        x = self.conv(x).flatten(1)
        return self.fc(x)
