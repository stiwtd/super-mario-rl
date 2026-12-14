"""真人可玩模式：键盘操控超级马里奥（弹出 pyglet 游戏窗口）。

操作键:
    方向: ← → 或 A/D        跳跃(A): Z / 空格 / ↑
    加速(B): X / 左Shift     退出: Esc 或关闭窗口

用法: python play.py [关卡 如 1-2]
"""
import sys
import time

import gym_super_mario_bros
from nes_py.wrappers import JoypadSpace
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT

level = sys.argv[1] if len(sys.argv) > 1 else "1-1"
env = gym_super_mario_bros.make(f"SuperMarioBros-{level}-v0", render_mode="human")
env = JoypadSpace(env, SIMPLE_MOVEMENT)

obs, info = env.reset()
env.render()  # 打开窗口
viewer = env.unwrapped.viewer
K = viewer.pyglet.window.key

# 用集合记录按键（pyglet 2.x 按住键会重复派发 on_key_press，
# nes-py 的列表去重不了，会导致"松手后角色停不下来"）
keys = set()


def on_key_press(symbol, modifiers):
    keys.add(symbol)


def on_key_release(symbol, modifiers):
    keys.discard(symbol)


viewer._window.event(on_key_press)
viewer._window.event(on_key_release)

print(f"[play] World {level} 开始！←→ 移动 | Z/空格 跳 | X 加速 | Esc 退出")

try:
    while viewer.is_open and K.ESCAPE not in keys:
        env.render()  # 内部会分发键盘事件
        right = K.RIGHT in keys or K.D in keys
        left = K.LEFT in keys or K.A in keys
        jump = K.Z in keys or ord(' ') in keys or K.UP in keys
        run = K.X in keys or K.LSHIFT in keys
        # SIMPLE_MOVEMENT: 0无 1右 2右+跳 3右+跑 4右+跑+跳 5跳 6左
        if right:
            a = 4 if (jump and run) else (2 if jump else (3 if run else 1))
        elif left:
            a = 6
        elif jump:
            a = 5
        else:
            a = 0
        obs, r, term, trunc, info = env.step(a)
        if term or trunc:
            obs, info = env.reset()
        time.sleep(1 / 60)
finally:
    env.close()
    print("[play] 游戏结束")
