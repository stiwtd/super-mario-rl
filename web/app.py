"""Flask Web 后端：启动/停止训练、实时曲线数据、评估与回放。

运行: python web/app.py  → 浏览器打开 http://127.0.0.1:8000
训练通过子进程调用 train.py（--stop-file 实现优雅停止）。
"""
import csv
import json
import os
import subprocess
import sys
import time

from flask import Flask, Response, jsonify, request, send_from_directory

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)  # 让 web/app.py 能 import 项目根的 env/agent 模块
app = Flask(__name__, static_folder="static")
STOP_FILE = os.path.join(ROOT, "logs", ".stop")

proc = None  # 当前训练子进程

FIELDS = ["episode", "reward", "steps", "loss", "x_pos", "cleared",
          "time_s", "eps", "learn_steps"]


def read_history(name):
    """读训练日志 CSV。兼容有/无表头两种格式（早期版本不写表头）。"""
    if not name:
        return []
    path = os.path.join(ROOT, "logs", f"{name}.csv")
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    if lines and lines[0].startswith("episode"):
        lines = lines[1:]
    rows = []
    for ln in lines:
        vals = ln.split(",")
        if len(vals) == len(FIELDS):
            rows.append(dict(zip(FIELDS, vals)))
    return rows


def csv_is_fresh(name):
    """CSV 最近 90 秒内被写过 → 视为有训练在跑（兼容外部启动的训练）。"""
    if not name:
        return False
    p = os.path.join(ROOT, "logs", f"{name}.csv")
    return os.path.exists(p) and (time.time() - os.path.getmtime(p) < 90)


def checkpoints():
    d = os.path.join(ROOT, "checkpoints")
    if not os.path.isdir(d):
        return []
    return sorted(f for f in os.listdir(d) if f.endswith(".pt"))


def latest_run():
    """未开始新训练时，默认展示最近一次实验的曲线。"""
    d = os.path.join(ROOT, "logs")
    if not os.path.isdir(d):
        return ""
    csvs = [f[:-4] for f in os.listdir(d) if f.endswith(".csv")]
    if not csvs:
        return ""
    return max(csvs, key=lambda n: os.path.getmtime(os.path.join(d, n + ".csv")))


@app.get("/")
def index():
    return send_from_directory(os.path.join(app.root_path, "static"), "index.html")


@app.get("/api/status")
def status():
    name = app.config.get("name", "")
    if not name:
        name = latest_run()  # 空闲时展示最近一次实验
    training = (proc is not None and proc.poll() is None) or csv_is_fresh(name)
    return jsonify({
        "training": training,
        "algo": app.config.get("algo", ""),
        "level": app.config.get("level", ""),
        "episodes": app.config.get("episodes", 0),
        "name": name,
        "history": read_history(name),
        "checkpoints": checkpoints(),
    })


@app.post("/api/train")
def start_train():
    global proc
    body = request.get_json(force=True, silent=True) or {}
    algo = body.get("algo", "ddqn")
    level = body.get("level", "1-1")
    episodes = int(body.get("episodes", 300))
    name = body.get("name") or f"{algo}_l{level}"
    if proc is not None and proc.poll() is None:
        return jsonify({"ok": False, "msg": "已有训练在进行中，请先停止"}), 409
    if csv_is_fresh(name):
        return jsonify({"ok": False, "msg": "同名训练似乎还在运行，请先停止"}), 409
    app.config.update(algo=algo, level=level, episodes=episodes, name=name)
    if os.path.exists(STOP_FILE):
        os.remove(STOP_FILE)
    cmd = [sys.executable, os.path.join(ROOT, "train.py"),
           "--algo", algo, "--level", level, "--episodes", str(episodes),
           "--name", name, "--stop-file", STOP_FILE]
    if body.get("shaping"):
        cmd += ["--shaping"]
    cmd += ["--eps-steps", str(int(body.get("epsSteps", 100_000)))]
    # 断点续训：同名 checkpoint 存在则自动 --resume
    ckpt = os.path.join(ROOT, "checkpoints", f"{name}.pt")
    if os.path.exists(ckpt):
        cmd += ["--resume", ckpt]
    log = open(os.path.join(ROOT, "logs", f"{name}.trainlog"), "a", encoding="utf-8")
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    return jsonify({"ok": True, "name": name,
                    "msg": "续训（从 checkpoint 继续）" if os.path.exists(ckpt)
                    else "新训练已启动"})


@app.post("/api/stop")
def stop_train():
    global proc
    open(STOP_FILE, "w").close()  # 写停止标记即可，任何训练进程都会在集末响应
    return jsonify({"ok": True,
                    "msg": "已发送停止信号，训练会在当前集结束后保存 checkpoint"})


@app.post("/api/play")
def play():
    """在本机弹出真人试玩窗口（pyglet 需要本机显示器）。"""
    body = request.get_json(force=True, silent=True) or {}
    level = body.get("level", "1-1")
    subprocess.Popen([sys.executable, os.path.join(ROOT, "play.py"), level],
                     cwd=ROOT)
    return jsonify({"ok": True, "msg": f"游戏窗口已启动（World {level}）"})


@app.post("/api/evaluate")
def evaluate():
    body = request.get_json(force=True, silent=True) or {}
    model = body.get("model", "")
    level = body.get("level", "1-1")
    episodes = int(body.get("episodes", 10))
    if not model:
        return jsonify({"ok": False, "msg": "请选择模型"}), 400
    gif = os.path.join("figures", f"eval_{os.path.basename(model).replace('.pt', '')}.gif")
    cmd = [sys.executable, os.path.join(ROOT, "evaluate.py"),
           "--model", os.path.join(ROOT, "checkpoints", model),
           "--level", level, "--episodes", str(episodes), "--gif", gif]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=3600)
    return jsonify({"ok": r.returncode == 0, "output": r.stdout[-2000:], "gif": gif})


@app.get("/watch")
def watch():
    """实时游戏画面流（MJPEG，浏览器 <img> 直接播放）。

    ?model=xxx.pt  用已训练模型（贪心策略）；不传则随机策略。
    """
    model = request.args.get("model", "")
    level = request.args.get("level", "1-1")
    explore = request.args.get("explore") == "1"  # 带探索观看=看它试错（用 checkpoint 当时的 ε）
    import time
    import cv2
    from env import build_env

    def frames():
        env = build_env(level, render_mode="rgb_array")
        agent = None
        if model:
            from agent import DQNAgent
            agent = DQNAgent(env.observation_space.shape, env.action_space.n,
                             double_dqn=True)
            agent.load(os.path.join(ROOT, "checkpoints", model))
            if not explore:
                agent.eps = 0.0  # 纯贪心回放
        try:
            obs, _ = env.reset()
            while True:
                a = (agent.act(obs, greedy=not explore)
                     if agent else env.action_space.sample())
                obs, _, term, trunc, _ = env.step(a)
                frame = env.render()[:, :, ::-1]  # RGB → BGR (cv2)
                ok, jpeg = cv2.imencode(".jpg", frame,
                                        [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                       + jpeg.tobytes() + b"\r\n")
                if term or trunc:
                    obs, _ = env.reset()
                time.sleep(0.04)
        finally:
            env.close()

    resp = Response(frames(), mimetype="multipart/x-mixed-replace; boundary=frame")
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.get("/logs/<path:fn>")
def logs(fn):
    return send_from_directory(os.path.join(ROOT, "logs"), fn)


@app.get("/figures/<path:fn>")
def figures(fn):
    return send_from_directory(os.path.join(ROOT, "figures"), fn)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="马里奥 RL 系统 Web 后端")
    ap.add_argument("--host", default="127.0.0.1",
                    help="默认仅本机；填 0.0.0.0 则同一局域网的其他人也能访问")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    if args.host == "0.0.0.0":
        import socket
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
        except Exception:
            ip = "127.0.0.1"
        finally:
            s.close()
        print(f"[LAN] 局域网访问地址: http://{ip}:{args.port}")
    app.run(host=args.host, port=args.port, debug=False)
