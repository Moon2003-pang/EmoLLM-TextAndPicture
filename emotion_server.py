# -*- coding: utf-8 -*-
"""本地侧车服务（threading HTTP）：

1. 托管 face-api.js 表情识别权重（emotion_models/ 目录），供前端 iframe 每次从本地加载；
2. 接收 iframe 上报的面部情绪数据，供 web_demo-Llama3.py 注入 EmoLLM 对话上下文。

只监听 127.0.0.1，带 CORS 头。
"""
import json
import os
import socket
import threading
import time
from collections import deque
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(_BASE_DIR, "emotion_models")

EMOTION_KEYS = ["happy", "sad", "angry", "surprised", "fearful", "disgusted", "neutral"]
EMOTION_ZH = {
    "happy": "快乐", "sad": "悲伤", "angry": "愤怒", "surprised": "惊讶",
    "fearful": "恐惧", "disgusted": "厌恶", "neutral": "平静",
}

_lock = threading.Lock()
_latest = None       # 最近一次上报 {"scores": {...}, "dominant": str, "confidence": float, "ts": float}
_history = deque(maxlen=300)  # 近期上报（用于趋势摘要）

_server = None
_port = None
_start_lock = threading.Lock()

_MODEL_FILES = {
    "tiny_face_detector_model-weights_manifest.json",
    "tiny_face_detector_model.bin",
    "face_landmark_68_tiny_model-weights_manifest.json",
    "face_landmark_68_tiny_model.bin",
    "face_expression_model-weights_manifest.json",
    "face_expression_model.bin",
}
_LIB_FILES = {"face-api.min.js"}


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # 静默日志
        pass

    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.end_headers()

    def _send_bytes(self, data, ctype):
        self.send_response(200)
        self._cors()
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path.startswith("/models/"):
            name = os.path.basename(path[len("/models/"):])
            if name not in _MODEL_FILES:
                self.send_error(404)
                return
            fp = os.path.join(MODEL_DIR, name)
            if not os.path.isfile(fp):
                self.send_error(404, "model file missing, please check emotion_models/")
                return
            with open(fp, "rb") as f:
                data = f.read()
            ctype = "application/json" if name.endswith(".json") else "application/octet-stream"
            self._send_bytes(data, ctype)
        elif path.startswith("/lib/"):
            name = os.path.basename(path[len("/lib/"):])
            if name not in _LIB_FILES:
                self.send_error(404)
                return
            with open(os.path.join(MODEL_DIR, name), "rb") as f:
                data = f.read()
            self._send_bytes(data, "application/javascript")
        elif path == "/api/emotion":
            with _lock:
                payload = json.dumps({"current": _latest}, ensure_ascii=False).encode("utf-8")
            self._send_bytes(payload, "application/json")
        else:
            self.send_error(404)

    def do_POST(self):
        global _latest
        if self.path.split("?")[0] != "/api/emotion":
            self.send_error(404)
            return
        try:
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n) or b"{}")
            scores = {}
            for k in EMOTION_KEYS:
                try:
                    scores[k] = float(body.get("scores", {}).get(k, 0.0))
                except (TypeError, ValueError):
                    scores[k] = 0.0
            record = {
                "scores": scores,
                "dominant": str(body.get("dominant", "")),
                "confidence": float(body.get("confidence", 0.0)),
                "ts": time.time(),
            }
            with _lock:
                _latest = record
                _history.append(record)
            self.send_response(204)
            self._cors()
            self.end_headers()
        except Exception:
            self.send_error(400)


def ensure_started():
    """幂等启动侧车服务，返回端口。"""
    global _server, _port
    if _server is not None:
        return _port
    with _start_lock:
        if _server is not None:
            return _port
        last_err = None
        for port in range(8765, 8775):
            try:
                srv = ThreadingHTTPServer(("127.0.0.1", port), _Handler)
            except OSError as e:  # 端口被占用，试下一个
                last_err = e
                continue
            _server = srv
            _port = port
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            return _port
        raise RuntimeError(f"无法绑定 8765-8774 端口: {last_err}")


def get_port():
    return _port


def get_context(max_age: float = 60.0, trend_window: float = 300.0):
    """返回用于注入 LLM 的中文情绪上下文；无数据或数据过期时返回空串。"""
    now = time.time()
    with _lock:
        latest = _latest
        recent = [r for r in _history if now - r["ts"] <= trend_window]
    if latest is None or now - latest["ts"] > max_age:
        return ""

    ts_str = datetime.fromtimestamp(latest["ts"]).strftime("%H:%M:%S")
    dist = "、".join(
        f"{EMOTION_ZH[k]} {round(latest['scores'].get(k, 0.0) * 100)}%"
        for k in EMOTION_KEYS if latest["scores"].get(k, 0.0) > 0.01
    ) or "无有效人脸"

    dom = latest["dominant"]
    lines = [
        f"【多模态实时感知 · 面部表情】{ts_str} 采样",
        f"主导情绪：{EMOTION_ZH.get(dom, dom)}（{round(latest['confidence'] * 100)}%）",
        f"情绪分布：{dist}",
    ]

    if len(recent) >= 5:
        counts = {}
        for r in recent:
            d = r["dominant"]
            if d:
                counts[d] = counts.get(d, 0) + 1
        if counts:
            total = sum(counts.values())
            trend = "、".join(
                f"{EMOTION_ZH.get(k, k)} {round(v / total * 100)}%"
                for k, v in sorted(counts.items(), key=lambda kv: -kv[1])[:3]
            )
            lines.append(f"近5分钟主导情绪趋势（{total}次采样）：{trend}")
    return "\n".join(lines)
