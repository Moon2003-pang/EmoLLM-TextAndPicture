# -*- coding: utf-8 -*-
"""侧边栏表情识别面板（摄像头 + EMOTION SPECTRUM）。

基于 emotion-detector-main/index.html（face-api.js）改编：
- 权重每次从本地 sidecar 服务加载（http://127.0.0.1:<port>/models/）；
- 识别结果每秒上报到 sidecar（POST /api/emotion），供 EmoLLM 对话融合。

返回的 HTML 在同一次进程内是确定性字符串，便于 Streamlit 复用 iframe（不重载摄像头）。
"""

_cache = {}


def build_html(port: int) -> str:
    if port in _cache:
        return _cache[port]

    html = _TEMPLATE.replace("__PORT__", str(port))
    _cache[port] = html
    return html


_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="UTF-8"/>
<style>
  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
  :root {
    --bg:     #0e1117;
    --bg2:    #131722;
    --border: #232a38;
    --accent: #00FFB2;
    --dim:    #5c6675;
    --mono:   'Share Tech Mono', 'Consolas', monospace;
  }
  html, body { background: transparent; color: #fff; font-family: var(--mono); }
  #wrap { width: 100%; padding: 2px 2px 6px; }

  /* ── 摄像头框 ── */
  .cam-wrap {
    position: relative; border-radius: 10px; overflow: hidden;
    background: #04060a; border: 1px solid var(--border);
    transition: border-color .4s, box-shadow .4s;
  }
  .cam-wrap.live { border-color: #00FFB250; box-shadow: 0 0 24px #00FFB20d; }
  #video {
    width: 100%; height: 178px; display: block;
    object-fit: cover; transform: scaleX(-1);
    background: #04060a;
  }
  #overlay {
    position: absolute; top: 0; left: 0;
    transform: scaleX(-1); pointer-events: none;
  }
  .scan-line { position: absolute; inset: 0; pointer-events: none; overflow: hidden; display: none; }
  .scan-line::after {
    content: ''; position: absolute; left: 0; right: 0; height: 2px;
    background: linear-gradient(90deg, transparent, var(--accent), transparent);
    animation: scanline 2.8s linear infinite;
    box-shadow: 0 0 12px var(--accent);
  }
  @keyframes scanline { 0% { top: -4px; } 100% { top: 102%; } }
  .grid-overlay {
    position: absolute; inset: 0; pointer-events: none; display: none;
    background-image:
      linear-gradient(rgba(0,255,178,.04) 1px, transparent 1px),
      linear-gradient(90deg, rgba(0,255,178,.04) 1px, transparent 1px);
    background-size: 30px 30px;
  }
  .bracket { position: absolute; width: 18px; height: 18px; pointer-events: none;
    border-color: var(--accent); border-style: solid; border-width: 0; }
  .b-tl { top: 6px;  left: 6px;  border-top-width: 2px;    border-left-width: 2px;  }
  .b-tr { top: 6px;  right: 6px; border-top-width: 2px;    border-right-width: 2px; }
  .b-bl { bottom: 6px; left: 6px;  border-bottom-width: 2px; border-left-width: 2px;  }
  .b-br { bottom: 6px; right: 6px; border-bottom-width: 2px; border-right-width: 2px; }

  .analyzing-badge {
    position: absolute; top: 8px; right: 8px;
    display: none; align-items: center; gap: 5px;
  }
  .analyzing-badge.show { display: flex; }
  .badge-dot { width: 6px; height: 6px; border-radius: 50%; background: var(--accent);
    animation: blink .6s ease infinite; }
  @keyframes blink { 0%, 100% { opacity: 1; } 50% { opacity: .15; } }
  .badge-text { font-size: 9px; color: var(--accent); letter-spacing: 2px; }

  .emotion-overlay {
    position: absolute; left: 8px; right: 8px; bottom: 8px;
    background: rgba(4,6,10,0.84); border-radius: 8px; padding: 7px 10px;
    border: 1px solid transparent; display: none; align-items: center; gap: 8px;
  }
  .emotion-overlay.show { display: flex; }
  .emo-glyph { font-size: 18px; }
  .emo-name { font-size: 12px; letter-spacing: 2px; text-transform: uppercase; font-weight: 700; }
  .emo-insight { font-size: 9px; color: #8a93a3; margin-top: 2px; font-style: italic; }

  /* ── 按钮 / 提示 ── */
  .btn {
    margin-top: 8px; width: 100%; padding: 9px;
    border-radius: 8px; font-family: var(--mono);
    font-size: 11px; letter-spacing: 2px; font-weight: 700;
    text-transform: uppercase; cursor: pointer; transition: all .2s;
  }
  .btn-start { background: var(--accent); color: #000; border: 1px solid var(--accent); }
  .btn-start:hover { filter: brightness(1.1); }
  .btn-stop { background: transparent; color: #FF4D6A; border: 1px solid #FF4D6A; }
  .btn-stop:hover { background: #FF4D6A10; }
  .error-box {
    margin-top: 8px; padding: 8px 10px;
    background: #FF4D6A0d; border: 1px solid #FF4D6A30;
    border-radius: 6px; font-size: 10px; color: #FF4D6A; letter-spacing: 1px; display: none;
  }

  /* ── EMOTION SPECTRUM ── */
  .spectrum { margin-top: 12px; background: var(--bg2); border: 1px solid var(--border);
    border-radius: 10px; padding: 14px 14px 8px; }
  .spectrum-title { font-size: 10px; letter-spacing: 3px; color: var(--dim);
    text-transform: uppercase; margin-bottom: 12px; }
  .bar-row { margin-bottom: 10px; }
  .bar-header { display: flex; justify-content: space-between; margin-bottom: 4px; }
  .bar-label { font-size: 10px; letter-spacing: 2px; text-transform: uppercase; }
  .bar-pct { font-size: 10px; color: #fff; }
  .bar-track { height: 4px; background: rgba(255,255,255,0.06); border-radius: 2px; overflow: hidden; }
  .bar-fill { height: 100%; border-radius: 2px;
    transition: width .7s cubic-bezier(.4,0,.2,1), background .5s ease; }
  .footnote { margin: 4px 0 8px; font-size: 9px; color: var(--dim); letter-spacing: 1px; text-align: center; }
</style>
</head>
<body>
<div id="wrap">

  <div class="cam-wrap" id="cam-wrap">
    <video id="video" autoplay muted playsinline></video>
    <canvas id="overlay"></canvas>
    <div class="scan-line" id="scan-line"></div>
    <div class="grid-overlay" id="grid-overlay"></div>
    <div class="bracket b-tl"></div>
    <div class="bracket b-tr"></div>
    <div class="bracket b-bl"></div>
    <div class="bracket b-br"></div>
    <div class="analyzing-badge" id="analyzing-badge">
      <div class="badge-dot"></div>
      <span class="badge-text">SCANNING</span>
    </div>
    <div class="emotion-overlay" id="emotion-overlay">
      <span class="emo-glyph" id="emo-glyph"></span>
      <div>
        <div class="emo-name" id="emo-name"></div>
        <div class="emo-insight" id="emo-insight"></div>
      </div>
    </div>
  </div>

  <button class="btn btn-start" id="main-btn">▶ 开始扫描</button>
  <div class="error-box" id="error-box"></div>

  <div class="spectrum">
    <div class="spectrum-title">◈ Emotion Spectrum</div>
    <div id="bars-container"></div>
    <div class="footnote">识别结果实时融入 EmoLLM 对话</div>
  </div>

</div>

<script src="http://127.0.0.1:__PORT__/lib/face-api.min.js"></script>
<script>
const BASE = "http://127.0.0.1:__PORT__";
const MODEL_URL = BASE + "/models";

const EMOTIONS = {
  happy:     { color:"#FFD700", glyph:"◈", insights:["Genuine happiness detected","Smile energy is off the charts","Pure joy radiating from your face"] },
  sad:       { color:"#6EB5FF", glyph:"◇", insights:["A quiet melancholy in your eyes","Subtle sadness in your expression","Your face tells a somber story"] },
  angry:     { color:"#FF4D6A", glyph:"◆", insights:["Tension visible in your brow","Intensity radiates from your face","Strong displeasure detected"] },
  surprised: { color:"#FF9F43", glyph:"◉", insights:["Eyes wide with surprise","Something clearly caught you off guard","Shock written all over your face"] },
  fearful:   { color:"#B39DDB", glyph:"◎", insights:["Tension and alertness detected","Your expression shows unease","A hint of anxiety in your eyes"] },
  disgusted: { color:"#A5D6A7", glyph:"◐", insights:["Displeasure clearly visible","Something doesn't sit well with you","Distaste written on your face"] },
  neutral:   { color:"#90CAF9", glyph:"○", insights:["Calm and composed","A blank canvas expression","Unreadable — very mysterious"] },
};
const ORDER = ["happy","sad","angry","surprised","fearful","disgusted","neutral"];

let streaming = false;
let animFrame = null;
let modelsReady = false;
let lastPostTs = 0;

const video          = document.getElementById("video");
const overlay        = document.getElementById("overlay");
const camWrap        = document.getElementById("cam-wrap");
const scanLine       = document.getElementById("scan-line");
const gridOverlay    = document.getElementById("grid-overlay");
const mainBtn        = document.getElementById("main-btn");
const errorBox       = document.getElementById("error-box");
const barsContainer  = document.getElementById("bars-container");
const analyBadge     = document.getElementById("analyzing-badge");
const emotionOverlay = document.getElementById("emotion-overlay");
const emoGlyph       = document.getElementById("emo-glyph");
const emoName        = document.getElementById("emo-name");
const emoInsight     = document.getElementById("emo-insight");

// 初始条形图（全 0）
renderBars({});

// ── 模型加载（每次从本地 sidecar 读取）──
async function loadModels() {
  if (modelsReady) return;
  await faceapi.nets.tinyFaceDetector.loadFromUri(MODEL_URL);
  await faceapi.nets.faceLandmark68TinyNet.loadFromUri(MODEL_URL);
  await faceapi.nets.faceExpressionNet.loadFromUri(MODEL_URL);
  modelsReady = true;
}

// ── 摄像头开关 ──
mainBtn.onclick = () => streaming ? stopCamera() : startCamera();

async function startCamera() {
  hideError();
  mainBtn.textContent = "加载模型中…";
  try {
    await loadModels();
  } catch (e) {
    showError("模型加载失败，请确认本地权重服务已启动");
    mainBtn.textContent = "▶ 开始扫描";
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user" } });
    video.srcObject = stream;
    await video.play();
    streaming = true;
    camWrap.classList.add("live");
    scanLine.style.display = "block";
    gridOverlay.style.display = "block";
    mainBtn.textContent = "◼ 停止扫描";
    mainBtn.className = "btn btn-stop";
    runDetection();
  } catch (err) {
    showError("摄像头访问被拒绝，请允许浏览器使用摄像头");
    mainBtn.textContent = "▶ 开始扫描";
  }
}

function stopCamera() {
  streaming = false;
  cancelAnimationFrame(animFrame);
  if (video.srcObject) video.srcObject.getTracks().forEach(t => t.stop());
  video.srcObject = null;
  camWrap.classList.remove("live");
  scanLine.style.display = "none";
  gridOverlay.style.display = "none";
  emotionOverlay.classList.remove("show");
  analyBadge.classList.remove("show");
  mainBtn.textContent = "▶ 开始扫描";
  mainBtn.className = "btn btn-start";
  const ctx = overlay.getContext("2d");
  ctx.clearRect(0, 0, overlay.width, overlay.height);
}

// ── 检测循环 ──
async function runDetection() {
  if (!streaming) return;
  analyBadge.classList.add("show");
  overlay.width  = video.videoWidth  || 640;
  overlay.height = video.videoHeight || 480;

  let result = null;
  try {
    result = await faceapi
      .detectSingleFace(video, new faceapi.TinyFaceDetectorOptions())
      .withFaceLandmarks(true)
      .withFaceExpressions();
  } catch (e) { /* 单帧失败忽略 */ }

  const ctx = overlay.getContext("2d");
  ctx.clearRect(0, 0, overlay.width, overlay.height);

  if (result) {
    analyBadge.classList.remove("show");
    const box = result.detection.box;
    ctx.strokeStyle = "#00FFB2";
    ctx.lineWidth = 1.5;
    ctx.strokeRect(box.x, box.y, box.width, box.height);
    ctx.fillStyle = "#00FFB250";
    result.landmarks.positions.forEach(pt => {
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, 1.4, 0, Math.PI * 2);
      ctx.fill();
    });

    const exps = result.expressions;
    const sorted = Object.entries(exps).sort((a, b) => b[1] - a[1]);
    const [dominantKey, dominantVal] = sorted[0];
    const cfg = EMOTIONS[dominantKey] || EMOTIONS.neutral;

    renderBars(exps);

    emotionOverlay.style.borderColor = cfg.color + "40";
    emoGlyph.textContent = cfg.glyph;
    emoGlyph.style.color = cfg.color;
    emoName.textContent = dominantKey.toUpperCase();
    emoName.style.color = cfg.color;
    emoInsight.textContent = cfg.insights[Math.floor(Math.random() * cfg.insights.length)];
    emotionOverlay.classList.add("show");

    document.querySelectorAll(".bracket").forEach(b => b.style.borderColor = cfg.color);

    // 每约 1 秒上报一次到 sidecar，供 EmoLLM 融合
    const now = performance.now();
    if (now - lastPostTs > 1000) {
      lastPostTs = now;
      postEmotion(exps, dominantKey, dominantVal);
    }
  } else {
    emotionOverlay.classList.remove("show");
    analyBadge.classList.add("show");
  }

  animFrame = requestAnimationFrame(runDetection);
}

function postEmotion(exps, dominant, confidence) {
  fetch(BASE + "/api/emotion", {
    method: "POST",
    mode: "cors",
    keepalive: true,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      scores: Object.fromEntries(ORDER.map(k => [k, exps[k] || 0])),
      dominant: dominant,
      confidence: confidence,
    }),
  }).catch(() => {});
}

function renderBars(exps) {
  barsContainer.innerHTML = ORDER.map(key => {
    const val = Math.round((exps[key] || 0) * 100);
    const cfg = EMOTIONS[key];
    return `
      <div class="bar-row">
        <div class="bar-header">
          <span class="bar-label" style="color:${cfg.color}">${cfg.glyph} ${key}</span>
          <span class="bar-pct">${val}%</span>
        </div>
        <div class="bar-track">
          <div class="bar-fill" style="width:${val}%;background:linear-gradient(90deg,${cfg.color}70,${cfg.color});box-shadow:0 0 8px ${cfg.color}60"></div>
        </div>
      </div>`;
  }).join("");
}

function showError(msg) {
  errorBox.textContent = "⚠ " + msg;
  errorBox.style.display = "block";
}
function hideError() { errorBox.style.display = "none"; }
</script>
</body>
</html>
"""
