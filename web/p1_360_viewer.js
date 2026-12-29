// P1_场景空镜工作流 V2.x — P1_ScenePanoramaSlicer 节点内 360 取景/点选 4 机位
// 纯本插件前端（不依赖任何第三方节点）：WebGL 针孔取景预览 + 拖动/滚轮/单击居中 + CAM1–4 写回 custom_angles
// 与 scene_slicer.py 的投影公式/预设/画幅保持一致：
//   x' = x cos(yaw) + z sin(yaw); z' = -x sin(yaw) + z cos(yaw)
//   y' = y cos(pitch) + z sin(pitch); z'' = -y sin(pitch) + z cos(pitch)
//   lon = atan2(x', z'); lat = asin(y'); u = lon / 2π + 0.5; v = 0.5 - lat / π
//   +pitch 抬头，-pitch 低头；+yaw 向右；FOV 为水平视场角（5–170）

import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const NODE_NAME = "P1_ScenePanoramaSlicer";
const DEFAULT_PRESET = "室内对话4机位 (0°全景 / 45°侧角 / 180°真反打 / 35°局部特写)";
const CUSTOM_PRESET = "自定义4视角 (读 custom_angles)";
const PRESETS = {
    "室内对话4机位 (0°全景 / 45°侧角 / 180°真反打 / 35°局部特写)": [
        [0, 0, 80], [45, 0, 62], [180, 0, 75], [18, -6, 38],
    ],
    "室外环视4机位 (0° / 90° / 180° / 270°)": [
        [0, 0, 78], [90, 0, 78], [180, 0, 78], [270, 0, 78],
    ],
    "正反打+双特写 (0°全景 / 180°真反打 / 左特写 / 右特写)": [
        [0, 0, 80], [180, 0, 78], [-35, -4, 40], [35, -4, 40],
    ],
};

const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const norm360 = (x) => ((x % 360) + 360) % 360;
const norm180 = (x) => ((x + 180) % 360 + 360) % 360 - 180;
const round1 = (x) => Math.round(x * 10) / 10;
const fmtDeg = (x) => { const r = round1(x); return Math.abs(r - Math.round(r)) < 1e-9 ? String(Math.round(r)) : r.toFixed(1); };

function widget(node, name) {
    return (node.widgets || []).find((w) => w && w.name === name);
}
function widgetNum(node, name, fallback = 0) {
    const w = widget(node, name);
    const n = Number(w ? w.value : fallback);
    return Number.isFinite(n) ? n : fallback;
}
function aspectOf(node) {
    const w = widget(node, "aspect_ratio");
    const s = String(w ? w.value : "");
    return s.trim().startsWith("9:16") ? 9 / 16 : 16 / 9;
}

// 与 scene_slicer._parse_custom_angles 同规则：4 组 yaw,pitch,fov，用 | 或换行分隔；兼容中文逗号/空格
function parseCustomAngles(text) {
    const s = String(text ?? "").trim();
    if (!s) return null;
    const parts = s.split(/\r?\n|\|/).map((x) => x.trim()).filter(Boolean);
    if (parts.length !== 4) return null;
    const out = [];
    for (const p of parts) {
        const toks = p.replace(/，/g, ",").replace(/\s+/g, ",").split(",").filter((x) => x.length > 0);
        if (toks.length !== 3) return null;
        const nums = toks.map(Number);
        if (nums.some((n) => !Number.isFinite(n))) return null;
        out.push(nums);
    }
    return out;
}
function formatAngles(raw) {
    return raw.map((r) => `${fmtDeg(r[0])},${fmtDeg(r[1])},${fmtDeg(r[2])}`).join(" | ");
}
function fallbackRaw() {
    return PRESETS[DEFAULT_PRESET].map((r) => r.slice());
}
function rawSlotsFromWidgets(node) {
    const preset = String((widget(node, "camera_preset") || {}).value ?? "");
    if (preset === CUSTOM_PRESET) {
        const parsed = parseCustomAngles((widget(node, "custom_angles") || {}).value);
        if (parsed) return parsed;
        return fallbackRaw();
    }
    const found = PRESETS[preset] || PRESETS[DEFAULT_PRESET];
    return found.map((r) => r.slice());
}
function widgetSignature(node) {
    return ["camera_preset", "custom_angles", "base_yaw", "pitch_offset", "aspect_ratio"]
        .map((n) => { const w = widget(node, n); return w ? String(w.value) : ""; }).join("\u0001");
}
function resolveSlots(raw, base, po) {
    return raw.map((r) => ({
        yaw: r[0] + base,
        pitch: clamp(r[1] + po, -75, 75),
        fov: clamp(r[2], 5, 170),
    }));
}

// ---------- CSS（只注入一次） ----------
function styleOnce() {
    if (document.getElementById("p1_360v-style")) return;
    const st = document.createElement("style");
    st.id = "p1_360v-style";
    st.textContent = `
.p1_360v-root { box-sizing: border-box; width: 100%; padding: 4px 6px 2px; display: flex; flex-direction: column; gap: 4px; color: #d8dde6; font: 12px/1.25 system-ui, -apple-system, "Segoe UI", sans-serif; user-select: none; }
.p1_360v-bar { display: flex; align-items: center; gap: 4px; flex-wrap: wrap; min-height: 22px; }
.p1_360v-slot { border: 1px solid rgba(255,255,255,.24); background: rgba(255,255,255,.07); color: #cfd6e0; padding: 2px 8px; border-radius: 4px; cursor: pointer; font: inherit; line-height: 1.25; }
.p1_360v-slot:hover { border-color: rgba(255,255,255,.45); }
.p1_360v-slot.active { border-color: #ffb347; background: rgba(255,179,71,.26); color: #fff; font-weight: 600; }
.p1_360v-mode { margin-left: auto; color: #8d98a8; font-size: 11px; white-space: nowrap; }
.p1_360v-mode.custom { color: #ffcf8a; }
.p1_360v-stage { position: relative; width: 100%; display: flex; align-items: center; justify-content: center; background: #101216; border: 1px solid rgba(255,255,255,.12); border-radius: 4px; overflow: hidden; }
.p1_360v-canvas { display: block; cursor: grab; touch-action: none; background: #101216; }
.p1_360v-canvas:active { cursor: grabbing; }
.p1_360v-empty { position: absolute; inset: 0; display: flex; align-items: center; justify-content: center; text-align: center; color: #8d98a8; font-size: 12px; padding: 8px 18px; pointer-events: none; }
.p1_360v-hud { position: absolute; left: 5px; top: 4px; background: rgba(0,0,0,.6); color: #f1f4f8; padding: 1px 6px; border-radius: 3px; font-size: 11px; font-variant-numeric: tabular-nums; pointer-events: none; white-space: nowrap; max-width: calc(100% - 10px); overflow: hidden; text-overflow: ellipsis; }
.p1_360v-hint { color: #8d98a8; font-size: 11px; line-height: 1.25; }
`;
    document.head.appendChild(st);
}

// ---------- WebGL 取景器 ----------
const VS = `
attribute vec2 aPos;
varying vec2 vPos;
void main() { vPos = aPos; gl_Position = vec4(aPos, 0.0, 1.0); }
`;
const FS = `
precision highp float;
varying vec2 vPos;
uniform sampler2D uTex;
uniform float uAspect, uTanHalf, uYaw, uPitch;
const float PI = 3.14159265358979323846;
void main() {
    // 与 scene_slicer._project_equirect_view 一致：uTanHalf 是“水平 FOV/2”的正切，
    // focal = (W/2)/tan(hfov/2)，故 x/z = vPos.x*tanHalf，y/z = vPos.y*tanHalf/aspect。
    vec3 d = normalize(vec3(vPos.x * uTanHalf, vPos.y * uTanHalf / uAspect, 1.0));
    float cp = cos(uPitch), sp = sin(uPitch);
    float y1 = d.y * cp + d.z * sp;
    float z1 = -d.y * sp + d.z * cp;
    float cy = cos(uYaw), sy = sin(uYaw);
    float x2 = d.x * cy + z1 * sy;
    float z2 = -d.x * sy + z1 * cy;
    float lon = atan(x2, z2);
    float lat = asin(clamp(y1, -1.0, 1.0));
    vec2 uv = vec2(lon / (2.0 * PI) + 0.5, 0.5 - lat / PI);
    gl_FragColor = texture2D(uTex, uv);
}
`;
function compile(gl, type, src) {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
        const msg = gl.getShaderInfoLog(sh);
        gl.deleteShader(sh);
        throw new Error("shader compile: " + msg);
    }
    return sh;
}
function initGL(st) {
    if (st.gl) return true;
    const gl = st.canvas.getContext("webgl", { alpha: false, antialias: false, preserveDrawingBuffer: false })
        || st.canvas.getContext("experimental-webgl", { alpha: false, antialias: false, preserveDrawingBuffer: false });
    if (!gl) return false;
    const prog = gl.createProgram();
    gl.attachShader(prog, compile(gl, gl.VERTEX_SHADER, VS));
    gl.attachShader(prog, compile(gl, gl.FRAGMENT_SHADER, FS));
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
        throw new Error("shader link: " + gl.getProgramInfoLog(prog));
    }
    gl.useProgram(prog);
    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    const loc = gl.getAttribLocation(prog, "aPos");
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
    const tex = gl.createTexture();
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.uniform1i(gl.getUniformLocation(prog, "uTex"), 0);
    st.gl = gl;
    st.prog = prog;
    st.tex = tex;
    st.u = {
        aspect: gl.getUniformLocation(prog, "uAspect"),
        tanHalf: gl.getUniformLocation(prog, "uTanHalf"),
        yaw: gl.getUniformLocation(prog, "uYaw"),
        pitch: gl.getUniformLocation(prog, "uPitch"),
    };
    return true;
}
function renderViewer(node, st) {
    const gl = st.gl, c = st.canvas;
    if (!gl || !st.tex || !st.image || !c.width || !c.height) return;
    const v = st.slots[st.active];
    if (!v) return;
    gl.viewport(0, 0, c.width, c.height);
    gl.useProgram(st.prog);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, st.tex);
    gl.uniform1f(st.u.aspect, c.width / c.height);
    gl.uniform1f(st.u.tanHalf, Math.tan(clamp(v.fov, 5, 170) * Math.PI / 360));
    gl.uniform1f(st.u.yaw, v.yaw * Math.PI / 180);
    gl.uniform1f(st.u.pitch, v.pitch * Math.PI / 180);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
}
function uploadPreview(st, img) {
    let ok = false;
    try { ok = initGL(st); } catch (e) { console.warn("[P1_360Viewer] WebGL init failed:", e); }
    if (!ok) {
        st.empty.textContent = "此浏览器 WebGL 不可用，无法显示 360 取景预览（仍可手填 custom_angles）";
        st.empty.style.display = "flex";
        return;
    }
    const gl = st.gl;
    // WebGL1 的 REPEAT 只对 2 的幂纹理合法；这里统一画到 2048×1024 的 2 次幂画布再上传
    // （同时兼容 1920×960 等非 2 次幂全景输入；切片器本身也按整张图=360°×180° 采样）。
    let src = img;
    try {
        const pc = document.createElement("canvas");
        pc.width = 2048;
        pc.height = 1024;
        const px = pc.getContext("2d");
        px.drawImage(img, 0, 0, 2048, 1024);
        src = pc;
    } catch (e) { src = img; }
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, st.tex);
    // uv.v=0 是图像顶行（north）；texImage2D 默认行 0 对应 v=0，不需要 FLIP_Y
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, src);
    st.image = img;
    st.empty.style.display = "none";
    renderViewer(st.__node, st);
}

// ---------- 状态/控件同步 ----------
function updateChrome(st) {
    if (!st) return;
    st.buttons.forEach((b, i) => b.classList.toggle("active", i === st.active));
    const v = st.slots[st.active];
    if (v) {
        st.hud.textContent = `CAM${st.active + 1} · yaw ${fmtDeg(norm360(v.yaw))}° · pitch ${fmtDeg(v.pitch)}° · FOV ${fmtDeg(v.fov)}°`;
    }
    const preset = String((widget(st.__node, "camera_preset") || {}).value ?? "");
    const isCustom = preset === CUSTOM_PRESET;
    st.mode.textContent = isCustom ? "自定义机位（写 custom_angles）" : "预设机位（编辑后自动切自定义）";
    st.mode.classList.toggle("custom", isCustom);
    st.root.style.setProperty("--p1_360v-ready", st.image ? "1" : "0");
}

function syncFromWidgets(node, st) {
    if (!st) return;
    const raw = rawSlotsFromWidgets(node);
    const base = widgetNum(node, "base_yaw", 0);
    const po = widgetNum(node, "pitch_offset", 0);
    st.raw = raw.map((r) => r.slice());
    st.slots = resolveSlots(st.raw, base, po);
    st.active = clamp(Number.isFinite(st.active) ? st.active : 0, 0, 3);
    st.sig = widgetSignature(node);
    updateChrome(st);
    layoutViewer(node);
}

function writeCustomAngles(node, st) {
    st.writing = true;
    try {
        const pw = widget(node, "camera_preset");
        if (pw) pw.value = CUSTOM_PRESET;
        const cw = widget(node, "custom_angles");
        if (cw) cw.value = formatAngles(st.raw);
    } finally {
        st.writing = false;
    }
    st.sig = widgetSignature(node);
    if (node.setDirtyCanvas) node.setDirtyCanvas(true, true);
}

function persistActive(node, st) {
    const base = widgetNum(node, "base_yaw", 0);
    const po = widgetNum(node, "pitch_offset", 0);
    const v = st.slots[st.active];
    st.raw[st.active] = [
        round1(norm180(v.yaw - base)),
        round1(clamp(v.pitch - po, -75, 75)),
        round1(clamp(v.fov, 5, 170)),
    ];
    // 写回后 viewer 仍用同一显示值，避免 0.1° 舍入跳动
    st.slots[st.active] = resolveSlots(st.raw, base, po)[st.active];
    writeCustomAngles(node, st);
    updateChrome(st);
    renderViewer(node, st);
}

function maybeSync(node, st) {
    if (!st) return;
    const sig = widgetSignature(node);
    if (sig !== st.sig) syncFromWidgets(node, st);
}

function hookWidget(node, st, name, after) {
    const w = widget(node, name);
    if (!w || w.__p1_360vHooked) return;
    w.__p1_360vHooked = true;
    const prev = w.callback;
    w.callback = function () {
        const r = prev ? prev.apply(this, arguments) : undefined;
        if (!st.writing) {
            try { after(String(w.value ?? "")); } catch (e) { console.warn("[P1_360Viewer] widget callback:", e); }
        }
        return r;
    };
}

// ---------- 画布布局 ----------
function layoutViewer(node) {
    const st = node && node.__p1_360;
    if (!st) return [node && node.size ? node.size[0] : 420, 0];
    const nodeW = Math.max(320, (node.size ? node.size[0] : 640));
    const rootW = Math.max(280, nodeW - 16);
    const aspect = aspectOf(node);
    const maxH = 280;
    const availW = Math.max(120, rootW - 8);
    let vw = Math.min(availW, maxH * aspect);
    let vh = vw / aspect;
    if (vh > maxH) { vh = maxH; vw = vh * aspect; }
    vw = Math.max(48, Math.round(vw));
    vh = Math.max(48, Math.round(vh));
    st.root.style.width = rootW + "px";
    st.stage.style.height = vh + "px";
    st.canvas.style.width = vw + "px";
    st.canvas.style.height = vh + "px";
    const frameH = vh + 64; // bar(~22)+gaps(8)+hint(~14)+padding(6)+stage border
    st.root.style.height = frameH + "px";
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const bw = Math.round(vw * dpr), bh = Math.round(vh * dpr);
    if (st.canvas.width !== bw || st.canvas.height !== bh) {
        st.canvas.width = bw;
        st.canvas.height = bh;
    }
    updateChrome(st);
    renderViewer(node, st);
    return [nodeW, frameH];
}

// 与 shader 相同的相机旋转；把画布内点击点（透视视图坐标）转成世界 yaw/pitch
function clickPointToWorld(v, nx, ny, aspect) {
    const tanHalf = Math.tan(clamp(v.fov, 5, 170) * Math.PI / 360);
    let dx = nx * tanHalf;
    let dy = ny * tanHalf / aspect;
    let dz = 1.0;
    const len = Math.hypot(dx, dy, dz) || 1.0;
    dx /= len; dy /= len; dz /= len;
    const cp = Math.cos(v.pitch * Math.PI / 180), sp = Math.sin(v.pitch * Math.PI / 180);
    const y1 = dy * cp + dz * sp;
    const z1 = -dy * sp + dz * cp;
    const cy = Math.cos(v.yaw * Math.PI / 180), sy = Math.sin(v.yaw * Math.PI / 180);
    const x2 = dx * cy + z1 * sy;
    const z2 = -dx * sy + z1 * cy;
    return {
        yaw: Math.atan2(x2, z2) * 180 / Math.PI,
        pitch: Math.asin(clamp(y1, -1, 1)) * 180 / Math.PI,
    };
}

function setupViewer(node) {
    if (node.__p1_360) return;
    styleOnce();
    const root = document.createElement("div");
    root.className = "p1_360v-root";
    root.innerHTML = `
<div class="p1_360v-bar">
  <button type="button" class="p1_360v-slot" data-slot="0">CAM1</button>
  <button type="button" class="p1_360v-slot" data-slot="1">CAM2</button>
  <button type="button" class="p1_360v-slot" data-slot="2">CAM3</button>
  <button type="button" class="p1_360v-slot" data-slot="3">CAM4</button>
  <span class="p1_360v-mode"></span>
</div>
<div class="p1_360v-stage">
  <canvas class="p1_360v-canvas"></canvas>
  <div class="p1_360v-empty">运行一次后显示 360 取景预览（可拖动/点选 4 机位）</div>
  <div class="p1_360v-hud"></div>
</div>
<div class="p1_360v-hint">切 CAM1–4 · 单击画面把该点居中 · 拖动转向 · 滚轮变焦（自动写回 custom_angles）</div>`;

    const st = {
        __node: node,
        root,
        bar: root.querySelector(".p1_360v-bar"),
        mode: root.querySelector(".p1_360v-mode"),
        stage: root.querySelector(".p1_360v-stage"),
        canvas: root.querySelector(".p1_360v-canvas"),
        empty: root.querySelector(".p1_360v-empty"),
        hud: root.querySelector(".p1_360v-hud"),
        buttons: Array.from(root.querySelectorAll(".p1_360v-slot")),
        active: 0,
        raw: fallbackRaw(),
        slots: resolveSlots(fallbackRaw(), 0, 0),
        sig: null,
        writing: false,
        gl: null,
        prog: null,
        tex: null,
        u: null,
        image: null,
        imageUrl: "",
        drag: null,
    };
    node.__p1_360 = st;

    const dw = node.addDOMWidget("p1_360_viewer", "div", root, {
        serialize: false,
        hideOnZoom: false,
    });
    if (dw) dw.computeSize = () => layoutViewer(node);

    // --- 控件回调 ---
    hookWidget(node, st, "camera_preset", () => syncFromWidgets(node, st));
    hookWidget(node, st, "custom_angles", () => {
        const preset = String((widget(node, "camera_preset") || {}).value ?? "");
        if (preset === CUSTOM_PRESET) syncFromWidgets(node, st);
    });
    hookWidget(node, st, "base_yaw", () => syncFromWidgets(node, st));
    hookWidget(node, st, "pitch_offset", () => syncFromWidgets(node, st));
    hookWidget(node, st, "aspect_ratio", () => { syncFromWidgets(node, st); layoutViewer(node); });

    // --- 机位按钮 ---
    st.buttons.forEach((btn, i) => {
        btn.addEventListener("click", (e) => {
            e.preventDefault();
            e.stopPropagation();
            maybeSync(node, st);
            st.active = i;
            updateChrome(st);
            renderViewer(node, st);
        });
    });

    // --- 指针交互：单击居中 / 拖动转向 / 滚轮变焦 ---
    const canvas = st.canvas;
    canvas.addEventListener("pointerdown", (e) => {
        if (!st.image) return;
        if (e.pointerType === "mouse" && e.button !== 0) return;
        e.preventDefault();
        e.stopPropagation();
        maybeSync(node, st);
        st.drag = {
            id: e.pointerId,
            startX: e.clientX, startY: e.clientY,
            lastX: e.clientX, lastY: e.clientY,
            moved: false,
        };
        try { canvas.setPointerCapture(e.pointerId); } catch (_) {}
    });
    canvas.addEventListener("pointermove", (e) => {
        const d = st.drag;
        if (!d || d.id !== e.pointerId) return;
        e.preventDefault();
        e.stopPropagation();
        const dx = e.clientX - d.lastX, dy = e.clientY - d.lastY;
        if (!d.moved && Math.hypot(e.clientX - d.startX, e.clientY - d.startY) >= 3) d.moved = true;
        d.lastX = e.clientX; d.lastY = e.clientY;
        if (!d.moved) return;
        const v = st.slots[st.active];
        const rect = canvas.getBoundingClientRect();
        const degPerPx = (2 * Math.tan(clamp(v.fov, 5, 170) * Math.PI / 360) / Math.max(1, rect.width)) * (180 / Math.PI);
        // grab-the-world：向右拖看左边，向下拖看上方
        v.yaw = norm180(v.yaw - dx * degPerPx);
        v.pitch = clamp(v.pitch + dy * degPerPx, -75, 75);
        // 拖拽中只刷新画面/HUD，不写 widget、不 setDirtyCanvas；pointerup 时再统一回写
        updateChrome(st);
        renderViewer(node, st);
    });
    const finishPointer = (e) => {
        const d = st.drag;
        if (!d || d.id !== e.pointerId) return;
        st.drag = null;
        try { canvas.releasePointerCapture(e.pointerId); } catch (_) {}
        if (e.type === "pointercancel") {
            // pointercancel 是手势取消：已拖动则保存当前视角，未拖动不要误当单击居中
            if (d.moved) persistActive(node, st);
            return;
        }
        if (d.moved) {
            persistActive(node, st);
            return;
        }
        // 单击：把该点转到取景中心（保留 FOV）
        const rect = canvas.getBoundingClientRect();
        if (rect.width < 1 || rect.height < 1) return;
        const px = e.clientX - rect.left, py = e.clientY - rect.top;
        if (px < 0 || py < 0 || px > rect.width || py > rect.height) return;
        const nx = (px / rect.width) * 2 - 1;
        const ny = 1 - (py / rect.height) * 2;
        const v = st.slots[st.active];
        const target = clickPointToWorld(v, nx, ny, rect.width / rect.height);
        v.yaw = norm180(target.yaw);
        v.pitch = clamp(round1(target.pitch), -75, 75);
        persistActive(node, st);
    };
    canvas.addEventListener("pointerup", finishPointer);
    canvas.addEventListener("pointercancel", finishPointer);
    canvas.addEventListener("webglcontextlost", (e) => {
        e.preventDefault();
        st.gl = null;
        st.prog = null;
        st.tex = null;
        st.u = null;
        st.empty.textContent = "WebGL 上下文丢失，等待恢复…";
        st.empty.style.display = "flex";
    });
    canvas.addEventListener("webglcontextrestored", () => {
        st.gl = null;
        st.prog = null;
        st.tex = null;
        st.u = null;
        try {
            if (st.image) uploadPreview(st, st.image);
        } catch (e) {
            console.warn("[P1_360Viewer] WebGL restore failed:", e);
            st.empty.textContent = "WebGL 上下文已恢复但纹理重建失败，重新运行一次即可";
            st.empty.style.display = "flex";
        }
    });
    canvas.addEventListener("wheel", (e) => {
        if (!st.image) return;
        e.preventDefault();
        e.stopPropagation();
        maybeSync(node, st);
        const v = st.slots[st.active];
        const factor = Math.exp(clamp(e.deltaY, -300, 300) * 0.0012);
        v.fov = clamp(round1(v.fov * factor), 5, 170);
        persistActive(node, st);
    }, { passive: false });

    // 初始状态（configure 后再同步一次，确保读到存档值）
    syncFromWidgets(node, st);
    setTimeout(() => {
        if (node.__p1_360) { syncFromWidgets(node, st); layoutViewer(node); }
    }, 0);
}

app.registerExtension({
    name: "p1.ref2v.panoViewer",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== NODE_NAME) return;

        const origCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = origCreated ? origCreated.apply(this, arguments) : undefined;
            try { setupViewer(this); } catch (e) { console.error("[P1_360Viewer] setup failed:", e); }
            return r;
        };

        const origConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const r = origConfigure ? origConfigure.apply(this, arguments) : undefined;
            const node = this;
            setTimeout(() => {
                if (!node.__p1_360) return;
                syncFromWidgets(node, node.__p1_360);
                layoutViewer(node);
            }, 0);
            return r;
        };

        const origExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (message) {
            const r = origExecuted ? origExecuted.apply(this, arguments) : undefined;
            const node = this;
            const st = node.__p1_360;
            if (!st) return r;
            try {
                const info = (message && message.p1_360_pano && message.p1_360_pano[0])
                    || (message && message.output && message.output.p1_360_pano && message.output.p1_360_pano[0]);
                if (info && info.filename) {
                    const url = api.apiURL("/view?filename=" + encodeURIComponent(info.filename)
                        + "&type=" + encodeURIComponent(info.type || "temp")
                        + "&subfolder=" + encodeURIComponent(info.subfolder || "")
                        + "&p1_360t=" + Date.now());
                    if (url !== st.imageUrl) {
                        st.imageUrl = url;
                        const img = new Image();
                        img.decoding = "async";
                        img.onload = () => {
                            if (node.__p1_360 === st && st.imageUrl === url) {
                                try { uploadPreview(st, img); } catch (e) { console.warn("[P1_360Viewer] upload:", e); }
                            }
                        };
                        img.onerror = () => {
                            if (node.__p1_360 === st && st.imageUrl === url) {
                                st.empty.textContent = "360 预览图加载失败（重新运行一次）";
                                st.empty.style.display = "flex";
                            }
                        };
                        img.src = url;
                    }
                }
                maybeSync(node, st);
                updateChrome(st);
            } catch (e) {
                console.warn("[P1_360Viewer] onExecuted:", e);
            }
            return r;
        };
    },
});
