/* arm-visual.js  (v3.4 — Locked Camera POV + Smooth Pose Interpolation)
 *
 * - Camera zoom & pan are locked to the HOME reference envelope (only orbit drag moves the POV).
 * - Joint & gripper angles smoothly interpolate across frames when switching poses.
 */
(() => {
  const panel = document.getElementById('manualArmPanel');
  if (!panel || panel.querySelector('.av3')) return;

  /* ---------- CONFIG: edit to match the real robot ---------- */
  const LIMITS = { 1: [0, 180], 2: [45, 135], 3: [0, 180], 4: [45, 135] };
  const GRIP_CLOSED = 45;     // servo angle with jaws closed
  const GRIP_OPEN = 135;      // servo angle with jaws fully open (swap if reversed)
  const BASE_SIGN = -1;       // set to -1 if the base turns the opposite way

  const SHOULDER_STRAIGHT = 45, SHOULDER_PERP = 135;
  const ELBOW_STRAIGHT = 90,    ELBOW_PERP = 180;

  const H0 = 36;      // shoulder pivot height above the chassis plate
  const L1 = 58;      // shoulder pivot -> elbow pivot
  const L2 = 32;      // elbow pivot -> gripper mounting wall
  const RING = 64;    // radius of the base-rotation arc on the floor
  /* ---------------------------------------------------------- */

  // Target angles (commanded/polled) vs. rendered angles (smoothly interpolated)
  const state = { 1: 90, 2: 45, 3: 0, 4: 90 };
  const renderState = { 1: 90, 2: 45, 3: 0, 4: 90 };

  let dragging = false;
  let localTs = 0;
  let unit = 'pct';           // gripper readout: 'pct' or 'deg'
  let armView = '3d';         // '3d' or 'sliders'
  try { armView = sessionStorage.getItem('mex.armView') || '3d'; } catch (_) {}

  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const rad = d => d * Math.PI / 180;
  const deg = r => r * 180 / Math.PI;
  const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const mul = (a, k) => [a[0] * k, a[1] * k, a[2] * k];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const wrap180 = d => ((d + 540) % 360) - 180;

  /* ---------- styles (Red / Black / White Mechatronics Theme) ---------- */
  const style = document.createElement('style');
  style.textContent = `
  .av3{flex:1;min-height:0;display:flex;flex-direction:column;gap:8px;margin-top:8px}

  /* Mode Switcher Bar */
  .av3-modebar{display:grid;grid-template-columns:1fr 1fr;gap:5px;flex:none}
  .av3-modebtn{height:28px;border:1px solid #2e2e38;background:#19191f;color:#8e8e98;border-radius:8px;
    font-size:9px;font-weight:900;letter-spacing:.11em;transition:.15s}
  .av3-modebtn.on{background:#e6192e;border-color:#ff2e43;color:#ffffff;box-shadow:0 2px 10px rgba(230,25,46,.35)}

  /* 3D Mode Containers */
  .av3-3d-wrap{flex:1;min-height:0;display:flex;flex-direction:column;gap:8px}
  .av3[data-view="sliders"] .av3-3d-wrap{display:none}
  .av3-view{flex:1;min-height:90px;position:relative;overflow:hidden;border:1px solid #2e2e38;border-radius:12px;
    background:radial-gradient(ellipse at 50% 85%,#1b1b22 0,#0a0a0d 72%)}
  .av3-view canvas{position:absolute;inset:0;width:100%;height:100%;display:block;touch-action:none;user-select:none;-webkit-user-select:none}
  .av3-reset{position:absolute;right:6px;top:6px;width:26px;height:26px;padding:0;border-radius:7px;
    border:1px solid #444450;background:#25252e;color:#ffffff;font-size:14px;line-height:1}
  .av3-reset:active{background:#e6192e;border-color:#ffffff}
  .av3-grip{background:#19191f;border:1px solid #2e2e38;border-radius:12px;padding:8px;display:flex;flex-direction:column;gap:6px}
  .av3-gtop{display:flex;align-items:center;gap:8px}
  .av3-label{font-size:9px;font-weight:900;letter-spacing:.14em;color:#8e8e98;margin-right:auto}
  .av3-unit{display:flex;border:1px solid #2e2e38;border-radius:7px;overflow:hidden}
  .av3-unit button{border:0;background:#111115;color:#8e8e98;padding:4px 10px;font-size:10px;font-weight:900}
  .av3-unit button.on{background:#e6192e;color:#ffffff}
  .av3-num{width:64px;height:26px;background:#0a0a0d;border:1px solid #2e2e38;border-radius:7px;color:#ffffff;
    font-size:12px;font-weight:900;text-align:center;font-variant-numeric:tabular-nums}
  .av3-gmain{display:flex;align-items:center;gap:7px}
  .av3-gmain button{width:34px;height:30px;flex:none;border-radius:8px;border:1px solid #444450;background:#25252e;
    color:#ffffff;font-size:18px;line-height:1;padding:0}
  .av3-gmain button:active,.av3-presets button:active{background:#e6192e;border-color:#ffffff}
  .av3-gmain input[type=range]{flex:1;min-width:0;margin:0;accent-color:#ff2e43;height:26px}
  .av3-presets{display:grid;grid-template-columns:repeat(5,1fr);gap:4px}
  .av3-presets button{height:24px;border-radius:7px;border:1px solid #2e2e38;background:#111115;color:#b4b4be;
    font-size:8px;font-weight:900;letter-spacing:.05em;padding:0}
  .av3-presets button:hover{border-color:#e6192e;color:#ffffff}

  /* Slider Mode Containers */
  .av3-sliders-wrap{flex:1;min-height:0;display:none;flex-direction:column;gap:8px}
  .av3[data-view="sliders"] .av3-sliders-wrap{display:flex}

  .av3-scard{background:#19191f;border:1px solid #2e2e38;border-radius:12px;padding:9px 11px;
    display:flex;flex-direction:column;gap:6px}
  .av3-shead{display:flex;align-items:center;justify-content:space-between;gap:6px}
  .av3-shead span{font-size:9px;font-weight:900;letter-spacing:.12em;color:#8e8e98}
  .av3-shead b{font-size:12px;font-weight:900;color:#ffffff;font-variant-numeric:tabular-nums}
  .av3-scard.grip-card .av3-shead b{color:#ff2e43}

  .av3-hrow{display:flex;align-items:center;gap:8px}
  .av3-hrow input[type=range]{flex:1;min-width:0;margin:0;height:26px;accent-color:#ffffff;cursor:pointer}
  .av3-scard.grip-card .av3-hrow input[type=range]{accent-color:#ff2e43}
  .av3-sbound{font-size:8px;font-weight:800;color:#6e6e7a;font-variant-numeric:tabular-nums}

  .av3-vmid{flex:1;min-height:110px;display:grid;grid-template-columns:1fr 1fr;gap:8px}
  .av3-vcard{background:#19191f;border:1px solid #2e2e38;border-radius:12px;padding:9px 8px;
    display:flex;flex-direction:column;align-items:center;justify-content:space-between;min-height:0}
  .av3-vtitle{font-size:9px;font-weight:900;letter-spacing:.12em;color:#8e8e98;text-align:center}
  .av3-vval{font-size:13px;font-weight:900;color:#ffffff;font-variant-numeric:tabular-nums}

  /* Cross-browser Vertical Range Slider */
  .av3-vtrack{flex:1;min-height:60px;width:100%;display:grid;place-items:center;position:relative;overflow:hidden}
  .av3-vrange{
    writing-mode:vertical-lr;
    direction:rtl;
    -webkit-appearance:slider-vertical;
    appearance:auto;
    width:28px;
    height:100%;
    min-height:56px;
    margin:0;
    accent-color:#ff2e43;
    cursor:pointer;
  }

/* Read-only 3D playback in Semi-Auto & Auto modes */
  #manualArmPanel.readonly-3d{flex:1 1 275px;min-height:260px;height:275px;margin-bottom:8px}
  #manualArmPanel.readonly-3d > :not(.av3),
  #manualArmPanel.readonly-3d .av3-modebar,
  #manualArmPanel.readonly-3d .av3-grip,
  #manualArmPanel.readonly-3d .av3-sliders-wrap{display:none !important}
  #manualArmPanel.readonly-3d .av3{margin-top:0;height:100%}
  #manualArmPanel.readonly-3d .av3-3d-wrap{display:flex !important;height:100%;min-height:250px}
  #manualArmPanel.readonly-3d .av3-view{height:100%;min-height:250px}

  @media (max-width:900px) and (orientation:landscape){
    .av3{gap:5px;margin-top:5px}
    .av3-modebtn{height:24px;font-size:8px}
    .av3-3d-wrap,.av3-sliders-wrap{gap:5px}
    .av3-grip,.av3-scard{padding:6px 8px;gap:4px}
    .av3-gmain button{height:26px}
    .av3-presets button{height:21px}
    .av3-num{height:24px}
    .av3-vcard{padding:6px}
    .av3-vmid{min-height:80px;gap:6px}
    #manualArmPanel.readonly-3d{flex:1 1 210px;min-height:195px;height:210px}
    #manualArmPanel.readonly-3d .av3-3d-wrap,
    #manualArmPanel.readonly-3d .av3-view{min-height:190px}
  }`;
  document.head.appendChild(style);

  /* ---------- DOM ---------- */
  const root = document.createElement('div');
  root.className = 'av3';
  root.dataset.view = armView;
  root.innerHTML = `
    <div class="av3-modebar" role="group" aria-label="Arm control mode">
      <button type="button" class="av3-modebtn ${armView === '3d' ? 'on' : ''}" data-armview="3d">3D POSE</button>
      <button type="button" class="av3-modebtn ${armView === 'sliders' ? 'on' : ''}" data-armview="sliders">SLIDERS</button>
    </div>

    <!-- VIEW 1: 3D DRAG-TO-POSE -->
    <div class="av3-3d-wrap">
      <div class="av3-view">
        <canvas id="av3Canvas"></canvas>
        <button type="button" class="av3-reset" id="av3Reset" title="Reset view">⟲</button>
      </div>
      <div class="av3-grip">
        <div class="av3-gtop">
          <span class="av3-label">GRIPPER</span>
          <div class="av3-unit">
            <button type="button" data-unit="pct" class="on">%</button>
            <button type="button" data-unit="deg">°</button>
          </div>
          <input class="av3-num" id="av3Num" type="number" inputmode="numeric" step="1">
        </div>
        <div class="av3-gmain">
          <button type="button" id="av3Minus">−</button>
          <input type="range" id="av3Slider" step="1">
          <button type="button" id="av3Plus">+</button>
        </div>
        <div class="av3-presets">
          <button type="button" data-p="0">0%</button>
          <button type="button" data-p="25">25%</button>
          <button type="button" data-p="50">50%</button>
          <button type="button" data-p="75">75%</button>
          <button type="button" data-p="100">100%</button>
        </div>
      </div>
    </div>

    <!-- VIEW 2: 4-AXIS SLIDERS (Top: Gripper | Middle: Shoulder & Elbow | Bottom: Base) -->
    <div class="av3-sliders-wrap">
      <div class="av3-scard grip-card">
        <div class="av3-shead">
          <span>04 · GRIPPER</span>
          <b id="av3SVal4">90° (50%)</b>
        </div>
        <div class="av3-hrow">
          <span class="av3-sbound">${LIMITS[4][0]}°</span>
          <input type="range" id="av3SAxis4" min="${LIMITS[4][0]}" max="${LIMITS[4][1]}" value="90" step="1">
          <span class="av3-sbound">${LIMITS[4][1]}°</span>
        </div>
      </div>

      <div class="av3-vmid">
        <div class="av3-vcard">
          <span class="av3-vtitle">02 · SHOULDER</span>
          <div class="av3-vtrack">
            <input type="range" class="av3-vrange" id="av3SAxis2" min="${LIMITS[2][0]}" max="${LIMITS[2][1]}" value="90" step="1">
          </div>
          <b class="av3-vval" id="av3SVal2">90°</b>
        </div>

        <div class="av3-vcard">
          <span class="av3-vtitle">03 · ELBOW</span>
          <div class="av3-vtrack">
            <input type="range" class="av3-vrange" id="av3SAxis3" min="${LIMITS[3][0]}" max="${LIMITS[3][1]}" value="90" step="1">
          </div>
          <b class="av3-vval" id="av3SVal3">90°</b>
        </div>
      </div>

      <div class="av3-scard">
        <div class="av3-shead">
          <span>01 · BASE ROTATION</span>
          <b id="av3SVal1">90°</b>
        </div>
        <div class="av3-hrow">
          <span class="av3-sbound">${LIMITS[1][1]}°</span>
          <input type="range" id="av3SAxis1" min="${LIMITS[1][0]}" max="${LIMITS[1][1]}" value="90" step="1">
          <span class="av3-sbound">${LIMITS[1][0]}°</span>
        </div>
      </div>
    </div>`;
  panel.insertBefore(root, panel.firstChild);

  const isReadOnly = () => panel.classList.contains('readonly-3d');

  /* ---------- Mode Switching ---------- */
  function setArmView(next) {
    armView = next;
    root.dataset.view = next;
    root.querySelectorAll('.av3-modebtn').forEach(b =>
      b.classList.toggle('on', b.dataset.armview === next));
    try { sessionStorage.setItem('mex.armView', next); } catch (_) {}
    if (next === '3d' || isReadOnly()) resize();
    else syncSliders();
  }

  root.querySelectorAll('.av3-modebtn').forEach(b =>
    b.addEventListener('click', () => setArmView(b.dataset.armview)));

  const cv = root.querySelector('#av3Canvas');
  const ctx = cv.getContext('2d');
  const slider = root.querySelector('#av3Slider');
  const num = root.querySelector('#av3Num');
  slider.min = LIMITS[4][0];
  slider.max = LIMITS[4][1];

  const off = document.createElement('canvas');
  const octx = off.getContext('2d');
  let DPR = 1;

  /* ---------- camera (locked center & zoom so only the arm moves) ---------- */
  const cam = { yaw: -0.6, pitch: 0.4, D: 700, target: [0, 62, 0], px: 0, py: 0 };
  const CAM_DEFAULT = { yaw: -0.6, pitch: 0.4 };
  let VW = 300, VH = 200, F = 300;

  function lockCameraFrame() {
    cam.px = 0;
    cam.py = VH * 0.08;
    F = Math.min(VH * 2.95, VW * 2.05);
    chassisKey = '';
  }

  function proj(p) {
    const x = p[0] - cam.target[0], y = p[1] - cam.target[1], z = p[2] - cam.target[2];
    const cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw);
    const x1 = x * cy + z * sy, z1 = -x * sy + z * cy;
    const cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
    const y2 = y * cp - z1 * sp, z2 = y * sp + z1 * cp;
    const depth = cam.D - z2, s = F / depth;
    return { x: VW / 2 + cam.px + x1 * s, y: VH * 0.52 + cam.py - y2 * s, s, z: depth };
  }

  function camToWorld(c, addTarget) {
    const cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw);
    const cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
    const y1 = c[1] * cp + c[2] * sp, z1 = -c[1] * sp + c[2] * cp, x1 = c[0];
    const x = x1 * cy - z1 * sy, z = x1 * sy + z1 * cy;
    return addTarget
      ? [x + cam.target[0], y1 + cam.target[1], z + cam.target[2]]
      : [x, y1, z];
  }

  function rayAt(sx, sy) {
    return {
      o: camToWorld([0, 0, cam.D], true),
      d: camToWorld([(sx - VW / 2 - cam.px) / F, -(sy - VH * 0.52 - cam.py) / F, -1], false)
    };
  }

  function hitPlane(ray, p0, n) {
    const den = dot(n, ray.d);
    if (Math.abs(den) < 1e-6) return null;
    const t = dot(n, sub(p0, ray.o)) / den;
    if (t < 0) return null;
    return add(ray.o, mul(ray.d, t));
  }

  /* ---------- arm geometry (uses smooth renderState) ---------- */
  const gripFrac = () => clamp((renderState[4] - GRIP_CLOSED) / (GRIP_OPEN - GRIP_CLOSED), 0, 1);

  const shoulderBend = () => (renderState[2] - SHOULDER_STRAIGHT) / (SHOULDER_PERP - SHOULDER_STRAIGHT) * 90;
  const elbowBend = () => (renderState[3] - ELBOW_STRAIGHT) / (ELBOW_PERP - ELBOW_STRAIGHT) * 90;
  const shoulderServo = bend => SHOULDER_STRAIGHT + bend / 90 * (SHOULDER_PERP - SHOULDER_STRAIGHT);
  const elbowServo = bend => ELBOW_STRAIGHT + bend / 90 * (ELBOW_PERP - ELBOW_STRAIGHT);

  function pose() {
    const a = rad(BASE_SIGN * (renderState[1] - 90));
    const u = [Math.sin(a), 0, -Math.cos(a)];
    const w = [Math.cos(a), 0, Math.sin(a)];
    const dirAt = d => [u[0] * Math.sin(rad(d)), Math.cos(rad(d)), u[2] * Math.sin(rad(d))];
    const lean = shoulderBend();
    const abs = lean + elbowBend();
    const S = [0, H0, 0];
    const E = add(S, mul(dirAt(lean), L1));
    const W = add(E, mul(dirAt(abs), L2));
    return { u, w, S, E, W, lean, abs, dir: dirAt(abs), perp: dirAt(abs - 90) };
  }

  /* ---------- drawing ---------- */
  let activeHandle = null;

  const norm = v => { const n = Math.hypot(v[0], v[1], v[2]) || 1; return [v[0] / n, v[1] / n, v[2] / n]; };
  const LIGHT = norm([-0.35, 0.8, 0.5]);
  function shade(hex, k) {
    const n = parseInt(hex.slice(1), 16);
    const c = v => Math.round(clamp(v * k, 0, 255));
    return `rgb(${c((n >> 16) & 255)},${c((n >> 8) & 255)},${c(n & 255)})`;
  }

  const WHITE = '#f2f2f5', EDGE = '#b0b0ba', SERVO = '#1e1e24', SERVO_EDGE = '#0a0a0d';
  const SILVER = '#cacad2';

  let chassisKey = '';
  function drawChassis() {
    const key = [VW, VH, DPR, cam.yaw, cam.pitch, F, cam.px, cam.py].join('|');
    if (key === chassisKey) { ctx.drawImage(off, 0, 0, VW, VH); return; }
    chassisKey = key;
    const o = octx;
    o.setTransform(DPR, 0, 0, DPR, 0, 0);
    o.clearRect(0, 0, VW, VH);
    o.globalCompositeOperation = 'source-over';
    const X = 66, Z = 56;
    const path = (pts, fill, stroke) => {
      o.beginPath();
      pts.forEach((p, i) => { const q = proj(p); i ? o.lineTo(q.x, q.y) : o.moveTo(q.x, q.y); });
      o.closePath();
      o.fillStyle = fill; o.fill();
      if (stroke) { o.lineWidth = 1; o.strokeStyle = stroke; o.stroke(); }
    };
    path([[-X, -3, Z], [X, -3, Z], [X, 0, Z], [-X, 0, Z]], '#a8a8b2');
    path([[X, -3, -Z], [X, -3, Z], [X, 0, Z], [X, 0, -Z]], '#92929c');
    path([[-X, 0, -Z], [X, 0, -Z], [X, 0, Z], [-X, 0, Z]], '#e8e8ee', '#b8b8c2');
    o.globalCompositeOperation = 'destination-out';
    const R = 9, hr = 7.4, dx = Math.sqrt(3) * R, dz = 1.5 * R;
    for (let r = -8; r <= 8; r++) {
      for (let c = -8; c <= 8; c++) {
        const cx = c * dx + (r & 1 ? dx / 2 : 0), cz = r * dz;
        if (Math.abs(cx) > X - 10 || Math.abs(cz) > Z - 9 || Math.hypot(cx, cz) < 32) continue;
        const pts = [];
        for (let k = 0; k < 6; k++) {
          const t = rad(30 + k * 60);
          pts.push([cx + Math.cos(t) * hr, 0, cz + Math.sin(t) * hr]);
        }
        path(pts, '#000');
      }
    }
    o.globalCompositeOperation = 'destination-in';
    const c0 = proj([0, 0, 0]);
    const m = Math.min(VW, VH);
    const g = o.createRadialGradient(c0.x, c0.y, m * 0.22, c0.x, c0.y, m * 0.62);
    g.addColorStop(0, 'rgba(0,0,0,1)');
    g.addColorStop(1, 'rgba(0,0,0,0)');
    o.fillStyle = g;
    o.fillRect(0, 0, VW, VH);
    o.globalCompositeOperation = 'source-over';
    ctx.drawImage(off, 0, 0, VW, VH);
  }

  function draw() {
    if (armView !== '3d' && !isReadOnly()) return;
    const LT = document.documentElement.classList.contains('light-theme');
    ctx.clearRect(0, 0, VW, VH);
    const P = pose();
    const CP = camToWorld([0, 0, cam.D], true);

    drawChassis();

    const fan = [];
    for (let a = -90; a <= 90; a += 6) fan.push(floorPt(a, RING));
    ctx.beginPath();
    const c0 = proj([0, 0, 0]);
    ctx.moveTo(c0.x, c0.y);
    fan.forEach(p => { const q = proj(p); ctx.lineTo(q.x, q.y); });
    ctx.closePath();
    ctx.fillStyle = 'rgba(230,25,46,.10)';
    ctx.fill();
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 3]);
    ctx.strokeStyle = 'rgba(255,46,67,.6)';
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.font = '800 8px ui-sans-serif, system-ui, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    [-90, -45, 0, 45, 90].forEach(a => {
      ctx.strokeStyle = 'rgba(255,46,67,.65)';
      line3(floorPt(a, RING - 4), floorPt(a, RING + 4));
    });
    [-90, 0, 90].map(a => [a, (90 + BASE_SIGN * a) + '°']).forEach(([a, t]) => {
      const q = proj(floorPt(a, RING + 15));
      ctx.fillStyle = LT ? '#55555f' : '#a0a0aa';
      ctx.fillText(t, q.x, q.y);
    });

    const B = floorPt(BASE_SIGN * (renderState[1] - 90), RING);
    ctx.strokeStyle = LT ? 'rgba(20,20,20,.8)' : 'rgba(255,255,255,.85)';
    ctx.lineWidth = 2;
    line3([0, 0, 0], B);

    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    const sh = [P.S, P.E, P.W].map(p => proj([p[0], 0, p[2]]));
    ctx.strokeStyle = 'rgba(0,0,0,.35)';
    ctx.lineWidth = 7 * sh[0].s;
    ctx.beginPath();
    ctx.moveTo(sh[0].x, sh[0].y);
    ctx.lineTo(sh[1].x, sh[1].y);
    ctx.lineTo(sh[2].x, sh[2].y);
    ctx.stroke();

    const items = [];
    const facing = (n, p) => dot(n, sub(CP, p)) > 0;
    const lit = (hex, n) => shade(hex, 0.62 + 0.5 * Math.max(0, dot(n, LIGHT)));

    const poly = (pts, fill, stroke, bias) => {
      const q = pts.map(proj);
      items.push({
        z: q.reduce((t, p) => t + p.z, 0) / q.length - (bias || 0),
        fn() {
          ctx.beginPath();
          q.forEach((p, i) => i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y));
          ctx.closePath();
          ctx.fillStyle = fill; ctx.fill();
          if (stroke) { ctx.lineWidth = 0.8; ctx.strokeStyle = stroke; ctx.stroke(); }
        }
      });
    };

    const seg = (a, b, wd, fill, outline) => {
      const pa = proj(a), pb = proj(b);
      items.push({
        z: (pa.z + pb.z) / 2,
        fn() {
          const wpx = wd * (pa.s + pb.s) / 2;
          ctx.lineCap = 'round';
          if (outline) {
            ctx.strokeStyle = outline;
            ctx.lineWidth = wpx + 1.6;
            ctx.beginPath(); ctx.moveTo(pa.x, pa.y); ctx.lineTo(pb.x, pb.y); ctx.stroke();
          }
          ctx.strokeStyle = fill;
          ctx.lineWidth = wpx;
          ctx.beginPath(); ctx.moveTo(pa.x, pa.y); ctx.lineTo(pb.x, pb.y); ctx.stroke();
        }
      });
    };

    const dot3 = (p, r, fillC, strokeC) => {
      const q = proj(p);
      items.push({
        z: q.z - 0.5,
        fn() {
          ctx.beginPath();
          ctx.arc(q.x, q.y, Math.max(r * q.s, 1), 0, 7);
          ctx.fillStyle = fillC; ctx.fill();
          ctx.lineWidth = 0.8; ctx.strokeStyle = strokeC; ctx.stroke();
        }
      });
    };

    const box = (c, ax, half, color, edge) => {
      for (let i = 0; i < 3; i++) {
        for (const sg of [-1, 1]) {
          const n = mul(ax[i], sg);
          const fc = add(c, mul(n, half[i]));
          if (!facing(n, fc)) continue;
          const j = (i + 1) % 3, l = (i + 2) % 3;
          const a = mul(ax[j], half[j]), b = mul(ax[l], half[l]);
          poly([add(add(fc, a), b), sub(add(fc, a), b), sub(sub(fc, a), b), add(sub(fc, a), b)],
            lit(color, n), edge || EDGE);
        }
      }
    };

    const cyl = (c, ax, b1, b2, r, hh, color, hole) => {
      const N = 20;
      const rim = i => {
        const t = i * 2 * Math.PI / N;
        return add(mul(b1, Math.cos(t) * r), mul(b2, Math.sin(t) * r));
      };
      for (let i = 0; i < N; i++) {
        const r0 = rim(i), r1 = rim(i + 1);
        const nn = norm(add(r0, r1));
        const mid = add(c, mul(add(r0, r1), 0.5));
        if (!facing(nn, mid)) continue;
        poly([add(add(c, r0), mul(ax, hh)), add(add(c, r1), mul(ax, hh)),
              sub(add(c, r1), mul(ax, hh)), sub(add(c, r0), mul(ax, hh))], lit(color, nn), null);
      }
      [-1, 1].forEach(sg => {
        const n = mul(ax, sg), fc = add(c, mul(n, hh));
        if (!facing(n, fc)) return;
        const ring = [], hl = [];
        for (let i = 0; i < N; i++) ring.push(add(fc, rim(i)));
        poly(ring, lit(color, n), EDGE);
        if (hole) {
          for (let i = 0; i < N; i++) hl.push(add(add(fc, mul(n, 0.05)), mul(rim(i), hole)));
          poly(hl, '#1e1e24', null, 0.3);
        }
      });
    };

    const Xa = [1, 0, 0], Ya = [0, 1, 0], Za = [0, 0, 1];
    const u = P.u, w = P.w;
    const loc = (a, b, c) => add(add(mul(w, a), mul(u, b)), [0, c, 0]);

    box([0, 4, 0], [Xa, Ya, Za], [13, 4, 11], WHITE);
    box([0, 17, 0], [Xa, Ya, Za], [11.4, 9, 6.1], SERVO, SERVO_EDGE);
    cyl([0, 28, 0], Ya, Xa, Za, 22, 2, WHITE, 0);
    dot3(loc(0, 16, 30.2), 1.8, '#e6192e', '#1e1e24');

    [-1, 1].forEach(sd => {
      box(loc(sd * 10.5, 0, 36), [w, u, Ya], [1.2, 9, 6.5], WHITE);
      cyl(add(P.S, mul(w, sd * 12)), w, u, Ya, 6.5, 1.2, WHITE, 0.22);
    });
    box(loc(0, -11, 36), [w, u, Ya], [6.1, 11.4, 6], SERVO, SERVO_EDGE);

    [-1, 1].forEach(sd => {
      const o = mul(w, sd * 7.2);
      seg(add(P.S, o), add(P.E, o), 7, WHITE, EDGE);
      cyl(add(P.E, mul(w, sd * 12)), w, u, Ya, 6.5, 1.2, WHITE, 0.22);
    });
    const mid = add(P.S, mul(sub(P.E, P.S), 0.5));
    seg(sub(mid, mul(w, 7.2)), add(mid, mul(w, 7.2)), 3, WHITE, EDGE);

    const d0 = P.dir, up = P.perp;
    const fa = [w, d0, up];
    [-1, 1].forEach(sd => {
      box(add(add(add(P.E, mul(d0, 13)), mul(up, 9)), mul(w, sd * 10.5)), fa, [1.2, 19, 15], WHITE);
    });
    box(add(add(P.E, mul(d0, 12)), mul(up, 12)), fa, [6.1, 11.4, 6], SERVO, SERVO_EDGE);
    box(add(P.W, mul(up, 9)), fa, [15, 1.2, 15], WHITE);

    const G = (x, d, n) => add(add(add(P.W, mul(w, x)), mul(d0, 1.2 + d)), mul(up, n || 0));
    box(G(0, 19, 0), fa, [15, 19, 1.2], WHITE);
    box(G(0, 8, -5.5), fa, [5.8, 6, 5], '#d6182c', '#7a0b17');

    const phi = rad(90 - gripFrac() * 50);
    const GR = 7, PXo = 7, PA = 11, PB = 27, LK = 24, JO = 4, EXT = 18;
    [-1, 1].forEach(sd => {
      const ang = sd > 0 ? phi : Math.PI - phi;
      const gear = [], gearLow = [];
      for (let i = 0; i < 24; i++) {
        const t = ang + i * Math.PI / 12, r = i % 2 ? GR - 0.7 : GR + 0.8;
        gear.push(G(sd * PXo + Math.cos(t) * r, PA + Math.sin(t) * r, 3.6));
        gearLow.push(G(sd * PXo + Math.cos(t) * r, PA + Math.sin(t) * r, 1.6));
      }
      poly(gearLow, shade(WHITE, 0.78), EDGE);
      poly(gear, WHITE, EDGE);

      const vx = sd * LK * Math.cos(phi), vd = LK * Math.sin(phi);
      const pa = [sd * PXo, PA], pb = [sd * PXo, PB];
      const ea = [pa[0] + vx, pa[1] + vd], eb = [pb[0] + vx, pb[1] + vd];
      const jx = sd * (Math.abs(ea[0]) - JO);
      const tipD = eb[1] + EXT;
      seg(G(pa[0], pa[1], 4.8), G(ea[0], ea[1], 4.8), 3.4, WHITE, EDGE);
      seg(G(pb[0], pb[1], 4.8), G(eb[0], eb[1], 4.8), 3.4, WHITE, EDGE);
      seg(G(ea[0], ea[1], 4.8), G(jx, ea[1], 5.6), 3, WHITE, EDGE);
      seg(G(eb[0], eb[1], 4.8), G(jx, eb[1], 5.6), 3, WHITE, EDGE);
      seg(G(jx, ea[1], 5.6), G(jx, eb[1] + 2, 5.6), 3.4, WHITE, EDGE);
      seg(G(jx, eb[1] + 2, 5.6), G(jx, tipD, 5.6), 6, WHITE, EDGE);
      for (let k = 0; k < 6; k++) {
        const dd = eb[1] + 4.5 + k * 2.2;
        seg(G(jx - 2.6, dd, 6.2), G(jx + 2.6, dd, 6.2), 0.6, '#b0b0ba', null);
      }

      [pb, eb].forEach(p => seg(G(p[0], p[1], 1), G(p[0], p[1], -17), 1.5, SILVER, '#686874'));
      [pa, pb, ea, eb].forEach(p => dot3(G(p[0], p[1], 6.4), 1.8, SILVER, '#686874'));
    });

    items.sort((a, b) => b.z - a.z).forEach(i => i.fn());

    if (!isReadOnly()) {
      drawHandle(B, 'B');
      drawHandle(P.E, 'E');
      drawHandle(P.W, 'W');
    }

    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    const parts = [
      ['BASE', Math.round(renderState[1]) + '°'],
      ['SHOULDER', Math.round(renderState[2]) + '°'],
      ['ELBOW', Math.round(renderState[3]) + '°'],
      ['GRIP', Math.round(gripFrac() * 100) + '%']
    ];
    let tx = 8;
    parts.forEach(([k, v]) => {
      ctx.font = '800 7px ui-sans-serif, system-ui, sans-serif';
      ctx.fillStyle = LT ? '#55555f' : '#8e8e98';
      ctx.fillText(k, tx, 9);
      tx += ctx.measureText(k).width + 3;
      ctx.font = '900 9px ui-sans-serif, system-ui, sans-serif';
      ctx.fillStyle = '#ff2e43';
      ctx.fillText(v, tx, 9);
      tx += ctx.measureText(v).width + 9;
    });
    ctx.fillStyle = LT ? '#66666f' : '#70707c';
    ctx.textAlign = 'center';
    ctx.font = '700 7px ui-sans-serif, system-ui, sans-serif';
    ctx.fillText(
      isReadOnly() ? 'locked POV · live arm & gripper animation · drag to orbit' : 'drag the glowing joints · drag empty space to orbit',
      VW / 2,
      VH - 8
    );
  }

  function floorPt(a, r) {
    const t = rad(a);
    return [Math.sin(t) * r, 0, -Math.cos(t) * r];
  }

  function line3(a, b) {
    const pa = proj(a), pb = proj(b);
    ctx.beginPath(); ctx.moveTo(pa.x, pa.y); ctx.lineTo(pb.x, pb.y); ctx.stroke();
  }

  function drawHandle(p, id) {
    const q = proj(p);
    ctx.beginPath();
    ctx.arc(q.x, q.y, id === 'B' ? 8 : 11, 0, 7);
    ctx.fillStyle = activeHandle === id ? 'rgba(230,25,46,.50)' : 'rgba(230,25,46,.20)';
    ctx.fill();
    ctx.lineWidth = activeHandle === id ? 2.5 : 1.5;
    ctx.strokeStyle = activeHandle === id ? '#ffffff' : '#ff2e43';
    ctx.stroke();
  }

  /* ---------- continuous smooth animation loop ---------- */
  let animRunning = false;
  function tickAnimation() {
    let moving = false;
    // Instant response while user is actively dragging a 3D joint; smooth easing for pose switches
    const ease = dragging ? 1.0 : 0.16;

    for (const ax of [1, 2, 3, 4]) {
      const diff = state[ax] - renderState[ax];
      if (Math.abs(diff) > 0.12) {
        renderState[ax] += diff * ease;
        moving = true;
      } else {
        renderState[ax] = state[ax];
      }
    }

    draw();

    if (moving) {
      requestAnimationFrame(tickAnimation);
    } else {
      animRunning = false;
    }
  }

  function requestDraw() {
    if (armView !== '3d' && !isReadOnly()) return;
    if (!animRunning) {
      animRunning = true;
      requestAnimationFrame(tickAnimation);
    }
  }

  /* ---------- sending ---------- */
  const lastSent = {}, timers = {};
  function send(axis, force) {
    const a = Math.round(state[axis]);
    if (!force && lastSent[axis] === a) return;
    if (!force && timers[axis]) return;
    const fire = () => {
      timers[axis] = null;
      const v = Math.round(state[axis]);
      if (lastSent[axis] === v && !force) return;
      lastSent[axis] = v;
      document.dispatchEvent(new CustomEvent('arm:set', { detail: { axis, angle: v } }));
    };
    if (force) { clearTimeout(timers[axis]); fire(); }
    else timers[axis] = setTimeout(fire, 45);
  }

  function setAxis(axis, value, force) {
    state[axis] = Math.round(clamp(value, LIMITS[axis][0], LIMITS[axis][1]));
    localTs = Date.now();
    refresh();
    send(axis, !!force);
  }

  /* ---------- gripper & 4-axis slider controls ---------- */
  const angleToPct = a => Math.round(clamp((a - GRIP_CLOSED) / (GRIP_OPEN - GRIP_CLOSED), 0, 1) * 100);
  const pctToAngle = p => GRIP_CLOSED + clamp(p, 0, 100) / 100 * (GRIP_OPEN - GRIP_CLOSED);

  const toSliderVal = (ax, angle) =>
    ax !== 4 ? LIMITS[ax][0] + LIMITS[ax][1] - angle : angle;

  const fromSliderVal = (ax, val) =>
    ax !== 4 ? LIMITS[ax][0] + LIMITS[ax][1] - val : val;

  function syncGrip() {
    slider.value = state[4];
    if (document.activeElement !== num) {
      num.value = unit === 'pct' ? angleToPct(state[4]) : Math.round(state[4]);
    }
    num.min = unit === 'pct' ? 0 : LIMITS[4][0];
    num.max = unit === 'pct' ? 100 : LIMITS[4][1];
  }

  function syncSliders() {
    [1, 2, 3, 4].forEach(ax => {
      const inp = root.querySelector('#av3SAxis' + ax);
      const val = root.querySelector('#av3SVal' + ax);
      if (inp) inp.value = toSliderVal(ax, state[ax]);
      if (val) {
        val.textContent = ax === 4
          ? `${Math.round(state[4])}° (${angleToPct(state[4])}%)`
          : `${Math.round(state[ax])}°`;
      }
    });
  }

  [1, 2, 3, 4].forEach(ax => {
    const inp = root.querySelector('#av3SAxis' + ax);
    if (!inp) return;
    inp.addEventListener('input', () => setAxis(ax, fromSliderVal(ax, Number(inp.value))));
    inp.addEventListener('change', () => send(ax, true));
  });

  function refresh() {
    syncGrip();
    syncSliders();
    requestDraw();
  }

  root.querySelectorAll('[data-unit]').forEach(b => b.addEventListener('click', () => {
    unit = b.dataset.unit;
    root.querySelectorAll('[data-unit]').forEach(x => x.classList.toggle('on', x === b));
    num.blur();
    syncGrip();
  }));

  slider.addEventListener('input', () => setAxis(4, Number(slider.value)));
  slider.addEventListener('change', () => send(4, true));

  num.addEventListener('change', () => {
    const v = Number(num.value);
    if (isNaN(v)) { syncGrip(); return; }
    setAxis(4, unit === 'pct' ? pctToAngle(v) : v, true);
    num.blur();
  });
  num.addEventListener('keydown', e => { if (e.key === 'Enter') num.blur(); });

  const stepGrip = dir => {
    const cur = unit === 'pct' ? angleToPct(state[4]) : state[4];
    const next = cur + dir * 5;
    setAxis(4, unit === 'pct' ? pctToAngle(next) : next, true);
  };
  root.querySelector('#av3Minus').addEventListener('click', () => stepGrip(-1));
  root.querySelector('#av3Plus').addEventListener('click', () => stepGrip(1));

  root.querySelectorAll('[data-p]').forEach(b =>
    b.addEventListener('click', () => setAxis(4, pctToAngle(Number(b.dataset.p)), true)));

  root.querySelector('#av3Reset').addEventListener('click', () => {
    cam.yaw = CAM_DEFAULT.yaw;
    cam.pitch = CAM_DEFAULT.pitch;
    lockCameraFrame();
    requestDraw();
  });

  /* ---------- pointer interaction on the 3D view ---------- */
  let drag = null;

  const local = e => {
    const r = cv.getBoundingClientRect();
    return { x: e.clientX - r.left, y: e.clientY - r.top };
  };

  function handleTargets() {
    const P = pose();
    return [
      ['B', floorPt(BASE_SIGN * (renderState[1] - 90), RING)],
      ['E', P.E],
      ['W', P.W]
    ];
  }

  function hit(pt) {
    let best = null, bd = 24;
    handleTargets().forEach(([id, p]) => {
      const q = proj(p);
      const d = Math.hypot(q.x - pt.x, q.y - pt.y);
      if (d < bd) { bd = d; best = id; }
    });
    return best;
  }

  function moveHandle(id, pt) {
    const ray = rayAt(pt.x, pt.y);
    const P = pose();
    if (id === 'B') {
      const Q = hitPlane(ray, [0, 0, 0], [0, 1, 0]);
      if (!Q) return;
      const a = deg(Math.atan2(Q[0], -Q[2]));
      setAxis(1, 90 + BASE_SIGN * a);
    } else if (id === 'E') {
      const Q = hitPlane(ray, P.S, P.w);
      if (!Q) return;
      const v = sub(Q, P.S);
      const lean = deg(Math.atan2(dot(v, P.u), v[1]));
      setAxis(2, shoulderServo(lean));
    } else if (id === 'W') {
      const Q = hitPlane(ray, P.E, P.w);
      if (!Q) return;
      const v = sub(Q, P.E);
      const abs = deg(Math.atan2(dot(v, P.u), v[1]));
      const bend = wrap180(abs - P.lean);
      setAxis(3, elbowServo(bend));
    }
  }

  cv.addEventListener('pointerdown', e => {
    e.preventDefault();
    cv.setPointerCapture(e.pointerId);
    const pt = local(e);
    const h = isReadOnly() ? null : hit(pt);
    if (h) {
      drag = { type: h };
      activeHandle = h;
      dragging = true;
      moveHandle(h, pt);
    } else {
      drag = { type: 'orbit', x: e.clientX, y: e.clientY };
    }
    requestDraw();
  });

  cv.addEventListener('pointermove', e => {
    if (!drag) return;
    if (drag.type === 'orbit') {
      cam.yaw += (e.clientX - drag.x) * 0.01;
      cam.pitch = clamp(cam.pitch + (e.clientY - drag.y) * 0.008, 0.08, 1.2);
      drag.x = e.clientX; drag.y = e.clientY;
      requestDraw();
    } else {
      moveHandle(drag.type, local(e));
    }
  });

  const endDrag = () => {
    if (!drag) return;
    if (drag.type !== 'orbit') {
      const axis = { B: 1, E: 2, W: 3 }[drag.type];
      dragging = false;
      send(axis, true);
    }
    drag = null;
    activeHandle = null;
    requestDraw();
  };
  cv.addEventListener('pointerup', endDrag);
  cv.addEventListener('pointercancel', endDrag);

  /* ---------- sizing ---------- */
  function resize() {
    const r = cv.getBoundingClientRect();
    if (!r.width || !r.height) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    DPR = dpr;
    VW = r.width; VH = r.height;
    cv.width = Math.round(VW * dpr);
    cv.height = Math.round(VH * dpr);
    off.width = cv.width; off.height = cv.height;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    lockCameraFrame();
    draw();
  }
  new ResizeObserver(resize).observe(cv);

  /* ---------- sync from app.js's hidden outputs ---------- */
  function pull(n) {
    const el = document.getElementById('angle' + n);
    if (!el || dragging || Date.now() - localTs < 300) return;
    const v = parseFloat(el.textContent);
    if (!isNaN(v)) {
      state[n] = clamp(v, LIMITS[n][0], LIMITS[n][1]);
      lastSent[n] = Math.round(state[n]);
      refresh();
    }
  }
  [1, 2, 3, 4].forEach(n => {
    const el = document.getElementById('angle' + n);
    if (el) new MutationObserver(() => pull(n))
      .observe(el, { childList: true, characterData: true, subtree: true });
    pull(n);
  });

  // Repaint the canvas when the light/dark theme is switched (theme.js)
  window.addEventListener('themechange', () => requestDraw());

  syncGrip();
  syncSliders();
  resize();
  window.ArmVisual = { state, setAxis, refresh, cam, drawNow: requestDraw, setArmView };
})();