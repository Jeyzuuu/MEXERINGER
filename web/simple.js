/* simple.js — "SIMPLE VIEW" toggle in the top bar.
 *
 * Simple view hides the full dashboard. MANUAL | SEMI | AUTO tabs in the
 * top bar pick what it shows:
 *   SEMI   : FORWARD/BACKWARD (left), camera + PICK UP BALL, LEFT/RIGHT (right)
 *   MANUAL : the same drive buttons, camera + one-tap arm actions
 *            (REACH, GRAB, LIFT, RELEASE, HOME - from the saved poses)
 *   AUTO   : big "bird's-eye view" camera, progress, status, START/ABORT
 * STOP stays in the top bar. Toggling again restores the normal dashboard
 * (and the mode that was active before).
 *
 * Uses app.js globals: currentMode, sendMotor, releaseDrive, toast.
 * The camera frame and the PICK UP button are *moved* (not copied), so the
 * video stream and all existing button logic keep working unchanged.
 */
(() => {
  const $ = id => document.getElementById(id);
  const STORE_KEY = 'mexeringhoy_simple_ui';

  const strip = document.querySelector('.connection-strip');
  const grid = document.querySelector('.controller-grid');
  const camFrame = document.querySelector('.camera-frame');
  const pickBtn = $('semiStart');
  if (!strip || !grid || !camFrame || !pickBtn) return;

  /* ---------- toggle button (first thing in the top bar strip) ---------- */
  const toggle = document.createElement('button');
  toggle.type = 'button';
  toggle.id = 'simpleToggle';
  toggle.className = 'mini-button';
  strip.insertBefore(toggle, strip.firstChild);

  /* ---------- MANUAL | SEMI | AUTO tabs (top bar, simple view only) ---------- */
  const MODE_KEY = 'mexeringhoy_simple_mode';
  const modeTabs = document.createElement('div');
  modeTabs.id = 'simpleModes';
  modeTabs.className = 'simple-modes';
  modeTabs.setAttribute('role', 'group');
  modeTabs.setAttribute('aria-label', 'Control mode');
  modeTabs.innerHTML = ['manual', 'semi', 'auto'].map(m =>
    `<button type="button" data-m="${m}">${m === 'semi' ? 'SEMI' : m.toUpperCase()}</button>`).join('');
  strip.insertBefore(modeTabs, toggle);

  /* ---------- simple layout ---------- */
  const view = document.createElement('section');
  view.className = 'simple-view';
  view.id = 'simpleView';
  view.hidden = true;
  view.setAttribute('aria-label', 'Simple controls');
  view.innerHTML = `
    <div class="simple-pad simple-left">
      <button type="button" class="simple-btn" data-dir="fwd" aria-label="Forward">▲<small>FORWARD</small></button>
      <button type="button" class="simple-btn" data-dir="back" aria-label="Backward">▼<small>BACKWARD</small></button>
    </div>
    <div class="simple-center">
      <div class="simple-auto-head" id="simpleAutoHead">
        <span class="simple-live-dot"></span><b>BIRD'S-EYE VIEW</b>
        <span class="simple-auto-prog" id="simpleAutoProg">READY</span>
      </div>
      <div class="simple-cam" id="simpleCamSlot">
        <div class="simple-dist" id="simpleDist" data-state="offline" title="Ultrasonic distance">-- cm</div>
        <div class="simple-ready" id="simpleReady" hidden role="status" aria-live="polite">
          <span class="simple-ready-dot"></span>READY FOR PICKUP<small id="simpleReadyCm"></small>
        </div>
      </div>
      <div class="simple-auto-status" id="simpleAutoStatus">
        <div class="simple-auto-track"><i id="simpleAutoBar"></i></div>
        <p id="simpleAutoMsg" aria-live="polite">Frame the robot, balls and both zones, then tap Start.</p>
      </div>
      <div class="simple-pick" id="simplePickSlot"></div>
      <div class="simple-arm" id="simpleArm" role="group" aria-label="Arm actions">
        <button type="button" data-arm="reach" title="Lower the arm with the jaws open">▼<small>REACH</small></button>
        <button type="button" data-arm="grab" title="Close the jaws">✊<small>GRAB</small></button>
        <button type="button" data-arm="lift" title="Raise the arm, keep the jaws as they are">▲<small>LIFT</small></button>
        <button type="button" data-arm="release" title="Open the jaws">✋<small>RELEASE</small></button>
        <button type="button" data-arm="home" title="Saved HOME pose">⌂<small>HOME</small></button>
      </div>
      <button type="button" class="simple-auto-start" id="simpleAutoStart">START AUTOMATIC SORT</button>
    </div>
    <div class="simple-pad simple-right">
      <button type="button" class="simple-btn" data-dir="left" aria-label="Turn left">◀<small>LEFT</small></button>
      <button type="button" class="simple-btn" data-dir="right" aria-label="Turn right">▶<small>RIGHT</small></button>
    </div>`;
  grid.parentNode.insertBefore(view, grid.nextSibling);

  /* ---------- READY FOR PICKUP sign: shown only while the sensor says so ---------- */
  // app.js sets #distancePill[data-state] from the Arduino's status every
  // ~350 ms ("ready" only for READY_TO_PICKUP; stale data becomes "offline").
  const pill = $('distancePill');
  const readyEl = view.querySelector('#simpleReady');
  const distEl = view.querySelector('#simpleDist');
  function paintDist() {
    const state = pill ? (pill.dataset.state || 'offline') : 'offline';
    const cm = ($('distanceCmValue') || {}).textContent || '';
    const has = cm && cm !== '--.-';
    distEl.dataset.state = state;
    distEl.textContent = state === 'offline' ? 'US --'
      : state === 'close' ? `TOO CLOSE${has ? ` ${cm} cm` : ''}`
      : has ? `${cm} cm` : '-- cm';
  }
  function paintReady() {
    paintDist();
    const ready = !!pill && pill.dataset.state === 'ready';
    readyEl.hidden = !ready;
    if (ready) {
      const cm = ($('distanceCmValue') || {}).textContent || '';
      view.querySelector('#simpleReadyCm').textContent = cm && cm !== '--.-' ? `${cm} cm` : '';
    }
  }
  if (pill) {
    new MutationObserver(paintReady).observe(pill, { attributes: true, attributeFilter: ['data-state'] });
    const cmEl = $('distanceCmValue');
    if (cmEl) new MutationObserver(paintReady).observe(cmEl, { childList: true, characterData: true, subtree: true });
  }
  paintReady();

  // Markers remembering where the moved elements live in the full dashboard
  const camHome = document.createComment('camera-frame home');
  const pickHome = document.createComment('pick button home');

  /* ---------- PICK UP button label: no colour / slot number in simple view ---------- */
  // app.js keeps writing e.g. "PICK UP ORANGE BALL (#1)"; remember that text
  // (for the full view) and show a plain label while in simple view.
  let fullLabel = pickBtn.textContent;
  function plainLabel(text) {
    if (/^PICK UP\b/i.test(text)) return 'PICK UP BALL';
    if (/^PLACE\b/i.test(text)) return 'PLACE BALL';
    if (/^CONFIRM PICKUP ANYWAY/i.test(text)) return 'CONFIRM PICKUP ANYWAY';
    return text;   // e.g. "EXECUTING ARM SEQUENCE..."
  }
  function paintPickLabel() {
    const simple = document.body.classList.contains('simple-ui');
    const want = simple ? plainLabel(fullLabel) : fullLabel;
    if (pickBtn.textContent !== want) pickBtn.textContent = want;
  }
  new MutationObserver(() => {
    const now = pickBtn.textContent;
    const simple = document.body.classList.contains('simple-ui');
    if (!simple || now !== plainLabel(fullLabel)) fullLabel = now;   // a fresh text from app.js
    paintPickLabel();
  }).observe(pickBtn, { childList: true, characterData: true, subtree: true });

  /* ---------- hold-to-drive buttons (several can be held at once) ---------- */
  const held = new Map();   // pointerId -> direction
  let driveTimer = null;
  const clamp = v => Math.max(-255, Math.min(255, Math.round(v)));

  function directions() { return new Set(held.values()); }

  function sendHeld() {
    const d = directions();
    const f = (d.has('fwd') ? 1 : 0) - (d.has('back') ? 1 : 0);
    const t = (d.has('right') ? 1 : 0) - (d.has('left') ? 1 : 0);
    const sp = Number(($('speedRange') || {}).value || 170);
    if (typeof sendMotor === 'function') sendMotor(clamp(f * sp + t * sp), clamp(f * sp - t * sp));
  }

  function paintHeld() {
    const d = directions();
    view.querySelectorAll('.simple-btn').forEach(b => b.classList.toggle('held', d.has(b.dataset.dir)));
  }

  function release(pointerId) {
    if (!held.has(pointerId)) return;
    held.delete(pointerId);
    paintHeld();
    if (held.size) {
      sendHeld();
    } else {
      clearInterval(driveTimer);
      driveTimer = null;
      if (typeof sendMotor === 'function') sendMotor(0, 0);
    }
  }

  function releaseAll() {
    [...held.keys()].forEach(release);
  }

  view.querySelectorAll('.simple-btn').forEach(btn => {
    btn.addEventListener('pointerdown', e => {
      if (view.dataset.mode === 'auto' || (typeof currentMode !== 'undefined' && currentMode === 'auto')) {
        if (typeof toast === 'function') toast('Driving is disabled in Automatic mode.');
        return;
      }
      e.preventDefault();
      try { btn.setPointerCapture(e.pointerId); } catch (_) {}
      held.set(e.pointerId, btn.dataset.dir);
      paintHeld();
      sendHeld();
      if (!driveTimer) driveTimer = setInterval(sendHeld, 120);   // same keep-alive rate as the joystick
    });
    ['pointerup', 'pointercancel', 'lostpointercapture'].forEach(type =>
      btn.addEventListener(type, e => release(e.pointerId)));
    btn.addEventListener('contextmenu', e => e.preventDefault());
  });
  // Never leave the motors running if the page loses focus
  window.addEventListener('blur', releaseAll);
  document.addEventListener('visibilitychange', () => { if (document.hidden) releaseAll(); });

  /* ---------- simple-view modes ---------- */
  function autoRunning() {
    const b = $('autoStart');
    return !!b && /ABORT/i.test(b.textContent || '');
  }

  function paintModeTabs(m) {
    modeTabs.querySelectorAll('button').forEach(b => {
      const on = b.dataset.m === m;
      b.classList.toggle('active', on);
      b.setAttribute('aria-pressed', on ? 'true' : 'false');
    });
  }

  function setSimpleMode(m, remember = true) {
    if (!['manual', 'semi', 'auto'].includes(m)) m = 'semi';
    if (m !== 'auto' && autoRunning()) {
      if (typeof toast === 'function') toast('Abort the automatic sort first.');
      m = 'auto';
    }
    releaseAll();
    clickMode(m);
    view.dataset.mode = m;
    paintModeTabs(m);
    paintAuto();
    if (remember) {
      try { localStorage.setItem(MODE_KEY, m); } catch (_) {}
    }
  }

  modeTabs.addEventListener('click', e => {
    const b = e.target.closest('button[data-m]');
    if (b) setSimpleMode(b.dataset.m);
  });

  /* ---------- AUTO: bird's-eye view, mirrors the full Auto panel ---------- */
  const autoBtn = view.querySelector('#simpleAutoStart');
  autoBtn.addEventListener('click', () => {
    const real = $('autoStart');
    if (real) real.click();
    setTimeout(paintAuto, 150);
  });

  function paintAuto() {
    if (!document.body.classList.contains('simple-ui')) return;
    // keep the tabs in step if the mode changed some other way
    if (typeof currentMode !== 'undefined' && view.dataset.mode !== currentMode) {
      view.dataset.mode = currentMode;
      paintModeTabs(currentMode);
    }
    if (view.dataset.mode !== 'auto') return;
    const running = autoRunning();
    autoBtn.textContent = running ? 'ABORT AUTOMATIC SORT' : 'START AUTOMATIC SORT';
    autoBtn.classList.toggle('abort', running);
    const prog = ($('autoProgressLabel') || {}).textContent || 'READY';
    view.querySelector('#simpleAutoProg').textContent = prog;
    const bar = $('autoProgressBar');
    view.querySelector('#simpleAutoBar').style.width = bar ? (bar.style.width || '0%') : '0%';
    const msg = ($('autoStatus') || {}).textContent || '';
    const msgEl = view.querySelector('#simpleAutoMsg');
    if (msg.trim() && msgEl.textContent !== msg.trim()) msgEl.textContent = msg.trim();
    view.querySelector('#simpleAutoHead').classList.toggle('live', running);
  }
  setInterval(paintAuto, 300);

  /* ---------- MANUAL: one-tap arm actions using the saved poses ---------- */
  // REACH = saved "grasp_open" (arm down, jaws open), HOME = saved "home".
  // GRAB / RELEASE move only the gripper; LIFT moves only the arm joints,
  // to the saved "lift" pose, so a held ball stays held.
  let armBusy = false;
  const wait = ms => new Promise(r => setTimeout(r, ms));

  async function getPoses() {
    const data = await api('/api/poses');
    return data.poses;
  }

  function syncAngles(angles) {
    try {
      servoAngles = [...angles];
      if (typeof renderAngles === 'function') renderAngles();
      if (window.ArmVisual && typeof window.ArmVisual.drawNow === 'function') window.ArmVisual.drawNow();
    } catch (_) {}
  }

  async function moveAxes(pairs) {
    const angles = [...servoAngles];
    for (const [axis, angle] of pairs) {
      await api('/api/command', { command: `S,${axis},${Math.round(angle)}` });
      angles[axis - 1] = Math.round(angle);
      await wait(180);
    }
    syncAngles(angles);
  }

  async function armAction(kind) {
    if (armBusy) return;
    if (typeof connected !== 'undefined' && !connected) {
      if (typeof toast === 'function') toast('Connect the Arduino first.');
      return;
    }
    armBusy = true;
    view.querySelectorAll('#simpleArm button').forEach(b => b.classList.toggle('busy', b.dataset.arm === kind));
    try {
      if (kind === 'reach' || kind === 'home') {
        const res = await api('/api/poses/test', { pose: kind === 'reach' ? 'grasp_open' : 'home' });
        if (Array.isArray(res.angles)) syncAngles(res.angles);
      } else {
        const poses = await getPoses();
        if (kind === 'grab') await moveAxes([[4, poses.grasp_close[3]]]);
        if (kind === 'release') await moveAxes([[4, poses.grasp_open[3]]]);
        if (kind === 'lift') await moveAxes([[2, poses.lift[1]], [3, poses.lift[2]], [1, poses.lift[0]]]);
      }
    } catch (err) {
      if (typeof toast === 'function') toast(err.message);
    } finally {
      armBusy = false;
      view.querySelectorAll('#simpleArm button').forEach(b => b.classList.remove('busy'));
    }
  }

  view.querySelectorAll('#simpleArm button').forEach(b =>
    b.addEventListener('click', () => armAction(b.dataset.arm)));

  /* ---------- switching ---------- */
  let modeBefore = null;

  function clickMode(mode) {
    const b = document.querySelector(`.mode-option[data-mode="${mode}"]`);
    if (b && typeof currentMode !== 'undefined' && currentMode !== mode) b.click();
  }

  function setSimple(on, remember = true) {
    const isOn = document.body.classList.contains('simple-ui');
    if (on === isOn) { paintToggle(on); return; }

    releaseAll();
    if (typeof releaseDrive === 'function') releaseDrive();

    if (on) {
      camFrame.parentNode.insertBefore(camHome, camFrame);
      pickBtn.parentNode.insertBefore(pickHome, pickBtn);
      $('simpleCamSlot').appendChild(camFrame);
      $('simplePickSlot').appendChild(pickBtn);
      modeBefore = typeof currentMode !== 'undefined' ? currentMode : null;
      let m = 'semi';
      try { m = localStorage.getItem(MODE_KEY) || 'semi'; } catch (_) {}
      if (autoRunning()) m = 'auto';            // never hide a running sort
      setSimpleMode(m, false);
    } else {
      camHome.parentNode.insertBefore(camFrame, camHome);
      camHome.remove();
      pickHome.parentNode.insertBefore(pickBtn, pickHome);
      pickHome.remove();
      if (modeBefore && !autoRunning()) clickMode(modeBefore);
      modeBefore = null;
    }

    view.hidden = !on;
    grid.hidden = on;
    document.body.classList.toggle('simple-ui', on);
    paintPickLabel();
    paintToggle(on);
    if (remember) {
      try { localStorage.setItem(STORE_KEY, on ? '1' : '0'); } catch (_) {}
    }
  }

  function paintToggle(on) {
    toggle.textContent = on ? 'FULL VIEW' : 'SIMPLE VIEW';
    toggle.title = on ? 'Show the full controller dashboard' : 'Show only the basic drive buttons, camera and Pick Up';
    toggle.classList.toggle('active', on);
    toggle.setAttribute('aria-pressed', on ? 'true' : 'false');
  }

  toggle.addEventListener('click', () => setSimple(!document.body.classList.contains('simple-ui')));

  paintToggle(false);
  // ?simple=1 / ?simple=0 in the address forces a view (handy as a bookmark)
  const params = new URLSearchParams(location.search);
  const forced = params.get('simple');
  // ?mode=manual|semi|auto picks the simple-view mode (also a bookmark)
  if (['manual', 'semi', 'auto'].includes(params.get('mode'))) {
    try { localStorage.setItem(MODE_KEY, params.get('mode')); } catch (_) {}
  }
  let saved = null;
  try { saved = localStorage.getItem(STORE_KEY); } catch (_) {}
  if (forced === '1' || (forced === null && saved === '1')) setSimple(true, forced === null ? false : true);
})();
