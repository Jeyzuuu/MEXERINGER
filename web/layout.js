/* layout.js — tab bar for phones/portrait screens + keyboard driving for computers.
 * Works alongside app.js without changing it (reads its globals: currentMode, sendMotor).
 */
(() => {
  const grid = document.querySelector('.controller-grid');
  if (!grid) return;
  const $ = id => document.getElementById(id);

  /* ---------- tab bar (only visible in the compact layouts, see responsive.css) ---------- */
  const TABS = [['drive', 'DRIVE'], ['arm', 'ARM'], ['camera', 'CAMERA'], ['mode', 'MODE']];
  const nav = document.createElement('nav');
  nav.className = 'tabbar';
  nav.setAttribute('aria-label', 'Panels');
  nav.innerHTML = TABS.map(([id, label]) =>
    `<button type="button" class="tab" data-tab="${id}">${label}</button>`).join('');
  grid.insertBefore(nav, grid.firstChild);

  const mqSplit = window.matchMedia('(orientation: landscape) and (max-height: 520px)');
  let tab = 'drive';
  try { tab = sessionStorage.getItem('mex.tab') || 'drive'; } catch (_) {}

  function applyTab(next, userAction) {
    // phone landscape keeps DRIVE on screen permanently, so its tab bar has no DRIVE tab
    if (mqSplit.matches && next === 'drive') next = 'arm';
    tab = next;
    document.body.dataset.tab = next;
    nav.querySelectorAll('.tab').forEach(b => {
      const on = b.dataset.tab === next;
      b.classList.toggle('active', on);
      b.setAttribute('aria-pressed', on ? 'true' : 'false');
    });
    try { sessionStorage.setItem('mex.tab', next); } catch (_) {}
    // if a control that was being held just got hidden, let go of it safely
    if (userAction) window.dispatchEvent(new Event('blur'));
  }

  nav.addEventListener('click', e => {
    const b = e.target.closest('.tab');
    if (b) applyTab(b.dataset.tab, true);
  });
  (mqSplit.addEventListener ? mqSplit.addEventListener.bind(mqSplit, 'change') : mqSplit.addListener.bind(mqSplit))(() => applyTab(tab, false));
  applyTab(tab, false);


  /* ---------- full screen ---------- */
  const rootEl = document.documentElement;
  const reqFs = rootEl.requestFullscreen || rootEl.webkitRequestFullscreen;
  const exitFs = document.exitFullscreen || document.webkitExitFullscreen;
  const inFs = () => !!(document.fullscreenElement || document.webkitFullscreenElement);
  const installed = window.matchMedia('(display-mode: fullscreen)').matches ||
                    window.matchMedia('(display-mode: standalone)').matches ||
                    window.navigator.standalone === true;
  const say = m => (typeof toast === 'function' ? toast(m) : window.alert(m));

  let wakeLock = null;
  async function keepAwake() {
    try {
      if ('wakeLock' in navigator && !wakeLock) {
        wakeLock = await navigator.wakeLock.request('screen');
        wakeLock.addEventListener('release', () => { wakeLock = null; });
      }
    } catch (_) { /* needs https or localhost; fine to skip */ }
  }
  function letSleep() { if (wakeLock) { wakeLock.release().catch(() => {}); wakeLock = null; } }
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'visible' && (inFs() || installed)) keepAwake();
  });
  if (installed) document.addEventListener('pointerdown', keepAwake, { once: true });

  const fsBtn = document.createElement('button');
  fsBtn.type = 'button';
  fsBtn.id = 'fsButton';
  fsBtn.className = 'mini-button';
  const strip = document.querySelector('.connection-strip');
  if (strip && !installed) strip.appendChild(fsBtn);

  function paintFs() {
    const on = inFs();
    fsBtn.textContent = on ? '✕' : '⛶';
    fsBtn.title = on ? 'Exit full screen (F)' : 'Full screen (F)';
    fsBtn.setAttribute('aria-label', fsBtn.title);
    document.body.classList.toggle('is-fullscreen', on);
    if (on) keepAwake(); else letSleep();
  }

  async function toggleFs() {
    if (!reqFs) {
      say('This browser cannot go full screen. On iPhone: Share → Add to Home Screen.');
      return;
    }
    try {
      if (inFs()) exitFs.call(document);
      else await reqFs.call(rootEl, { navigationUI: 'hide' });
    } catch (err) {
      say('Full screen was blocked: ' + (err && err.message ? err.message : 'try again'));
    }
  }
  fsBtn.addEventListener('click', toggleFs);
  document.addEventListener('fullscreenchange', paintFs);
  document.addEventListener('webkitfullscreenchange', paintFs);
  paintFs();

  /* ---------- keyboard driving (computers) ---------- */
  const hint = document.createElement('div');
  hint.className = 'kbd-hint';
  hint.innerHTML = 'Keyboard: <b>W A S D</b> or <b>arrow keys</b> to drive · <b>Space</b> = STOP · <b>F</b> = full screen';
  const driveBay = document.querySelector('.drive-bay');
  if (driveBay) driveBay.appendChild(hint);

  const MAP = {
    KeyW: 'fwd', ArrowUp: 'fwd', KeyS: 'back', ArrowDown: 'back',
    KeyA: 'left', ArrowLeft: 'left', KeyD: 'right', ArrowRight: 'right'
  };
  const down = new Set();
  let timer = null;
  const clampM = v => Math.max(-255, Math.min(255, v));

  function moveThumb(f, t) {
    const pad = $('drivePad'), thumb = $('driveThumb');
    if (!pad || !thumb) return;
    const m = pad.getBoundingClientRect().width * 0.34;
    const k = f && t ? 0.707 : 1;
    thumb.style.transform = `translate(calc(-50% + ${t * m * k}px), calc(-50% + ${-f * m * k}px))`;
  }

  function sendKeys() {
    const f = (down.has('fwd') ? 1 : 0) - (down.has('back') ? 1 : 0);
    const t = (down.has('right') ? 1 : 0) - (down.has('left') ? 1 : 0);
    const sp = Number($('speedRange').value);
    if (typeof sendMotor === 'function') sendMotor(clampM(f * sp + t * sp), clampM(f * sp - t * sp));
    moveThumb(f, t);
  }

  function stopKeys() {
    down.clear();
    clearInterval(timer);
    timer = null;
    moveThumb(0, 0);
    if (typeof sendMotor === 'function') sendMotor(0, 0);
  }

  const isTextInput = e => {
    const el = e.target;
    if (!el || !el.closest) return false;
    if (el.closest('textarea, [contenteditable="true"]')) return true;
    const inp = el.closest('input');
    if (!inp) return false;
    const t = (inp.type || 'text').toLowerCase();
    // Only block driving keys when typing into actual text/URL/number boxes—NOT range sliders!
    return ['text', 'url', 'search', 'email', 'password', 'number'].includes(t);
  };

  function dropControlFocus(el) {
    if (!el || typeof el.blur !== 'function') return;
    if (el.matches && el.matches('textarea, [contenteditable="true"]')) return;
    if (el.tagName === 'INPUT') {
      const t = (el.type || 'text').toLowerCase();
      if (['text', 'url', 'search', 'email', 'password', 'number'].includes(t)) return;
    }
    el.blur();
  }

// Automatically release focus from buttons and sliders right after interaction
  // (Do NOT blur <select> on pointerup, or its dropdown menu closes immediately!)
  document.addEventListener('pointerup', e => {
    const ctrl = e.target && e.target.closest && e.target.closest('button, input[type="range"]');
    if (ctrl) setTimeout(() => dropControlFocus(ctrl), 0);
  }, true);

  document.addEventListener('change', e => {
    const ctrl = e.target && e.target.closest && e.target.closest('input[type="range"], select');
    if (ctrl) dropControlFocus(ctrl);
  }, true);

  window.addEventListener('keydown', e => {
    if (isTextInput(e) || e.ctrlKey || e.metaKey || e.altKey) return;

    if (e.code === 'Space' || e.code === 'Escape') {
      e.preventDefault();
      dropControlFocus(document.activeElement);
      if (down.size) stopKeys();
      const stop = $('stopButton');
      if (stop && !e.repeat) stop.click();
      return;
    }

    if (e.code === 'KeyF' && !e.repeat) {
      e.preventDefault();
      dropControlFocus(document.activeElement);
      toggleFs();
      return;
    }

    const k = MAP[e.code];
    if (!k) return;
    if (typeof currentMode !== 'undefined' && currentMode === 'auto') return;

    e.preventDefault();
    dropControlFocus(document.activeElement);

    if (e.repeat) return;
    down.add(k);
    sendKeys();
    if (!timer) timer = setInterval(sendKeys, 120);   // keep the motors alive while held
  }, { capture: true });

  window.addEventListener('keyup', e => {
    if (e.code === 'Space') { e.preventDefault(); return; }
    const k = MAP[e.code];
    if (!k || !down.has(k)) return;
    down.delete(k);
    if (down.size) sendKeys(); else stopKeys();
  }, { capture: true });

  window.addEventListener('blur', () => { if (down.size) stopKeys(); });
})();