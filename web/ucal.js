/* ucal.js — ultrasonic ruler calibration window.
 * Opened by tapping the distance reading (cm) on the dashboard.
 * Flow: put the ball at a ruler-measured distance -> RECORD (2.5 s) ->
 * repeat for several distances -> APPLY (fit is stored on the Arduino).
 */
(() => {
  const pill = document.getElementById('distancePill');
  if (!pill) return;
  const say = m => (typeof toast === 'function' ? toast(m) : alert(m));
  const SUGGESTED = [4, 5, 7, 10, 15, 20];
  const RANGES = [
    { key: 'close', label: 'CLOSE RANGE', hint: 'ball right at the gripper (default 4 cm)' },
    { key: 'long', label: 'LONG RANGE', hint: 'ball further out in front of the robot' },
  ];

  const modal = document.createElement('div');
  modal.className = 'ucal-backdrop';
  modal.hidden = true;
  modal.innerHTML = `
    <div class="ucal-card" role="dialog" aria-modal="true" aria-labelledby="ucalTitle">
      <div class="ucal-head">
        <div>
          <span class="eyebrow">ULTRASONIC SENSOR</span>
          <strong id="ucalTitle">RULER CALIBRATION</strong>
        </div>
        <button type="button" class="mini-button" id="ucalClose" aria-label="Close">✕</button>
      </div>

      <div class="ucal-live">
        <div><small>RAW</small><b id="ucalRaw">--.-</b><span>cm</span></div>
        <div><small>CORRECTED</small><b id="ucalCorr">--.-</b><span>cm</span></div>
        <div><small>STATUS</small><b id="ucalStatus" class="ucal-status">--</b></div>
      </div>

      <ol class="ucal-steps">
        <li>Keep the robot still. Put the ball straight in front of the sensor.</li>
        <li>Measure with a ruler from the <b>front of the sensor</b> to the <b>nearest point of the ball</b>.</li>
        <li>Type that distance and press <b>RECORD</b>. Do this for several distances (e.g. 4, 5, 7, 10, 15 cm).</li>
        <li>Press <b>APPLY</b>. The Arduino stores the correction, even after power-off.</li>
      </ol>

      <div class="ucal-record">
        <label>RULER DISTANCE
          <input type="number" id="ucalActual" min="1" max="100" step="0.1" inputmode="decimal" placeholder="cm">
        </label>
        <button type="button" class="workflow-start" id="ucalRecord">RECORD</button>
      </div>
      <div class="ucal-suggest" id="ucalSuggest"></div>

      <table class="ucal-table">
        <thead><tr><th>RULER</th><th>SENSOR</th><th>JUMPS</th><th>NO ECHO</th><th>AFTER FIX</th><th></th></tr></thead>
        <tbody id="ucalRows"><tr><td colspan="6" class="ucal-empty">No distances recorded yet.</td></tr></tbody>
      </table>
      <p class="ucal-note" id="ucalNote"></p>

      <div class="ucal-gate">
        <div class="ucal-gate-head">
          <strong>READY-TO-PICK-UP DISTANCE</strong>
          <small id="ucalGateNow"></small>
        </div>
        <p class="ucal-gate-help">Each pickup range has its own distance. Put the ball exactly where the
          gripper grabs it best in that range, then press <b>USE CURRENT READING</b> (or type the distance)
          and <b>SAVE</b>. The robot picks the range from the reading: ball in the close window → close-range
          grab, in the long window → long-range grab, anywhere else → not ready. The Arduino brakes at the
          <b>nearer</b> window and won't drive forward closer than it. Keep the two windows apart.</p>
        ${RANGES.map(r => `
        <div class="ucal-gate-range" data-range="${r.key}">
          <div class="ucal-gate-range-head">
            <b>${r.label}</b><small>${r.hint}</small>
            <span class="ucal-gate-active" hidden>BALL HERE</span>
          </div>
          <div class="ucal-gate-row">
            <label>DISTANCE
              <input type="number" data-field="target" min="1" max="40" step="0.1" inputmode="decimal" placeholder="cm">
            </label>
            <label>± TOLERANCE
              <input type="number" data-field="tol" min="0.1" max="5" step="0.1" inputmode="decimal" placeholder="cm">
            </label>
          </div>
          <div class="ucal-gate-row">
            <button type="button" class="mini-button" data-act="use">USE CURRENT READING</button>
            <button type="button" class="workflow-start" data-act="save">SAVE ${r.label} DISTANCE</button>
          </div>
        </div>`).join('')}
      </div>

      <div class="ucal-actions">
        <button type="button" class="mini-button" id="ucalClear">CLEAR POINTS</button>
        <button type="button" class="mini-button" id="ucalReset">REMOVE CORRECTION</button>
        <button type="button" class="workflow-start" id="ucalApply">APPLY</button>
      </div>
      <p class="ucal-current" id="ucalCurrent"></p>
    </div>`;
  document.body.appendChild(modal);
  const $ = id => document.getElementById(id);

  let timer = null;
  let busy = false;
  let gateFilled = {};
  let lastCorrected = null;

  // Keep the dashboard texts ("CLOSE 4.0 CM / LONG 6.3 CM") in step with the stored windows.
  // The robot picks the range itself: a ball in the close window -> close, long window -> long.
  function updateGateLabels(ranges) {
    const c = ranges && ranges.close;
    const l = ranges && ranges.long;
    if (!c || c.target_cm == null) return;
    const cm = r => (r && r.target_cm != null ? Number(r.target_cm).toFixed(1) : '?');
    const win = r => (r && r.target_cm != null
      ? `${(r.target_cm - r.tolerance_cm).toFixed(1)}-${(r.target_cm + r.tolerance_cm).toFixed(1)} cm` : 'not set');
    const banner = document.querySelector('#semiDistanceBanner > span');
    if (banner) banner.textContent = `ULTRASONIC · CLOSE ${cm(c)} / LONG ${cm(l)} CM`;
    const step = document.querySelector('[data-pose-step="idle"] small');
    if (step) step.textContent = `Align target ball in camera view. Drive in to ${cm(c)} cm (close range, ` +
      `robot brakes itself) or stop at ${cm(l)} cm (long range).`;
    document.querySelectorAll('.pickup-range-note').forEach(el => {
      el.textContent = `Chosen by the ultrasonic reading: CLOSE ${win(c)} · LONG ${win(l)}` +
        (c.grasp_estimated ? ' · close-range grip point not calibrated yet (estimated)' : '');
    });
    pill.title = `Ready to pick up at ${win(c)} (close) or ${win(l)} (long). Tap to calibrate the sensor.`;
    window.mexPickupGate = c;          // auto mode drives to the close-range grip point
    window.mexPickupRanges = ranges;
  }
  window.mexRefreshGate = () =>
    call('/api/ultrasonic/cal').then(d => { updateGateLabels(d.ranges); return d; }).catch(() => {});

  async function call(url, body) {
    const opts = body === undefined ? {} : {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body)
    };
    const r = await fetch(url, opts);
    const data = await r.json().catch(() => ({}));
    if (!r.ok || data.ok === false) {
      const err = new Error(data.error || `Request failed (${r.status})`);
      err.data = data;
      throw err;
    }
    return data;
  }

  const fmt = v => (v === null || v === undefined || v >= 400 ? '--.-' : Number(v).toFixed(1));

  function render(d) {
    $('ucalRaw').textContent = fmt(d.raw_cm);
    $('ucalCorr').textContent = fmt(d.distance_cm);
    const st = $('ucalStatus');
    st.textContent = (d.status || '--').replaceAll('_', ' ');
    st.dataset.state = d.status || '';

    const pts = d.points || [];
    const fit = d.preview_fit;
    const rows = $('ucalRows');
    if (!pts.length) {
      rows.innerHTML = '<tr><td colspan="6" class="ucal-empty">No distances recorded yet.</td></tr>';
    } else {
      rows.innerHTML = pts.map((p, i) => {
        const err = fit && fit.errors_cm ? fit.errors_cm[i] : null;
        const bad = p.spread > 1.0 || p.missing > 0.2;
        return `<tr class="${bad ? 'ucal-bad' : ''}">
          <td>${p.actual.toFixed(1)} cm</td>
          <td>${p.raw.toFixed(1)} cm</td>
          <td>±${(p.spread / 2).toFixed(1)}</td>
          <td>${Math.round(p.missing * 100)}%</td>
          <td>${err === null ? '' : (err >= 0 ? '+' : '') + err.toFixed(1) + ' cm'}</td>
          <td><button type="button" class="ucal-del" data-actual="${p.actual}" aria-label="Delete">✕</button></td>
        </tr>`;
      }).join('');
    }

    const notes = [];
    if (!d.connected) notes.push('Arduino not connected.');
    else if (!d.firmware_supports_raw) notes.push('Waiting for raw readings: upload the new firmware, then reconnect.');
    if (pts.some(p => p.spread > 1.0 || p.missing > 0.2)) {
      notes.push('Red rows: the reading jumps or often gets no echo at that distance. The sensor can\'t measure the ball reliably there.');
    }
    if (fit && pts.length >= 2) {
      notes.push(`Correction: actual = raw × ${fit.scale} ${fit.offset >= 0 ? '+' : '−'} ${Math.abs(fit.offset)} cm, worst error after fix ${fit.max_error_cm} cm.`);
    }
    $('ucalNote').textContent = notes.join(' ');

    const cal = d.arduino_cal;
    $('ucalCurrent').textContent = cal
      ? (cal.scale === 1 && cal.offset === 0
          ? 'Arduino: no correction stored.'
          : `Arduino uses: actual = raw × ${cal.scale} ${cal.offset >= 0 ? '+' : '−'} ${Math.abs(cal.offset)} cm.`)
      : '';

    const done = new Set(pts.map(p => p.actual));
    $('ucalSuggest').innerHTML = SUGGESTED.map(v =>
      `<button type="button" class="ucal-chip${done.has(v) ? ' done' : ''}" data-v="${v}">${v} cm</button>`).join('');

    lastCorrected = (typeof d.distance_cm === 'number' && d.distance_cm < 400) ? d.distance_cm : null;
    const ranges = d.ranges || {};
    updateGateLabels(ranges);
    const ag = d.arduino_gate;
    const detected = d.detected_range;
    const here = detected ? `Ball in ${detected.toUpperCase()} range` : 'Ball in no range';
    if (!d.connected) {
      $('ucalGateNow').textContent = 'Arduino not connected.';
    } else if (ag) {
      $('ucalGateNow').textContent = `${here} · Arduino brakes at ` +
        `${(ag.target_cm - ag.tolerance_cm).toFixed(1)}-${(ag.target_cm + ag.tolerance_cm).toFixed(1)} cm`;
    } else {
      $('ucalGateNow').textContent = `${here} · reading from Arduino...`;
    }
    modal.querySelectorAll('.ucal-gate-range').forEach(box => {
      const key = box.dataset.range;
      const r = ranges[key];
      box.classList.toggle('active', key === detected);
      box.querySelector('.ucal-gate-active').hidden = key !== detected;
      if (r && r.target_cm != null && !gateFilled[key]) {
        box.querySelector('[data-field="target"]').value = Number(r.target_cm).toFixed(1);
        box.querySelector('[data-field="tol"]').value = Number(r.tolerance_cm).toFixed(1);
        gateFilled[key] = true;
      }
    });

    $('ucalApply').disabled = pts.length < 2 || busy;
    $('ucalRecord').disabled = busy;
  }

  async function refresh() {
    try { render(await call('/api/ultrasonic/cal')); } catch (_) {}
  }

  function open() {
    gateFilled = {};
    modal.hidden = false;
    refresh();
    clearInterval(timer);
    timer = setInterval(refresh, 500);
  }
  function close() {
    modal.hidden = true;
    clearInterval(timer);
    timer = null;
  }

  pill.classList.add('ucal-open');
  pill.title = 'Tap to calibrate the ultrasonic sensor with a ruler';
  pill.setAttribute('role', 'button');
  pill.tabIndex = 0;
  pill.addEventListener('click', open);
  pill.addEventListener('keydown', e => { if (e.key === 'Enter') open(); });
  $('ucalClose').addEventListener('click', close);
  modal.addEventListener('click', e => { if (e.target === modal) close(); });

  $('ucalSuggest').addEventListener('click', e => {
    const b = e.target.closest('.ucal-chip');
    if (b) { $('ucalActual').value = b.dataset.v; $('ucalActual').focus(); }
  });

  $('ucalRecord').addEventListener('click', async () => {
    const v = parseFloat($('ucalActual').value);
    if (!(v >= 1 && v <= 100)) { say('Type the ruler distance in cm first.'); return; }
    busy = true;
    const btn = $('ucalRecord');
    btn.disabled = true;
    btn.textContent = 'MEASURING... KEEP STILL';
    try {
      const d = await call('/api/ultrasonic/cal/sample', { actual_cm: v });
      const p = d.point;
      say(`${v} cm recorded: sensor read ${p.raw.toFixed(1)} cm`);
      $('ucalActual').value = '';
      busy = false;
      render(d);
    } catch (err) {
      busy = false;
      say(err.message);
      refresh();
    } finally {
      btn.textContent = 'RECORD';
      btn.disabled = false;
    }
  });

  $('ucalRows').addEventListener('click', async e => {
    const b = e.target.closest('.ucal-del');
    if (!b) return;
    try { render(await call('/api/ultrasonic/cal/delete', { actual_cm: parseFloat(b.dataset.actual) })); }
    catch (err) { say(err.message); }
  });

  $('ucalClear').addEventListener('click', async () => {
    if (!confirm('Delete all recorded distances?')) return;
    try { render(await call('/api/ultrasonic/cal/clear', {})); } catch (err) { say(err.message); }
  });

  $('ucalReset').addEventListener('click', async () => {
    if (!confirm('Remove the correction stored on the Arduino (use raw readings again)?')) return;
    try { render(await call('/api/ultrasonic/cal/reset', {})); say('Correction removed.'); }
    catch (err) { say(err.message); }
  });

  $('ucalApply').addEventListener('click', async () => {
    try {
      const d = await call('/api/ultrasonic/cal/apply', {});
      render(d);
      say(`Calibration saved on the Arduino (worst error ${d.fit.max_error_cm} cm).`);
    } catch (err) {
      say(err.message);
    }
  });

  modal.querySelectorAll('.ucal-gate-range').forEach(box => {
    const key = box.dataset.range;
    const label = RANGES.find(r => r.key === key).label;
    const target = box.querySelector('[data-field="target"]');
    const tolIn = box.querySelector('[data-field="tol"]');
    box.querySelector('[data-act="use"]').addEventListener('click', () => {
      if (lastCorrected === null) { say('No reading right now: is the ball in front of the sensor?'); return; }
      target.value = lastCorrected.toFixed(1);
    });
    box.querySelector('[data-act="save"]').addEventListener('click', async () => {
      const t = parseFloat(target.value);
      const tol = parseFloat(tolIn.value);
      if (!(t >= 1 && t <= 40)) { say('Pickup distance must be between 1 and 40 cm.'); return; }
      if (!(tol >= 0.1 && tol <= 5)) { say('Tolerance must be between 0.1 and 5 cm.'); return; }
      try {
        const d = await call('/api/ultrasonic/gate', { profile: key, target_cm: t, tolerance_cm: tol });
        delete gateFilled[key];
        render(d);
        const where = !d.connected ? 'saved; the Arduino gets it when it connects'
          : d.brake_profile === key ? 'saved; the Arduino brakes here' : 'saved';
        say(`${label}: ready between ${(t - tol).toFixed(1)} and ${(t + tol).toFixed(1)} cm (${where}).`);
      } catch (err) {
        if (err.data && err.data.ranges) render(err.data);
        say(err.message);
      }
    });
  });

  document.addEventListener('keydown', e => { if (e.key === 'Escape' && !modal.hidden) close(); });

  // Load the stored window once so the dashboard labels are right from the start
  setTimeout(() => window.mexRefreshGate(), 1500);
})();
