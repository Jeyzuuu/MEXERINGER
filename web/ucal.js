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
        <p class="ucal-gate-help">Put the ball exactly where the gripper grabs it best, then press
          <b>USE CURRENT READING</b> (or type the distance) and <b>SAVE</b>. The robot reports
          READY TO PICK UP only inside this window, and won't drive forward closer than it.</p>
        <div class="ucal-gate-row">
          <label>DISTANCE
            <input type="number" id="ucalGateTarget" min="1" max="40" step="0.1" inputmode="decimal" placeholder="cm">
          </label>
          <label>± TOLERANCE
            <input type="number" id="ucalGateTol" min="0.1" max="5" step="0.1" inputmode="decimal" placeholder="cm">
          </label>
        </div>
        <div class="ucal-gate-row">
          <button type="button" class="mini-button" id="ucalGateUse">USE CURRENT READING</button>
          <button type="button" class="workflow-start" id="ucalGateSave">SAVE PICKUP DISTANCE</button>
        </div>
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
  let gateFilled = false;
  let lastCorrected = null;

  // Keep the dashboard texts ("3.7 CM") in step with the stored window
  function updateGateLabels(g) {
    if (!g) return;
    const t = Number(g.target_cm).toFixed(1);
    const lo = (g.target_cm - g.tolerance_cm).toFixed(1);
    const hi = (g.target_cm + g.tolerance_cm).toFixed(1);
    const banner = document.querySelector('#semiDistanceBanner > span');
    if (banner) banner.textContent = `ULTRASONIC GATE (${t} CM)`;
    const step = document.querySelector('[data-pose-step="idle"] small');
    if (step) step.textContent = `Align target ball in camera view and brake at ${t} cm.`;
    pill.title = `Ready to pick up between ${lo} and ${hi} cm. Tap to calibrate the sensor.`;
    window.mexPickupGate = g;
  }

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
    const g = d.pickup_gate;
    if (g) {
      updateGateLabels(g);
      $('ucalGateNow').textContent =
        `Now: ready between ${(g.target_cm - g.tolerance_cm).toFixed(1)} and ${(g.target_cm + g.tolerance_cm).toFixed(1)} cm`;
      if (!gateFilled) {
        $('ucalGateTarget').value = Number(g.target_cm).toFixed(1);
        $('ucalGateTol').value = Number(g.tolerance_cm).toFixed(1);
        gateFilled = true;
      }
    } else {
      $('ucalGateNow').textContent = d.connected ? 'Reading from Arduino...' : 'Arduino not connected.';
    }

    $('ucalApply').disabled = pts.length < 2 || busy;
    $('ucalRecord').disabled = busy;
  }

  async function refresh() {
    try { render(await call('/api/ultrasonic/cal')); } catch (_) {}
  }

  function open() {
    gateFilled = false;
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

  $('ucalGateUse').addEventListener('click', () => {
    if (lastCorrected === null) { say('No reading right now: is the ball in front of the sensor?'); return; }
    $('ucalGateTarget').value = lastCorrected.toFixed(1);
  });

  $('ucalGateSave').addEventListener('click', async () => {
    const t = parseFloat($('ucalGateTarget').value);
    const tol = parseFloat($('ucalGateTol').value);
    if (!(t >= 1 && t <= 40)) { say('Pickup distance must be between 1 and 40 cm.'); return; }
    if (!(tol >= 0.1 && tol <= 5)) { say('Tolerance must be between 0.1 and 5 cm.'); return; }
    try {
      const d = await call('/api/ultrasonic/gate', { target_cm: t, tolerance_cm: tol });
      gateFilled = false;
      render(d);
      say(`Ready to pick up between ${(t - tol).toFixed(1)} and ${(t + tol).toFixed(1)} cm (saved on the Arduino).`);
    } catch (err) {
      say(err.message);
    }
  });

  document.addEventListener('keydown', e => { if (e.key === 'Escape' && !modal.hidden) close(); });

  // Load the stored window once so the dashboard labels are right from the start
  setTimeout(() => {
    call('/api/ultrasonic/cal').then(d => updateGateLabels(d.pickup_gate)).catch(() => {});
  }, 1500);
})();
