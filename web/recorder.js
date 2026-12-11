/* recorder.js — "teach by demonstration" controls in the Semi panel.
 * RECORD saves everything you do (driving, arm) plus what the robot senses
 * (camera + ultrasonic) 10x a second. After each grab, tap GRAB WORKED or
 * GRAB MISSED so only good grabs are learned from. Then run
 * learn_from_recordings.py to turn the runs into auto-mode settings.
 */
(() => {
  const panel = document.getElementById('semiPanel');
  if (!panel) return;
  const say = m => (typeof toast === 'function' ? toast(m) : alert(m));

  const box = document.createElement('div');
  box.className = 'rec-box';
  box.innerHTML = `
    <style>
      .rec-box { margin-top: 12px; padding: 10px; border: 1px solid rgba(128,138,150,.4); border-radius: 10px; }
      .rec-box .rec-head { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
      .rec-box .rec-head strong { letter-spacing: .06em; font-size: 12px; }
      .rec-box .rec-dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%;
                          background: #66707c; margin-right: 6px; vertical-align: middle; }
      .rec-box[data-active="1"] .rec-dot { background: #e5484d; animation: recblink 1s infinite; }
      @keyframes recblink { 50% { opacity: .25; } }
      .rec-box small { display: block; opacity: .75; margin: 6px 0 8px; font-size: 11px; }
      .rec-box .rec-row { display: flex; gap: 6px; flex-wrap: wrap; }
      .rec-box .rec-row[hidden] { display: none; }
      .rec-box .rec-row button { flex: 1 1 45%; }
      /* Simple view: one compact row under PICK UP (SEMI and MANUAL only) */
      .simple-view .rec-box { margin-top: 6px; padding: 6px 8px; }
      .simple-view .rec-box small { display: none; }
      .simple-view .rec-box .rec-head strong { font-size: 11px; }
      .simple-view .rec-box .rec-head span { font-size: 11px; }
      .simple-view .rec-box .rec-row { margin-top: 6px; flex-wrap: nowrap; }
      .simple-view .rec-box .rec-row button { flex: 1 1 0; min-height: 36px; padding: 4px 6px;
                                               font-size: 11px; white-space: nowrap; }
      .simple-view[data-mode="auto"] .rec-box { display: none; }
    </style>
    <div class="rec-head">
      <strong><span class="rec-dot"></span>TEACH AUTO MODE</strong>
      <span id="recInfo">not recording</span>
    </div>
    <small>Record yourself doing pickups and drop-offs. After every grab, mark whether it worked.</small>
    <div class="rec-row" id="recIdle">
      <button type="button" class="workflow-start" id="recStart">● RECORD</button>
    </div>
    <div class="rec-row" id="recLive" hidden>
      <button type="button" class="mini-button" id="recOk">✓ WORKED</button>
      <button type="button" class="mini-button" id="recMiss">✗ MISSED</button>
      <button type="button" class="workflow-start" id="recSave">■ SAVE</button>
      <button type="button" class="mini-button" id="recDiscard">DISCARD</button>
    </div>`;
  panel.appendChild(box);

  // Simple view hides the full dashboard (and this panel): move the box into
  // the simple layout, under PICK UP, and back again when it's switched off.
  const home = document.createComment('recorder home');
  panel.insertBefore(home, box);
  function place() {
    const simple = document.body.classList.contains('simple-ui');
    const slot = document.getElementById('simplePickSlot');
    if (simple && slot) {
      if (box.previousSibling !== slot) slot.parentNode.insertBefore(box, slot.nextSibling);
    } else if (box.previousSibling !== home) {
      home.parentNode.insertBefore(box, home.nextSibling);
    }
  }
  new MutationObserver(place).observe(document.body, { attributes: true, attributeFilter: ['class'] });
  place();

  const $ = id => document.getElementById(id);

  async function call(path, body) {
    const r = await fetch(path, body === undefined ? {} : {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body)
    });
    const d = await r.json().catch(() => ({}));
    if (!r.ok || d.ok === false) throw new Error(d.error || `Request failed (${r.status})`);
    return d;
  }

  function show(d) {
    box.dataset.active = d.active ? '1' : '0';
    $('recIdle').hidden = !!d.active;
    $('recLive').hidden = !d.active;
    $('recInfo').textContent = d.active
      ? `${Math.floor(d.seconds / 60)}:${String(Math.floor(d.seconds % 60)).padStart(2, '0')} · ${d.commands} cmds · ${d.marks} marked`
      : `${d.saved_runs} saved run${d.saved_runs === 1 ? '' : 's'}`;
  }

  async function refresh() {
    if (!box.offsetParent) return;            // not on screen right now
    try { show(await call('/api/record/status')); } catch (_) { /* server busy: try again */ }
  }

  $('recStart').addEventListener('click', async () => {
    try { show(await call('/api/record/start', {})); say('Recording. Drive and pick up as you normally would.'); }
    catch (e) { say(e.message); }
  });
  $('recOk').addEventListener('click', async () => {
    try { show(await call('/api/record/mark', { ok: true })); say('Marked: grab worked.'); }
    catch (e) { say(e.message); }
  });
  $('recMiss').addEventListener('click', async () => {
    try { show(await call('/api/record/mark', { ok: false })); say('Marked: grab missed.'); }
    catch (e) { say(e.message); }
  });
  $('recSave').addEventListener('click', async () => {
    try { const d = await call('/api/record/stop', { keep: true }); show(d); say(`Run saved (${d.saved_runs} total).`); }
    catch (e) { say(e.message); }
  });
  $('recDiscard').addEventListener('click', async () => {
    if (!confirm('Throw this recording away?')) return;
    try { show(await call('/api/record/stop', { keep: false })); say('Recording discarded.'); }
    catch (e) { say(e.message); }
  });

  setInterval(refresh, 1000);
  refresh();
})();
