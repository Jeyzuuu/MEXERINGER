/* linemode.js - camera placement (phone on robot / bird's eye), arena outline
 * toggle and green-line readout. Settings are saved by the server. */
(() => {
  const mode = document.getElementById('camMode');
  const arena = document.getElementById('optArena');
  const line = document.getElementById('optLine');
  const out = document.getElementById('lineReadout');
  if (!mode) return;

  const post = body => fetch('/api/vision/mode', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  }).then(r => r.json()).catch(() => null);

  function apply(d) {
    if (!d || !d.ok) return;
    if (document.activeElement !== mode) mode.value = d.camera_mode;
    arena.checked = d.arena_lines;
    line.checked = d.line_detect;
    const l = d.line;
    out.textContent = !d.line_detect ? 'line: off'
      : l ? `line: ${l.offset >= 0 ? '+' : ''}${l.offset.toFixed(2)}  ${l.angle_deg}\u00b0`
          : 'line: not seen';
  }

  mode.addEventListener('change', () => post({ camera_mode: mode.value }).then(apply));
  arena.addEventListener('change', () => post({ arena_lines: arena.checked }).then(apply));
  line.addEventListener('change', () => post({ line_detect: line.checked }).then(apply));

  const poll = () => fetch('/api/vision/mode').then(r => r.json()).then(apply).catch(() => {});
  poll();
  setInterval(poll, 700);
})();
