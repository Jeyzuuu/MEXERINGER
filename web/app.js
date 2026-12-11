const $ = (id) => document.getElementById(id);

let connected = false;
let cameraRunning = false;
let cameraRotation = 0;
let toastTimer = 0;
let drivePointer = null;
let driveTimer = null;
let driveVector = { x: 0, y: 0 };
let motorBusy = false;
let pendingMotor = null;
let servoAngles = [90, 45, 0, 90];
let servoStep = 10;
let telemetryTimer = null;

const SERVO_LIMITS = [
  [0, 180],
  [45, 135],
  [0, 180],
  [45, 135]
];

let jogTimers = new Map();
let currentPlan = ["orange", "white", "orange", "white"];
let currentSlot = 1;
let currentMode = "manual";
let currentPreset = "alternating";
let selectedSlot = null;
let semiPollTimer = null;
let autoPollTimer = null;
let latestUltrasonicMap = null;
let liveUltrasonicDist = null;
let liveUltrasonicStatus = "OFFLINE";

/* GENERAL HELPERS */

function toast(message) {
  const el = $("toast");
  el.textContent = message;
  el.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(
    () => el.classList.remove("show"),
    2300
  );
}

async function api(path, body) {
  const response = await fetch(path, {
    method: body === undefined ? "GET" : "POST",
    headers: body === undefined
      ? {}
      : { "Content-Type": "application/json" },
    body: body === undefined
      ? undefined
      : JSON.stringify(body)
  });

  const data = await response.json().catch(() => ({}));

  if (!response.ok || data.ok === false) {
    throw new Error(
      data.error || `Request failed (${response.status})`
    );
  }

  return data;
}

function updateSpeedometer(telemetry) {
  const mpsEl = $("speedMpsValue");
  const rpmEl = $("speedRpmValue");
  const distEl = $("distanceCmValue");
  const statusEl = $("pickupStatusText");
  const pillEl = $("distancePill");
  const semiBanner = $("semiDistanceBanner");
  const semiCm = $("semiDistanceCm");
  const semiLabel = $("semiDistanceLabel");

  if (!connected || !telemetry) {
    liveUltrasonicDist = null;
    liveUltrasonicStatus = "OFFLINE";
    if (typeof drawUltrasonicRadar === "function") drawUltrasonicRadar();

    if (mpsEl) mpsEl.textContent = "0.0";
    if (rpmEl) rpmEl.textContent = "0";
    if (distEl) distEl.textContent = "--.-";
    if (statusEl) statusEl.textContent = "OFFLINE";
    if (pillEl) pillEl.dataset.state = "offline";
    if (semiBanner) semiBanner.dataset.state = "offline";
    if (semiCm) semiCm.textContent = "--.- cm";
    if (semiLabel) semiLabel.textContent = "OFFLINE";
    return;
  }

  if (mpsEl && rpmEl) {
    const cmps = Number(telemetry.mps ?? 0) * 100;
    const rpm = Number(telemetry.avg_rpm ?? telemetry.rpm ?? 0);
    mpsEl.textContent = cmps.toFixed(1);
    rpmEl.textContent = `${Math.round(rpm)}`;
  }

  const dist = telemetry.distance_cm;
  const rawStatus = String(telemetry.pickup_status || "NO_SIGNAL").toUpperCase();

  const statusMap = {
    READY_TO_PICKUP: { text: "RIGHT TO PICK UP", state: "ready" },
    TOO_CLOSE:       { text: "TOO CLOSE",        state: "close" },
    APPROACHING:     { text: "APPROACHING",      state: "approaching" },
    NO_SIGNAL:       { text: "NO SIGNAL",        state: "offline" },
    OFFLINE:         { text: "OFFLINE",          state: "offline" }
  };

  const info = { ...(statusMap[rawStatus] || { text: rawStatus, state: "approaching" }) };
  const distText = (typeof dist === "number" && dist < 400) ? dist.toFixed(1) : "--.-";

  liveUltrasonicDist = (typeof dist === "number" && dist > 0 && dist < 400) ? dist : null;
  liveUltrasonicStatus = rawStatus;
  if (typeof drawUltrasonicRadar === "function") drawUltrasonicRadar();

  const range = telemetry.pickup_range;      // "close" / "long" when READY
  const rangeText = range === "long" ? "LONG RANGE" : range === "close" ? "CLOSE RANGE" : "";
  if (rawStatus === "READY_TO_PICKUP" && rangeText) info.text = `READY · ${rangeText}`;
  document.querySelectorAll(".pickup-range-now").forEach(el => {
    el.dataset.range = range || "";
    el.textContent = rangeText || (info.state === "offline" ? "--" : "NOT IN RANGE");
  });

  if (distEl) distEl.textContent = distText;
  if (statusEl) statusEl.textContent = info.text;
  if (pillEl) pillEl.dataset.state = info.state;

  if (semiBanner) semiBanner.dataset.state = info.state;
  if (semiCm) semiCm.textContent = `${distText} cm`;
  if (semiLabel) semiLabel.textContent = info.text;
}

async function pollTelemetry() {
  if (!connected) {
    updateSpeedometer(null);
    return;
  }

  try {
    const data = await api("/api/status");
    if (data.telemetry) {
      updateSpeedometer(data.telemetry);
    }

    updatePiTemp(data.pi);
  } catch (_) {
    // Ignore transient polling errors
  }
}

function setConnection(ok, port) {
  connected = ok;

  $("controllerStat").textContent =
    ok ? "Online" : "Offline";

  $("controllerDot").classList.toggle("online", ok);

  $("connectButton").textContent =
    ok ? "DISCONNECT" : "CONNECT";

  $("portSelect").disabled = ok;

  if (ok) {
    if (!telemetryTimer) {
      telemetryTimer = setInterval(pollTelemetry, 350);
    }
    pollTelemetry();
  } else {
    clearInterval(telemetryTimer);
    telemetryTimer = null;
    updateSpeedometer(null);
  }
}

function setRotationLabel(rotation) {
  cameraRotation = Number(rotation) || 0;
  const btn = $("rotateCameraBtn");
  if (btn) {
    btn.textContent = `ROTATE (${cameraRotation}°)`;
  }
}

function syncCameraInputVisibility() {
  const urlInput = $("cameraUrl");
  if (!urlInput) return;
  const isUrlMode = $("cameraIndex").value === "url";
  urlInput.style.display = isUrlMode ? "inline-block" : "none";
}

function setCamera(ok, source) {
  cameraRunning = ok;

  $("cameraState").classList.toggle("online", ok);

  $("cameraState").innerHTML =
    `<i></i> ${ok ? "LIVE" : "STANDBY"}`;

  $("cameraPlaceholder").style.display =
    ok ? "none" : "flex";

  $("cameraFeed").classList.toggle("visible", ok);

  const srcText = String(source ?? "url");
  if (srcText.startsWith("http://") || srcText.startsWith("https://") || srcText.startsWith("rtsp://")) {
    $("cameraIndex").value = "url";
    if ($("cameraUrl")) {
      $("cameraUrl").value = srcText;
      localStorage.setItem("mexeringhoy_phone_url", srcText);
    }
  } else {
    $("cameraIndex").value = srcText;
  }

  syncCameraInputVisibility();

  $("startCamera").disabled = ok;
  $("stopCamera").disabled = !ok;

  if (ok) {
    showBothCameraStreams();
  } else {
    $("cameraFeed").removeAttribute("src");
  }
}

/* Raspberry Pi CPU temperature (built-in sensor, no extra hardware) */
function updatePiTemp(pi) {
  const el = $("piTemp");
  if (!el) return;
  if (!pi || pi.temp_c == null) {
    el.textContent = "PI --.-°C";
    el.dataset.state = "unknown";
    return;
  }
  const t = pi.temp_c;
  let state = t >= 75 ? "hot" : t >= 65 ? "warm" : "ok";
  const notes = [];
  if (pi.undervoltage_now) { notes.push("LOW VOLTAGE now"); state = "hot"; }
  else if (pi.undervoltage_since_boot) notes.push("low voltage happened since boot");
  if (pi.throttled_now || pi.temp_limit_now) { notes.push("CPU SLOWED DOWN now"); state = "hot"; }
  else if (pi.throttled_since_boot) notes.push("CPU was slowed down since boot");
  el.textContent = `PI ${t.toFixed(1)}°C${pi.undervoltage_now ? " ⚡" : ""}`;
  el.dataset.state = state;
  el.title = "Raspberry Pi CPU temperature" +
    "\nOK below 65°C, warm 65-75°C, hot above 75°C (the Pi slows itself at 80°C)" +
    (notes.length ? "\n" + notes.join("\n") : "");
}

async function refreshStatus() {
  try {
    const data = await api("/api/status");

    setConnection(
      data.serial.connected,
      data.serial.port
    );

    if (data.telemetry) {
      updateSpeedometer(data.telemetry);
    }

    const select = $("portSelect");

    if (data.available_ports) {
      const detectedPorts = data.available_ports.map(p => p.device);
      const preferred =
        select.value ||
        data.serial.port ||
        (detectedPorts.includes("/dev/ttyUSB0") ? "/dev/ttyUSB0" : detectedPorts[0]) ||
        "/dev/ttyUSB0";

      const ports = [
        ...new Set([
          preferred,
          ...detectedPorts
        ])
      ];

      select.innerHTML = ports.map(port =>
        `<option value="${port}">${port}</option>`
      ).join("");

      select.value = preferred;
    }

    if (data.camera && typeof data.camera.rotation === "number") {
      setRotationLabel(data.camera.rotation);
    }

    if (data.camera.running !== cameraRunning) {
      setCamera(data.camera.running, data.camera.index);
    }

    if (Array.isArray(data.plan) && data.plan.length === 4) {
      currentPlan = [...data.plan];
      if (typeof data.current_slot === "number") {
        currentSlot = data.current_slot;
      }
      renderPlan();
    }

    if (data.semi && currentMode !== "manual") {
      updateSemiUi(data.semi);
    }
  } catch (_) {
    // Server may still be starting.
  }
}

async function sendCommand(command, quiet = false) {
  if (!connected) {
    if (!quiet) toast("Connect the Arduino first.");
    throw new Error("Arduino is not connected.");
  }

  return api("/api/command", { command });
}

/* DRIVE CONTROLS */

async function sendMotor(left, right) {
  const values = [
    Math.round(left),
    Math.round(right)
  ];

  $("leftMotorValue").textContent = values[0];
  $("rightMotorValue").textContent = values[1];

  if (!connected) return;

  if (motorBusy) {
    pendingMotor = values;
    return;
  }

  motorBusy = true;

  try {
    await sendCommand(
      `M,${values[0]},${values[1]}`,
      true
    );
  } catch (err) {
    toast(err.message);
  } finally {
    motorBusy = false;

    if (pendingMotor) {
      const next = pendingMotor;
      pendingMotor = null;
      sendMotor(next[0], next[1]);
    }
  }
}

function updateDriveFromPointer(event) {
  if (currentMode === "auto") return;

  const pad = $("drivePad");
  const rect = pad.getBoundingClientRect();

  const cx = rect.left + rect.width / 2;
  const cy = rect.top + rect.height / 2;
  const max = rect.width * 0.34;

  let dx = event.clientX - cx;
  let dy = event.clientY - cy;

  const distance = Math.hypot(dx, dy);

  if (distance > max) {
    dx = dx / distance * max;
    dy = dy / distance * max;
  }

  // Snap to straight: a thumb a little off centre would otherwise send
  // slightly unequal wheel powers, and the firmware's wheel sync holds that
  // ratio exactly -> a steady curve. Small sideways offsets mean "straight".
  let x = dx / max;
  const STRAIGHT_SNAP = 0.15;
  if (Math.abs(x) < STRAIGHT_SNAP) {
    x = 0;
  } else {
    x = Math.sign(x) * (Math.abs(x) - STRAIGHT_SNAP) / (1 - STRAIGHT_SNAP);
  }

  driveVector = {
    x: x,
    y: dy / max
  };

  $("driveThumb").style.transform =
    `translate(calc(-50% + ${dx}px), calc(-50% + ${dy}px))`;

  const speed = Number($("speedRange").value);

  const forward = -driveVector.y * speed;
  const turn = driveVector.x * speed;

  const left = Math.max(
    -255,
    Math.min(255, forward + turn)
  );

  const right = Math.max(
    -255,
    Math.min(255, forward - turn)
  );

  sendMotor(left, right);
}

function startDrive(event) {
  if (
    currentMode === "auto" ||
    drivePointer !== null
  ) return;

  drivePointer = event.pointerId;

  $("drivePad").setPointerCapture(event.pointerId);

  updateDriveFromPointer(event);

  clearInterval(driveTimer);

  driveTimer = setInterval(() => {
    const speed = Number($("speedRange").value);

    const forward = -driveVector.y * speed;
    const turn = driveVector.x * speed;

    sendMotor(
      Math.max(-255, Math.min(255, forward + turn)),
      Math.max(-255, Math.min(255, forward - turn))
    );
  }, 120);
}

function releaseDrive() {
  if (drivePointer === null) return;

  drivePointer = null;

  clearInterval(driveTimer);
  driveTimer = null;

  driveVector = { x: 0, y: 0 };

  $("driveThumb").style.transform =
    "translate(-50%, -50%)";

  sendMotor(0, 0);
}

$("drivePad").addEventListener(
  "pointerdown",
  startDrive
);

$("drivePad").addEventListener(
  "pointermove",
  event => {
    if (event.pointerId === drivePointer) {
      updateDriveFromPointer(event);
    }
  }
);

[
  "pointerup",
  "pointercancel",
  "lostpointercapture"
].forEach(type => {
  $("drivePad").addEventListener(type, releaseDrive);
});

$("speedRange").addEventListener("input", () => {
  $("speedValue").textContent =
    `${Math.round(
      Number($("speedRange").value) / 255 * 100
    )}%`;
});

/* SERVO CONTROLS */

function renderAngles() {
  servoAngles.forEach((angle, i) => {
    $(`angle${i + 1}`).textContent = `${angle}°`;
  });
}

async function nudgeServo(axis, direction) {
  const index = axis - 1;
  const [minimum, maximum] = SERVO_LIMITS[index];

  const nextAngle =
    servoAngles[index] + direction * servoStep;

  servoAngles[index] = Math.max(
    minimum,
    Math.min(maximum, nextAngle)
  );

  renderAngles();

  try {
    await sendCommand(
      `S,${axis},${servoAngles[index]}`,
      true
    );
  } catch (err) {
    toast(err.message);
    stopJog(axis);
  }
}

function startJog(event) {
  if (currentMode !== "manual") return;

  const button = event.currentTarget;
  const axis = Number(button.dataset.axis);
  const direction = Number(button.dataset.dir);

  if (jogTimers.has(axis)) {
    stopJog(axis);
  }

  button.setPointerCapture(event.pointerId);
  button.classList.add("pressed");

  nudgeServo(axis, direction);

  const timer = setInterval(
    () => nudgeServo(axis, direction),
    90
  );

  jogTimers.set(axis, { timer, button });
}

function stopJog(axis) {
  const active = jogTimers.get(axis);

  if (!active) return;

  clearInterval(active.timer);
  active.button.classList.remove("pressed");

  jogTimers.delete(axis);
}

document.querySelectorAll(".jog-button").forEach(button => {
  button.addEventListener("pointerdown", startJog);

  [
    "pointerup",
    "pointercancel",
    "lostpointercapture"
  ].forEach(type => {
    button.addEventListener(type, () => {
      stopJog(Number(button.dataset.axis));
    });
  });
});

document.querySelectorAll("[data-step]").forEach(button => {
  button.addEventListener("click", () => {
    servoStep = Number(button.dataset.step);

    document.querySelectorAll("[data-step]").forEach(item => {
      item.classList.toggle("selected", item === button);
    });
  });
});

/* VISUAL ARM CONTROLLER (arm-visual.js) */

let lastOfflineToast = 0;

document.addEventListener("arm:set", async (event) => {
  if (currentMode !== "manual") return;

  const { axis, angle } = event.detail;
  const index = axis - 1;
  const [minimum, maximum] = SERVO_LIMITS[index];

  servoAngles[index] = Math.max(minimum, Math.min(maximum, angle));
  renderAngles();

  if (!connected) {
    if (Date.now() - lastOfflineToast > 2500) {
      lastOfflineToast = Date.now();
      toast("Connect the Arduino first.");
    }
    return;
  }

  try {
    await sendCommand(`S,${axis},${servoAngles[index]}`, true);
  } catch (err) {
    toast(err.message);
  }
});

/* HOME */

$("homeButton").addEventListener("click", async () => {
  if (currentMode !== "manual" || !connected) return;

  const button = $("homeButton");
  const port = $("portSelect").value;

  for (const axis of [...jogTimers.keys()]) {
    stopJog(axis);
  }

  button.disabled = true;
  button.textContent = "HOMING...";

  try {
    await sendCommand("HOME");

    servoAngles = [90, 45, 0, 90];
    renderAngles();

    await new Promise(resolve =>
      setTimeout(resolve, 2000)
    );

    await api("/api/disconnect", {});

    setConnection(false, port);

    await new Promise(resolve =>
      setTimeout(resolve, 300)
    );

    const result = await api("/api/connect", { port });

    setConnection(true, result.serial.port);

    toast("Homing complete. Arduino reconnected.");
  } catch (err) {
    setConnection(false, port);
    toast("Home/reconnect failed: " + err.message);
  } finally {
    button.disabled = false;
    button.textContent = "⌂ HOME";
  }
});

/* STOP */

$("stopButton").addEventListener("click", async () => {
  releaseDrive();

  for (const axis of [...jogTimers.keys()]) {
    stopJog(axis);
  }

  try {
    await sendCommand("STOP");
    updateSpeedometer(null);
    toast("Drive motors stopped.");
  } catch (err) {
    toast(err.message);
  }
});

/* SORTING PLAN */

function renderPlan() {
  document.querySelectorAll(".sort-slot").forEach((button, i) => {
    const color = currentPlan[i];

    button.classList.toggle(
      "orange", color === "orange"
    );

    button.classList.toggle(
      "white", color === "white"
    );

    button.textContent =
      `${color === "orange" ? "O" : "W"}${
        currentPlan
          .slice(0, i + 1)
          .filter(c => c === color).length
      }`;

    button.classList.toggle(
      "chosen",
      selectedSlot === i
    );
  });

  $("planState").textContent =
    `${currentPlan.filter(c => c === "orange").length} ORANGE · ` +
    `${currentPlan.filter(c => c === "white").length} WHITE`;
}

async function savePlan() {
  try {
    const res = await api("/api/plan", {
      slots: currentPlan
    });
    if (typeof res.current_slot === "number") {
      currentSlot = res.current_slot;
    }
    updateSemiUi({
      busy: false,
      step: "idle",
      slot: currentSlot,
      expected_color: currentPlan[currentSlot - 1],
      error: null
    });
  } catch (err) {
    toast(err.message);
  }
}

function choosePreset(preset) {
  currentPreset = preset;
  selectedSlot = null;

  if (preset === "alternating") {
    currentPlan = [
      "orange", "white", "orange", "white"
    ];
  }

  if (preset === "grouped") {
    currentPlan = [
      "orange", "orange", "white", "white"
    ];
  }

  document.querySelectorAll(".preset").forEach(button => {
    button.classList.toggle(
      "active",
      button.dataset.preset === preset
    );
  });

  renderPlan();

  if (preset !== "custom") {
    savePlan();
  }
}

document.querySelectorAll(".preset").forEach(button => {
  button.addEventListener("click", () => {
    choosePreset(button.dataset.preset);
  });
});

document.querySelectorAll(".sort-slot").forEach(button => {
  button.addEventListener("click", () => {
    if (currentPreset !== "custom") {
      choosePreset("custom");
    }

    const index = Number(button.dataset.slot);

    if (selectedSlot === null) {
      selectedSlot = index;
      renderPlan();
      toast("Select a slot of the other color to swap positions.");
      return;
    }

    if (selectedSlot === index) {
      selectedSlot = null;
      renderPlan();
      return;
    }

    if (currentPlan[selectedSlot] === currentPlan[index]) {
      selectedSlot = index;
      renderPlan();
      return;
    }

    [
      currentPlan[selectedSlot],
      currentPlan[index]
    ] = [
      currentPlan[index],
      currentPlan[selectedSlot]
    ];

    selectedSlot = null;

    renderPlan();
    savePlan();
  });
});

/* SHARED 3D ARM PLAYBACK & SINGLE-STEP PROCESS SYNC (SEMI + AUTO MODES) */

function setAutoStep(stepKey) {
  document.querySelectorAll("#autoPoseSteps .workflow-step").forEach((el) => {
    el.classList.toggle("active", el.dataset.autoStep === stepKey);
  });
}

function drawUltrasonicRadar(mapData) {
  if (mapData !== undefined) {
    latestUltrasonicMap = mapData;
  }
  const activeMap = latestUltrasonicMap;

  const canvas = $("ultrasonicRadar");
  const readout = $("ultrasonicRadarReadout");
  if (!canvas || !readout) return;

  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  const cx = w / 2;
  const cy = h - 18;
  const maxR = h - 32;
  const maxCm = 110;

  ctx.clearRect(0, 0, w, h);

  // Draw distance rings (25, 50, 75, 100 cm)
  ctx.strokeStyle = "#1b323d";
  ctx.lineWidth = 1;
  [25, 50, 75, 100].forEach(cm => {
    const r = (cm / maxCm) * maxR;
    ctx.beginPath();
    ctx.arc(cx, cy, r, Math.PI, 0);
    ctx.stroke();
  });

  // Always draw center 0° forward guide line
  ctx.strokeStyle = "#233f4d";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(cx, cy);
  ctx.lineTo(cx, cy - maxR);
  ctx.stroke();

  // Overlay multi-angle sweep points if a sweep has run
  const hasSweep = activeMap && Array.isArray(activeMap.points) && activeMap.points.length > 0;
  if (hasSweep) {
    activeMap.points.forEach(pt => {
      const rad = ((pt.angle_deg - 90) * Math.PI) / 180;
      ctx.strokeStyle = "#162933";
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(cx + Math.cos(rad) * maxR, cy + Math.sin(rad) * maxR);
      ctx.stroke();

      if (typeof pt.distance_cm === "number") {
        const r = Math.min(maxR, (pt.distance_cm / maxCm) * maxR);
        const px = cx + Math.cos(rad) * r;
        const py = cy + Math.sin(rad) * r;
        ctx.fillStyle = pt.in_cluster ? "#00ff88" : "#3a7ca5";
        ctx.beginPath();
        ctx.arc(px, py, pt.in_cluster ? 5 : 3.5, 0, Math.PI * 2);
        ctx.fill();
      }
    });

    if (typeof activeMap.best_angle === "number" && typeof activeMap.best_cm === "number") {
      const bestRad = ((activeMap.best_angle - 90) * Math.PI) / 180;
      const bestR = Math.min(maxR, (activeMap.best_cm / maxCm) * maxR);
      ctx.strokeStyle = "#ffaa00";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(cx + Math.cos(bestRad) * bestR, cy + Math.sin(bestRad) * bestR);
      ctx.stroke();
    }
  }

  // Always plot live 0° forward ultrasonic ping
  if (typeof liveUltrasonicDist === "number") {
    const clampedCm = Math.min(maxCm, liveUltrasonicDist);
    const liveR = (clampedCm / maxCm) * maxR;
    const py = cy - liveR;
    const isReady = liveUltrasonicStatus === "READY_TO_PICKUP";
    const isClose = liveUltrasonicStatus === "TOO_CLOSE";
    const color = isReady ? "#00ff88" : isClose ? "#ff5566" : "#38bdf8";

    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.lineTo(cx, py);
    ctx.stroke();

    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(cx, py, 5, 0, Math.PI * 2);
    ctx.fill();

    if (hasSweep && typeof activeMap.best_angle === "number") {
      readout.textContent = `LIVE 0°: ${liveUltrasonicDist.toFixed(1)} cm · SWEEP: ${activeMap.best_angle}° @ ${activeMap.best_cm} cm`;
    } else {
      readout.textContent = `ULTRASONIC LIVE (0°): ${liveUltrasonicDist.toFixed(1)} cm`;
    }
  } else if (hasSweep && typeof activeMap.best_angle === "number") {
    const memTag = activeMap.used_memory ? " (TRACED)" : "";
    readout.textContent = `TURN #${activeMap.turn} · CLOSEST: ${activeMap.best_angle}° @ ${activeMap.best_cm} cm${memTag}`;
  } else {
    readout.textContent = (liveUltrasonicStatus === "OFFLINE" || liveUltrasonicStatus === "NO_SIGNAL")
      ? "ULTRASONIC MAP: SENSOR OFFLINE"
      : "ULTRASONIC LIVE (0°): CLEAR (>110 cm)";
  }
}

function updateAutoUi(auto) {
  const labelEl = $("autoProgressLabel");
  const barEl = $("autoProgressBar");
  const statusEl = $("autoStatus");
  const btn = $("autoStart");
  if (!labelEl || !barEl || !statusEl || !btn) return;

  setAutoStep(auto.step || "init");
  drawUltrasonicRadar(auto.ultrasonic_map);
  barEl.style.width = `${auto.progress || 0}%`;
  labelEl.textContent = auto.running
    ? `BALL #${auto.slot} (${String(auto.expected_color || "").toUpperCase()}) · ${auto.progress || 0}%`
    : (auto.step === "finish" ? "COMPLETE (100%)" : "READY");

  statusEl.textContent = auto.error ? `Error: ${auto.error}` : (auto.message || "Ready.");

  if (auto.running) {
    btn.textContent = "ABORT AUTOMATIC SORT";
    btn.style.background = "#e6192e";
  } else {
    btn.textContent = "START AUTOMATIC SORT";
    btn.style.background = "";
  }

  if (Array.isArray(auto.current_pose) && auto.current_pose.length === 4 && currentMode === "auto") {
    servoAngles = [...auto.current_pose];
    renderAngles();
    if (window.ArmVisual && typeof window.ArmVisual.drawNow === "function") {
      window.ArmVisual.drawNow();
    }
  }
}

async function pollAutoStatus() {
  try {
    const data = await api("/api/auto/status");
    if (data.auto) {
      updateAutoUi(data.auto);
      if (!data.auto.running && autoPollTimer && currentMode !== "auto") {
        clearInterval(autoPollTimer);
        autoPollTimer = null;
      }
    }
  } catch (_) {}
}

if ($("autoStart")) {
  $("autoStart").addEventListener("click", async () => {
    try {
      const status = await api("/api/auto/status");
      if (status.auto?.running) {
        await api("/api/auto/stop", {});
        toast("Autonomous sort aborted.");
        pollAutoStatus();
        return;
      }

      await api("/api/auto/start", {});
      toast("Autonomous sorting started! Pickup range is chosen by the ultrasonic sensor.");
      clearInterval(autoPollTimer);
      autoPollTimer = setInterval(pollAutoStatus, 250);
      pollAutoStatus();
    } catch (err) {
      toast(err.message);
      if ($("autoStatus")) $("autoStatus").textContent = err.message;
    }
  });
}

if ($("autoCalibrate")) {
  $("autoCalibrate").addEventListener("click", async () => {
    const btn = $("autoCalibrate");
    btn.disabled = true;
    const gate = window.mexPickupGate;
    const dist = gate ? `${Number(gate.target_cm).toFixed(1)} cm` : "the pickup distance";
    const rangeLabel = "close-range";
    toast(`Measuring grip point... keep the ball in front of the gripper at ${dist} (close range, READY).`);
    try {
      const data = await api("/api/auto/calibrate_grasp", {});
      const g = data.geometry || {};
      const label = data.range?.label || rangeLabel;
      if (window.mexRefreshGate) window.mexRefreshGate();
      const msg = `${label} grip point saved: ${g.grasp_forward} marker widths ahead, ${g.grasp_side} to the side` +
        (data.ultrasonic_cm != null ? ` (sensor ${data.ultrasonic_cm} cm).` : ".");
      toast(msg);
      if ($("autoStatus")) $("autoStatus").textContent = msg;
    } catch (err) {
      toast(err.message);
      if ($("autoStatus")) $("autoStatus").textContent = err.message;
    } finally {
      btn.disabled = false;
    }
  });
}

function syncArmPlayback(state) {
  const step = String(state.step || "idle");

  let activeKey = "idle";
  if (state.busy) {
    if (step === "hover") activeKey = "hover";
    else if (step === "grasp_open") activeKey = "grasp_open";
    else if (step === "grasp_close") activeKey = "grasp_close";
    else if (step === "lift") activeKey = "lift";
    else if (step === "place_approach" || step === "place_drop" || step === "return_home") activeKey = "place";
  } else if (state.holding) {
    activeKey = "lift";
  }

  document.querySelectorAll("#semiPoseSteps .workflow-step").forEach((el) => {
    el.classList.toggle("active", el.dataset.poseStep === activeKey);
  });

  if (currentMode === "manual") return;

  if (Array.isArray(state.current_pose) && state.current_pose.length === 4) {
    servoAngles = [...state.current_pose];
    renderAngles();
    if (window.ArmVisual && typeof window.ArmVisual.drawNow === "function") {
      window.ArmVisual.drawNow();
    }
  }
}

/* SEMI-AUTOMATIC WORKFLOW */

let semiForceConfirm = false;

function updateSemiVisionBanner(readiness) {
  const banner = $("semiVisionBanner");
  const label = $("semiVisionLabel");
  if (!banner || !label || !readiness) return;

  const expected = String(readiness.expected_color || "orange").toUpperCase();
  const ball = readiness.ball;

  if (!ball) {
    banner.dataset.state = "offline";
    label.textContent = `NEED ${expected} · NO BALL LOCKED`;
    return;
  }

  const seen = String(ball.color).toUpperCase();
  const alignText =
    readiness.alignment === "centered" ? "CENTERED" :
    readiness.alignment === "steer_left" ? "STEER LEFT" :
    readiness.alignment === "steer_right" ? "STEER RIGHT" : "";
  const lockTag = ball.source === "locked" ? ` (LOCKED ${ball.age}s)` : "";

  if (readiness.color_match === "match") {
    banner.dataset.state = readiness.alignment === "centered" ? "ready" : "approaching";
    label.textContent = `${seen} MATCH · ${alignText}${lockTag}`;
  } else {
    banner.dataset.state = "close";
    label.textContent = `MISMATCH: SAW ${seen} (NEED ${expected})`;
  }
}

function updateSemiUi(semi, readiness = null) {
  const statusEl = $("semiStatus");
  const btn = $("semiStart");
  if (!statusEl || !btn) return;

  if (readiness) {
    updateSemiVisionBanner(readiness);
  }

  const slot = semi.slot || currentSlot || 1;
  const color = (semi.expected_color || currentPlan[slot - 1] || "orange").toUpperCase();
  currentSlot = slot;

  syncArmPlayback(semi);

  if (semi.busy) {
    semiForceConfirm = false;
    btn.disabled = true;
    btn.textContent = "EXECUTING ARM SEQUENCE...";
    statusEl.textContent = `Ball #${slot} (${color}): Executing ${semi.step.replaceAll("_", " ")}...`;
    return;
  }

  btn.disabled = false;

  if (semiForceConfirm) {
    btn.textContent = `CONFIRM PICKUP ANYWAY (#${slot}: ${color})`;
  } else if (semi.holding) {
    btn.textContent = `PLACE ${color} BALL (#${slot})`;
  } else {
    btn.textContent = `PICK UP ${color} BALL (#${slot})`;
  }

  if (semi.error) {
    statusEl.textContent = `Warning: ${semi.error}`;
  } else if (semi.holding) {
    statusEl.textContent = `Holding ${color} ball! Drive to the rack, then tap Place ${color} Ball.`;
  } else {
    statusEl.textContent = `Next: Ball #${slot} (${color}). Drive to the ${color} ball first, then tap Pick Up Ball.`;
  }
}

async function pollSemiStatus() {
  try {
    const data = await api("/api/semi/status");
    if (data.semi) {
      updateSemiUi(data.semi, data.readiness);
      if (!data.semi.busy && semiPollTimer && currentMode !== "semi") {
        clearInterval(semiPollTimer);
        semiPollTimer = null;
      }
    }
  } catch (_) {}
}

if ($("semiStart")) {
  $("semiStart").addEventListener("click", async () => {
    releaseDrive();

    try {
      const response = await fetch("/api/semi/grab", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          force: semiForceConfirm
        })
      });
      const res = await response.json().catch(() => ({}));

      if (!response.ok || res.ok === false) {
        if (res.mismatch) {
          semiForceConfirm = true;
          toast(`${res.error} Tap again to pick up anyway.`);
          pollSemiStatus();
          return;
        }
        throw new Error(res.error || `Request failed (${response.status})`);
      }

      semiForceConfirm = false;
      updateSemiUi({
        busy: true,
        holding: res.phase === "place",
        step: "starting",
        slot: res.slot,
        expected_color: res.color,
        error: null
      });
      toast(
        res.phase === "place"
          ? `Placing ${res.color} ball into rack...`
          : `Picking up ${res.color} ball (${(res.range_label || "").toLowerCase() || "range"})...` +
            (res.note ? ` ${res.note}` : "")
      );

      clearInterval(semiPollTimer);
      semiPollTimer = setInterval(pollSemiStatus, 300);
    } catch (err) {
      toast(err.message);
      if ($("semiStatus")) {
        $("semiStatus").textContent = err.message;
      }
    }
  });
}

/* CONTROL MODES */

function applyMode(mode) {
  currentMode = mode;

  document.body.dataset.mode = mode;

  document.querySelectorAll(".mode-option").forEach(item => {
    item.classList.toggle(
      "active",
      item.dataset.mode === mode
    );
  });

  const labels = {
    manual: "MANUAL CONTROL",
    semi: "SEMI-AUTOMATIC",
    auto: "AUTOMATIC"
  };

  $("modeState").textContent = labels[mode];

  // Keep #manualArmPanel visible across all modes; in Semi/Auto it renders read-only 3D playback
  $("manualArmPanel").hidden = false;
  $("manualArmPanel").classList.toggle("readonly-3d", mode !== "manual");
  $("semiPanel").hidden = mode !== "semi";
  $("autoPanel").hidden = mode !== "auto";

  if (window.ArmVisual && typeof window.ArmVisual.setArmView === "function" && mode !== "manual") {
    window.ArmVisual.setArmView("3d");
  }

  $("homeButton").hidden = mode !== "manual";

  $("rightEyebrow").textContent =
    mode === "manual"
      ? "MANUAL OPERATION"
      : mode === "semi"
        ? "SUPERVISED WORKFLOW"
        : "AUTONOMOUS WORKFLOW";

  $("rightTitle").textContent =
    mode === "manual"
      ? "ROBOTIC ARM"
      : mode === "semi"
        ? "SEMI-AUTO PROCESS"
        : "AUTO PROCESS";

  $("joystickWrap").hidden = mode === "auto";
  $("driveFooter").hidden = mode === "auto";
  $("driveReadout").hidden = mode === "auto";

  $("autonomousDriveState").hidden =
    mode !== "auto";

  $("drivePad").setAttribute(
    "aria-disabled",
    mode === "auto" ? "true" : "false"
  );

  const notes = {
    manual:
      "You control the drive motors and all four arm axes.",
    semi:
      "Drive using the phone camera feed, then tap Pick Up / Place.",
    auto:
      "Hold camera above the arena showing the robot's ArUco tag, balls, and Drop-Off Zone, then tap Start."
  };

  $("modeNote").textContent = notes[mode];

  if (mode !== "manual") {
    releaseDrive();

    for (const axis of [...jogTimers.keys()]) {
      stopJog(axis);
    }

    if (connected) {
      sendCommand("STOP", true).catch(
        err => toast(err.message)
      );
    }
  }

  if (mode === "semi") {
    pollSemiStatus();
    clearInterval(semiPollTimer);
    semiPollTimer = setInterval(pollSemiStatus, 350);
  } else {
    if (semiPollTimer) {
      clearInterval(semiPollTimer);
      semiPollTimer = null;
      semiForceConfirm = false;
    }
    if (mode === "auto") {
      drawUltrasonicRadar();
      pollAutoStatus();
      clearInterval(autoPollTimer);
      autoPollTimer = setInterval(pollAutoStatus, 300);
    } else if (autoPollTimer) {
      clearInterval(autoPollTimer);
      autoPollTimer = null;
    }
  }
}

document.querySelectorAll(".mode-option").forEach(button => {
  button.addEventListener("click", () => {
    const nextMode = button.dataset.mode;

    if (nextMode === currentMode) return;

    applyMode(nextMode);

    if (nextMode === "semi") {
      toast("Semi-Auto active. Drive to a ball and tap Pick Up.");
    } else if (nextMode === "auto") {
  toast("Auto mode active. Frame the robot, balls, and Drop-Off Zone, then tap Start.");
    }
  });
});

/* CONNECTION */

$("connectButton").addEventListener("click", async () => {
  const button = $("connectButton");

  button.disabled = true;

  try {
    if (connected) {
      releaseDrive();

      await api("/api/disconnect", {});

      setConnection(false, $("portSelect").value);

      toast("Arduino disconnected.");
    } else {
      const data = await api("/api/connect", {
        port: $("portSelect").value
      });

      setConnection(true, data.serial.port);

      toast(`Connected to ${data.serial.port}.`);
    }
  } catch (err) {
    toast(err.message);
  } finally {
    button.disabled = false;
  }
});

$("refreshPorts").addEventListener(
  "click",
  refreshStatus
);

/* CAMERA */

$("cameraIndex").addEventListener("change", syncCameraInputVisibility);

if ($("rotateCameraBtn")) {
  $("rotateCameraBtn").addEventListener("click", async () => {
    try {
      const data = await api("/api/camera/rotate", {});
      setRotationLabel(data.rotation);
      toast(`Camera rotated to ${data.rotation}° (saved).`);
    } catch (err) {
      toast(err.message);
    }
  });
}

$("startCamera").addEventListener("click", async () => {
  try {
    const mode = $("cameraIndex").value;
    let payload;

    if (mode === "url") {
      const url = ($("cameraUrl")?.value || "").trim();
      if (!url) {
        toast("Enter your phone's http:// stream URL first.");
        return;
      }
      localStorage.setItem("mexeringhoy_phone_url", url);
      payload = { url };
    } else {
      payload = { index: Number(mode) };
    }

    const data = await api("/api/camera/start", payload);

    setCamera(true, data.camera.index);

    toast("Camera feed started.");
  } catch (err) {
    toast(err.message);
  }
});

$("stopCamera").addEventListener("click", async () => {
  try {
    await api("/api/camera/stop", {});

    setCamera(
      false,
      $("cameraIndex").value
    );

    toast("Camera stopped.");
  } catch (err) {
    toast(err.message);
  }
});

function showBothCameraStreams() {
  $("cameraFeed").src = `/video_feed?t=${Date.now()}`;
  $("cameraFeed").classList.add("visible");
}

/* TOP BAR SHUTDOWN PI BUTTON */

if ($("shutdownButton")) {
  $("shutdownButton").addEventListener("click", async () => {
    if (!confirm("Safely shut down the Raspberry Pi now?")) return;

    releaseDrive();

    try {
      const data = await api("/api/shutdown", {});
      toast(data.message || "Shutting down Raspberry Pi...");
    } catch (err) {
      toast("Shutdown command sent. Wait 15s before unplugging power.");
    }
  });
}

/* SAFETY: RELEASE CONTROLS WHEN THE PAGE LOSES FOCUS */

window.addEventListener("blur", () => {
  if (drivePointer !== null) {
    releaseDrive();
  }

  for (const axis of [...jogTimers.keys()]) {
    stopJog(axis);
  }
});

window.addEventListener("beforeunload", () => {
  if (connected) {
    navigator.sendBeacon(
      "/api/command",
      new Blob(
        [JSON.stringify({ command: "STOP" })],
        { type: "application/json" }
      )
    );
  }
});

/* POSE CALIBRATOR & CLOSE/LONG RANGE PROFILE SWITCHER */

let posesState = null;
// Which range's hover / grasp-open poses the calibrator edits. Only a choice
// for editing: the robot picks the range itself from the ultrasonic reading.
let calibProfile = "close";

function getSelectedPoseAngles() {
  if (!posesState || !$("poseSelect")) return null;
  const key = $("poseSelect").value;
  const prof = calibProfile;
  if (key === "hover" || key === "grasp_open") {
    return posesState.profiles?.[prof]?.[key] || posesState[key];
  }
  if (key === "home" || key === "grasp_close" || key === "lift" || key === "place_approach" || key === "place_drop") {
    return posesState[key];
  }
  if (key.startsWith("slot_")) {
    const [, slotNum, kind] = key.split("_");
    return posesState.slots?.[slotNum]?.[kind];
  }
  return null;
}

function renderPoseCalibrator() {
  if (!posesState) return;
  const activeProf = calibProfile;
  document.querySelectorAll(".pose-profile-btn").forEach(btn => {
    const isActive = btn.dataset.profile === activeProf;
    btn.style.background = isActive ? "#1f6feb" : "";
    btn.style.color = isActive ? "#fff" : "";
  });

  const angles = getSelectedPoseAngles();
  if ($("poseSavedReadout") && angles) {
    const key = $("poseSelect").value;
    const perRange = key === "hover" || key === "grasp_open";
    $("poseSavedReadout").textContent =
      `Saved${perRange ? ` (${activeProf.toUpperCase()} RANGE)` : ""}: [${angles.join(", ")}]`;
  }
}

async function loadPoses() {
  try {
    const res = await api("/api/poses");
    if (res.poses) {
      posesState = res.poses;
      renderPoseCalibrator();
    }
  } catch (_) {}
}

document.querySelectorAll(".pose-profile-btn").forEach(btn => {
  btn.addEventListener("click", async () => {
    calibProfile = btn.dataset.profile;
    renderPoseCalibrator();
    toast(`Editing ${calibProfile.toUpperCase()} RANGE hover / grasp-open poses`);
  });
});

if ($("poseSelect")) {
  $("poseSelect").addEventListener("change", renderPoseCalibrator);
}

if ($("testPoseBtn")) {
  $("testPoseBtn").addEventListener("click", async () => {
    const pose = $("poseSelect").value;
    try {
      const res = await api("/api/poses/test", { pose, profile: calibProfile });
      if (Array.isArray(res.angles)) {
        servoAngles = [...res.angles];
        renderAngles();
      }
      toast(`Moved to ${pose}`);
    } catch (err) {
      toast(err.message);
    }
  });
}

if ($("savePoseBtn")) {
  $("savePoseBtn").addEventListener("click", async () => {
    const pose = $("poseSelect").value;
    try {
      const res = await api("/api/poses/save", { pose, profile: calibProfile, angles: servoAngles });
      posesState = res.poses;
      renderPoseCalibrator();
      toast(`Saved [${servoAngles.join(", ")}] to ${pose}`);
    } catch (err) {
      toast(err.message);
    }
  });
}

/* STARTUP INITIALIZATION */

const savedPhoneUrl = localStorage.getItem("mexeringhoy_phone_url");
if (savedPhoneUrl && $("cameraUrl")) {
  $("cameraUrl").value = savedPhoneUrl;
}
syncCameraInputVisibility();

renderAngles();
renderPlan();
loadPoses();
refreshStatus();

setInterval(refreshStatus, 3000);