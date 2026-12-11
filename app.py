import os
import json
import threading
import time
import math
import subprocess
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
import serial
from serial.tools import list_ports
from flask import (
    Flask, Response, jsonify, request, send_from_directory
)

from vision import BallDetector, DEFAULT_SETTINGS, DEFAULT_ROBOT_GEOMETRY, LatestFrameGrabber


ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
VISION_SETTINGS_FILE = ROOT / "vision_settings.json"
POSES_FILE = ROOT / "poses.json"
ROBOT_GEOMETRY_FILE = ROOT / "robot_geometry.json"
ULTRASONIC_CAL_FILE = ROOT / "ultrasonic_calibration.json"

app = Flask(
    __name__,
    static_folder=str(WEB),
    static_url_path=""
)

DEFAULT_PORT = "/dev/ttyUSB0" if os.name == "posix" else "COM5"
SERIAL_PORT = os.getenv("MEXERINGHOY_PORT", DEFAULT_PORT)
SERIAL_BAUD = int(os.getenv("MEXERINGHOY_BAUD", "9600"))
CAMERA_SOURCE = os.getenv("MEXERINGHOY_CAMERA", "0").strip()
CAMERA_BACKEND = (
    cv2.CAP_V4L2 if os.name == "posix"
    else cv2.CAP_DSHOW
)

DEFAULT_POSES = {
    "active_profile": "close",
    "profiles": {
        "close": {
            "hover": [90, 75, 40, 30],
            "grasp_open": [90, 105, 65, 30]
        },
        "long": {
            "hover": [90, 60, 25, 30],
            "grasp_open": [90, 82, 42, 30]
        }
    },
    "home": [90, 45, 0, 90],
    "hover": [90, 75, 40, 30],
    "grasp_open": [90, 105, 65, 30],
    "grasp_close": [90, 105, 65, 88],
    "lift": [90, 60, 25, 88],
    "place_approach": [45, 60, 25, 88],
    "place_drop": [45, 85, 45, 30],
    "slots": {
        "1": {"approach": [45, 60, 25, 88], "drop": [45, 85, 45, 30]},
        "2": {"approach": [75, 60, 25, 88], "drop": [75, 85, 45, 30]},
        "3": {"approach": [105, 60, 25, 88], "drop": [105, 85, 45, 30]},
        "4": {"approach": [135, 60, 25, 88], "drop": [135, 85, 45, 30]}
    },
    "step_delay": 0.45
}

serial_conn = None
serial_lock = threading.Lock()
serial_reader_stop = threading.Event()

telemetry_lock = threading.Lock()
telemetry_state = {
    "left_rpm": 0.0,
    "right_rpm": 0.0,
    "avg_rpm": 0.0,
    "mps": 0.0,
    "distance_cm": None,
    "pickup_status": "OFFLINE",
    "updated_at": 0.0,
    "distance_updated_at": 0.0,
    "raw_cm": None,
    "ucal": None,           # (scale, offset) reported by the Arduino
    "ugate": None           # (target cm, tolerance cm) of the pickup gate
}
# Recent raw single readings (time, cm) for ruler calibration
raw_distance_history = []

camera = None
camera_lock = threading.Lock()
camera_running = False
latest_frame = None
# Newest processed JPEG, shared by every /video_feed viewer
stream_cond = threading.Condition()
latest_jpeg = None
latest_jpeg_id = 0
stream_viewers = 0   # open /video_feed connections (encode only when > 0)
vision_worker = None
camera_rotation = 0  # Persisted in vision_settings.json (0, 90, 180, 270)

saved_plan = ["orange", "white", "orange", "white"]
current_slot_index = 0

vision_settings = deepcopy(DEFAULT_SETTINGS)
ball_detector = BallDetector(vision_settings)

latest_detections = []
detections_lock = threading.Lock()
last_seen_ball = {
    "color": None,
    "norm_x": 0.0,
    "area": 0,
    "seen_at": 0.0
}

latest_scene = {
    "robot": None,
    "robot_seen_at": 0.0,
    "dropoff": None,
    "dropoff_seen_at": 0.0,
    "pickup": None,
    "pickup_seen_at": 0.0
}
robot_geometry = deepcopy(DEFAULT_ROBOT_GEOMETRY)

auto_lock = threading.Lock()
auto_stop_event = threading.Event()
auto_state = {
    "running": False,
    "step": "init",
    "progress": 0,
    "slot": 1,
    "expected_color": "orange",
    "message": "Ready to start autonomous sorting.",
    "error": None,
    "ultrasonic_map": None
}

poses_config = deepcopy(DEFAULT_POSES)
semi_lock = threading.Lock()
semi_state = {
    "busy": False,
    "holding": False,
    "step": "idle",
    "current_pose": [90, 45, 0, 90],
    "slot": 1,
    "expected_color": "orange",
    "error": None,
    "range": None           # pickup range ("close" / "long") of the ball held
}


def reset_telemetry():
    with telemetry_lock:
        telemetry_state["left_rpm"] = 0.0
        telemetry_state["right_rpm"] = 0.0
        telemetry_state["avg_rpm"] = 0.0
        telemetry_state["mps"] = 0.0
        telemetry_state["distance_cm"] = None
        telemetry_state["pickup_status"] = "OFFLINE"
        telemetry_state["updated_at"] = time.time()
        telemetry_state["distance_updated_at"] = 0.0


# One steady pickup status for the indicator AND auto mode. The Arduino's
# own READY window (e.g. 6.3 +/- 0.2 cm) is narrower than the sensor's noise
# (~2 cm at 6 cm), so its per-reading status flickers READY / TOO_CLOSE /
# APPROACHING: the indicator showed one, auto mode acted on the next.
PICKUP_STEADY = {
    "window_s": 0.35,    # short window so stationary readings update immediately
    "min_n": 2,
    "slack_cm": 0.4,     # READY band = tolerance + this, each side
    "hold_cm": 0.3,      # once READY, stays READY until this much further out
}
_recent_dist = []        # (time, cm) of the latest D readings
_steady = {"status": None, "range": None}

# Which pickup range is used is decided by the ultrasonic reading: a ball in
# the close window -> close range, in the long window -> long range.
#   in_use: the range the last READY reading was in (default close)
#   lock:   auto mode aims at one range at a time; only its window counts then
_range_state = {"in_use": "close", "lock": None}


def _gate_of(prof):
    """(target, tolerance) cm of a range; lock-free (called under telemetry_lock)."""
    return _profile_gate(prof) or telemetry_state.get("ugate") or CLOSE_RANGE_GATE

# READY TO PICKUP only at exactly 6.0 cm: only the long (6.0 cm) range counts,
# and only a reading that IS 6.0 (the Arduino sends one decimal) - no 5.7 / 6.3
READY_ONLY_RANGE = "long"


def _ready_ranges():
    return (READY_ONLY_RANGE,)


def _steady_pickup_status(now, raw_status):
    recent = [d for t, d in _recent_dist if now - t <= PICKUP_STEADY["window_s"]]
    if not recent:
        _steady["status"] = raw_status if raw_status != "READY_TO_PICKUP" else "APPROACHING"
        _steady["range"] = None
        return _steady["status"]
    med = sorted(recent)[len(recent) // 2]
    match, nearest = None, None
    for prof in _ready_ranges():
        target, _tol = _gate_of(prof)
        # Exactly the target at one decimal: 6.0 is READY, 5.9 / 6.1 are not
        off = abs(round(med, 1) - round(target, 1))
        if off < 1e-6:
            match = (prof, off)
        nearest = target if nearest is None else min(nearest, target)
    if match:
        status = "READY_TO_PICKUP"
        _range_state["in_use"] = match[0]
    elif med < nearest:
        status = "TOO_CLOSE"
    else:
        status = "APPROACHING"
    _steady["status"] = status
    _steady["range"] = match[0] if match else None
    return status


def get_telemetry_snapshot():
    now = time.time()
    with telemetry_lock:
        speed_stale = (now - telemetry_state["updated_at"] > 1.2)
        dist_stale = (now - telemetry_state["distance_updated_at"] > 1.0)
        steady = None if dist_stale else _steady_pickup_status(now, telemetry_state["pickup_status"])

        return {
            "left_rpm": 0.0 if speed_stale else telemetry_state["left_rpm"],
            "right_rpm": 0.0 if speed_stale else telemetry_state["right_rpm"],
            "avg_rpm": 0.0 if speed_stale else telemetry_state["avg_rpm"],
            "mps": 0.0 if speed_stale else telemetry_state["mps"],
            "distance_cm": None if dist_stale else telemetry_state["distance_cm"],
            "pickup_status": "NO_SIGNAL" if dist_stale else steady,
            # Range the ball is in when READY ("close" / "long"), else None
            "pickup_range": None if dist_stale or steady != "READY_TO_PICKUP" else _steady["range"],
            # The Arduino's own per-reading status (it also brakes on it)
            "pickup_status_raw": "NO_SIGNAL" if dist_stale else telemetry_state["pickup_status"],
        }


def serial_reader_worker():
    """Continuously reads SPD and D (ultrasonic) telemetry lines from the Arduino."""
    buffer = ""
    while not serial_reader_stop.is_set():
        chunk = ""
        with serial_lock:
            conn = serial_conn
            if conn and conn.is_open:
                try:
                    waiting = conn.in_waiting
                    if waiting > 0:
                        chunk = conn.read(waiting).decode("ascii", errors="ignore")
                except Exception:
                    chunk = ""

        if not chunk:
            time.sleep(0.03)
            continue

        buffer += chunk
        while "\n" in buffer:
            line, buffer = buffer.split("\n", 1)
            line = line.strip()
            if not line:
                continue

            if line.startswith("SPD,"):
                parts = line.split(",")
                if len(parts) == 5:
                    try:
                        l_rpm = float(parts[1])
                        r_rpm = float(parts[2])
                        avg_rpm = float(parts[3])
                        mps = float(parts[4])
                        with telemetry_lock:
                            telemetry_state["left_rpm"] = l_rpm
                            telemetry_state["right_rpm"] = r_rpm
                            telemetry_state["avg_rpm"] = avg_rpm
                            telemetry_state["mps"] = mps
                            telemetry_state["updated_at"] = time.time()
                    except ValueError:
                        pass

            elif line.startswith("D,"):
                # D,<cm>,<STATUS>[,<raw cm>]  (raw added by the calibration firmware)
                parts = line.split(",")
                if len(parts) >= 3:
                    try:
                        dist_cm = float(parts[1])
                        status_flag = parts[2].strip().upper()
                        raw_cm = float(parts[3]) if len(parts) >= 4 else None
                        now_ts = time.time()
                        with telemetry_lock:
                            telemetry_state["distance_cm"] = dist_cm
                            telemetry_state["pickup_status"] = status_flag
                            _recent_dist.append((now_ts, dist_cm))
                            del _recent_dist[:-15]
                            telemetry_state["distance_updated_at"] = now_ts
                            telemetry_state["raw_cm"] = raw_cm
                            if raw_cm is not None:
                                raw_distance_history.append((now_ts, raw_cm))
                                if len(raw_distance_history) > 200:
                                    del raw_distance_history[:-200]
                    except ValueError:
                        pass

            elif line.startswith("UGATE,"):
                parts = line.split(",")
                if len(parts) == 3:
                    try:
                        with telemetry_lock:
                            telemetry_state["ugate"] = (float(parts[1]), float(parts[2]))
                    except ValueError:
                        pass

            elif line.startswith("UCAL,"):
                parts = line.split(",")
                if len(parts) == 3:
                    try:
                        with telemetry_lock:
                            telemetry_state["ucal"] = (float(parts[1]), float(parts[2]))
                    except ValueError:
                        pass


def normalize_frame(frame, max_dim=640):
    """Apply saved rotation (0/90/180/270) and scale proportionally keeping 100% FOV."""
    rot = camera_rotation % 360
    if rot == 90:
        frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    elif rot == 180:
        frame = cv2.rotate(frame, cv2.ROTATE_180)
    elif rot == 270:
        frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)

    h, w = frame.shape[:2]
    longest = max(w, h)
    if longest <= max_dim:
        return frame

    scale = max_dim / float(longest)
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))
    return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)


def persist_vision_and_rotation():
    """Save vision settings and camera_rotation atomically to disk."""
    snapshot = deepcopy(vision_settings)
    snapshot["camera_rotation"] = camera_rotation
    temporary = VISION_SETTINGS_FILE.with_suffix(".tmp")
    with open(temporary, "w", encoding="utf-8") as file:
        json.dump(snapshot, file, indent=4)
    temporary.replace(VISION_SETTINGS_FILE)


# Two ways of gripping the ball. Each has its own arm poses (hover/grasp_open),
# its own ultrasonic READY distance and its own camera grasp point.
#   close - ball right at the gripper (was "ground"), READY at 4 cm
#   long  - ball further out in front of the robot (was "rack")
PICKUP_PROFILES = ("close", "long")
_LEGACY_PROFILE = {"ground": "close", "rack": "long"}
PROFILE_LABEL = {"close": "CLOSE RANGE", "long": "LONG RANGE"}


def normalize_profile(name, default=None):
    """'close' / 'long' (old names 'ground' / 'rack' accepted), else default."""
    name = str(name or "").strip().lower()
    name = _LEGACY_PROFILE.get(name, name)
    return name if name in PICKUP_PROFILES else default


def active_profile():
    """The range in use: the one auto mode aims at, else the last detected one."""
    return _range_state["lock"] or _range_state["in_use"]


def get_active_pickup_poses(profile=None):
    profile = normalize_profile(profile, active_profile())
    profiles = poses_config.get("profiles", {})
    active = profiles.get(profile, {})
    hover = active.get("hover", poses_config["hover"])
    grasp_open = active.get("grasp_open", poses_config["grasp_open"])
    return profile, hover, grasp_open


def load_poses_from_disk():
    global poses_config

    if not POSES_FILE.exists():
        try:
            with open(POSES_FILE, "w", encoding="utf-8") as file:
                json.dump(DEFAULT_POSES, file, indent=4)
        except Exception as exc:
            print(f"Could not initialize poses.json: {exc}")
        return

    try:
        with open(POSES_FILE, "r", encoding="utf-8") as file:
            data = json.load(file)

        merged = deepcopy(DEFAULT_POSES)
        if normalize_profile(data.get("active_profile")):
            merged["active_profile"] = normalize_profile(data["active_profile"])

        for key in ("home", "hover", "grasp_open", "grasp_close", "lift", "place_approach", "place_drop"):
            if isinstance(data.get(key), list) and len(data[key]) == 4:
                merged[key] = [int(v) for v in data[key]]

        merged["profiles"]["close"]["hover"] = list(merged["hover"])
        merged["profiles"]["close"]["grasp_open"] = list(merged["grasp_open"])

        if isinstance(data.get("profiles"), dict):
            for prof in PICKUP_PROFILES:
                pdata = data["profiles"].get(prof)
                if pdata is None:       # poses.json from before the rename
                    old = next(k for k, v in _LEGACY_PROFILE.items() if v == prof)
                    pdata = data["profiles"].get(old)
                if isinstance(pdata, dict):
                    for key in ("hover", "grasp_open"):
                        arr = pdata.get(key)
                        if isinstance(arr, list) and len(arr) == 4:
                            merged["profiles"][prof][key] = [int(v) for v in arr]

        if isinstance(data.get("slots"), dict):
            for slot_key in ("1", "2", "3", "4"):
                slot_data = data["slots"].get(slot_key)
                if isinstance(slot_data, dict):
                    for pose_name in ("approach", "drop"):
                        arr = slot_data.get(pose_name)
                        if isinstance(arr, list) and len(arr) == 4:
                            merged["slots"][slot_key][pose_name] = [int(v) for v in arr]
            # Migrate existing Slot 1 calibration if universal place poses weren't saved yet
            if "place_approach" not in data and "1" in data["slots"]:
                merged["place_approach"] = list(merged["slots"]["1"]["approach"])
            if "place_drop" not in data and "1" in data["slots"]:
                merged["place_drop"] = list(merged["slots"]["1"]["drop"])

        if "step_delay" in data:
            merged["step_delay"] = max(0.1, float(data["step_delay"]))

        poses_config = merged
    except Exception as exc:
        print(f"Could not load poses.json: {exc}")


def save_poses_to_disk():
    temporary = POSES_FILE.with_suffix(".tmp")
    with open(temporary, "w", encoding="utf-8") as file:
        json.dump(poses_config, file, indent=4)
    temporary.replace(POSES_FILE)


def resolve_pose_angles(pose_key, profile=None):
    prof = normalize_profile(profile, active_profile())
    if pose_key in ("hover", "grasp_open"):
        return poses_config["profiles"][prof][pose_key]
    if pose_key in ("home", "grasp_close", "lift", "place_approach", "place_drop"):
        return poses_config[pose_key]
    if pose_key.startswith("slot_"):
        _, slot_num, kind = pose_key.split("_")
        return poses_config["slots"][slot_num][kind]
    raise KeyError(f"Unknown pose: {pose_key}")


@app.get("/api/poses")
def get_poses():
    return jsonify({"ok": True, "poses": poses_config})


@app.post("/api/poses/test")
def test_single_pose():
    data = request.get_json(silent=True) or {}
    pose_key = str(data.get("pose", "")).strip()
    profile = data.get("profile")
    try:
        angles = resolve_pose_angles(pose_key, profile)
        send_arm_pose(angles, delay_after=0.1)
        return jsonify({"ok": True, "pose": pose_key, "angles": angles})
    except KeyError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 503


@app.post("/api/poses/save")
def save_single_pose():
    data = request.get_json(silent=True) or {}
    pose_key = str(data.get("pose", "")).strip()
    profile = data.get("profile")
    raw_angles = data.get("angles")
    if not isinstance(raw_angles, list) or len(raw_angles) != 4:
        return jsonify({"ok": False, "error": "Expected 4 servo angles."}), 400

    clamped = [max(0, min(180, int(v))) for v in raw_angles]
    prof = normalize_profile(profile, active_profile())

    try:
        if pose_key in ("hover", "grasp_open"):
            poses_config["profiles"][prof][pose_key] = clamped
            if prof == "close":
                poses_config[pose_key] = clamped
        elif pose_key in ("home", "grasp_close", "lift", "place_approach", "place_drop"):
            poses_config[pose_key] = clamped
            if pose_key == "place_approach":
                poses_config["slots"]["1"]["approach"] = clamped
            elif pose_key == "place_drop":
                poses_config["slots"]["1"]["drop"] = clamped
        elif pose_key.startswith("slot_"):
            _, slot_num, kind = pose_key.split("_")
            poses_config["slots"][slot_num][kind] = clamped
        else:
            return jsonify({"ok": False, "error": f"Unknown pose: {pose_key}"}), 400

        save_poses_to_disk()
        return jsonify({"ok": True, "pose": pose_key, "profile": prof, "angles": clamped, "poses": poses_config})
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400


def load_vision_settings_from_disk():
    global vision_settings, camera_rotation

    if not VISION_SETTINGS_FILE.exists():
        return

    try:
        with open(VISION_SETTINGS_FILE, "r", encoding="utf-8") as file:
            data = json.load(file)

        if "camera_rotation" in data:
            saved_rot = int(data["camera_rotation"]) % 360
            if saved_rot in (0, 90, 180, 270):
                camera_rotation = saved_rot

        merged = deepcopy(DEFAULT_SETTINGS)

        for color in ("orange", "white", "line"):
            if isinstance(data.get(color), dict):
                merged[color].update(data[color])

        for key in (
            "camera_mode",
            "arena_lines",
            "line_detect",
            "line_min_area",
            "phone_ball_min_y",
            "phone_ball_min_radius",
            "phone_ball_min_radius_orange",
            "min_area",
            "max_area",
            "min_circularity",
            "min_solidity",
            "roi_top",
            "blur",
            "view"
        ):
            if key in data:
                merged[key] = data[key]

        validate_vision_settings(merged)

        vision_settings = merged
        ball_detector.update_settings(vision_settings)

    except Exception as exc:
        print(f"Could not load vision settings: {exc}")


def validate_vision_settings(data):
    if not isinstance(data, dict):
        raise ValueError("Settings must be a JSON object.")

    for color in ("orange", "white"):
        bounds = data.get(color)

        if not isinstance(bounds, dict):
            raise ValueError(f"Missing {color} settings.")

        for key, maximum in (
            ("h_min", 179),
            ("h_max", 179),
            ("s_min", 255),
            ("s_max", 255),
            ("v_min", 255),
            ("v_max", 255)
        ):
            value = int(bounds[key])

            if not 0 <= value <= maximum:
                raise ValueError(
                    f"{color}.{key} must be between 0 and {maximum}."
                )

        if bounds["h_min"] > bounds["h_max"]:
            raise ValueError(f"{color} hue minimum cannot exceed maximum.")

        if bounds["s_min"] > bounds["s_max"]:
            raise ValueError(f"{color} saturation minimum cannot exceed maximum.")

        if bounds["v_min"] > bounds["v_max"]:
            raise ValueError(f"{color} value minimum cannot exceed maximum.")

    min_area = int(data["min_area"])
    max_area = int(data["max_area"])
    circularity = float(data["min_circularity"])
    solidity = float(data.get("min_solidity", 0.82))
    roi_top = float(data.get("roi_top", 0.20))
    blur = int(data["blur"])
    view = str(data["view"])

    if min_area < 1 or max_area < min_area:
        raise ValueError("Invalid minimum or maximum area.")

    if not 0.0 <= circularity <= 1.0:
        raise ValueError("Circularity must be between 0 and 1.")

    if not 0.0 <= solidity <= 1.0:
        raise ValueError("Solidity must be between 0 and 1.")

    if not 0.0 <= roi_top <= 0.75:
        raise ValueError("Top ROI cutoff must be between 0.0 and 0.75.")

    if not 1 <= blur <= 15 or blur % 2 == 0:
        raise ValueError("Blur must be an odd number from 1 to 15.")

    if view not in ("annotated", "orange", "white", "masks"):
        raise ValueError("Invalid preview mode.")

    return True


def serial_status():
    with serial_lock:
        connected = bool(serial_conn and serial_conn.is_open)
        port = serial_conn.port if connected else SERIAL_PORT

    return {
        "connected": connected,
        "port": port,
        "baud": SERIAL_BAUD
    }


def camera_status():
    with camera_lock:
        return {
            "running": camera_running,
            "index": CAMERA_SOURCE,
            "rotation": camera_rotation
        }


# Demonstration recorder state (see DEMONSTRATION RECORDER below). Defined
# here because send_serial_raw reports every command to it.
_rec = {"active": False, "file": None, "path": None, "started": 0.0,
        "samples": 0, "commands": 0, "marks": 0, "last_m": (0, 0)}
_rec_lock = threading.Lock()


def send_serial_raw(cmd):
    with serial_lock:
        if not serial_conn or not serial_conn.is_open:
            raise RuntimeError("Arduino is not connected.")
        serial_conn.write((cmd + "\n").encode("ascii"))

    if cmd in ("STOP", "HOME", "M,0,0"):
        reset_telemetry()
    # Remember where each servo was last sent (any sender: manual jog too),
    # so arm moves can be ramped from the real starting angle
    if _rec["active"]:
        _rec_command(cmd)
    if cmd == "HOME":
        _arm_angles[:] = [90, 45, 0, 90]          # firmware goHome()
    elif cmd.startswith("S,"):
        try:
            _, axis, angle = cmd.split(",")
            _arm_angles[int(axis) - 1] = int(angle)
        except (ValueError, IndexError):
            pass


# Last angle sent to each servo (None = unknown, e.g. just after start-up)
_arm_angles = [None, None, None, None]

# Power-friendly arm moves. A servo told to jump far pulls its stall current
# for the whole swing; four of them together (or one plus the drive motors)
# can sag the supply enough to reset the Arduino. So: one servo at a time,
# big moves broken into small steps, and a rest after every pose.
ARM_POWER = {
    "step_deg": 12,         # largest jump sent to a servo in one command
    "step_s": 0.04,         # pause between those small steps
    "between_servos_s": 0.15,  # rest before the next servo starts moving
    "rest_s": 0.35,         # extra rest after each pose, on top of delay_after
}


def send_arm_pose(angles, delay_after=0.45):
    moved = False
    for axis_idx, angle in enumerate(angles, start=1):
        target = max(0, min(180, int(angle)))
        current = _arm_angles[axis_idx - 1]
        if current == target:
            continue                              # already there: no current drawn
        if current is not None:
            step = ARM_POWER["step_deg"]
            pos = current
            while abs(target - pos) > step:
                pos += step if target > pos else -step
                send_serial_raw(f"S,{axis_idx},{pos}")
                time.sleep(ARM_POWER["step_s"])
        send_serial_raw(f"S,{axis_idx},{target}")
        moved = True
        time.sleep(ARM_POWER["between_servos_s"])
    time.sleep(delay_after + (ARM_POWER["rest_s"] if moved else 0.0))


load_vision_settings_from_disk()
load_poses_from_disk()

serial_reader_thread = threading.Thread(
    target=serial_reader_worker,
    daemon=True
)
serial_reader_thread.start()


@app.get("/")
def index():
    return send_from_directory(WEB, "index.html")


_pi_health_cache = {"at": 0.0, "data": None}


def pi_health():
    """Raspberry Pi CPU temperature (built-in sensor) + throttling flags.

    Cached for 2 s so the status poll never runs vcgencmd too often.
    """
    now = time.time()
    if _pi_health_cache["data"] is not None and now - _pi_health_cache["at"] < 2.0:
        return _pi_health_cache["data"]
    temp_c = None
    try:
        with open("/sys/class/thermal/thermal_zone0/temp") as f:
            temp_c = round(int(f.read().strip()) / 1000.0, 1)
    except (OSError, ValueError):
        pass
    flags = None
    try:
        out = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True,
                             text=True, timeout=1).stdout
        flags = int(out.strip().split("=")[1], 16)
    except Exception:
        pass
    data = {
        "temp_c": temp_c,
        "throttled_raw": flags,
        # bits 0-3: happening now, bits 16-19: happened since boot
        "undervoltage_now": bool(flags & 0x1) if flags is not None else None,
        "throttled_now": bool(flags & 0x6) if flags is not None else None,
        "temp_limit_now": bool(flags & 0x8) if flags is not None else None,
        "undervoltage_since_boot": bool(flags & 0x10000) if flags is not None else None,
        "throttled_since_boot": bool(flags & 0x60000) if flags is not None else None,
    }
    _pi_health_cache.update(at=now, data=data)
    return data


@app.get("/api/status")
def status():
    ports = [
        {
            "device": p.device,
            "description": p.description
        }
        for p in list_ports.comports()
    ]

    with semi_lock:
        semi_snapshot = deepcopy(semi_state)

    return jsonify({
        "serial": serial_status(),
        "telemetry": get_telemetry_snapshot(),
        "camera": camera_status(),
        "available_ports": ports,
        "plan": saved_plan,
        "current_slot": current_slot_index + 1,
        "semi": semi_snapshot,
        "pi": pi_health()
    })


@app.post("/api/connect")
def connect():
    global serial_conn, SERIAL_PORT

    data = request.get_json(silent=True) or {}
    port = str(data.get("port", SERIAL_PORT)).strip()

    if not port:
        return jsonify({
            "ok": False,
            "error": "Select an Arduino port."
        }), 400

    try:
        with serial_lock:
            if serial_conn and serial_conn.is_open:
                serial_conn.close()

            serial_conn = serial.Serial(
                port,
                SERIAL_BAUD,
                timeout=0.15,
                write_timeout=1
            )
            SERIAL_PORT = port

        reset_telemetry()
        with telemetry_lock:
            telemetry_state["ugate"] = None     # may be a different Arduino / firmware
        time.sleep(2)
        # The Arduino holds one READY window: give it the active range's
        threading.Thread(target=sync_pickup_gate, kwargs={"timeout": 2.0}, daemon=True).start()

        return jsonify({
            "ok": True,
            "serial": serial_status(),
            "telemetry": get_telemetry_snapshot()
        })

    except Exception as exc:
        with serial_lock:
            serial_conn = None
        reset_telemetry()

        return jsonify({
            "ok": False,
            "error": str(exc)
        }), 500


@app.post("/api/disconnect")
def disconnect():
    global serial_conn

    with serial_lock:
        if serial_conn and serial_conn.is_open:
            try:
                serial_conn.write(b"STOP\n")
            except Exception:
                pass

            serial_conn.close()

        serial_conn = None

    reset_telemetry()
    return jsonify({"ok": True})


def validate_command(command):
    if command in {"STOP", "HOME", "STRIM?"}:
        return True, None

    # Straight-line trim in percent (+ fixes a drift to the left)
    if command.startswith("STRIM,"):
        try:
            value = float(command[6:])
        except ValueError:
            return False, "STRIM value must be a number."
        if not -10.0 <= value <= 10.0:
            return False, "STRIM must be between -10 and 10 (percent)."
        return True, None

    parts = command.split(",")

    if len(parts) == 3 and parts[0] == "M":
        try:
            left = int(parts[1])
            right = int(parts[2])
        except ValueError:
            return False, "Motor values must be integers."

        if not (-255 <= left <= 255 and -255 <= right <= 255):
            return False, "Motor values must be between -255 and 255."

        return True, None

    if len(parts) == 3 and parts[0] == "S":
        try:
            axis = int(parts[1])
            angle = int(parts[2])
        except ValueError:
            return False, "Servo axis and angle must be integers."

        if axis not in (1, 2, 3, 4):
            return False, "Invalid servo axis."

        if not 0 <= angle <= 180:
            return False, "Servo angle must be between 0 and 180."

        return True, None

    return False, (
        "Unsupported command. Use STOP, HOME, "
        "M,left,right, S,axis,angle, STRIM? or STRIM,percent."
    )


@app.post("/api/command")
def command():
    data = request.get_json(silent=True) or {}
    cmd = str(data.get("command", "")).strip().upper()

    valid, error = validate_command(cmd)

    if not valid:
        return jsonify({
            "ok": False,
            "error": error
        }), 400

    if cmd == "STOP":
        auto_stop_event.set()

    try:
        send_serial_raw(cmd)

        return jsonify({
            "ok": True,
            "sent": cmd
        })

    except RuntimeError as exc:
        return jsonify({
            "ok": False,
            "error": str(exc)
        }), 409

    except Exception as exc:
        return jsonify({
            "ok": False,
            "error": str(exc)
        }), 500


@app.post("/api/plan")
def save_plan():
    global saved_plan, current_slot_index

    data = request.get_json(silent=True) or {}
    slots = data.get("slots")

    if not isinstance(slots, list) or len(slots) != 4:
        return jsonify({
            "ok": False,
            "error": "A sorting plan must contain exactly four slots."
        }), 400

    if any(color not in ("orange", "white") for color in slots):
        return jsonify({
            "ok": False,
            "error": "Each slot must be orange or white."
        }), 400

    if slots.count("orange") != 2 or slots.count("white") != 2:
        return jsonify({
            "ok": False,
            "error": "The plan must contain two orange and two white balls."
        }), 400

    saved_plan = list(slots)
    current_slot_index = 0

    with semi_lock:
        semi_state["slot"] = 1
        semi_state["expected_color"] = saved_plan[0]
        semi_state["error"] = None

    return jsonify({
        "ok": True,
        "saved": True,
        "slots": saved_plan,
        "current_slot": 1
    })


@app.post("/api/camera/rotate")
def rotate_camera():
    global camera_rotation

    data = request.get_json(silent=True) or {}
    with camera_lock:
        if "rotation" in data:
            val = int(data["rotation"]) % 360
            if val not in (0, 90, 180, 270):
                return jsonify({
                    "ok": False,
                    "error": "Rotation must be 0, 90, 180, or 270."
                }), 400
            camera_rotation = val
        else:
            camera_rotation = (camera_rotation + 90) % 360

        rot = camera_rotation
        try:
            persist_vision_and_rotation()
        except Exception as exc:
            print(f"Could not save rotation: {exc}")

    return jsonify({
        "ok": True,
        "rotation": rot
    })


@app.get("/api/vision/mode")
def vision_mode_get():
    return jsonify({
        "ok": True,
        "camera_mode": vision_settings.get("camera_mode", "phone"),
        "arena_lines": bool(vision_settings.get("arena_lines", False)),
        "line_detect": bool(vision_settings.get("line_detect", True)),
        "line": ball_detector.latest_line,
    })


@app.post("/api/vision/mode")
def vision_mode_set():
    """Switch between the phone-on-robot camera and the bird's-eye camera,
    and toggle arena outline / green-line detection. Saved to disk."""
    global vision_settings
    data = request.get_json(silent=True) or {}
    new = deepcopy(vision_settings)
    if "camera_mode" in data:
        mode = str(data["camera_mode"])
        if mode not in ("phone", "birdseye"):
            return jsonify({"ok": False, "error": "camera_mode must be phone or birdseye."}), 400
        new["camera_mode"] = mode
    for key in ("arena_lines", "line_detect"):
        if key in data:
            new[key] = bool(data[key])
    if isinstance(data.get("line"), dict):
        for k in ("h_min", "h_max", "s_min", "s_max", "v_min", "v_max"):
            if k in data["line"]:
                new["line"][k] = max(0, min(179 if k.startswith("h") else 255, int(data["line"][k])))
    vision_settings = new
    ball_detector.update_settings(vision_settings)
    ball_detector.reset_tracking()
    try:
        persist_vision_and_rotation()
    except Exception as exc:
        print(f"Could not save vision mode: {exc}")
    return vision_mode_get()


@app.get("/api/vision/arena")
def vision_arena_get():
    """Current arena-mat colour range and which thirds ahead are inside."""
    return jsonify({"ok": True,
                    "arena_mat": ball_detector.settings.get("arena_mat"),
                    "side": _get_vision_snapshot().get("arena"),
                    "samples": len(ball_detector._mat_samples)})


@app.post("/api/vision/arena/learn")
def vision_arena_learn():
    """Learn the arena mat colour from the mat right beside the green line
    (always inside the arena). The floor outside is never sampled."""
    global vision_settings
    rng, why = ball_detector.learned_mat_range()
    if rng is None:
        return jsonify({"ok": False, "error": why}), 409
    new = deepcopy(vision_settings)
    new["arena_mat"] = rng
    vision_settings = new
    ball_detector.update_settings(vision_settings)
    try:
        persist_vision_and_rotation()
    except Exception as exc:
        print(f"Could not save arena colour: {exc}")
    return jsonify({"ok": True, "arena_mat": rng, "detail": why})


@app.post("/api/camera/start")
def start_camera():
    global camera, camera_running, CAMERA_SOURCE, latest_frame

    data = request.get_json(silent=True) or {}
    raw_source = str(
        data.get("url") or data.get("index") or CAMERA_SOURCE
    ).strip()

    is_url = raw_source.startswith(("http://", "https://", "rtsp://"))

    if is_url:
        device = raw_source
        # Background reader keeps only the newest frame -> no stream lag
        cap = LatestFrameGrabber(device)
    else:
        try:
            index = int(raw_source)
        except (TypeError, ValueError):
            return jsonify({
                "ok": False,
                "error": "Camera source must be an index (0) or http:// stream URL."
            }), 400

        device = (
            f"/dev/video{index}"
            if os.name == "posix"
            else index
        )
        cap = LatestFrameGrabber(device, backend=CAMERA_BACKEND, props={
            cv2.CAP_PROP_FRAME_WIDTH: 640,
            cv2.CAP_PROP_FRAME_HEIGHT: 480,
            cv2.CAP_PROP_FPS: 30,
        })

    if not cap.isOpened():
        cap.release()
        _swap_camera(None)
        return jsonify({
            "ok": False,
            "error": f"Could not open camera {device}."
        }), 500

    # Wait for the first frame outside camera_lock so the running feed and
    # other requests are not blocked while the new stream connects
    ok, frame = cap.wait_first_frame(timeout=6.0)
    if not ok or frame is None:
        cap.release()
        _swap_camera(None)
        return jsonify({
            "ok": False,
            "error": f"Camera {device} failed to capture a frame."
        }), 500

    frame = normalize_frame(frame, 640)
    ball_detector.reset_tracking()
    _swap_camera(cap, latest=frame.copy())
    with camera_lock:
        CAMERA_SOURCE = raw_source
    _ensure_vision_worker()

    return jsonify({
        "ok": True,
        "camera": camera_status()
    })


def _swap_camera(new_cap, latest=None):
    """Install new_cap as the active camera and release the previous one."""
    global camera, camera_running, latest_frame
    with camera_lock:
        old = camera
        camera = new_cap
        camera_running = new_cap is not None
        latest_frame = latest
    if old is not None and old is not new_cap:
        old.release()  # outside the lock: may wait for the reader thread
    with stream_cond:
        stream_cond.notify_all()


@app.post("/api/camera/stop")
def stop_camera():
    _swap_camera(None)
    ball_detector.reset_tracking()

    with detections_lock:
        latest_detections.clear()
        last_seen_ball.update({
            "color": None,
            "norm_x": 0.0,
            "area": 0,
            "seen_at": 0.0
        })

    return jsonify({"ok": True})


def _ensure_vision_worker():
    global vision_worker
    with camera_lock:
        if vision_worker is not None and vision_worker.is_alive():
            return
        vision_worker = threading.Thread(target=_vision_loop, daemon=True)
        vision_worker.start()


def _vision_loop():
    """
    Single processing loop: grab newest frame -> detect -> encode once.
    Runs whether or not anyone is watching, so autonomous mode always has
    fresh detections, and extra viewers cost no extra CPU.
    """
    global latest_frame, latest_jpeg, latest_jpeg_id

    last_id = 0
    last_cap = None
    while True:
        with camera_lock:
            cap = camera if camera_running else None

        if cap is None:
            time.sleep(0.1)
            continue
        if cap is not last_cap:
            last_cap, last_id = cap, 0

        ok, frame, last_id = cap.read_new(last_id, timeout=1.0)
        if not ok or frame is None:
            continue

        frame = normalize_frame(frame, 640)
        with camera_lock:
            if camera is not cap:
                continue  # camera was switched while we were reading
            latest_frame = frame

        try:
            output, detections = ball_detector.process_with_detections(frame)
        except Exception as exc:  # keep the stream alive on a bad frame
            print(f"Vision error: {exc}")
            continue

        now_ts = time.time()
        _persist_learned_arena(now_ts)
        with detections_lock:
            latest_detections[:] = detections
            if ball_detector.latest_robot is not None:
                latest_scene["robot"] = deepcopy(ball_detector.latest_robot)
                latest_scene["robot_seen_at"] = now_ts
            latest_scene["line"] = deepcopy(ball_detector.latest_line)
            latest_scene["arena"] = deepcopy(ball_detector.latest_arena_side)
            dropoff = ball_detector.latest_dropoff
            if dropoff is not None and not dropoff.get("held") and not dropoff.get("inferred"):
                latest_scene["dropoff"] = _strip_zone(dropoff)
                latest_scene["dropoff_seen_at"] = now_ts
            pickup = ball_detector.latest_pickup
            if pickup is not None and not pickup.get("held") and not pickup.get("inferred"):
                latest_scene["pickup"] = _strip_zone(pickup)
                latest_scene["pickup_seen_at"] = now_ts
            if detections:
                top_ball = detections[0]
                last_seen_ball.update({
                    "color": top_ball["color"],
                    "norm_x": float(top_ball.get("norm_x", 0.0)),
                    "area": int(top_ball.get("area", 0)),
                    "seen_at": now_ts
                })

        # Only encode if someone is actually watching (skip if no viewers)
        with stream_cond:
            has_viewers = stream_viewers > 0

        if has_viewers:
            ok, encoded = cv2.imencode(
                ".jpg",
                output,
                [cv2.IMWRITE_JPEG_QUALITY, 55]  # reduced from 75 for speed
            )
            if ok:
                with stream_cond:
                    latest_jpeg = encoded.tobytes()
                    latest_jpeg_id += 1
                    stream_cond.notify_all()


def generate_frames():
    # Each viewer always gets the newest frame; a slow browser skips frames
    # instead of falling further and further behind.
    global stream_viewers
    with stream_cond:
        stream_viewers += 1
    last_sent = -1
    try:
        while True:
            with stream_cond:
                stream_cond.wait_for(
                    lambda: latest_jpeg_id != last_sent and latest_jpeg is not None,
                    timeout=1.0
                )
                jpeg = latest_jpeg
                jpeg_id = latest_jpeg_id

            if jpeg is None or jpeg_id == last_sent:
                continue
            last_sent = jpeg_id
            if not camera_running:
                continue

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + jpeg
                + b"\r\n"
            )
    finally:
        with stream_cond:
            stream_viewers -= 1


@app.get("/video_feed")
def video_feed():
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


def get_semi_readiness():
    slot_num = current_slot_index + 1
    expected_color = saved_plan[current_slot_index]
    telem = get_telemetry_snapshot()

    with detections_lock:
        current_dets = deepcopy(latest_detections)
        locked = deepcopy(last_seen_ball)

    now = time.time()
    if current_dets:
        active_ball = {
            "color": current_dets[0]["color"],
            "norm_x": float(current_dets[0].get("norm_x", 0.0)),
            "source": "live",
            "age": 0.0
        }
    elif locked["color"] and (now - locked["seen_at"]) <= 6.0:
        active_ball = {
            "color": locked["color"],
            "norm_x": float(locked["norm_x"]),
            "source": "locked",
            "age": round(now - locked["seen_at"], 1)
        }
    else:
        active_ball = None

    if active_ball is None:
        color_match = "unknown"
        alignment = "unknown"
    else:
        color_match = "match" if active_ball["color"] == expected_color else "mismatch"
        nx = active_ball["norm_x"]
        if abs(nx) <= 0.28:
            alignment = "centered"
        elif nx < -0.28:
            alignment = "steer_left"
        else:
            alignment = "steer_right"

    return {
        "slot": slot_num,
        "expected_color": expected_color,
        "profile": active_profile(),
        "pickup_range": telem.get("pickup_range"),
        "pickup_gate": active_gate(),
        "pickup_ranges": {p: range_summary(p) for p in PICKUP_PROFILES},
        "ball": active_ball,
        "color_match": color_match,
        "alignment": alignment,
        "distance_cm": telem.get("distance_cm"),
        "pickup_status": telem.get("pickup_status", "NO_SIGNAL")
    }


@app.get("/api/semi/status")
def get_semi_status():
    with semi_lock:
        semi_copy = deepcopy(semi_state)

    return jsonify({
        "ok": True,
        "semi": semi_copy,
        "readiness": get_semi_readiness(),
        "plan": saved_plan,
        "current_slot": current_slot_index + 1
    })


@app.get("/api/semi/poses")
def get_semi_poses():
    return jsonify({
        "ok": True,
        "poses": deepcopy(poses_config)
    })


@app.post("/api/semi/poses")
def update_semi_poses():
    global poses_config

    data = request.get_json(silent=True) or {}

    try:
        updated = deepcopy(poses_config)
        for key in ("home", "hover", "grasp_open", "grasp_close", "lift", "place_approach", "place_drop"):
            if key in data:
                arr = data[key]
                if not isinstance(arr, list) or len(arr) != 4:
                    raise ValueError(f"{key} must be a list of 4 angles.")
                updated[key] = [max(0, min(180, int(v))) for v in arr]

        if isinstance(data.get("slots"), dict):
            for slot_key in ("1", "2", "3", "4"):
                if slot_key in data["slots"]:
                    for pose_name in ("approach", "drop"):
                        if pose_name in data["slots"][slot_key]:
                            arr = data["slots"][slot_key][pose_name]
                            if not isinstance(arr, list) or len(arr) != 4:
                                raise ValueError(
                                    f"Slot {slot_key} {pose_name} must have 4 angles."
                                )
                            updated["slots"][slot_key][pose_name] = [
                                max(0, min(180, int(v))) for v in arr
                            ]

        if "step_delay" in data:
            updated["step_delay"] = max(0.1, float(data["step_delay"]))

        poses_config = updated
        save_poses_to_disk()

        return jsonify({
            "ok": True,
            "poses": deepcopy(poses_config)
        })
    except Exception as exc:
        return jsonify({
            "ok": False,
            "error": str(exc)
        }), 400


def run_semi_phase_worker(slot_num, target_color, phase="pickup", pickup_range=None):
    global current_slot_index

    delay = poses_config.get("step_delay", 0.45)
    _, hover_pose, grasp_open_pose = get_active_pickup_poses(pickup_range)

    grasp_close_pose = list(poses_config["grasp_close"])
    grasp_close_pose[0] = grasp_open_pose[0]
    grasp_close_pose[1] = grasp_open_pose[1]
    grasp_close_pose[2] = grasp_open_pose[2]

    lift_pose = list(poses_config["lift"])
    lift_pose[0] = hover_pose[0]
    lift_pose[1] = hover_pose[1]
    lift_pose[2] = hover_pose[2]

    # Single universal drop poses (operator drives robot to align with target slot)
    fallback_slot = poses_config.get("slots", {}).get("1", {})
    place_approach = poses_config.get("place_approach") or fallback_slot.get("approach", lift_pose)
    place_drop = poses_config.get("place_drop") or fallback_slot.get("drop", place_approach)

    if phase == "pickup":
        sequence = [
            ("stopping_base", None),
            ("hover", hover_pose),
            ("grasp_open", grasp_open_pose),
            ("grasp_close", grasp_close_pose),
            ("lift", lift_pose)
        ]
    else:
        sequence = [
            ("stopping_base", None),
            ("place_approach", place_approach),
            ("place_drop", place_drop),
            ("return_home", poses_config["home"])
        ]

    try:
        for step_name, pose in sequence:
            with semi_lock:
                semi_state["step"] = step_name
                if pose is not None:
                    semi_state["current_pose"] = list(pose)

            if step_name == "stopping_base":
                send_serial_raw("STOP")
                time.sleep(0.15)
            else:
                send_arm_pose(pose, delay)

        if phase == "pickup":
            with semi_lock:
                semi_state["busy"] = False
                semi_state["holding"] = True
                semi_state["step"] = "holding"
                semi_state["error"] = None
        else:
            next_idx = (slot_num % 4)
            current_slot_index = next_idx
            with semi_lock:
                semi_state["busy"] = False
                semi_state["holding"] = False
                semi_state["step"] = "idle"
                semi_state["slot"] = next_idx + 1
                semi_state["expected_color"] = saved_plan[next_idx]
                semi_state["error"] = None

    except Exception as exc:
        with semi_lock:
            semi_state["busy"] = False
            semi_state["step"] = "error"
            semi_state["error"] = str(exc)


@app.post("/api/semi/grab")
def trigger_grab_and_sort():
    global current_slot_index

    data = request.get_json(silent=True) or {}
    force = bool(data.get("force", False))
    pickup_only = bool(data.get("pickup_only", False))

    if "slot" in data:
        try:
            requested_slot = int(data["slot"])
            if requested_slot not in (1, 2, 3, 4):
                raise ValueError
            current_slot_index = requested_slot - 1
        except (TypeError, ValueError):
            return jsonify({
                "ok": False,
                "error": "Slot must be 1, 2, 3, or 4."
            }), 400

    slot_num = current_slot_index + 1
    expected_color = saved_plan[current_slot_index]

    with semi_lock:
        if semi_state["busy"]:
            return jsonify({
                "ok": False,
                "error": f"Arm macro already running ({semi_state['step']})."
            }), 409
        is_holding = bool(semi_state.get("holding", False))

    with serial_lock:
        if not serial_conn or not serial_conn.is_open:
            return jsonify({
                "ok": False,
                "error": "Arduino is not connected."
            }), 409

    pickup_range, range_note = None, None
    if is_holding and not pickup_only:
        phase = "place"
        with semi_lock:
            pickup_range = semi_state.get("range")   # lift height of the pickup
    else:
        phase = "pickup"
        # The ultrasonic reading decides the range: close or long window only
        telem = get_telemetry_snapshot()
        status = telem.get("pickup_status")
        if status == "READY_TO_PICKUP" and telem.get("pickup_range"):
            pickup_range = telem["pickup_range"]
        elif status in ("NO_SIGNAL", "OFFLINE"):
            pickup_range = active_profile()
            range_note = f"No ultrasonic reading - using {PROFILE_LABEL[pickup_range].lower()}."
        else:
            d = telem.get("distance_cm")
            seen = f"{d:.1f} cm" if isinstance(d, (int, float)) and d < 400 else "no ball"
            return jsonify({
                "ok": False,
                "range_required": True,
                "error": f"Ball not in a pickup range (sensor: {seen}). "
                         f"Drive until it's in {_windows_text()}."
            }), 409
        readiness = get_semi_readiness()
        if readiness["color_match"] == "mismatch" and not force:
            seen = readiness["ball"]["color"].upper()
            return jsonify({
                "ok": False,
                "mismatch": True,
                "seen_color": readiness["ball"]["color"],
                "expected_color": expected_color,
                "error": f"Detected {seen} ball, but Target #{slot_num} expects {expected_color.upper()}."
            }), 409

    with semi_lock:
        semi_state["busy"] = True
        semi_state["step"] = "starting"
        semi_state["slot"] = slot_num
        semi_state["expected_color"] = expected_color
        semi_state["error"] = None
        if phase == "pickup":
            semi_state["range"] = pickup_range

    worker = threading.Thread(
        target=run_semi_phase_worker,
        args=(slot_num, expected_color, phase, pickup_range),
        daemon=True
    )
    worker.start()

    return jsonify({
        "ok": True,
        "started": True,
        "phase": phase,
        "slot": slot_num,
        "color": expected_color,
        "range": pickup_range,
        "range_label": PROFILE_LABEL.get(pickup_range),
        "note": range_note
    })

def _log_auto(message):
    """Every auto decision to the app log (journalctl -u mexeringhoy) with what
    the robot saw, so a run can be checked afterwards."""
    try:
        snap = _get_vision_snapshot()
        tel = get_telemetry_snapshot()
        balls = " ".join("%s(%+.2f,%s,r%s)" % (b["color"][0], b.get("norm_x", 0.0), b["y"], b.get("radius"))
                         for b in snap["balls"][:3]) or "-"
        ln = snap.get("line")
        line = "-" if not ln else "%+.2f/%+.2f" % (ln["offset"], ln.get("far_offset", ln["offset"]))
        ar = snap.get("arena")
        bars = "-" if not ar else "%.2f/%.2f/%.2f" % (ar["left"], ar["center"], ar["right"])
        print("[auto] %s || balls %s | line %s | bars %s | us %s %s"
              % (message, balls, line, bars, tel.get("distance_cm"), tel.get("pickup_status")), flush=True)
    except Exception as exc:
        print("[auto] %s (no details: %s)" % (message, exc), flush=True)


def _set_auto(step=None, progress=None, slot=None, color=None, message=None, error=None, running=None):
    with auto_lock:
        if running is not None:
            auto_state["running"] = running
        if step is not None:
            auto_state["step"] = step
        if progress is not None:
            auto_state["progress"] = int(max(0, min(100, progress)))
        if slot is not None:
            auto_state["slot"] = slot
        if color is not None:
            auto_state["expected_color"] = color
        if message is not None:
            if message != auto_state.get("message"):
                _log_auto(message)
            auto_state["message"] = message
        auto_state["error"] = error


# ---------------------------------------------------------------------------
# AUTONOMOUS MODE
#
# Coordinates: everything is steered in the robot's own frame, measured in
# ArUco-marker widths (forward, side; +side = robot's right). Because both the
# robot and its target are seen in the same camera frame, this works with a
# hand-held camera that moves or zooms: only their relative position matters.
# ---------------------------------------------------------------------------

ROBOT_POSE_MAX_AGE = 0.5      # s: older robot pose = treat as not visible
ZONE_MAX_AGE = 3.0            # s: keep using a zone briefly after it is occluded
LOST_ABORT_S = 120.0          # s: give up only after this long without the robot/target

DRIVE = {
    "wheel_min": 105,         # PWM: lowered so slow creep pulses don't lurch (raise to 110 if motors stall)
    "fwd_min": 105,           # PWM: slowest reliable forward speed
    "fwd_max": 145,           # PWM: cruise speed far from the target
    "ball_fwd_max": 112,      # PWM: gentle top speed when approaching a ball
    "ball_ramp": 1.5,         # marker widths to slow down over before the creep zone (the camera only sees ~6 widths)
    "ball_step_min_s": 0.10,  # shortest mid-range step (right at the edge of the creep zone)
    "ball_step_max_s": 0.14,  # max mid-range step duration
    "far_fwd_max": 140,       # PWM: top speed while the ball is still far (ramps down to fwd_min near it)
    "far_step_max_s": 0.55,   # s: longest step while the ball is far (ramps down to ball_step_min_s)
    "turn_min": 112,          # PWM: gentle spin speed
    "turn_max": 150,
    "ball_turn_max": 122,     # PWM: slow spin while aiming at a ball
    "reverse": 110,
    "turn_in_place_rad": 0.40,
    "kp_steer": 85.0,
    "ki_trim": 12.0,
    "trim_max": 45.0,
    "loop_s": 0.10,
    "turn_pulse_s": 0.07,     # shorter spin step so it doesn't overshoot the ball
    "creep_max_s": 0.7,
    "slow_within": 2.0,       # creep zone (tiny taps): within this many marker widths of the ball (~19 cm). Was 5 = most of the view
    "creep_pwm": 105,
    "creep_pulse_min_s": 0.035,  # tiny tap forward near the ball
    "creep_pulse_max_s": 0.065,
    "creep_settle_s": 0.22,      # full stop between steps so momentum dies out
    "creep_extra_pwm_max": 8.0,
    "creep_extra_s_max": 0.03,
}

ULTRASONIC_MOUNT = "chassis"   # "chassis" (pivots robot) or "arm" (sweeps Servo 1)

ULTRASONIC_SCAN = {
    "angles_deg": [-45, -30, -15, 0, 15, 30, 45],  # relative to forward (0 deg)
    "step_deg": 15,
    "turn_step_s": 0.11,       # seconds at DRIVE["turn_min"] to pivot 15 deg (tune on your floor)
    "settle_s": 0.08,          # wait after stopping so old echoes die out
    "samples_per_angle": 3,    # median of 3 fresh pings per angle
    "min_cm": 3.0,
    "max_cm": 110.0,           # ignore arena walls farther than this
    "cluster_jump_cm": 6.0,    # max distance jump between adjacent angles in same object
    "max_ball_steps": 3,       # 1-3 steps wide = ball; 4+ steps = flat wall
}

# Remembers closest angle across consecutive turns so the robot never loses its trace
_us_trace = {
    "turn": 0,
    "last_best_angle": 0.0,
    "last_best_cm": None,
    "last_side": 0,            # -1 = left, +1 = right, 0 = center
    "history": []              # list of {"turn", "angle_deg", "distance_cm"}
}


def reset_ultrasonic_trace():
    _us_trace["turn"] = 0
    _us_trace["last_best_angle"] = 0.0
    _us_trace["last_best_cm"] = None
    _us_trace["last_side"] = 0
    _us_trace["history"].clear()


def _read_ultrasonic_median(samples=3, timeout_s=0.45):
    """Wait for fresh D telemetry readings at the current angle and return their median."""
    time.sleep(ULTRASONIC_SCAN["settle_s"])
    readings = []
    last_ts = 0.0
    deadline = time.time() + timeout_s

    while len(readings) < samples and time.time() < deadline:
        if auto_stop_event.is_set():
            break
        with telemetry_lock:
            ts = telemetry_state["distance_updated_at"]
            cm = telemetry_state["distance_cm"]
        if ts > last_ts and cm is not None:
            last_ts = ts
            if ULTRASONIC_SCAN["min_cm"] <= cm <= ULTRASONIC_SCAN["max_cm"]:
                readings.append(float(cm))
        time.sleep(0.025)

    if not readings:
        return None
    readings.sort()
    return round(readings[len(readings) // 2], 1)


def _pivot_steps(steps):
    """Pivot chassis by discrete 15-deg increments (+ = right, - = left)."""
    if steps == 0:
        return
    pwm = DRIVE["turn_min"]
    left_pwm = pwm if steps > 0 else -pwm
    right_pwm = -pwm if steps > 0 else pwm
    duration = abs(steps) * ULTRASONIC_SCAN["turn_step_s"]
    send_serial_raw(f"M,{left_pwm},{right_pwm}")
    time.sleep(duration)
    send_serial_raw("STOP")
    time.sleep(0.06)


def _detect_ball_cluster(scan_map):
    """
    Group valid readings into contiguous angular clusters, reject wide walls,
    and return (best_angle_deg, best_cm, enriched_scan_map).
    """
    valid_pts = [p for p in scan_map if p["distance_cm"] is not None]
    if not valid_pts:
        return None, None, scan_map

    clusters = []
    current = [valid_pts[0]]
    for pt in valid_pts[1:]:
        prev = current[-1]
        angle_gap = abs(pt["angle_deg"] - prev["angle_deg"])
        dist_gap = abs(pt["distance_cm"] - prev["distance_cm"])
        if angle_gap <= ULTRASONIC_SCAN["step_deg"] * 1.5 and dist_gap <= ULTRASONIC_SCAN["cluster_jump_cm"]:
            current.append(pt)
        else:
            clusters.append(current)
            current = [pt]
    clusters.append(current)

    # Prefer narrow clusters (balls) over wide clusters (walls)
    ball_like = [c for c in clusters if len(c) <= ULTRASONIC_SCAN["max_ball_steps"]]
    candidates = ball_like if ball_like else clusters

    # Pick the cluster with the closest minimum distance
    best_cluster = min(candidates, key=lambda c: min(p["distance_cm"] for p in c))

    # Inverse-distance weighted centroid angle points at the sphere's closest tangent
    weights = [1.0 / max(1.0, p["distance_cm"]) for p in best_cluster]
    best_angle = round(
        sum(p["angle_deg"] * w for p, w in zip(best_cluster, weights)) / sum(weights),
        1
    )
    best_cm = round(min(p["distance_cm"] for p in best_cluster), 1)

    best_angles_set = {p["angle_deg"] for p in best_cluster}
    for p in scan_map:
        p["in_cluster"] = p["angle_deg"] in best_angles_set

    return best_angle, best_cm, scan_map


def ultrasonic_sweep_and_aim(aim=True):
    """
    Sweep across ULTRASONIC_SCAN['angles_deg'], build a 1D angular distance map,
    save it to auto_state['ultrasonic_map'], trace closest angle across turns,
    and optionally turn the robot to face the detected ball cluster.
    """
    send_serial_raw("STOP")
    angles = ULTRASONIC_SCAN["angles_deg"]
    scan_map = []

    if ULTRASONIC_MOUNT == "arm":
        for rel_deg in angles:
            if auto_stop_event.is_set():
                return None, None
            servo_deg = max(0, min(180, 90 - rel_deg))
            send_serial_raw(f"S,1,{servo_deg}")
            time.sleep(0.14)
            dist = _read_ultrasonic_median(ULTRASONIC_SCAN["samples_per_angle"])
            scan_map.append({"angle_deg": rel_deg, "distance_cm": dist, "in_cluster": False})
        send_serial_raw("S,1,90")
    else:
        # Order scan left-to-right; bias start side toward last known ball direction
        ordered = list(angles) if _us_trace["last_side"] <= 0 else list(reversed(angles))
        current_rel = 0
        for target_rel in ordered:
            if auto_stop_event.is_set():
                return None, None
            delta_steps = round((target_rel - current_rel) / ULTRASONIC_SCAN["step_deg"])
            _pivot_steps(delta_steps)
            current_rel += delta_steps * ULTRASONIC_SCAN["step_deg"]
            dist = _read_ultrasonic_median(ULTRASONIC_SCAN["samples_per_angle"])
            scan_map.append({"angle_deg": current_rel, "distance_cm": dist, "in_cluster": False})
        scan_map.sort(key=lambda p: p["angle_deg"])

    best_angle, best_cm, scan_map = _detect_ball_cluster(scan_map)
    _us_trace["turn"] += 1

    # Fallback: if this sweep missed the ball, steer slightly toward last traced angle
    used_memory = False
    if best_angle is None and _us_trace["last_best_cm"] is not None:
        best_angle = round(_us_trace["last_best_angle"] * 0.6, 1)
        best_cm = _us_trace["last_best_cm"]
        used_memory = True
    elif best_angle is not None:
        _us_trace["last_best_angle"] = best_angle
        _us_trace["last_best_cm"] = best_cm
        _us_trace["last_side"] = -1 if best_angle < -5 else (1 if best_angle > 5 else 0)
        _us_trace["history"].append({
            "turn": _us_trace["turn"],
            "angle_deg": best_angle,
            "distance_cm": best_cm
        })
        del _us_trace["history"][:-12]

    with auto_lock:
        auto_state["ultrasonic_map"] = {
            "turn": _us_trace["turn"],
            "points": scan_map,
            "best_angle": best_angle,
            "best_cm": best_cm,
            "used_memory": used_memory,
            "history": list(_us_trace["history"])
        }

    # Turn robot from end of sweep directly to best_angle
    if aim and best_angle is not None and not auto_stop_event.is_set():
        if ULTRASONIC_MOUNT == "chassis":
            end_rel = ordered[-1]
            correction_steps = round((best_angle - end_rel) / ULTRASONIC_SCAN["step_deg"])
            _pivot_steps(correction_steps)
        else:
            correction_steps = round(best_angle / ULTRASONIC_SCAN["step_deg"])
            _pivot_steps(correction_steps)
    elif ULTRASONIC_MOUNT == "chassis":
        # Return to center heading if nothing was found
        end_rel = ordered[-1]
        _pivot_steps(round(-end_rel / ULTRASONIC_SCAN["step_deg"]))

    return best_angle, best_cm

# Final check before grabbing a ball (auto mode). Once the gripper is close,
# the robot only grabs when ALL of these agree:
#   1. orientation: the robot points at the ball and the ball is centred
#      between the jaws (camera),
#   2. surroundings: no other ball in the jaws' path or right beside the
#      target (camera),
#   3. the ultrasonic sensor reports READY_TO_PICKUP (calibrated window).
# Every pickup starts by driving up to the pickup zone (no ball search on the way)
ZONE_DRIVE = {
    "stop_before": 0.8,   # stop the gripper this many marker widths before the zone edge
    "near_enough": 0.8,   # already within this of that spot: don't drive
    # Fast start: if, leaving the START zone, the robot already points at the
    # pickup zone, it first drives straight (no stop-and-measure) for this
    # long, then the normal approach finishes the drive.
    "start_dash_s": 1.5,
    "start_dash_pwm": 150,           # PWM for both wheels during the dash
    "start_dash_max_heading": 0.15,  # rad (~9 deg): counts as "already aimed"
    "start_dash_min_ahead": 3.0,     # marker widths: zone must be at least this far ahead
    "start_dash_max_ahead": 10.0,    # marker widths: farther than this = probably a
                                     # miscalculated distance, so don't dash (it could
                                     # run into a ball): use the careful approach
}

FINAL = {
    "near": 0.9,                 # marker widths before the grasp point: "close"
    "max_heading_rad": 0.17,     # ~10 deg: robot must point at the ball
    "jaw_half_width_r": 3.0,     # jaw corridor half-width, in ball radii
    "corridor_behind": 1.2,      # corridor starts this far before the grasp point
    "corridor_ahead_r": 1.8,     # ...and ends this many ball radii past it (a ball
                                 # touching the back of the target isn't caught)
    "confirm_creep_s": 0.35,     # extra creeping allowed while waiting for the ultrasonic
    "max_disagree": 2,           # camera says "there", sensor never READY: retries
    "hidden_ok_s": 1.5,          # ball hidden by the jaws: last good check this recent
}

# Ultrasonic lock-on (auto ball pickup). The camera sees the robot's ArUco
# marker from an angle and the marker sits above the robot, so the camera's
# idea of "where the gripper is" can be off by a few cm - different at every
# angle. The ultrasonic sensor sits at the gripper and measures the real
# distance. Once the camera sees the ball roughly ahead and the sensor sees it
# too, the robot drives straight in on the sensor alone (slowly, in one smooth
# move) and grabs at READY - no camera lining-up cycles near the ball.
US_LOCK = {
    "max_cm": 35.0,            # start locking on within this distance
    "max_bearing_rad": 0.35,   # ~20 deg: ball roughly ahead (camera)
    "ball_radius_cm": 2.0,     # ping-pong ball: converts marker units to cm
    "agree_cm": 10.0,          # sensor vs camera distance may differ this much...
    "agree_frac": 0.5,         # ...or this fraction of the reading
    "pwm_near": 112,           # drive power right before the READY window
    "pwm_far": 116,            # drive power at max_cm
    "kp_steer": 40.0,          # gentle camera steering while locked (PWM/rad)
    "steer_max": 25.0,
    "near_stall_s": 0.4,       # ...and stop pushing after this long there (don't shove the ball)
    "near_stall_cm": 3.0,      # stalled this close to the READY distance: let the camera decide
    "stall_s": 1.2,            # distance not shrinking for this long: give up
    "jump_cm": 6.0,            # reading jumps up this much: ball left the beam
    "lost_bearing_rad": 0.6,   # camera sees the ball this far off: give up
    "timeout_s": 12.0,
    "cooldown_s": 1.5,         # after giving up, camera steering only this long
    # Sweep: find the ball's real direction with the sensor's beam
    "scan_max_rad": 0.6,       # turn at most this far each way looking for the beam edge
    "scan_pulse_s": 0.08,      # spin pulse per step
    "scan_pwm": 145,           # spin power for the sweep (the slowest spin doesn't start the wheels)
    "scan_pwm_max": 185,       # raised step by step up to this while the robot doesn't turn
    "scan_settle_s": 1.0,      # after every sweep step: stand still this long so the
                               # sensor gives a fresh, steady reading before looking on
    "lost_wait_s": 1.0,        # ultrasonic lost the ball: wait this long before looking again
    "long_retries": 3,         # too-long readings in a row handled by camera steps before giving up
    "aim_tol_rad": 0.035,      # ~2 deg: close enough to the sweep's centre
    "kp_hold": 60.0,           # PWM per rad: hold the swept heading while driving in
}

auto_pose_info = {"waiting_for": None}


def _strip_zone(zone):
    if zone is None:
        return None
    return {k: v for k, v in zone.items() if k not in ("text_mask", "quad", "_bbox_f")}


def load_robot_geometry():
    global robot_geometry
    merged = deepcopy(DEFAULT_ROBOT_GEOMETRY)
    merged["drive_trim"] = 0.0
    merged["camera_lag_s"] = 1.0    # camera -> detection delay (s), see _camera_lag
    if ROBOT_GEOMETRY_FILE.exists():
        try:
            with open(ROBOT_GEOMETRY_FILE, "r", encoding="utf-8") as file:
                data = json.load(file)
            for key in merged:
                if key in data:
                    merged[key] = float(data[key])
        except Exception as exc:
            print(f"Could not load robot geometry: {exc}")
    robot_geometry = merged
    ball_detector.set_robot_geometry(robot_geometry)


def save_robot_geometry():
    temporary = ROBOT_GEOMETRY_FILE.with_suffix(".tmp")
    with open(temporary, "w", encoding="utf-8") as file:
        json.dump(robot_geometry, file, indent=4)
    temporary.replace(ROBOT_GEOMETRY_FILE)
    ball_detector.set_robot_geometry(robot_geometry)


_arena_saved = {"at": 0.0}


def _persist_learned_arena(now_ts):
    """Vision re-learns the arena mat colour (inside only, beside the line):
    save it to vision_settings.json, at most every 30 s."""
    global vision_settings
    if now_ts - _arena_saved["at"] < 30.0:
        return
    _arena_saved["at"] = now_ts
    learned = ball_detector.settings.get("arena_mat")
    if not learned or learned == vision_settings.get("arena_mat"):
        return
    new = deepcopy(vision_settings)
    new["arena_mat"] = dict(learned)
    vision_settings = new
    try:
        persist_vision_and_rotation()
        print(f"Arena mat colour re-learned (inside only): {learned}", flush=True)
    except Exception as exc:
        print(f"Could not save arena colour: {exc}")


def _get_vision_snapshot():
    now = time.time()
    with detections_lock:
        robot_age = now - latest_scene["robot_seen_at"]
        return {
            "now": now,
            "balls": deepcopy(latest_detections),
            "robot": deepcopy(latest_scene["robot"]) if robot_age <= ROBOT_POSE_MAX_AGE else None,
            "robot_seen_at": latest_scene["robot_seen_at"],
            "dropoff": deepcopy(latest_scene["dropoff"])
            if (now - latest_scene["dropoff_seen_at"] <= ZONE_MAX_AGE) else None,
            "pickup": deepcopy(latest_scene["pickup"])
            if (now - latest_scene["pickup_seen_at"] <= ZONE_MAX_AGE) else None,
            "line": deepcopy(latest_scene.get("line")) if (
                latest_scene.get("line") and now - latest_scene["line"]["ts"] <= 0.6) else None,
            # Share of arena mat (inside) in the left / centre / right of the view ahead
            "arena": deepcopy(latest_scene.get("arena")) if (
                latest_scene.get("arena") and now - latest_scene["arena"]["ts"] <= 0.6) else None,
        }


def _camera_lag():
    """Seconds between something happening and the vision result showing it
    (stream delay + processing). Tune "camera_lag_s" in robot_geometry.json."""
    return max(0.0, float(robot_geometry.get("camera_lag_s", 1.0)))


def _wait_fresh_pose(after_ts, timeout=0.35):
    """Wait until the camera shows the scene as it was at after_ts or later.
    A pose processed right after after_ts still comes from an older frame
    (camera lag), so wait for one processed at least camera_lag_s later -
    otherwise the robot reacts to where it was, not where it is."""
    target = after_ts + _camera_lag()
    deadline = target + timeout
    while time.time() < deadline and not auto_stop_event.is_set():
        with detections_lock:
            if latest_scene["robot_seen_at"] >= target:
                return True
        time.sleep(0.015)
    return False


def _wrap_angle_rad(a):
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


def _in_bbox(x, y, bbox, margin=0.0):
    bx, by, bw, bh = bbox
    return (bx - margin) <= x <= (bx + bw + margin) and (by - margin) <= y <= (by + bh + margin)


def _in_zone(x, y, zone, margin=0.0):
    """Is the point inside the zone's real (tilted) outline, or within
    `margin` pixels of it?"""
    poly = zone.get("poly")
    if not poly:
        return _in_bbox(x, y, zone["bbox"], margin)
    contour = np.asarray(poly, dtype=np.float32).reshape(-1, 1, 2)
    return cv2.pointPolygonTest(contour, (float(x), float(y)), True) >= -margin


def _focus(*items):
    """Tell the vision what the current step needs to see (None = all)."""
    ball_detector.set_focus(None if items == (None,) else set(items))


def _rel(robot, x, y):
    return BallDetector.image_to_robot(robot, x, y)


# Arena fence (auto mode). The arena is a printed tarpaulin with a white
# unprinted border; the vision finds the printed area (see vision.py
# _update_arena). Near the edge nothing is refused - the edge estimate isn't
# accurate enough, and the zones sit right at the edge anyway. Only when the
# robot has FULLY crossed the border (its centre and every body corner the
# camera can see are outside the printed area) does auto mode stop what it
# is doing and drive back in, towards the middle of the arena.
FENCE = {
    "max_age_s": 1.5,        # arena older than this: unknown, do nothing
    "back_in": 0.5,          # back in when the robot centre is this many marker widths inside
    "aim_rad": 0.35,         # turn towards the arena middle until within this
    "drive_s": 0.30,         # forward pulse while driving back in
    "max_steps": 30,         # moves allowed to get back in before auto mode stops
}
_fence_state = {"returning": False, "last_msg": 0.0}


def _fence_robot():
    """Fresh robot pose and a fresh arena, or (None, None)."""
    arena = ball_detector.latest_arena
    if arena is None or time.time() - arena["ts"] > FENCE["max_age_s"]:
        return None, None
    with detections_lock:
        robot = deepcopy(latest_scene["robot"])
        seen_at = latest_scene["robot_seen_at"]
    if robot is None or time.time() - seen_at > ROBOT_POSE_MAX_AGE:
        return None, None
    return robot, arena

def _edge_d(robot, f, s):
    return None


def _fully_outside(robot):
    return False


def _return_to_arena():
    return


MOTOR_TRIM = {
    "left_fwd": 1.00,   # lower this (e.g. 0.88) if the robot curves RIGHT when driving forward
    "right_fwd": 1.00,  # lower this (e.g. 0.88) if the robot curves LEFT when driving forward
    "left_rev": 1.00,
    "right_rev": 1.00,
}

def _apply_wheel_floor(left, right):
    """Keep every driven wheel at or above DRIVE["wheel_min"] PWM.
    Steering is added to one wheel and taken from the other (e.g. 115 - 70
    = 45), and a motor below its start power only whines - the robot doesn't
    move. Driving straight/curving (same direction): shift BOTH wheels up so
    the left-right difference (the steering) is kept. Spinning on the spot:
    each wheel's power is raised to the floor."""
    floor = DRIVE["wheel_min"]
    if left == 0 and right == 0:
        return left, right
    if left * right > 0:                       # both forward or both reverse
        sign = 1 if left > 0 else -1
        lo = min(abs(left), abs(right))
        if lo < floor:
            lift = floor - lo
            left = sign * min(255, abs(left) + lift)
            right = sign * min(255, abs(right) + lift)
    else:                                      # spin / pivot: floor each moving wheel
        if left != 0 and abs(left) < floor:
            left = floor if left > 0 else -floor
        if right != 0 and abs(right) < floor:
            right = floor if right > 0 else -floor
    return left, right


def _motors(left, right):
    left = int(max(-255, min(255, round(left))))
    right = int(max(-255, min(255, round(right))))
    left, right = _apply_wheel_floor(left, right)
    if (auto_state.get("running") and not _fence_state["returning"]
            and (left != 0 or right != 0)):
        robot, _ = _fence_robot()
        if robot is not None and _fully_outside(robot):
            _return_to_arena()
            return        # this command was planned from the old position: the caller re-plans
    send_serial_raw(f"M,{left},{right}")


def _stop():
    send_serial_raw("STOP")


def _timed_motion(left, right, seconds):
    _motors(left, right)
    end = time.time() + seconds
    while time.time() < end and not auto_stop_event.is_set():
        time.sleep(0.02)
    _stop()


def _wait_status(message):
    """Show why the robot is paused (without overwriting progress)."""
    if auto_pose_info.get("waiting_for") != message:
        auto_pose_info["waiting_for"] = message
        _set_auto(message=message)


def _jaw_intruders(snap, robot, target_xy, goal_f, goal_s):
    """Other balls in the gripper's path or right beside the target:
    [(ball, f, s)] in robot coordinates (marker widths)."""
    r = float(robot_geometry.get("ball_radius_ratio", 0.25))
    half_w = FINAL["jaw_half_width_r"] * r
    f_lo = goal_f - FINAL["corridor_behind"]
    f_hi = goal_f + FINAL["corridor_ahead_r"] * r
    near_px = float(robot["marker_px"]) * r * 0.8      # same detection as the target
    out = []
    for b in snap["balls"]:
        if math.hypot(b["x"] - target_xy[0], b["y"] - target_xy[1]) < near_px:
            continue
        f, s = _rel(robot, b["x"], b["y"])
        if f_lo <= f <= f_hi and abs(s - goal_s) <= half_w:
            out.append((b, f, s))
    out.sort(key=lambda item: item[1])
    return out


def _final_check(snap, robot, target, f, s, e_f, e_s, goal_f, goal_s, tol_f, tol_s, status, us_alive):
    """
    Decide what to do near a ball. Returns {"kind", "msg", "heading_ok",
    "clear", ...}. kinds:
      skip          - not close yet (normal driving)
      far_ready     - ultrasonic READY/close while the camera says the ball is far
      crowded       - another ball in the jaws' path / beside the target
      turn_away     - close but not pointing at the ball
      steer         - close, still lining up (normal driving continues)
      confirm_creep - camera: ball at the grasp point, ultrasonic not READY yet
      vision_only   - ultrasonic not working: camera check alone passed
      grab          - orientation OK, surroundings clear, ultrasonic READY
    """
    g = robot_geometry
    pivot = g["pivot_forward"]
    d_f = f - pivot
    dist = math.hypot(d_f, s)
    alpha = math.atan2(s, d_f)
    offset = math.asin(max(-0.9, min(0.9, goal_s / max(dist, 1e-3))))
    phi = _wrap_angle_rad(alpha - offset)
    heading_ok = abs(phi) <= FINAL["max_heading_rad"] and abs(e_s) <= tol_s
    base = {"heading_ok": heading_ok, "clear": True, "phi": phi}

    # "Close" = the ball is just ahead of the gripper and roughly in front.
    # A ball beside or behind the gripper is left to the normal steering.
    in_front = -0.6 <= e_f and abs(e_s) <= 1.0 and abs(phi) <= 0.7
    if e_f > FINAL["near"] or not in_front:
        if status == "READY_TO_PICKUP" and e_f > FINAL["near"] + 0.5:
            return dict(base, kind="far_ready", msg="")
        return dict(base, kind="skip", msg="")

    intruders = _jaw_intruders(snap, robot, target, goal_f, goal_s)
    if intruders:
        return dict(base, kind="crowded", clear=False, intruder=intruders[0],
                    msg="another ball is in the way")

    heading_txt = f"heading {math.degrees(phi):+.0f} deg, {'OK' if heading_ok else 'lining up'}"
    if status == "READY_TO_PICKUP":
        if heading_ok:
            return dict(base, kind="grab",
                        msg=f"orientation OK ({heading_txt}), surroundings clear, ultrasonic READY - grabbing")
        return dict(base, kind="turn_away",
                    msg=f"ultrasonic READY but not lined up ({heading_txt}) - backing off to re-aim")

    at_grasp = abs(e_f) <= tol_f and abs(e_s) <= tol_s
    if e_f <= tol_f and not heading_ok:
        return dict(base, kind="turn_away",
                    msg=f"at the ball but not lined up ({heading_txt}) - backing off to re-aim")
    if at_grasp and heading_ok:
        if not us_alive:
            return dict(base, kind="vision_only",
                        msg="ultrasonic not responding - grabbing on the camera check alone")
        return dict(base, kind="confirm_creep",
                    msg=f"camera: ball at the gripper ({heading_txt}); waiting for ultrasonic READY")
    return dict(base, kind="steer",
                msg=f"close - {'orientation OK' if heading_ok else 'lining up'}, surroundings clear, "
                    "waiting for ultrasonic READY")


def _gate_cm():
    """(target, tolerance) of the READY window of the range in use, in cm."""
    with telemetry_lock:
        return _gate_of(active_profile())


def _marker_cm():
    """Real size of one marker width in cm (from the ball's known size)."""
    ratio = float(robot_geometry.get("ball_radius_ratio", 0.25)) or 0.25
    return US_LOCK["ball_radius_cm"] / ratio


def _bearing(f, s, goal_s):
    """Heading error that puts (f, s) on the line through the grasp point."""
    d_f = f - robot_geometry["pivot_forward"]
    dist = math.hypot(d_f, s)
    offset = math.asin(max(-0.9, min(0.9, goal_s / max(dist, 1e-3))))
    return _wrap_angle_rad(math.atan2(s, d_f) - offset)


def _balls_in_between(snap, robot, target, goal_f, goal_s, target_f):
    """Other balls between the gripper and the target (the sensor would see
    them first)."""
    r = float(robot_geometry.get("ball_radius_ratio", 0.25))
    near_px = float(robot["marker_px"]) * r * 0.8
    for b in snap["balls"]:
        if math.hypot(b["x"] - target[0], b["y"] - target[1]) < near_px:
            continue
        f, s = _rel(robot, b["x"], b["y"])
        if goal_f - 0.5 <= f <= target_f + r and abs(s - goal_s) <= 3.0 * r:
            return True
    return False


def _us_lock_ok(snap, robot, target, f, s, e_f, goal_f, goal_s, us_dist):
    """Is the ball the camera sees the thing the ultrasonic sensor measures?"""
    gate_t, gate_tol = _gate_cm()
    if us_dist is None or not (gate_t + gate_tol < us_dist <= US_LOCK["max_cm"]):
        return False
    if abs(_bearing(f, s, goal_s)) > US_LOCK["max_bearing_rad"]:
        return False
    cam_cm = gate_t + max(0.0, e_f) * _marker_cm()
    if abs(us_dist - cam_cm) > max(US_LOCK["agree_cm"], US_LOCK["agree_frac"] * us_dist):
        return False
    return not _balls_in_between(snap, robot, target, goal_f, goal_s, f)


# Set once a plain lock-on loses the ball (the camera's aim is biased, e.g. by
# its viewing angle): from then on every lock-on sweeps first.
_us_sweep_needed = False


def _robot_heading():
    """Fresh robot heading from the camera (unaffected by the raised-marker
    shift, unlike its position), or None."""
    _wait_fresh_pose(time.time())
    snap = _get_vision_snapshot()
    return None if snap["robot"] is None else float(snap["robot"]["heading_rad"])


def _us_reading():
    t = get_telemetry_snapshot()
    d = t.get("distance_cm")
    return t.get("pickup_status"), (d if d is not None and d < 400 else None)


def _us_scan(show):
    """Sweep left and right until the ultrasonic loses the ball on each side;
    the ball sits in the middle of the two beam edges. Turns there and
    returns that heading (camera heading, radians), or None."""
    h0 = _robot_heading()
    _, d0 = _us_reading()
    if h0 is None or d0 is None:
        return None
    lost_at = d0 + US_LOCK["jump_cm"]
    spin = US_LOCK["scan_pwm"]
    edges = []
    for sign in (-1.0, 1.0):                       # left edge, then right edge
        last_seen = None
        h_prev = _robot_heading()
        if h_prev is None:
            return None
        while True:
            if auto_stop_event.is_set():
                return None
            _timed_motion(sign * spin, -sign * spin, US_LOCK["scan_pulse_s"])
            time.sleep(US_LOCK["scan_settle_s"])
            h = _robot_heading()
            status, d = _us_reading()
            if h is None or status == "TOO_CLOSE":
                return None
            if abs(_wrap_angle_rad(h - h_prev)) < 0.01:
                spin = min(US_LOCK["scan_pwm_max"], spin + 10)   # didn't turn: push harder
            elif abs(_wrap_angle_rad(h - h_prev)) > 0.12:
                spin = max(US_LOCK["scan_pwm"], spin - 10)       # turning a lot: ease off
            h_prev = h
            if d is None or d > lost_at:
                break                                 # beam edge found
            last_seen = h
            if abs(_wrap_angle_rad(h - h0)) > US_LOCK["scan_max_rad"]:
                return None                           # never lost it: not a small ball
        edges.append(h0 if last_seen is None else last_seen)
        show(f"ultrasonic sweep: {'left' if sign < 0 else 'right'} edge found")
    mid = edges[0] + _wrap_angle_rad(edges[1] - edges[0]) / 2.0
    h_prev = None
    for _ in range(30):                               # turn to the middle
        if auto_stop_event.is_set():
            return None
        h = _robot_heading()
        if h is None:
            return None
        err = _wrap_angle_rad(mid - h)
        if abs(err) <= US_LOCK["aim_tol_rad"]:
            break
        if h_prev is not None and abs(_wrap_angle_rad(h - h_prev)) < 0.01:
            spin = min(US_LOCK["scan_pwm_max"], spin + 10)
        h_prev = h
        sign = 1.0 if err > 0 else -1.0
        # smaller steps when nearly there
        _timed_motion(sign * spin, -sign * spin,
                      US_LOCK["scan_pulse_s"] * (0.6 if abs(err) < 0.1 else 1.0))
        time.sleep(US_LOCK["scan_settle_s"])
    return mid


def _camera_step_to_target(get_target, goal_s):
    """The sensor reading can't be used: make one small move towards the
    ball by the camera (turn if it's off to the side, else inch forward if
    it's still clearly ahead), then wait for a fresh camera view - which
    also gives the sensor time for a new reading."""
    snap = _get_vision_snapshot()
    robot = snap["robot"]
    target = get_target(snap) if robot is not None else None
    if robot is not None and target is not None:
        f, s = _rel(robot, target[0], target[1])
        phi = _bearing(f, s, goal_s)
        if abs(phi) > 2 * US_LOCK["aim_tol_rad"]:
            sign = 1.0 if phi > 0 else -1.0
            _timed_motion(sign * DRIVE["turn_min"], -sign * DRIVE["turn_min"], DRIVE["turn_pulse_s"])
        elif f - robot_geometry["grasp_forward"] > 0.5:
            _timed_motion(DRIVE["creep_pwm"], DRIVE["creep_pwm"], DRIVE["creep_pulse_min_s"])
    _wait_fresh_pose(time.time())


def _wait_fresh_ultrasonic(settle_s=0.30, timeout_s=0.55):
    """Pause after stopping so vibration settles, then wait for a fresh
    ultrasonic reading taken while the robot is completely still."""
    end_settle = time.time() + settle_s
    while time.time() < end_settle and not auto_stop_event.is_set():
        time.sleep(0.025)

    stopped_at = time.time()
    deadline = stopped_at + timeout_s
    while time.time() < deadline and not auto_stop_event.is_set():
        with telemetry_lock:
            ts = telemetry_state.get("distance_updated_at", 0.0)
        if ts > stopped_at:
            return
        time.sleep(0.025)


def _wait_fresh_ultrasonic(settle_s=0.30, timeout_s=0.55):
    """Pause after stopping so vibration settles, then wait for a fresh
    ultrasonic reading taken while the robot is completely still."""
    end_settle = time.time() + settle_s
    while time.time() < end_settle and not auto_stop_event.is_set():
        time.sleep(0.025)

    stopped_at = time.time()
    deadline = stopped_at + timeout_s
    while time.time() < deadline and not auto_stop_event.is_set():
        with telemetry_lock:
            ts = telemetry_state.get("distance_updated_at", 0.0)
        if ts > stopped_at:
            return
        time.sleep(0.025)


def _us_look_sides(show):
    """The sensor heard nothing after a forward step. Look one step left and
    one step right, keep the side with the closer obstacle as the radar
    point, and turn to it (the new trajectory). Returns (side, cm), or None
    when neither side heard anything (robot is back on its original heading)."""
    n = ULTRASONIC_SCAN["samples_per_angle"]
    step = ULTRASONIC_SCAN["step_deg"]
    _stop()
    _pivot_steps(-1)                       # one step left
    left = _read_ultrasonic_median(n)
    _pivot_steps(2)                        # two steps: one step right of centre
    right = _read_ultrasonic_median(n)

    options = [(cm, side) for cm, side in ((left, -1), (right, 1)) if cm is not None]
    if not options:
        _pivot_steps(-1)                   # back to the original heading
        show("ultrasonic heard nothing ahead or to either side")
        with auto_lock:
            auto_state["ultrasonic_map"] = {
                "turn": _us_trace["turn"],
                "points": [{"angle_deg": -step, "distance_cm": left, "in_cluster": False},
                           {"angle_deg": step, "distance_cm": right, "in_cluster": False}],
                "best_angle": None, "best_cm": None, "used_memory": False,
                "history": list(_us_trace["history"]),
            }
        return None

    cm, side = min(options)                # closest obstacle wins (ties: left)
    if side < 0:
        _pivot_steps(-2)                   # from one step right back to one step left
    _us_trace["turn"] += 1
    with auto_lock:
        auto_state["ultrasonic_map"] = {
            "turn": _us_trace["turn"],
            "points": [{"angle_deg": -step, "distance_cm": left, "in_cluster": side < 0},
                       {"angle_deg": step, "distance_cm": right, "in_cluster": side > 0}],
            "best_angle": side * step, "best_cm": cm, "used_memory": False,
            "history": list(_us_trace["history"]),
        }
    show(f"ultrasonic radar: closest obstacle {cm:.1f} cm to the "
         f"{'left' if side < 0 else 'right'} - new trajectory, stepping on")
    return side, cm


def _us_homing(get_target, goal_s, show, hold_heading=None):
    """Step-by-step ultrasonic homing with the direction locked.

    - Direction locked (hold_heading, or set by a look): head straight on it.
      No learned drive trim is added while homing.
    - Every step is a short pulse, a full stop, then a fresh echo.
    - No echo after a step: look one step left and right, take the closer
      obstacle as the new trajectory, and keep stepping.
    - Stops when the sensor is in the READY band (about 6 cm).
    """
    gate_t, gate_tol = _gate_cm()
    start = time.time()
    best = None              # smallest reading since the last heading change
    best_at = start
    long_count = 0           # camera fallbacks in a row
    hold = hold_heading      # locked heading (camera frame), or None
    try:
        while not auto_stop_event.is_set():
            now = time.time()
            telem = get_telemetry_snapshot()
            status = telem.get("pickup_status")
            d = telem.get("distance_cm")
            if status == "READY_TO_PICKUP" or (
                isinstance(d, (int, float)) and (gate_t - gate_tol - 0.4) <= d <= (gate_t + gate_tol)
            ):
                _stop()
                return "ready"
            if status == "TOO_CLOSE" or (
                isinstance(d, (int, float)) and 2.0 <= d < (gate_t - gate_tol - 0.4)
            ):
                _stop()
                return "too_close"

            no_echo = d is None or d >= 400 or d > US_LOCK["max_cm"]
            jumped = (not no_echo) and best is not None and d > best + US_LOCK["jump_cm"]
            if no_echo or jumped:
                _stop()
                if no_echo:
                    # Already at the ball and it fell into the jaws: don't look away
                    if best is not None and best - gate_t <= US_LOCK["near_stall_cm"]:
                        show(f"ultrasonic lost the ball at {best:.1f} cm - checking with the camera")
                        return "near_stall"
                    look = _us_look_sides(show)
                    _wait_fresh_ultrasonic(settle_s=0.30, timeout_s=0.55)
                    if look is not None:
                        _wait_fresh_pose(time.time())
                        hold = _robot_heading()          # the look's direction is locked
                        best, best_at = None, time.time()
                        long_count = 0
                        continue
                long_count += 1
                if long_count > US_LOCK["long_retries"]:
                    show("ultrasonic has no ball ahead or to either side - lining up with the camera again")
                    return "lost"
                seen = "no echo" if no_echo else f"{d:.0f} cm"
                show(f"ultrasonic reading {seen} - camera step towards the ball "
                     f"({long_count}/{US_LOCK['long_retries']})")
                _camera_step_to_target(get_target, goal_s)
                _stop()
                _wait_fresh_ultrasonic(settle_s=0.30, timeout_s=0.55)
                best_at = time.time()          # camera steps don't count as a stall
                continue

            long_count = 0
            if best is None or d < best - 0.5:
                best, best_at = d, now
            elif now - best_at > (max(US_LOCK["near_stall_s"], 2.2) if best - gate_t <= US_LOCK["near_stall_cm"]
                                  else max(US_LOCK["stall_s"], 3.0)):
                _stop()
                if (_range_state["lock"] == "close" and auto_state.get("running")
                        and range_for_distance(best) == "long"):
                    _aim_range("long")
                    show(f"can't get closer - ball at {best:.1f} cm is in LONG range: grabbing from here")
                    return "ready"
                if best - gate_t <= US_LOCK["near_stall_cm"]:
                    show(f"stopped at {best:.1f} cm without READY - checking with the camera")
                    return "near_stall"
                show("not getting closer on the ultrasonic - lining up with the camera again")
                return "lost"

            # Steering: locked -> straight on the locked heading (no trim).
            # Not locked -> gentle camera steering while the camera sees the ball.
            snap = _get_vision_snapshot()
            robot = snap["robot"]
            target = get_target(snap) if robot is not None else None
            steer = 0.0
            if hold is not None:
                if robot is not None:
                    steer = US_LOCK["kp_hold"] * _wrap_angle_rad(hold - float(robot["heading_rad"]))
            elif robot is not None and target is not None:
                f, s = _rel(robot, target[0], target[1])
                phi = _bearing(f, s, goal_s)
                if abs(phi) > US_LOCK["lost_bearing_rad"]:
                    _stop()
                    show("ball is off to the side - lining up with the camera again")
                    return "lost"
                steer = US_LOCK["kp_steer"] * phi
            limit = min(US_LOCK["steer_max"], 30.0)
            steer = max(-limit, min(limit, steer))

            # One short step forward, then a full stop and a fresh echo
            frac = max(0.0, min(1.0, (d - gate_t) / max(1.0, US_LOCK["max_cm"] - gate_t)))
            pwm_low = min(US_LOCK["pwm_near"], 112.0)
            pwm_high = min(US_LOCK["pwm_far"], 120.0)
            pwm = pwm_low + (pwm_high - pwm_low) * frac
            pulse = 0.04 + 0.05 * frac
            settle = 0.34 if (d - gate_t) < 12.0 else 0.28

            show(f"ultrasonic: {d:.1f} cm ahead - stepping on" + (" (heading locked)" if hold is not None else ""))
            _timed_motion(pwm + steer, pwm - steer, pulse)
            _stop()
            _wait_fresh_ultrasonic(settle_s=settle, timeout_s=0.55)
        _stop()
        return "stopped"
    except Exception:
        _stop()
        raise



def _approach(get_target, goal_f, goal_s, tol_f, tol_s, label,
              use_ultrasonic=False, blind_finish=False, timeout_s=60.0, gentle=False,
              done_if=None, early_tol_f=None):
    """
    early_tol_f: if set, how far SHORT of the goal (marker widths) is still
    accepted; tol_f then only applies to overshooting. Used for the drop-off,
    where stopping early drops the ball before the slot.

    done_if(snapshot, robot) -> bool: optional early success test, checked on
    every camera result before anything else (used to stop as soon as the
    gripper is anywhere inside the drop-off zone).

    Drive until the robot point (goal_f, goal_s) - e.g. the gripper's grasp
    point - sits on the target returned by get_target(snapshot).

    gentle=True (ball pickup): moves step-by-step in short micro-pulses with
    full braking pauses so the robot never hits the ball with momentum and
    always reads a fresh stationary ultrasonic echo.

    get_target returns (x, y) image coords, or None when the target is not
    visible. Loss of the robot or target pauses (motors stopped) instead of
    aborting; the run continues as soon as both are visible again.
    """
    global robot_geometry
    g = robot_geometry
    active_time = 0.0
    lost_since = None
    last_good = None          # (time, e_f, e_s)
    creep_used = 0.0
    trim_dirty = False
    # Adaptive creep: if a pulse doesn't move the robot (motor dead-band),
    # make the next one longer/stronger; if it jumps too far, gentler.
    creep_extra_s = 0.0
    creep_extra_pwm = 0.0
    creep_prev_ef = None
    creep_stalls = 0
    # Final check (gentle + ultrasonic = ball pickup)
    final_mode = gentle and use_ultrasonic
    target_color = getattr(get_target, "color", None)
    last_check = None          # (time, heading_ok, clear)
    confirm_creep = 0.0
    disagree = 0
    crowded_since = None
    far_ready_count = 0
    shown = None
    us_lock_block_until = 0.0
    turning = False
    global _us_sweep_needed

    def show(msg):
        nonlocal shown
        if msg != shown:
            shown = msg
            _set_auto(message=f"{label}: {msg}")

    try:
        while not auto_stop_event.is_set():
            loop_t = time.time()

            status = get_telemetry_snapshot().get("pickup_status") if use_ultrasonic else None
            # A sensor that gets no echo reports 999 cm as "APPROACHING":
            # count it as alive only when it actually measures something
            us_dist = get_telemetry_snapshot().get("distance_cm") if use_ultrasonic else None
            # 999 / no echo just means "nothing in front" from a sensor that
            # gave real readings lately; only a long silence means it's dead
            if us_dist is not None and us_dist < 400:
                _us_valid_at[0] = time.time()
            us_alive = (status in ("READY_TO_PICKUP", "TOO_CLOSE", "APPROACHING")
                        and time.time() - _us_valid_at[0] < US_ALIVE_S)

            if status == "TOO_CLOSE":
                show("too close (ultrasonic) - backing up a little")
                _timed_motion(-DRIVE["reverse"], -DRIVE["reverse"], 0.12)
                _stop()
                _wait_fresh_ultrasonic(settle_s=0.28, timeout_s=0.50)
                _wait_fresh_pose(time.time())
                continue

            snap = _get_vision_snapshot()
            robot = snap["robot"]
            target = get_target(snap) if robot is not None else None

            if done_if is not None and robot is not None and done_if(snap, robot):
                _stop()
                show("inside the zone - stopping here")
                return True

            # Ball hidden between the jaws: the camera can't see it any more,
            # so rely on the last camera check made just before it vanished
            if (final_mode and target is None and robot is not None
                    and last_check is not None and loop_t - last_check[0] <= FINAL["hidden_ok_s"]
                    and last_check[1] and last_check[2]):
                if status == "READY_TO_PICKUP":
                    _stop()
                    show("ultrasonic READY, ball between the jaws, last check OK - grabbing")
                    return True
                if not us_alive:
                    _stop()
                    show("ball between the jaws, last check OK, ultrasonic not responding - grabbing")
                    return True
                if confirm_creep < FINAL["confirm_creep_s"]:
                    # Sensor working but not READY yet: inch on in tiny steps and read sensor
                    show("ball between the jaws - creeping until the ultrasonic says READY")
                    pulse = min(DRIVE["creep_pulse_min_s"], 0.045)
                    _timed_motion(DRIVE["creep_pwm"], DRIVE["creep_pwm"], pulse)
                    _stop()
                    confirm_creep += pulse
                    _wait_fresh_ultrasonic(settle_s=0.34, timeout_s=0.55)
                    last_check = (time.time(), last_check[1], last_check[2])
                    continue
                disagree += 1
                confirm_creep = 0.0
                last_check = None
                if disagree > FINAL["max_disagree"]:
                    _stop()
                    show("ball between the jaws but the ultrasonic never said READY - "
                         "grabbing on the camera's check")
                    return True
                show("ball between the jaws but no ultrasonic READY - backing off to look again")
                _timed_motion(-DRIVE["reverse"], -DRIVE["reverse"], 0.25)
                _stop()
                _wait_fresh_ultrasonic(settle_s=0.28, timeout_s=0.50)
                _wait_fresh_pose(time.time())
                continue

            if robot is None or target is None:
                # Ball hidden between the jaws right at the end: creep the
                # last bit straight, guarded by the ultrasonic sensor
                if (
                    blind_finish and robot is not None and last_good is not None
                    and loop_t - last_good[0] < 1.5
                    and last_good[1] <= 0.6 and abs(last_good[2]) <= tol_s
                    and creep_used < DRIVE["creep_max_s"]
                ):
                    if last_good[1] <= tol_f:
                        _stop()
                        return True
                    pulse = min(DRIVE["creep_pulse_min_s"], 0.045)
                    _timed_motion(DRIVE["creep_pwm"], DRIVE["creep_pwm"], pulse)
                    _stop()
                    if use_ultrasonic:
                        _wait_fresh_ultrasonic(settle_s=0.30, timeout_s=0.50)
                    else:
                        time.sleep(0.20)
                    creep_used += pulse
                    continue

                _stop()
                if lost_since is None:
                    lost_since = loop_t
                what = "robot ArUco marker" if robot is None else label
                _wait_status(f"Paused: {what} not visible - adjust the camera. Waiting...")
                if loop_t - lost_since > LOST_ABORT_S:
                    raise RuntimeError(f"{what} not visible for {int(LOST_ABORT_S)} s.")
                time.sleep(0.1)
                continue

            if lost_since is not None:
                lost_since = None
                auto_pose_info["waiting_for"] = None
                _set_auto(message=f"Tracking again: {label}.")

            f, s = _rel(robot, target[0], target[1])
            e_f = f - goal_f
            e_s = s - goal_s
            last_good = (loop_t, e_f, e_s)

            # Ultrasonic lock-on: the sensor sees the ball the camera sees
            # roughly ahead -> drive straight in on the sensor and grab at READY
            if (final_mode and us_alive and status == "APPROACHING" and loop_t >= us_lock_block_until
                    and _us_lock_ok(snap, robot, target, f, s, e_f, goal_f, goal_s, us_dist)):
                aim = None
                if _us_sweep_needed:
                    show(f"ultrasonic lock-on: ball {us_dist:.1f} cm ahead - sweeping for its exact direction")
                    aim = _us_scan(show)
                    if aim is None:
                        show("ultrasonic sweep inconclusive - driving in on the camera's aim")
                else:
                    show(f"ultrasonic lock-on: ball {us_dist:.1f} cm ahead")
                result = _us_homing(get_target, goal_s, show, hold_heading=aim)
                if result == "lost" and aim is None and not _us_sweep_needed:
                    _us_sweep_needed = True
                    show("camera aim looks off - next lock-ons will sweep with the ultrasonic")
                if result == "ready":
                    snap2 = _get_vision_snapshot()
                    r2 = snap2["robot"]
                    t2 = get_target(snap2) if r2 is not None else None
                    if r2 is not None and t2 is None:
                        t2 = _grasp_xy(r2)            # hidden between the jaws: it's there
                    if r2 is not None and _jaw_intruders(snap2, r2, t2, goal_f, goal_s):
                        show("another ball is right beside the jaws - backing off to look again")
                        _timed_motion(-DRIVE["reverse"], -DRIVE["reverse"], 0.22)
                        _stop()
                        _wait_fresh_ultrasonic(settle_s=0.28, timeout_s=0.50)
                        _wait_fresh_pose(time.time())
                        us_lock_block_until = time.time() + US_LOCK["cooldown_s"]
                        continue                      # the final check below handles it
                    gate_t, _ = _gate_cm()
                    show(f"ultrasonic READY after lock-on ({PROFILE_LABEL[active_profile()].lower()}, "
                         f"~{gate_t:.1f} cm) - grabbing")
                    return True
                us_lock_block_until = time.time() + US_LOCK["cooldown_s"]
                if result in ("lost", "too_close"):
                    # Stand still so sensor and camera settle before looking around again
                    show(f"waiting {US_LOCK['lost_wait_s']:.0f} s for the sensor before looking again")
                    _stop()
                    end = time.time() + US_LOCK["lost_wait_s"]
                    while time.time() < end and not auto_stop_event.is_set():
                        time.sleep(0.05)
                if result == "near_stall":
                    # Stopped just short of READY (sensor offset, or the ball is
                    # already against the jaws). If the tracked ball has vanished
                    # into the jaws, it is there: grab. Otherwise the camera's
                    # final check decides for this ball.
                    _wait_fresh_pose(time.time())
                    snap2 = _get_vision_snapshot()
                    if snap2["robot"] is not None and get_target(snap2) is None:
                        show("ultrasonic stopped just short of READY and the ball is hidden "
                             "between the jaws - grabbing")
                        return True
                    us_lock_block_until = float("inf")
                if result == "stopped":
                    break
                _wait_fresh_pose(time.time())
                continue

            if final_mode:
                verdict = _final_check(snap, robot, target, f, s, e_f, e_s, goal_f, goal_s, tol_f, tol_s,
                                       status, us_alive)
                kind = verdict["kind"]
                if kind == "grab":
                    _stop()
                    show(verdict["msg"])
                    return True
                if kind == "skip":
                    pass                                   # not close yet: normal driving below
                else:
                    last_check = (loop_t, verdict["heading_ok"], verdict["clear"])
                    if kind != "crowded":
                        crowded_since = None
                    if kind == "far_ready":
                        # Sensor sees something in front but the ball is still far:
                        # something else is in the way. Back off and re-aim.
                        far_ready_count += 1
                        show("ultrasonic sees something closer than the ball - backing off")
                        _timed_motion(-DRIVE["reverse"], -DRIVE["reverse"], 0.16)
                        _stop()
                        _wait_fresh_ultrasonic(settle_s=0.28, timeout_s=0.50)
                        _wait_fresh_pose(time.time())
                        if far_ready_count >= 4:
                            raise RuntimeError("Something other than the ball is right in front of "
                                               "the ultrasonic sensor.")
                        continue
                    if kind == "crowded":
                        _stop()
                        b, bf, bs = verdict["intruder"]
                        if target_color is not None and b["color"] == target_color:
                            # A ball of the same colour is in front: take that one instead
                            if hasattr(get_target, "retarget"):
                                get_target.retarget({"x": float(b["x"]), "y": float(b["y"]),
                                                     "f": bf, "s": bs, "color": b["color"],
                                                     "id": b.get("id")})
                            show(f"another {b['color'].upper()} ball is in front - taking that one")
                            continue
                        if crowded_since is None:
                            crowded_since = loop_t
                            # Try a different ball of the wanted colour that is clear
                            alt = _choose_ball(snap, target_color, avoid=[
                                (target[0], target[1], float(robot["marker_px"]) * 0.6),
                                (b["x"], b["y"], float(robot["marker_px"]) * 0.6)]) if target_color else None
                            if alt is not None and hasattr(get_target, "retarget"):
                                get_target.retarget(alt)
                                show(f"a {b['color'].upper()} ball is next to the target - "
                                     f"switching to another {target_color.upper()} ball")
                                _timed_motion(-DRIVE["reverse"], -DRIVE["reverse"], 0.22)
                                _stop()
                                _wait_fresh_ultrasonic(settle_s=0.28, timeout_s=0.50)
                                _wait_fresh_pose(time.time())
                                crowded_since = None
                                continue
                        _wait_status(f"Paused: a {b['color'].upper()} ball is in the gripper's way "
                                     f"next to the {label}. Move it apart. Waiting...")
                        if loop_t - crowded_since > LOST_ABORT_S:
                            raise RuntimeError("Another ball stayed in the gripper's way.")
                        time.sleep(0.2)
                        continue
                    if kind == "turn_away":
                        # Ready/close but not pointing at the ball: too close to
                        # turn safely - back off a little, the loop re-aims
                        show(verdict["msg"])
                        _timed_motion(-DRIVE["reverse"], -DRIVE["reverse"], 0.14)
                        _stop()
                        _wait_fresh_ultrasonic(settle_s=0.28, timeout_s=0.50)
                        _wait_fresh_pose(time.time())
                        continue
                    if kind == "confirm_creep":
                        show(verdict["msg"])
                        pulse = min(DRIVE["creep_pulse_min_s"], 0.045)
                        if confirm_creep < FINAL["confirm_creep_s"]:
                            _timed_motion(DRIVE["creep_pwm"], DRIVE["creep_pwm"], pulse)
                            _stop()
                            confirm_creep += pulse
                            _wait_fresh_ultrasonic(settle_s=0.34, timeout_s=0.55)
                            _wait_fresh_pose(time.time())
                            continue
                        # Crept as far as allowed: camera and sensor disagree
                        disagree += 1
                        confirm_creep = 0.0
                        if disagree > FINAL["max_disagree"]:
                            _stop()
                            show("camera says the ball is in the gripper but the ultrasonic never "
                                 "reported READY - grabbing on the camera's check")
                            return True
                        show("camera and ultrasonic disagree - backing off to try again")
                        _timed_motion(-DRIVE["reverse"], -DRIVE["reverse"], 0.25)
                        _stop()
                        _wait_fresh_ultrasonic(settle_s=0.28, timeout_s=0.50)
                        _wait_fresh_pose(time.time())
                        continue
                    if kind == "vision_only":
                        _stop()
                        show(verdict["msg"])
                        return True
                    # kind == "steer": close, still lining up -> normal driving below
                    show(verdict["msg"])
            elif (-tol_f <= e_f <= (tol_f if early_tol_f is None else early_tol_f)
                  and abs(e_s) <= (tol_s * 1.35 if gentle else tol_s)):
                _stop()
                return True

            active_time += DRIVE["loop_s"]
            if active_time > timeout_s:
                _stop()
                raise RuntimeError(f"Could not reach {label} within {int(timeout_s)} s of driving.")

            pivot = g["pivot_forward"]
            reach = max(0.05, goal_f - pivot)          # gripper distance ahead of pivot
            d_f = f - pivot
            dist = math.hypot(d_f, s)

            # Only reverse if genuinely overshot past the target or wedged beside the chassis
            overshot = e_f < -(tol_f * 1.5 if gentle else tol_f)
            wedged_side = d_f < 0.15 and abs(e_s) > tol_s * 1.5
            if overshot or wedged_side:
                turning = False
                _timed_motion(-DRIVE["reverse"], -DRIVE["reverse"], 0.14)
                _stop()
                if use_ultrasonic:
                    _wait_fresh_ultrasonic(settle_s=0.28, timeout_s=0.50)
                else:
                    time.sleep(0.15)
                _wait_fresh_pose(time.time())
                continue

            # Heading error that puts the target on the line through the
            # grasp point (accounts for a gripper that is off-centre)
            alpha = math.atan2(s, max(d_f, 0.05))
            offset = math.asin(max(-0.9, min(0.9, goal_s / max(dist, 1e-3))))
            phi = _wrap_angle_rad(alpha - offset)

            # Hysteresis deadband prevents left/right spin oscillation when motors have unequal speed
            turn_enter = DRIVE["turn_in_place_rad"]
            turn_exit = turn_enter * 0.45
            if abs(phi) > turn_enter or (e_f < 0.35 and abs(e_s) > tol_s * 1.25):
                turning = True
            elif abs(phi) <= turn_exit:
                turning = False

            if turning:
                if gentle and e_f < DRIVE["slow_within"]:
                    # Near the ball: tiny micro-pivot in place + ultrasonic read pause
                    sign = 1.0 if phi > 0 else -1.0
                    _timed_motion(sign * DRIVE["turn_min"], -sign * DRIVE["turn_min"],
                                  min(DRIVE["creep_pulse_min_s"], 0.045))
                    _stop()
                    if use_ultrasonic:
                        _wait_fresh_ultrasonic(settle_s=0.28, timeout_s=0.50)
                    else:
                        time.sleep(0.24)
                    _wait_fresh_pose(time.time())
                    continue
                # Spin on the spot. Small errors: short pulse then re-measure,
                # so camera latency can't make it overshoot.
                turn_top = DRIVE["ball_turn_max"] if gentle else DRIVE["turn_max"]
                pwm = DRIVE["turn_min"] + (turn_top - DRIVE["turn_min"]) * min(1.0, abs(phi) / 1.5)
                sign = 1.0 if phi > 0 else -1.0
                if gentle:
                    # Going for a ball: one short spin step, stop, then wait for sensor & camera
                    pulse = min(0.12, DRIVE["turn_pulse_s"] * (1.0 + min(1.0, abs(phi) / 1.2)))
                    _timed_motion(sign * pwm, -sign * pwm, pulse)
                    _stop()
                    if use_ultrasonic:
                        _wait_fresh_ultrasonic(settle_s=0.26, timeout_s=0.50)
                    else:
                        time.sleep(0.22)
                    _wait_fresh_pose(time.time())
                elif abs(phi) < 0.9:
                    _timed_motion(sign * pwm, -sign * pwm, DRIVE["turn_pulse_s"])
                    _wait_fresh_pose(time.time())
                else:
                    _motors(sign * pwm, -sign * pwm)
                    time.sleep(DRIVE["loop_s"])
                continue

            # Final close-range ball approach: tiny micro-pulses + pause for fresh ultrasonic ping
            if gentle and e_f < DRIVE["slow_within"]:
                if abs(phi) > 0.04:
                    g["drive_trim"] = max(-35.0, min(35.0, g.get("drive_trim", 0.0) + 10.0 * phi))
                    trim_dirty = True

                if creep_prev_ef is not None:
                    progress = creep_prev_ef - e_f
                    creep_stalls = creep_stalls + 1 if progress < 0.025 else 0
                    if creep_stalls >= 2:
                        creep_stalls = 0
                        creep_extra_s = min(DRIVE["creep_extra_s_max"], creep_extra_s + 0.008)
                        creep_extra_pwm = min(DRIVE["creep_extra_pwm_max"], creep_extra_pwm + 3.0)
                    elif progress > 0.25:
                        creep_extra_s = max(0.0, creep_extra_s - 0.015)
                        creep_extra_pwm = max(0.0, creep_extra_pwm - 5.0)

                zone_span = DRIVE["slow_within"]
                frac = max(0.0, min(1.0, e_f / zone_span))
                raw_pulse = DRIVE["creep_pulse_min_s"] + (
                    DRIVE["creep_pulse_max_s"] - DRIVE["creep_pulse_min_s"]) * frac + creep_extra_s
                pulse = min(0.055, raw_pulse)
                pwm = min(DRIVE["creep_pwm"], 115.0) + creep_extra_pwm
                steer = max(-35.0, min(35.0, DRIVE["kp_steer"] * phi + g.get("drive_trim", 0.0)))
                _timed_motion(pwm + steer, pwm - steer, pulse)
                _stop()
                # Full pause so inertia dies out and a fresh ultrasonic ping arrives
                if use_ultrasonic:
                    _wait_fresh_ultrasonic(settle_s=0.34, timeout_s=0.55)
                else:
                    time.sleep(0.28)
                _wait_fresh_pose(time.time())
                creep_prev_ef = e_f
                continue
            creep_prev_ef = None

            if gentle:
                # Mid-range stop-and-go towards the ball: short step -> brake -> read sensor & camera
                zone_span = DRIVE["slow_within"]
                frac = min(1.0, max(0.0, (e_f - zone_span) / DRIVE["ball_ramp"]))
                # Still far from the ball: faster, longer steps (frac 0 at the creep zone, 1 far out)
                pwm = DRIVE["fwd_min"] + (DRIVE["far_fwd_max"] - DRIVE["fwd_min"]) * frac
                pulse = DRIVE["ball_step_min_s"] + (DRIVE["far_step_max_s"] - DRIVE["ball_step_min_s"]) * frac
                steer = max(-45.0, min(45.0, DRIVE["kp_steer"] * phi + g.get("drive_trim", 0.0)))
                _timed_motion(pwm + steer, pwm - steer, pulse)
                _stop()
                far = frac > 0.3          # the sensor can't see the ball yet: a shorter pause is enough
                if use_ultrasonic:
                    _wait_fresh_ultrasonic(settle_s=0.16 if far else 0.28, timeout_s=0.35 if far else 0.50)
                else:
                    time.sleep(0.14 if far else 0.24)
                _wait_fresh_pose(time.time())
                continue

            # Decelerate over the last 3 marker widths before the slow zone
            ramp = DRIVE["ball_ramp"] if gentle else 2.0
            start = DRIVE["slow_within"] if gentle else 0.0
            speed_scale = min(1.0, max(0.0, (e_f - start) / ramp))
            top = DRIVE["ball_fwd_max"] if gentle else DRIVE["fwd_max"]
            base = DRIVE["fwd_min"] + (top - DRIVE["fwd_min"]) * speed_scale
            if abs(phi) < 0.25:
                trim = g.get("drive_trim", 0.0) + DRIVE["ki_trim"] * phi * DRIVE["loop_s"]
                g["drive_trim"] = max(-DRIVE["trim_max"], min(DRIVE["trim_max"], trim))
                trim_dirty = True
            steer = DRIVE["kp_steer"] * phi + g.get("drive_trim", 0.0)
            steer = max(-70.0, min(70.0, steer))
            _motors(base + steer, base - steer)

            elapsed = time.time() - loop_t
            time.sleep(max(0.0, DRIVE["loop_s"] - elapsed))

        _stop()
        return False
    finally:
        auto_pose_info["waiting_for"] = None
        if trim_dirty:
            try:
                save_robot_geometry()
            except Exception:
                pass

def _execute_arm_sequence(sequence):
    delay = poses_config.get("step_delay", 0.45)
    for step_name, pose in sequence:
        if auto_stop_event.is_set():
            _stop()
            return
        with semi_lock:
            semi_state["step"] = step_name
            if pose is not None:
                semi_state["current_pose"] = list(pose)
        if step_name == "stopping_base":
            _stop()
            time.sleep(0.15)
        else:
            send_arm_pose(pose, delay)


def _wait_for(predicate, message, abort_s=LOST_ABORT_S):
    """Poll the camera until predicate(snapshot) is truthy; returns its value."""
    start = time.time()
    while not auto_stop_event.is_set():
        snap = _get_vision_snapshot()
        value = predicate(snap)
        if value:
            auto_pose_info["waiting_for"] = None
            return value
        _wait_status(message)
        if time.time() - start > abort_s:
            raise RuntimeError(message.replace("Waiting...", "").strip())
        time.sleep(0.15)
    return None


US_ALIVE_S = 20.0           # sensor counts as working this long after its last real reading
_us_valid_at = [0.0]        # time of the last real (< 400 cm) ultrasonic reading


LOCK_CONFIRM = {
    "hold_s": 1.5,          # must stay locked on the ball this long before grabbing
    "ready_frac": 0.8,      # share of ultrasonic readings that must say READY
    "edge_cm": 0.6,         # steady reading this far outside the READY window still counts
    "stable_cm": 1.5,       # no READY (sensor offset): distance must hold this steady
    "cam_tol": 0.45,        # camera: ball within this of the grasp point (marker widths)
    "tries": 3,             # failed confirmations before counting as a missed attempt
}


def _grasp_xy(robot):
    """Image position of the gripper's grasp point."""
    g = robot_geometry
    return tuple(ball_detector.robot_to_image(robot, g["grasp_forward"], g["grasp_side"]))


def _confirm_lock(lock, label):
    """Robot stopped at the ball: watch it for LOCK_CONFIRM["hold_s"]. True when
    the ball stayed put between the jaws the whole time."""
    _stop()
    g = robot_geometry
    hold = LOCK_CONFIRM["hold_s"]
    _set_auto(message=f"{label}: locked on - holding {hold:.1f} s to confirm before grabbing...")
    ready = total = 0
    dists = []
    cam_bad = 0
    crowded = 0
    last_status = None
    end = time.time() + hold
    while time.time() < end:
        if auto_stop_event.is_set():
            return False
        telem = get_telemetry_snapshot()
        last_status = telem.get("pickup_status")
        d = telem.get("distance_cm")
        total += 1
        if last_status == "READY_TO_PICKUP":
            ready += 1
        if d is not None and d < 400:
            dists.append(float(d))
            _us_valid_at[0] = time.time()
        snap = _get_vision_snapshot()
        robot = snap["robot"]
        if robot is not None:
            # Read-only check (the lock itself may re-pick while the ball is
            # hidden): a ball of this colour visible at the jaws' mouth but
            # not in them means the robot isn't on it. Hidden = in the jaws.
            near, near_b = None, None
            for b in snap["balls"]:
                if b["color"] != lock.color:
                    continue
                f, s_ = _rel(robot, b["x"], b["y"])
                dd = math.hypot(f - g["grasp_forward"], s_ - g["grasp_side"])
                if near is None or dd < near:
                    near, near_b = dd, b
            if near is not None and LOCK_CONFIRM["cam_tol"] < near < 1.5:
                cam_bad += 1
            # The target: the ball at the jaws if visible, else hidden at the grasp point
            if near_b is not None and near <= LOCK_CONFIRM["cam_tol"]:
                tgt = (float(near_b["x"]), float(near_b["y"]))
            else:
                tgt = _grasp_xy(robot)
            if _jaw_intruders(snap, robot, tgt, g["grasp_forward"], g["grasp_side"]):
                crowded += 1
        time.sleep(0.1)
    total = max(1, total)
    _confirm_lock.why = (f"READY {ready}/{total}, camera off {cam_bad}, other ball beside {crowded}, "
                         f"distance {min(dists) if dists else -1:.1f}-{max(dists) if dists else -1:.1f} cm")
    if crowded > 0.3 * total:
        return False                   # another ball would be caught too
    if ready / total >= LOCK_CONFIRM["ready_frac"] and last_status == "READY_TO_PICKUP":
        return True
    if len(dists) >= 0.6 * total:
        # Steady reading at the gripper distance: READY only flickers because
        # the ball sits on the edge of the window (sensor noise)
        gate_t, gate_tol = _gate_cm()
        med = sorted(dists)[len(dists) // 2]
        steady = max(dists) - min(dists) <= LOCK_CONFIRM["stable_cm"]
        if steady and abs(med - gate_t) <= gate_tol + LOCK_CONFIRM["edge_cm"]:
            return True
    if cam_bad > 0.3 * total:
        return False                   # no sensor lock, and the camera sees the ball outside the jaws
    if ready == 0:
        # Sensor never says READY (offset / dead): steady reading + camera agreement
        if len(dists) >= 0.5 * total:
            return max(dists) - min(dists) <= LOCK_CONFIRM["stable_cm"]
        # No reading at all: fine only if the sensor is really dead; a
        # working sensor that sees nothing means nothing is in the jaws
        return len(dists) == 0 and time.time() - _us_valid_at[0] >= US_ALIVE_S
    return False                       # READY came and went: not locked in


DROP_CONFIRM = {
    "hold_s": 1.5,          # stand still and watch this long before placing
    "ok_frac": 0.8,         # share of camera views that must show the gripper at the slot
    "min_views": 4,         # at least this many views of robot + drop-off zone
    "tries": 3,             # failed checks (each followed by a re-approach) before giving up
}


def _confirm_dropoff(get_target, tol_f, tol_s, label):
    """Robot stopped at the drop-off slot: watch it for DROP_CONFIRM["hold_s"].
    True when the camera keeps showing the gripper's grasp point on the slot.
    Sets _confirm_dropoff.why to a short reason."""
    _stop()
    g = robot_geometry
    hold = DROP_CONFIRM["hold_s"]
    _set_auto(message=f"{label}: arrived - checking for {hold:.1f} s that the gripper is really at the slot...")
    # The robot has just stopped: views until now still show it moving
    _wait_fresh_pose(time.time(), timeout=0.6)
    good = views = 0
    worst = 0.0
    end = time.time() + hold
    last_seen = 0.0
    while time.time() < end:
        if auto_stop_event.is_set():
            return False
        with detections_lock:
            seen_at = latest_scene["robot_seen_at"]
        if seen_at <= last_seen:           # same camera result as before: don't count twice
            time.sleep(0.03)
            continue
        last_seen = seen_at
        snap = _get_vision_snapshot()
        robot = snap["robot"]
        target = get_target(snap) if robot is not None else None
        if robot is None or target is None:
            time.sleep(0.05)
            continue
        f, s = _rel(robot, target[0], target[1])
        e_f, e_s = f - g["grasp_forward"], s - g["grasp_side"]
        views += 1
        worst = max(worst, abs(e_f) / tol_f, abs(e_s) / tol_s)
        if abs(e_f) <= tol_f and abs(e_s) <= tol_s:
            good += 1
        time.sleep(0.05)
    _confirm_dropoff.why = (f"at the slot in {good}/{views} camera views, "
                            f"worst error {worst:.1f}x the tolerance")
    if views < DROP_CONFIRM["min_views"]:
        _confirm_dropoff.why = f"robot or drop-off zone seen in only {views} camera views"
        return False
    return good / views >= DROP_CONFIRM["ok_frac"]


def _zone_entry_point(snap):
    """Where the straight line from the robot to the pickup zone's centre
    enters the zone (image px), or None."""
    robot, zone = snap["robot"], snap["pickup"]
    if robot is None or zone is None:
        return None
    rx, ry = float(robot["x"]), float(robot["y"])
    zx, zy = float(zone["x"]), float(zone["y"])
    for i in range(41):
        t = i / 40.0
        x, y = rx + (zx - rx) * t, ry + (zy - ry) * t
        if _in_zone(x, y, zone):
            return (x, y)
    return (zx, zy)


def _start_dash():
    """Leaving the START zone: if the robot is inside the START zone and
    already points at the pickup zone, drive straight for
    ZONE_DRIVE["start_dash_s"] without stopping to re-measure.
    Returns True if it dashed."""
    # The START zone is read by vision a little after it is enabled: wait for it
    deadline = time.time() + 3.0
    start_zone = None
    while time.time() < deadline and not auto_stop_event.is_set():
        start_zone = ball_detector.latest_start_zone
        if start_zone is not None:
            break
        time.sleep(0.05)
    snap = _get_vision_snapshot()
    if snap["robot"] is None:
        _set_auto(message="[start] Robot marker not visible - no START check, normal approach.")
        return False
    if start_zone is None:
        # Say why, so a missed START is visible instead of silent
        _set_auto(message="[start] START zone not seen by the camera (its label was not read "
                          "and no layout fallback) - normal approach.")
        print("[start] START zone not seen within 3 s", flush=True)
        return False
    robot = snap["robot"]
    if not _in_zone(float(robot["x"]), float(robot["y"]), start_zone):
        _set_auto(message=f"[start] Robot at ({robot['x']:.0f}, {robot['y']:.0f}) is outside the "
                          f"START zone bbox {start_zone['bbox']} - normal approach.")
        print(f"[start] robot outside START zone: robot={robot['x']:.0f},{robot['y']:.0f} "
              f"bbox={start_zone['bbox']} source={start_zone.get('source')}", flush=True)
        return False                                  # not in the START zone
    entry = _zone_entry_point(snap)
    if entry is None:
        return False
    f, s = _rel(robot, entry[0], entry[1])
    ahead = f - robot_geometry["grasp_forward"]
    heading = math.atan2(s, f) if f > 0 else math.pi
    if abs(heading) > ZONE_DRIVE["start_dash_max_heading"]:
        return False
    if not ZONE_DRIVE["start_dash_min_ahead"] <= ahead <= ZONE_DRIVE["start_dash_max_ahead"]:
        if ahead > ZONE_DRIVE["start_dash_max_ahead"]:
            _set_auto(message=f"[start] Pickup zone reads {ahead:.1f} widths away - "
                              "unusually far, not dashing (careful approach instead).")
        return False
    secs = ZONE_DRIVE["start_dash_s"]
    pwm = ZONE_DRIVE["start_dash_pwm"]
    _set_auto(message=f"[start] In the START zone, aimed at the PICKUP ZONE - straight for {secs:.1f}s...")
    _timed_motion(pwm, pwm, secs)
    time.sleep(0.3)          # let the camera catch up before the normal approach
    return True


def _drive_to_pickup_zone(tag):
    """First step of every pickup: drive up to the pickup zone's edge, without
    looking for balls yet. Only the robot and the zone are tracked on the way.
    Returns True when there (or already there)."""
    g = robot_geometry
    stop_before = ZONE_DRIVE["stop_before"]
    _focus("robot", "pickup")
    snap = _get_vision_snapshot()
    entry = _zone_entry_point(snap)
    if entry is None:
        return False
    f, s = _rel(snap["robot"], entry[0], entry[1])
    if f - g["grasp_forward"] <= stop_before + ZONE_DRIVE["near_enough"] and abs(s) < 2.0:
        return True                                   # already right at the zone
    _set_auto(message=f"{tag} Driving to the PICKUP ZONE...")
    arrived = _approach(_zone_entry_point, g["grasp_forward"] + stop_before, 0.0,
                        tol_f=0.5, tol_s=0.8, label="pickup zone", gentle=True, timeout_s=45.0)
    _stop()
    return bool(arrived)


def _choose_ball(snap, color, avoid=None):
    """Pick the ball of the wanted colour closest to the gripper, without
    relying on inaccurate pickup-zone outlines."""
    robot = snap["robot"]
    if robot is None:
        return None
    g = robot_geometry
    dropoff = snap.get("dropoff")
    cands = []
    for b in snap["balls"]:
        if b["color"] != color:
            continue
        if avoid and any(math.hypot(b["x"] - ax, b["y"] - ay) < ar for ax, ay, ar in avoid):
            continue
        if dropoff is not None and _in_zone(b["x"], b["y"], dropoff):
            continue
        f, s = _rel(robot, b["x"], b["y"])
        dist = math.hypot(f - g["grasp_forward"], s - g["grasp_side"])
        cands.append((dist, b, f, s))
    if not cands:
        return None
    cands.sort(key=lambda c: c[0])
    _, b, f, s = cands[0]
    return {"x": float(b["x"]), "y": float(b["y"]), "f": f, "s": s, "color": color, "id": b.get("id")}

class _BallLock:
    """
    Follows one chosen ball. Matching is done in robot-relative coordinates,
    so a moving hand-held camera doesn't make it jump to another ball.
    """

    def __init__(self, chosen):
        self.f, self.s = chosen["f"], chosen["s"]
        self.x, self.y = chosen["x"], chosen["y"]
        self.color = chosen["color"]
        self.id = chosen.get("id")   # vision track id: the surest match
        self.seen_at = time.time()

    def retarget(self, chosen):
        self.__init__(chosen)

    def __call__(self, snap):
        robot = snap["robot"]
        if robot is None:
            return None
        best = None
        m = float(robot["marker_px"])
        # Last seen right at the jaws: if it's gone now it is hidden between
        # them - don't let a neighbour next to the jaws take its place
        g = robot_geometry
        at_jaws = math.hypot(self.f - g["grasp_forward"], self.s - g["grasp_side"]) < 0.6
        max_jump = 0.45 if at_jaws else 1.2
        for b in snap["balls"]:
            if b["color"] != self.color:
                continue
            f, s = _rel(robot, b["x"], b["y"])
            # Robot-relative match survives camera motion; image match
            # survives fast robot spins. Accept whichever is closer.
            d_rel = math.hypot(f - self.f, s - self.s)
            d_img = math.hypot(b["x"] - self.x, b["y"] - self.y) / m
            d = min(d_rel, d_img)
            # Same vision track = same ball (unless it jumped implausibly far)
            if self.id is not None and b.get("id") == self.id and d <= 2.5:
                best = (-1.0, b, f, s)
                break
            if d <= max_jump and (best is None or d < best[0]):
                best = (d, b, f, s)
        if best is None:
            if time.time() - self.seen_at > 2.5:
                # Ball rolled or was moved: pick again
                fresh = _choose_ball(snap, self.color)
                if fresh is not None:
                    self.__init__(fresh)
                    return (self.x, self.y)
            return None
        _, b, self.f, self.s = best
        self.x, self.y = float(b["x"]), float(b["y"])
        self.id = b.get("id", self.id)
        self.seen_at = time.time()
        return (self.x, self.y)


def _grasp_missed(color, ball_xy):
    """After grasp + lift + reverse: is the ball still lying on the floor?"""
    snap = _get_vision_snapshot()
    robot = snap["robot"]
    if robot is None:
        return False  # can't tell; assume success
    g = robot_geometry
    near = float(robot["marker_px"]) * 0.6
    for b in snap["balls"]:
        if b["color"] != color:
            continue
        f, s = _rel(robot, b["x"], b["y"])
        ahead = g["grasp_forward"] + 0.3 <= f <= g["grasp_forward"] + 2.2
        if ahead and abs(s - g["grasp_side"]) < 0.7 \
                and math.hypot(b["x"] - ball_xy[0], b["y"] - ball_xy[1]) < near:
            return True
    return False


def _verify_dropoff(wait_s=8.0):
    """Look at the drop-off zone and compare what is in it with the plan.
    Returns {"ok": bool, "detail": str}. Never raises: a zone the camera
    can't see is reported as unverified, not as a failure of the sort."""
    expected = {}
    for c in saved_plan:
        expected[c] = expected.get(c, 0) + 1
    deadline = time.time() + wait_s
    snap = None
    while time.time() < deadline and not auto_stop_event.is_set():
        snap = _get_vision_snapshot()
        if snap["dropoff"] is not None:
            break
        _wait_status("Verifying: looking for the DROP-OFF ZONE - point the camera at it...")
        time.sleep(0.15)
    if auto_stop_event.is_set():
        return {"ok": False, "detail": "stopped"}
    if snap is None or snap["dropoff"] is None:
        return {"ok": False, "detail": "drop-off zone not visible, could not check the balls."}
    time.sleep(0.5)                       # let the tracker settle on a fresh view
    snap = _get_vision_snapshot()
    zone = snap["dropoff"]
    if zone is None:
        return {"ok": False, "detail": "drop-off zone lost while checking."}
    found = {}
    for b in snap["balls"]:
        if _in_zone(b["x"], b["y"], zone, margin=4):
            found[b["color"]] = found.get(b["color"], 0) + 1
    summary = ", ".join(f"{found.get(c, 0)}/{n} {c}" for c, n in expected.items())
    extra = {c: n for c, n in found.items() if c not in expected}
    if all(found.get(c, 0) >= n for c, n in expected.items()) and not extra:
        return {"ok": True, "detail": f"Drop-off zone holds {summary}."}
    return {"ok": False, "detail": f"drop-off zone shows {summary}."}


def run_auto_sort_worker():
    global current_slot_index
    reset_ultrasonic_trace()

    try:
        g = robot_geometry

        # 1. SYSTEM INITIALIZATION (no start-zone outline check)
        ball_detector.disable_start_zone()
        _focus("robot")
        _set_auto(step="init", progress=5, message="Checking Arduino, camera, and ArUco tag...")
        send_serial_raw("STOP")
        send_arm_pose(poses_config["home"])
        time.sleep(0.6)
        if not _wait_for(lambda s: s["robot"] is not None,
                         "Waiting for the robot ArUco marker - point the camera at the robot. Waiting..."):
            raise _Stopped()

        # 2 & 3. DETECT & CLASSIFY BALLS DIRECTLY (no zone outline gating)
        _focus("robot", "balls:orange", "balls:white")
        _set_auto(step="detect", progress=15, message="Scanning for orange and white balls...")
        if not _wait_for(
            lambda s: len(s["balls"]) > 0,
            "Looking for balls in camera view. Waiting..."
        ):
            raise _Stopped()

        time.sleep(0.3)
        saved_balls = [deepcopy(b) for b in _get_vision_snapshot()["balls"]]
        _set_auto(
            step="classify",
            progress=18,
            message=f"Classified {sum(b['color']=='orange' for b in saved_balls)} orange, "
                    f"{sum(b['color']=='white' for b in saved_balls)} white."
        )
        time.sleep(0.3)
        _set_auto(step="plan", progress=22,
                  message=f"Sort order: {' -> '.join(c.upper() for c in saved_plan)}")
        time.sleep(0.3)

        def pickup_sequence_poses(prof):
            _, hover, grasp_open = get_active_pickup_poses(prof)
            grasp_close = list(poses_config["grasp_close"])
            grasp_close[0:3] = grasp_open[0:3]
            lift = list(poses_config["lift"])
            lift[0:3] = hover[0:3]
            return hover, grasp_open, grasp_close, lift

        hover_pose, grasp_open_pose, grasp_close_pose, lift_pose = pickup_sequence_poses(AUTO_PICKUP_RANGE)

        fallback_slot = poses_config.get("slots", {}).get("1", {})
        place_approach = poses_config.get("place_approach") or fallback_slot.get("approach", lift_pose)
        place_drop = poses_config.get("place_drop") or fallback_slot.get("drop", place_approach)

        def pick_live_or_saved(snap, color):
            live = _choose_ball(snap, color)
            if live is not None:
                return live
            if saved_balls and snap.get("robot") is not None:
                fallback_snap = dict(snap)
                fallback_snap["balls"] = deepcopy(saved_balls)
                return _choose_ball(fallback_snap, color)
            return None

        # 4. PICK & PLACE LOOP
        for idx, target_color in enumerate(saved_plan):
            if auto_stop_event.is_set():
                break

            slot_num = idx + 1
            current_slot_index = idx
            base_prog = 25 + idx * 17
            total = len(saved_plan)

            picked = False
            for attempt in range(1, 4):
                if auto_stop_event.is_set():
                    break
                tag = f"[{slot_num}/{total}]" + (f" retry {attempt - 1}" if attempt > 1 else "")
                _set_auto(step="execute", progress=base_prog, slot=slot_num, color=target_color,
                          message=f"{tag} Looking for {target_color.upper()} ball...")

                # Refresh saved_balls from live camera without any zone outline restriction
                _focus("robot", "balls:orange", "balls:white")
                fresh_balls = _get_vision_snapshot()["balls"]
                if fresh_balls:
                    saved_balls = [deepcopy(b) for b in fresh_balls]

                _focus("robot", f"balls:{target_color}")
                chosen = pick_live_or_saved(_get_vision_snapshot(), target_color)
                if chosen is None:
                    chosen = _wait_for(
                        lambda s: pick_live_or_saved(s, target_color),
                        f"{tag} No {target_color.upper()} ball found yet. Waiting..."
                    )
                if not chosen:
                    break

                _set_auto(message=f"{tag} Driving gripper to {target_color.upper()} ball...")
                _focus("robot", "balls:orange", "balls:white")
                lock = _BallLock(chosen)
                _aim_range(AUTO_PICKUP_RANGE)
                reached = _approach(
                    lock, g["grasp_forward"], g["grasp_side"],
                    tol_f=0.22, tol_s=0.16, label=f"{target_color} ball",
                    use_ultrasonic=True, blind_finish=True, timeout_s=90.0, gentle=True
                )
                if auto_stop_event.is_set():
                    break
                if not reached:
                    continue

                _stop()
                _wait_fresh_ultrasonic(settle_s=0.30, timeout_s=0.55)

                # Sweep with ultrasonic immediately to center on the ball while it is hidden under the arm
                best_angle, best_cm = ultrasonic_sweep_and_aim(aim=True)
                if best_cm is not None:
                    _set_auto(message=f"{tag} Ultrasonic map locked: {best_angle}° at {best_cm} cm")

                # Only nudge forward if the ball is still farther than the 6.0 cm gate
                gate_t, gate_tol = _gate_cm()
                telem_after = get_telemetry_snapshot()
                d_after = telem_after.get("distance_cm")
                already_at_gate = (
                    telem_after["pickup_status"] == "READY_TO_PICKUP"
                    or (isinstance(d_after, (int, float)) and d_after <= gate_t + gate_tol)
                )
                if (
                    not already_at_gate
                    and best_cm is not None
                    and (gate_t + gate_tol) < best_cm <= 15.0
                ):
                    _set_auto(message=f"{tag} Nudging forward ({best_cm} cm -> {gate_t:.1f} cm)...")
                    for _ in range(4):
                        if auto_stop_event.is_set():
                            break
                        telem_now = get_telemetry_snapshot()
                        d_now = telem_now.get("distance_cm")
                        if telem_now["pickup_status"] == "READY_TO_PICKUP" or (
                            isinstance(d_now, (int, float)) and d_now <= gate_t + gate_tol
                        ):
                            break
                        _timed_motion(DRIVE["creep_pwm"], DRIVE["creep_pwm"], 0.045)
                        _stop()
                        _wait_fresh_ultrasonic(settle_s=0.32, timeout_s=0.55)
                if auto_stop_event.is_set():
                    break

                grab_range = active_profile()
                hover_pose, grasp_open_pose, grasp_close_pose, lift_pose = pickup_sequence_poses(grab_range)
                _set_auto(progress=base_prog + 6, message=f"{tag} Grasping {target_color.upper()} ball "
                                                          f"({PROFILE_LABEL[grab_range].lower()})...")
                _execute_arm_sequence([
                    ("stopping_base", None),
                    ("hover", hover_pose),
                    ("grasp_open", grasp_open_pose),
                    ("grasp_close", grasp_close_pose),
                    ("lift", lift_pose)
                ])
                if auto_stop_event.is_set():
                    break

                _timed_motion(-130, -130, 0.35)
                _wait_fresh_pose(time.time(), timeout=0.6)
                time.sleep(0.25)

                if _grasp_missed(target_color, (lock.x, lock.y)):
                    _set_auto(message=f"{tag} Missed the ball - retrying...")
                    send_arm_pose(hover_pose, 0.3)
                    continue

                for i, sb in enumerate(saved_balls):
                    if sb.get("color") == target_color and "x" in sb and "y" in sb:
                        if math.hypot(sb["x"] - lock.x, sb["y"] - lock.y) < 0.8:
                            saved_balls.pop(i)
                            break

                picked = True
                break

            if auto_stop_event.is_set():
                break
            if not picked:
                raise RuntimeError(f"Could not pick up the {target_color} ball after 3 attempts.")

            # Step B: Drive directly to Drop-Off slot (no zone-outline early stop)
            _focus("robot", "dropoff")
            _set_auto(progress=base_prog + 9,
                      message=f"[{slot_num}/{total}] Ball collected. Looking for the DROP-OFF ZONE...")
            if not _wait_for(lambda s: s["dropoff"] is not None,
                             f"[{slot_num}/{total}] Looking for the DROP-OFF ZONE - point the camera at it. Waiting..."):
                break
            _set_auto(progress=base_prog + 10,
                      message=f"[{slot_num}/{total}] Carrying ball to Drop-Off slot #{slot_num}...")

            def drop_target(snap, s_num=slot_num):
                d = snap["dropoff"]
                if d is None:
                    return None
                return d["slots"].get(s_num) or d["slots"].get(str(s_num)) or (d["x"], d["y"])

            arrived = _approach(
                drop_target, g["grasp_forward"], g["grasp_side"],
                tol_f=0.3, tol_s=0.25, label="drop-off zone",
                use_ultrasonic=False, blind_finish=False, timeout_s=90.0, gentle=True,
                done_if=None, early_tol_f=0.06      # ~0.6 cm short at most; 0.3 dropped ~3 cm early
            )
            if not arrived or auto_stop_event.is_set():
                break
            _wait_fresh_pose(time.time(), timeout=0.6)

            _set_auto(progress=base_prog + 14,
                      message=f"[{slot_num}/{total}] Placing {target_color.upper()} ball...")
            _execute_arm_sequence([
                ("stopping_base", None),
                ("place_approach", place_approach),
                ("place_drop", place_drop),
                ("return_home", poses_config["home"])
            ])

            _timed_motion(-135, -135, 0.45)

        if auto_stop_event.is_set():
            raise _Stopped()

        # 5. FINISH (skip inaccurate outline-based drop-off verification)
        send_serial_raw("STOP")
        send_arm_pose(poses_config["home"])
        _set_auto(running=False, step="finish", progress=100,
                  message="Mission complete! All balls sorted.")

    except _Stopped:
        _stop()
        _set_auto(running=False, step="init", message="Autonomous sort stopped by operator.")

    except Exception as exc:
        try:
            _stop()
        except Exception:
            pass
        _set_auto(
            running=False,
            error=str(exc),
            message=f"Auto-sort halted: {exc}"
        )

    finally:
        ball_detector.disable_start_zone()
        _focus(None)
        _aim_range(None)


class _Stopped(Exception):
    pass

load_robot_geometry()

LEARNED_FILE = ROOT / "learned_settings.json"

def load_learned_settings():
    """Settings learned from recorded demonstrations (learn_from_recordings.py
    --apply). Only known keys of DRIVE / US_LOCK / robot geometry are taken."""
    if not LEARNED_FILE.exists():
        return
    try:
        data = json.loads(LEARNED_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"learned_settings.json ignored: {exc}")
        return
    geometry = dict(data.get("geometry") or {})
    # The learned grasp point belongs to the pickup range the runs were recorded
    # in (older files have no "profile": those runs were all long range)
    prof = normalize_profile(data.get("profile"), "long")
    if isinstance(geometry.get("grasp_forward"), (int, float)) and isinstance(geometry.get("grasp_side"), (int, float)):
        _learned_grasp[prof] = (float(geometry.pop("grasp_forward")), float(geometry.pop("grasp_side")))
    for name, table, values in (("DRIVE", DRIVE, data.get("DRIVE")), ("US_LOCK", US_LOCK, data.get("US_LOCK")),
                                ("geometry", robot_geometry, geometry)):
        for k, v in (values or {}).items():
            if k in table and isinstance(v, (int, float)):
                table[k] = v
    print(f"Learned settings applied from {LEARNED_FILE.name}")


# =====================================================
# PICKUP RANGES: CLOSE / LONG
# =====================================================
# Each range has its own ultrasonic READY window (the Arduino holds only one,
# so the active range's window is sent to it on connect and on every switch)
# and its own camera grasp point (where the ball sits when it's READY).
# Stored in pickup_ranges.json:
#   {"close": {"target_cm", "tolerance_cm", "grasp_forward", "grasp_side"}, "long": {...}}
PICKUP_RANGES_FILE = ROOT / "pickup_ranges.json"
# Default READY window of the close range (target cm, tolerance cm). Only used
# when pickup_ranges.json has no value: what is saved there (the gate setting
# in the UI) always wins.
CLOSE_RANGE_GATE = (3.7, 0.4)
# Automatic mode uses the existing ultrasonic indicator's READY status.
# Its target is fixed at exactly 6 cm; the existing configured tolerance and
# indicator smoothing remain unchanged.
AUTO_PICKUP_TRIGGER_CM = 6.0
AUTO_PICKUP_RANGE = "long"
# Long range keeps the window that was on the Arduino before the split
# (read from it on the first connect).
pickup_ranges = {"close": {}, "long": {}}
_learned_grasp = {}                 # {profile: (forward, side)} from learned_settings.json
_gate_sync_lock = threading.Lock()


def _save_pickup_ranges():
    temporary = PICKUP_RANGES_FILE.with_suffix(".tmp")
    temporary.write_text(json.dumps(pickup_ranges, indent=4), encoding="utf-8")
    temporary.replace(PICKUP_RANGES_FILE)


def _load_pickup_ranges():
    try:
        data = json.loads(PICKUP_RANGES_FILE.read_text(encoding="utf-8"))
        existed = True
    except (OSError, ValueError):
        data, existed = {}, False
    changed = not existed
    for prof in PICKUP_PROFILES:
        src = data.get(prof) if isinstance(data.get(prof), dict) else {}
        pickup_ranges[prof] = {k: float(src[k]) for k in ("target_cm", "tolerance_cm", "grasp_forward", "grasp_side")
                               if isinstance(src.get(k), (int, float))}
    for key, default in zip(("target_cm", "tolerance_cm"), CLOSE_RANGE_GATE):
        if key not in pickup_ranges["close"]:       # only fill what is missing
            pickup_ranges["close"][key] = default
            changed = True
    if "grasp_forward" not in pickup_ranges["long"]:
        # The grip point calibrated before the split was made for the long range
        pickup_ranges["long"]["grasp_forward"] = float(robot_geometry["grasp_forward"])
        pickup_ranges["long"]["grasp_side"] = float(robot_geometry["grasp_side"])
        changed = True
    # Ignore an older learned long-range target: automatic pickup is tied to
    # the existing indicator's 6 cm READY point. Keep its saved tolerance.
    if pickup_ranges["long"].get("target_cm") != AUTO_PICKUP_TRIGGER_CM:
        pickup_ranges["long"]["target_cm"] = AUTO_PICKUP_TRIGGER_CM
        changed = True
    if changed:
        _save_pickup_ranges()
    for prof, (f, s_) in _learned_grasp.items():
        pickup_ranges[prof]["grasp_forward"], pickup_ranges[prof]["grasp_side"] = f, s_


def _profile_gate(prof):
    """(target, tolerance) cm of a range's READY window, or None if not known yet."""
    entry = pickup_ranges.get(prof) or {}
    if "target_cm" in entry and "tolerance_cm" in entry:
        return entry["target_cm"], entry["tolerance_cm"]
    return None


def _grasp_point(prof):
    """(forward, side, estimated) camera grasp point of a range. A range that
    was never calibrated borrows the other range's point, moved by the
    difference of their READY distances."""
    entry = pickup_ranges.get(prof) or {}
    if "grasp_forward" in entry and "grasp_side" in entry:
        return entry["grasp_forward"], entry["grasp_side"], False
    other = "long" if prof == "close" else "close"
    o = pickup_ranges.get(other) or {}
    f = o.get("grasp_forward", robot_geometry["grasp_forward"])
    side = o.get("grasp_side", robot_geometry["grasp_side"])
    g_this, g_other = _profile_gate(prof), _profile_gate(other)
    if g_this and g_other:
        f += (g_this[0] - g_other[0]) / _marker_cm()
    return round(f, 3), side, True


def apply_profile_geometry():
    """Point auto mode's camera grasp point at the range it aims at (close
    unless it fell back to long range)."""
    f, side, _ = _grasp_point(_range_state["lock"] or "close")
    robot_geometry["grasp_forward"] = float(f)
    robot_geometry["grasp_side"] = float(side)
    ball_detector.set_robot_geometry(robot_geometry)


def _aim_range(prof):
    """Auto mode: only this range's window counts as READY from now on
    (None = both again), and the camera aims at its grasp point."""
    with telemetry_lock:
        _range_state["lock"] = prof
        if prof:
            _range_state["in_use"] = prof
        _steady["status"] = _steady["range"] = None
    apply_profile_geometry()
    # The Arduino brakes on the window of the range now in use
    sync_pickup_gate(timeout=1.0)


def _brake_profile():
    """The range whose window the Arduino holds: the nearest one, so the
    robot can still be driven into the other (further) window."""
    known = [(g[0], p) for p in PICKUP_PROFILES for g in [_profile_gate(p)] if g]
    return min(known)[1] if known else "close"


def range_for_distance(d, slack=None):
    """'close' / 'long': which range's READY window a reading is in, or None."""
    if d is None or d >= 400:
        return None
    slack = PICKUP_STEADY["slack_cm"] if slack is None else slack
    best = None
    for prof in PICKUP_PROFILES:
        gate = _profile_gate(prof)
        if gate is None:
            continue
        off = abs(d - gate[0])
        if off <= gate[1] + slack and (best is None or off < best[1]):
            best = (prof, off)
    return best[0] if best else None


def _windows_text():
    parts = []
    for prof in PICKUP_PROFILES:
        gate = _profile_gate(prof)
        if gate:
            parts.append(f"{prof} {gate[0] - gate[1]:.1f}-{gate[0] + gate[1]:.1f} cm")
    return " or ".join(parts)


def range_summary(prof):
    gate = _profile_gate(prof)
    f, side, estimated = _grasp_point(prof)
    return {
        "profile": prof,
        "label": PROFILE_LABEL[prof],
        "target_cm": gate[0] if gate else None,
        "tolerance_cm": gate[1] if gate else None,
        "grasp_forward": f,
        "grasp_side": side,
        "grasp_estimated": estimated,
    }


def active_gate():
    out = range_summary(active_profile())
    if out["target_cm"] is None:          # long range before the first connect
        t, tol = _gate_cm()
        out["target_cm"], out["tolerance_cm"] = t, tol
    return out


def _wait_ugate(timeout):
    deadline = time.time() + timeout
    while time.time() < deadline:
        with telemetry_lock:
            gate = telemetry_state["ugate"]
        if gate is not None:
            return gate
        time.sleep(0.05)
    return None


def sync_pickup_gate(timeout=1.5):
    """Put the active range's READY window on the Arduino: it brakes on that
    window, so auto/semi stop at the range they are aiming at (a long-range
    target is no longer driven past to the close window). Returns (ok, message)."""
    if not (serial_conn and serial_conn.is_open):
        return False, "Arduino not connected: the pickup distance is sent when it connects."
    with _gate_sync_lock:
        try:
            with telemetry_lock:
                have = telemetry_state["ugate"]
            if have is None:
                send_serial_raw("UGATE?")
                have = _wait_ugate(timeout)
            if "target_cm" not in pickup_ranges["long"]:
                # First connect after the close/long split: the Arduino holds the long-range window
                if have is None:
                    return False, "The Arduino didn't report its pickup distance (upload the new firmware?)."
                pickup_ranges["long"]["target_cm"], pickup_ranges["long"]["tolerance_cm"] = have
                _save_pickup_ranges()
                apply_profile_geometry()      # the close grasp estimate depends on it
            want = _profile_gate(active_profile()) or _profile_gate(_brake_profile())
            # The firmware rejects tolerance < 0.1 and float parsing can land just
            # under 0.1 (-> "ERR UGATE RANGE", no reply): keep clear of the limit
            want = (want[0], max(want[1], 0.05))
            if have and abs(have[0] - want[0]) < 0.02 and abs(have[1] - want[1]) < 0.02:
                return True, "Pickup distance already set on the Arduino."
            with telemetry_lock:
                telemetry_state["ugate"] = None
            send_serial_raw(f"UGATE,{want[0]:.2f},{want[1]:.2f}")
            if _wait_ugate(timeout) is None and want[1] < 0.12:
                # Older firmware rejects a tolerance below 0.1: its window is only used
                # for braking; READY itself is decided here at exactly 6.0
                send_serial_raw(f"UGATE,{want[0]:.2f},0.12")
            if _wait_ugate(timeout) is None:
                return False, "The Arduino didn't confirm the pickup distance (upload the new firmware?)."
            return True, f"Arduino now stops at {want[0]:.1f} cm."
        except Exception as exc:
            return False, str(exc)


load_learned_settings()
_load_pickup_ranges()
apply_profile_geometry()


@app.post("/api/auto/calibrate_grasp")
def calibrate_grasp():
    """
    Put an ORANGE ball where the arm picks it up in the ACTIVE pickup range
    (close or long), in front of the robot at that range's ultrasonic READY
    distance, with robot and ball in view, then call this. Measures where that
    grasp point is relative to the ArUco marker, so the camera aims auto mode
    at the same spot the ultrasonic gate stops at. Saved for that range only.
    """
    if not camera_running:
        return jsonify({"ok": False, "error": "Start the camera first."}), 409

    # Let the detector see the area right in front of the robot body
    ball_detector.body_front_override = robot_geometry["pivot_forward"]
    try:
        samples = []
        us_samples = []
        deadline = time.time() + 2.5
        while time.time() < deadline and len(samples) < 8:
            time.sleep(0.12)
            _, us_d = _us_reading()
            if us_d is not None:
                us_samples.append(us_d)
            snap = _get_vision_snapshot()
            robot = snap["robot"]
            if robot is None:
                continue
            best = None
            for b in snap["balls"]:
                f, s = _rel(robot, b["x"], b["y"])
                if not (0.8 <= f <= 5.0 and abs(s) <= 1.2):
                    continue
                score = (0 if b["color"] == "orange" else 1, abs(s), f)
                if best is None or score < best[0]:
                    best = (score, f, s, float(b["radius"]) / float(robot["marker_px"]))
            if best is not None:
                samples.append(best[1:])
    finally:
        ball_detector.body_front_override = None

    if len(samples) < 3:
        return jsonify({
            "ok": False,
            "error": "Need the robot marker and the ball in front of the gripper in view. Try again."
        }), 409

    # The camera's grasp point must be where the ultrasonic gate says READY,
    # otherwise auto mode drives to one spot and the sensor stops at another.
    # The reading also says which range this grip point is for.
    us_med = sorted(us_samples)[len(us_samples) // 2] if us_samples else None
    if us_med is None:
        return jsonify({
            "ok": False,
            "error": "No ultrasonic reading - is the Arduino connected? Nothing saved."
        }), 409
    prof = range_for_distance(us_med, slack=LOCK_CONFIRM["edge_cm"])
    if prof is None:
        return jsonify({
            "ok": False,
            "error": f"The sensor reads {us_med:.1f} cm: that's in neither pickup range "
                     f"({_windows_text()}). Move the ball into one and try again. Nothing saved."
        }), 409

    arr = sorted(samples)
    mid = arr[len(arr) // 2]
    pickup_ranges[prof]["grasp_forward"] = round(float(mid[0]), 3)
    pickup_ranges[prof]["grasp_side"] = round(float(sorted(x[1] for x in samples)[len(samples) // 2]), 3)
    _learned_grasp.pop(prof, None)        # a fresh calibration beats older learned runs
    _save_pickup_ranges()
    apply_profile_geometry()
    ratio = float(sorted(x[2] for x in samples)[len(samples) // 2])
    if 0.10 <= ratio <= 0.5:
        robot_geometry["ball_radius_ratio"] = round(ratio, 3)
    save_robot_geometry()

    return jsonify({"ok": True, "geometry": robot_geometry, "samples": len(samples),
                    "ultrasonic_cm": round(us_med, 1), "profile": prof,
                    "range": range_summary(prof)})


# =====================================================
# PHONE-MODE AUTO (camera on the robot, no ArUco marker)
# Numbers come from recorded demonstrations (recordings/run_*.jsonl):
#  - ball at the pick-up pose: x ~ -0.17, y ~ 580-590 (of 640), radius 53-55 px,
#    ultrasonic READY (6.0-6.3 cm)
#  - the operator drives in short bursts and waits ~1 s (camera lag) between them
#  - the robot drifts LEFT: about 0.45 s of right turn per 1 s of forward driving
# =====================================================
PHONE_AUTO = {
    "target_x": -0.17,        # where the ball sits in the picture when it is at the gripper
    "x_tol": 0.10,            # aligned: |x - target| below this -> drive forward
    "turn_pwm": 170,
    "fwd_pwm": 170,
    "turn_min_s": 0.04, "turn_max_s": 0.12, "turn_gain": 0.30,   # turn s = min + gain*|err|
    "fwd_far_s": 0.25,        # forward burst while the ball is still small / high
    "fwd_mid_s": 0.12,
    "fwd_near_s": 0.07,
    "mid_y": 500, "near_y": 550,
    "drift_right_ratio": 0.45,   # feed-forward right turn after a forward burst (x forward s)
    "settle_s": 0.25,         # extra wait on top of the camera lag
    "ready_hold_s": 1.0,      # ultrasonic READY must hold this long (and the ball be in pose)
    "pose_min_y": 540, "pose_min_r": 40,
    "confirm_frames": 2,      # consecutive looks that must agree before a drive step
    "search_turn_s": 0.08,    # turn right in small steps while looking for a ball
    "pickup_range": "long",   # READY window auto aims at: long = 6.0 cm (what the recordings used)
    "stop_cm": 2.5,           # never drive forward closer than this (ultrasonic)
    # Landing on exactly 6.0 cm (from run_20261209_060451: you backed off in
    # ~0.05-0.13 s reverse taps, typically 0.07, waiting ~1-1.5 s between them)
    "exact_back_s": 0.06,     # reverse tap when closer than 6.0
    "exact_fwd_s": 0.05,      # forward tap in the last 2 cm
    "exact_wait_s": 1.0,      # wait after a tap for fresh ultrasonic readings
    "give_up_s": 150.0,       # per ball
    # Drop-off (provisional, from one recorded sample): box centre and size in the picture
    "drop_x": 356.0, "drop_y": 534.0, "drop_h": 192.0, "drop_x_tol": 45.0,   # lowest of runs 1-2 (367,534,h221), (354,546,h192): both must be reached
    "drop_top": 469.0,        # stop when the box's top edge is this low (px); your places: 418, 448, 469
    "drop_search_s": 60.0,
    # After the pick-up every recorded carry started with LEFT turns (0.9-1.1 s in
    # total, in ~0.12 s bursts) to bring the drop-off box into view
    "carry_left_total_s": 1.0,
    "carry_left_burst_s": 0.12,
    "after_place_right_s": 0.9,    # after a place the operator turned right (0.7-1.9 s, mostly ~0.9) to head back
    "return_turn_max_s": 4.0,      # ...and kept turning right until the pickup zone / ball / line showed (at most this long)
    # FIXED route from the drop-off (arm home after a place) to the pickup zone,
    # replayed exactly as you drove it in run_20261209_061742:
    # (move, seconds, pause after). R = turn right, F = forward, at 170 PWM.
    # After it the ball approach takes over (the ball showed close, x 0.23, 11 cm).
    "return_route": [
        ("R", 0.42, 0.80), ("R", 0.16, 0.80), ("R", 0.19, 1.00), ("R", 0.19, 1.33),
        ("R", 0.17, 1.02), ("R", 0.08, 2.38),
        ("F", 0.18, 1.21), ("F", 0.15, 1.00),
    ],
    # Following the green line (from the recordings: with no ball in view the
    # operator drove forward while the line sat within about -0.15..+0.4 of
    # centre, and turned right when it slid right of ~+0.5)
    "line_right_at": 0.45,    # line offset above this -> turn right
    "line_left_at": -0.30,    # line offset below this -> turn left
    "line_fwd_s": 0.30,
    "line_max_angle": 60.0,   # a "line" lying nearly flat across the view is not the guide
    "look_left_steps": 3,     # ball not found: look LEFT first (this many turn steps), then right
    "look_step_s": 0.10,      # turn per look step (a camera wait follows each one)
    "look_again_after": 12,   # line steps before looking around again (only if the line is lost)
    "line_far_weight": 0.6,   # steer on where the line GOES (look-ahead row), not only where it starts
    # A third of the view ahead with less mat than this = outside the arena.
    # run_20261209_060451 (all inside): with 0.30, 73% of frames read "all outside";
    # with 0.05 only 4%. Your outside screenshot read right = 0.00, so 0.05 still sees it.
    "arena_in_frac": 0.05,
    "lost_side_x": 0.35,      # ball lost while |x| was beyond this -> turn towards that side
    "lost_side_s": 3.0,       # ...for this long after it vanished
    "lost_wait_s": 1.2,       # a ball that drops out of view is waited for this long before reacting
                              # (recordings: it dropped out for 0.8-1.0 s and you did nothing; it came back)
    # Ball lost while it was already close (hidden under the arm / below the picture):
    # step back until it shows again
    "back_s": 0.08, "back_pwm": 170, "back_max_steps": 6,
    "close_y": 540,           # last seen at least this far down = it was close
    "close_cm": 12.0,         # ...or the ultrasonic reads less than this
    # After the grab: is the ball really in the gripper? (from the recordings)
    # A held ball shows at a fixed spot at the bottom of the picture; a ball that
    # was missed is still lying where it was (big, low, at the pick-up pose).
    "held_x": -0.28, "held_x_tol": 0.14, "held_min_y": 595, "held_max_r": 34,
    "check_back_steps": 3,    # step back up to this many times to look for the ball on the floor
    "grab_tries": 3,          # grabs per ball before giving up
}


PHONE_LEARNED_FILE = ROOT / "learned_phone.json"


def _load_phone_learned():
    """Override PHONE_AUTO with what learn_phone_auto.py --apply learned."""
    try:
        data = json.loads(PHONE_LEARNED_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    for k, v in data.items():
        if k in PHONE_AUTO and isinstance(v, (int, float)):
            PHONE_AUTO[k] = v
    print(f"Phone-auto settings learned from {PHONE_LEARNED_FILE.name}")


_load_phone_learned()


def _phone_sleep(seconds):
    end = time.time() + seconds
    while time.time() < end and not auto_stop_event.is_set():
        time.sleep(0.03)


def _phone_wait_view():
    """Let the camera catch up with the last move (its picture is ~1 s old)."""
    _phone_sleep(_camera_lag() + PHONE_AUTO["settle_s"])


def _phone_pulse(left, right, seconds):
    _motors(left, right)
    _phone_sleep(seconds)
    _stop()


def _phone_target(color):
    """Best ball of `color` in the lower part of the picture (largest = nearest)."""
    best = None
    for b in _get_vision_snapshot()["balls"]:
        if b["color"] != color:
            continue
        if best is None or b.get("radius", 0) > best.get("radius", 0):
            best = b
    return best


def _phone_ready(ball):
    """Ultrasonic says READY and the ball is where it was when you pressed PICK UP."""
    P = PHONE_AUTO
    if get_telemetry_snapshot().get("pickup_status") != "READY_TO_PICKUP":
        return False
    return (ball is not None and ball["y"] >= P["pose_min_y"] and ball.get("radius", 0) >= P["pose_min_r"]
            and abs(float(ball.get("norm_x", 0.0)) - P["target_x"]) <= P["x_tol"] + 0.05)


def _phone_arena():
    """Which thirds of the view ahead are arena (mat), or None if not measured.
    {"left": bool, "center": bool, "right": bool, "raw": {...}}"""
    a = _get_vision_snapshot().get("arena")
    if not a:
        return None
    t = float(ball_detector.settings.get("arena_in_frac", PHONE_AUTO["arena_in_frac"]))
    return {"left": a["left"] >= t, "center": a["center"] >= t, "right": a["right"] >= t, "raw": a}


def _phone_arena_turn_dir(default):
    """Turn direction (+1 right, -1 left) that keeps the robot looking into the arena."""
    ar = _phone_arena()
    if ar is not None:
        if not (ar["left"] or ar["center"] or ar["right"]):
            return -1                  # all outside: find the arena by turning left
        if ar["left"] and not ar["right"]:
            return -1
        if ar["right"] and not ar["left"]:
            return 1
    return default


def _phone_line_step(tag):
    """One step of following the green line (no ball to aim at). True if it moved.
    Steers on where the line goes (near + look-ahead point), and never turns or
    drifts towards a side of the view that is outside the arena."""
    P = PHONE_AUTO
    line = _get_vision_snapshot().get("line")
    if not line or abs(line["angle_deg"]) > P["line_max_angle"]:
        return False
    off = float(line["offset"])
    far = float(line.get("far_offset", off))
    wf = P["line_far_weight"]
    aim = (1.0 - wf) * off + wf * far
    ar = _phone_arena()
    right_out = ar is not None and not ar["right"]
    left_out = ar is not None and not ar["left"]
    n_in = 3 if ar is None else sum(1 for k in ("left", "center", "right") if ar[k])
    # Forward is fine while at least TWO of the three bars are green (inside)
    fwd_ok = n_in >= 2

    want = "right" if aim > P["line_right_at"] else ("left" if aim < P["line_left_at"] else "fwd")
    why = ""
    if n_in == 0:
        want, why = "left", " (all outside the arena - turning left to find it)"
    elif want == "right" and right_out:
        want, why = ("fwd" if fwd_ok else "left"), " (right side is outside the arena)"
    elif want == "left" and left_out:
        want, why = ("fwd" if fwd_ok else "right"), " (left side is outside the arena)"
    if want == "fwd" and not fwd_ok:
        # Only one bar green: turn towards it (centre only -> left, as when searching)
        if ar["right"] and not ar["left"]:
            want, why = "right", " (only the right is inside the arena)"
        else:
            want, why = "left", " (only one side is inside the arena - turning left)"

    if want == "right":
        _set_auto(message=f"{tag} Following the line: turning right (aim {aim:+.2f}){why}")
        _phone_pulse(P["turn_pwm"], -P["turn_pwm"],
                     min(P["turn_max_s"] + 0.05, 0.10 + 0.08 * max(0.0, aim - P["line_right_at"])))
    elif want == "left":
        _set_auto(message=f"{tag} Following the line: turning left (aim {aim:+.2f}){why}")
        _phone_pulse(-P["turn_pwm"], P["turn_pwm"],
                     min(P["turn_max_s"] + 0.05, 0.08 + 0.08 * max(0.0, P["line_left_at"] - aim)))
    else:
        _set_auto(message=f"{tag} Following the line forward (aim {aim:+.2f}){why}")
        _phone_pulse(P["fwd_pwm"], P["fwd_pwm"], P["line_fwd_s"])
        # The robot drifts left on its own: correct with a small right turn, but
        # not when the line heads left or the right side is already outside
        if not right_out and aim > -0.1:
            _phone_sleep(0.12)
            _phone_pulse(P["turn_pwm"], -P["turn_pwm"], P["line_fwd_s"] * P["drift_right_ratio"])
    return True


def _phone_check_held(color, tag):
    """After grab + lift: True when the ball is in the gripper, False when it was missed.
    Held = seen at the gripper's spot in the picture. Missed = a ball of this colour is
    still on the floor in the pick-up pose. Neither -> step back a little to see (up to
    check_back_steps); still neither -> nothing is lying there, so take it as held."""
    P = PHONE_AUTO
    for step in range(P["check_back_steps"] + 1):
        _phone_wait_view()
        held = floor = False
        for b in _get_vision_snapshot()["balls"]:
            if b["color"] != color:
                continue
            x, y, r = float(b.get("norm_x", 0.0)), int(b["y"]), b.get("radius", 0)
            if (abs(x - P["held_x"]) <= P["held_x_tol"] and y >= P["held_min_y"]
                    and r <= P["held_max_r"]):
                held = True
            elif (y >= P["pose_min_y"] - 20 and r >= P["pose_min_r"] - 6
                  and abs(x - P["target_x"]) <= P["x_tol"] + 0.12):
                floor = True
        if floor:
            _set_auto(message=f"{tag} The {color} ball is still on the floor - the grab missed.")
            return False
        if held:
            _set_auto(message=f"{tag} The {color} ball is in the gripper.")
            return True
        if step < P["check_back_steps"]:
            _set_auto(message=f"{tag} Checking the gripper: stepping back to look ({step + 1})...")
            _phone_pulse(-P["back_pwm"], -P["back_pwm"], P["back_s"])
    _set_auto(message=f"{tag} Nothing left on the floor - taking the ball as held.")
    return True


def _phone_pick_one(color, tag):
    P = PHONE_AUTO
    t_start = time.time()
    seen_n = 0
    ready_since = None
    lost = 0
    last_seen = None
    back_steps = 0
    lost_since = None
    look_i = 0             # left-first look-around step, reset whenever the ball is seen
    while not auto_stop_event.is_set():
        if time.time() - t_start > P["give_up_s"]:
            raise RuntimeError(f"{tag} gave up looking for the {color} ball.")
        ball = _phone_target(color)

        # Pick up as soon as READY has held while the ball is in the pick-up pose
        if _phone_ready(ball):
            ready_since = ready_since or time.time()
            if time.time() - ready_since >= P["ready_hold_s"]:
                return True
            _phone_sleep(0.1)
            continue
        ready_since = None

        if ball is not None:
            last_seen = (float(ball.get("norm_x", 0.0)), time.time(), int(ball["y"]))
            back_steps = 0
            look_i = 0
        if ball is None:
            lost += 1
            seen_n = 0
            lost_since = lost_since or time.time()
            if time.time() - lost_since < P["lost_wait_s"]:
                _phone_sleep(0.2)
                continue
            # It was already close: it has slipped below the picture, so step back to see it again
            d_cm = get_telemetry_snapshot().get("distance_cm")
            was_close = (last_seen is not None and time.time() - last_seen[1] < 5.0
                         and last_seen[2] >= P["close_y"])
            us_close = isinstance(d_cm, (int, float)) and 0 < d_cm < P["close_cm"]
            if (was_close or us_close) and back_steps < P["back_max_steps"]:
                back_steps += 1
                _set_auto(message=f"{tag} Ball is close but out of view: stepping back ({back_steps})")
                _phone_pulse(-P["back_pwm"], -P["back_pwm"], P["back_s"])
            # Ball just left the picture at the side: turn that way to get it back
            elif last_seen and time.time() - last_seen[1] < P["lost_side_s"] and abs(last_seen[0]) >= P["lost_side_x"]:
                d = 1 if last_seen[0] > 0 else -1
                _set_auto(message=f"{tag} Ball left the view on the {'right' if d > 0 else 'left'}: turning {'right' if d > 0 else 'left'}")
                _phone_pulse(d * P["turn_pwm"], -d * P["turn_pwm"], P["search_turn_s"])
            # No ball: FOLLOW THE LINE first - it leads to the balls
            elif _phone_line_step(tag):
                look_i = 0
            # No line either: look LEFT first, then right, then back to where it
            # started (so the look-around never undoes a heading)
            elif look_i < 4 * P["look_left_steps"]:
                L = P["look_left_steps"]
                d = -1 if (look_i < L or look_i >= 3 * L) else 1
                look_i += 1
                what = "looking left" if look_i <= L else ("looking right" if look_i <= 3 * L else "back to centre")
                _set_auto(message=f"{tag} No ball and no line: {what} ({look_i}/{4 * L})")
                _phone_pulse(d * P["turn_pwm"], -d * P["turn_pwm"], P["look_step_s"])
            else:
                d = -1             # always look left first
                _set_auto(message=f"{tag} Looking for the {color.upper()} ball (turning left)...")
                _phone_pulse(d * P["turn_pwm"], -d * P["turn_pwm"], P["search_turn_s"])
            _phone_wait_view()
            continue
        lost = 0
        lost_since = None
        seen_n += 1
        if seen_n < P["confirm_frames"]:
            _phone_sleep(0.3)
            continue

        err = float(ball.get("norm_x", 0.0)) - P["target_x"]
        if abs(err) > P["x_tol"]:
            sec = min(P["turn_max_s"], P["turn_min_s"] + P["turn_gain"] * abs(err))
            d = 1 if err > 0 else -1                       # ball right of the aim point -> turn right
            _set_auto(message=f"{tag} Aligning ({'right' if d > 0 else 'left'}, x={ball['norm_x']:+.2f})")
            _phone_pulse(d * P["turn_pwm"], -d * P["turn_pwm"], sec)
            seen_n = 0
        else:
            telem = get_telemetry_snapshot()
            d_cm = telem.get("distance_cm")
            if isinstance(d_cm, (int, float)) and 0 < d_cm < P["stop_cm"]:
                _set_auto(message=f"{tag} Too close ({d_cm:.1f} cm): backing off a little.")
                _phone_pulse(-P["fwd_pwm"], -P["fwd_pwm"], 0.08)
                _phone_wait_view()
                continue
            if telem.get("pickup_status") == "TOO_CLOSE" and isinstance(d_cm, (int, float)) and d_cm < 8.0:
                # Closer than exactly 6.0 cm: a tiny step back, READY only at 6.0
                _set_auto(message=f"{tag} {d_cm:.1f} cm - backing to exactly 6.0 cm")
                _phone_pulse(-P["back_pwm"], -P["back_pwm"], P["exact_back_s"])
                _phone_sleep(P["exact_wait_s"])
                continue
            y = ball["y"]
            sec = P["fwd_far_s"] if y < P["mid_y"] else (P["fwd_mid_s"] if y < P["near_y"] else P["fwd_near_s"])
            exact = isinstance(d_cm, (int, float)) and 0 < d_cm < 8.0
            if exact:
                sec = min(sec, P["exact_fwd_s"])       # last 2 cm: tiny taps so it stops ON 6.0
            _set_auto(message=f"{tag} Driving to the {color} ball (y={y}, r={ball.get('radius')})")
            _phone_pulse(P["fwd_pwm"], P["fwd_pwm"], sec)
            # The robot veers left: straighten with a small right turn, like the operator does
            fix = sec * P["drift_right_ratio"]
            if fix >= 0.03:
                _phone_sleep(0.12)
                _phone_pulse(P["turn_pwm"], -P["turn_pwm"], fix)
            seen_n = 0
        _phone_wait_view()
    return False


def _phone_carry_to_dropoff(tag):
    """Search for the drop-off box, then drive to where the recorded place happened.
    Returns True when in place; False means 'let the operator finish this one'."""
    P = PHONE_AUTO
    t0 = time.time()
    seen = 0
    # Like the operator: turn left first (stop as soon as the drop-off box shows)
    turned = 0.0
    while (turned < P["carry_left_total_s"] and not auto_stop_event.is_set()
           and _get_vision_snapshot().get("dropoff") is None):
        _set_auto(message=f"{tag} Turning left to find the drop-off box...")
        _phone_pulse(-P["turn_pwm"], P["turn_pwm"], P["carry_left_burst_s"])
        turned += P["carry_left_burst_s"]
        _phone_sleep(0.1)
    _phone_wait_view()
    while not auto_stop_event.is_set() and time.time() - t0 < P["drop_search_s"]:
        z = _get_vision_snapshot().get("dropoff")
        if z is None:
            seen = 0
            if not _phone_line_step(tag):
                _set_auto(message=f"{tag} Looking for the drop-off box (turning left)...")
                _phone_pulse(-P["turn_pwm"], P["turn_pwm"], P["search_turn_s"])
            _phone_wait_view()
            continue
        seen += 1
        if seen < 2:
            _phone_sleep(0.3)
            continue
        zx, zy = float(z["x"]), float(z["y"])
        zh = float(z["bbox"][3]) if z.get("bbox") else 0.0
        ztop = float(z["bbox"][1]) if z.get("bbox") else 0.0
        err = zx - P["drop_x"]
        if abs(err) > P["drop_x_tol"]:
            d = 1 if err > 0 else -1
            _set_auto(message=f"{tag} Aligning to the drop-off (x={zx:.0f})")
            _phone_pulse(d * P["turn_pwm"], -d * P["turn_pwm"], P["turn_min_s"] + 0.0003 * abs(err))
            seen = 0
        elif ztop >= P["drop_top"]:
            # Close up the box runs off the bottom of the picture, so its TOP edge
            # tells how near it is. Drive on until the top edge is as low as where
            # you pressed PLACE (deepest recorded place: top 469 px)
            _set_auto(message=f"{tag} At the drop-off (box top {ztop:.0f} px >= {P['drop_top']:.0f})")
            return True
        else:
            d_cm = get_telemetry_snapshot().get("distance_cm")
            if isinstance(d_cm, (int, float)) and 0 < d_cm < 12:
                return True
            _set_auto(message=f"{tag} Driving to the drop-off (box top {ztop:.0f} px, stop at {P['drop_top']:.0f})")
            _phone_pulse(P["fwd_pwm"], P["fwd_pwm"], P["fwd_mid_s"])
            ar = _phone_arena()
            if ar is None or ar["right"]:          # never drift towards the outside
                _phone_sleep(0.12)
                _phone_pulse(P["turn_pwm"], -P["turn_pwm"], P["fwd_mid_s"] * P["drift_right_ratio"])
            seen = 0
        _phone_wait_view()
    return False


def _phone_turn_to_pickup(tag, next_color):
    """After a place: drive the FIXED recorded route from the drop-off to the
    pickup zone (PHONE_AUTO["return_route"]), tap for tap. The arena bars read
    ~0 around the zones, so they are not used here. Forward taps are skipped if
    something is already close in front (ultrasonic)."""
    P = PHONE_AUTO
    route = P["return_route"]
    for i, (move, secs, pause) in enumerate(route, 1):
        if auto_stop_event.is_set():
            return
        if move == "F":
            d_cm = get_telemetry_snapshot().get("distance_cm")
            if isinstance(d_cm, (int, float)) and 0 < d_cm < 12.0:
                _set_auto(message=f"{tag} Return route: something {d_cm:.0f} cm ahead - "
                                  f"handing over to the ball approach.")
                return
            _set_auto(message=f"{tag} Return route to the pickup zone: forward {secs:.2f} s ({i}/{len(route)})")
            _phone_pulse(P["fwd_pwm"], P["fwd_pwm"], secs)
        else:
            d = 1 if move == "R" else -1
            _set_auto(message=f"{tag} Return route to the pickup zone: turning "
                              f"{'right' if d > 0 else 'left'} {secs:.2f} s ({i}/{len(route)})")
            _phone_pulse(d * P["turn_pwm"], -d * P["turn_pwm"], secs)
        _phone_sleep(pause)
    _set_auto(message=f"{tag} At the pickup zone - looking for the {next_color.upper()} ball.")


def run_phone_auto_worker():
    global current_slot_index
    try:
        _focus(None)                      # all balls, pickup + drop-off zones
        _set_auto(step="init", progress=5, message="Phone auto: checking Arduino and camera...")
        send_serial_raw("STOP")
        send_arm_pose(poses_config["home"])
        time.sleep(0.6)
        with semi_lock:
            semi_state["holding"] = False
        _aim_range(PHONE_AUTO["pickup_range"])     # READY window of that range, also set on the Arduino

        total = len(saved_plan)
        for idx, color in enumerate(saved_plan):
            if auto_stop_event.is_set():
                break
            current_slot_index = idx
            tag = f"[{idx + 1}/{total}]"
            prog = 10 + idx * 22
            _set_auto(step="execute", progress=prog, slot=idx + 1, color=color,
                      message=f"{tag} Looking for the {color.upper()} ball...")
            got = False
            for attempt in range(1, int(PHONE_AUTO["grab_tries"]) + 1):
                ptag = tag if attempt == 1 else f"{tag} retry {attempt - 1}"
                if not _phone_pick_one(color, ptag):
                    break
                _stop()
                # Same arm routine as the PICK UP button
                pr = get_telemetry_snapshot().get("pickup_range") or PHONE_AUTO["pickup_range"]
                with semi_lock:
                    semi_state.update(busy=True, step="starting", slot=idx + 1, expected_color=color,
                                      error=None, range=pr)
                _set_auto(message=f"{ptag} Picking up the {color.upper()} ball...")
                run_semi_phase_worker(idx + 1, color, "pickup", pr)
                with semi_lock:
                    if semi_state.get("error"):
                        raise RuntimeError(f"{ptag} pick-up failed: {semi_state['error']}")
                if auto_stop_event.is_set():
                    break
                if _phone_check_held(color, ptag):
                    got = True
                    break
                # Missed: arm back home (gripper empty), then look for the ball again
                send_arm_pose(poses_config["home"])
                with semi_lock:
                    semi_state.update(holding=False, busy=False, step="idle")
            if auto_stop_event.is_set():
                break
            if not got:
                raise RuntimeError(f"{tag} could not get the {color} ball into the gripper after "
                                   f"{int(PHONE_AUTO['grab_tries'])} grabs.")

            _set_auto(step="carry", progress=prog + 10, message=f"{tag} Carrying to the drop-off...")
            there = _phone_carry_to_dropoff(tag)
            _stop()
            if auto_stop_event.is_set():
                break
            if not there:
                # Provisional drop-off logic did not find the box: let the operator drive + press PICK UP (place)
                _set_auto(message=f"{tag} Drop-off not reached: drive there and press the pick-up button to place. Waiting...")
                while not auto_stop_event.is_set():
                    with semi_lock:
                        if not semi_state.get("holding") and not semi_state.get("busy"):
                            break
                    time.sleep(0.3)
                continue
            _set_auto(step="place", message=f"{tag} Placing the {color.upper()} ball...")
            with semi_lock:
                semi_state.update(busy=True, step="starting", error=None)
            run_semi_phase_worker(idx + 1, color, "place", pr)
            with semi_lock:
                if semi_state.get("error"):
                    raise RuntimeError(f"{tag} place failed: {semi_state['error']}")
            # Like the operator: turn right to face the pickup zone again; the next
            # loop pass then drives to the ball / along the line, picks, and so on
            nxt = saved_plan[idx + 1] if idx + 1 < len(saved_plan) else None
            if nxt is not None:
                _phone_turn_to_pickup(tag, nxt)

        if auto_stop_event.is_set():
            _set_auto(step="stopped", message="Phone auto stopped.", running=False)
        else:
            _set_auto(step="done", progress=100, message="Phone auto finished.", running=False)
    except Exception as exc:
        try:
            send_serial_raw("STOP")
        except Exception:
            pass
        _set_auto(step="error", message=str(exc), error=str(exc), running=False)
    finally:
        try:
            _aim_range(None)              # both windows count again for manual / semi
        except Exception:
            pass
        _set_auto(running=False)


@app.get("/api/auto/status")
def get_auto_status():
    with auto_lock:
        snapshot = deepcopy(auto_state)
    with semi_lock:
        snapshot["current_pose"] = list(semi_state["current_pose"])
        snapshot["arm_step"] = semi_state["step"]
    snap = _get_vision_snapshot()
    snapshot["robot_detected"] = snap["robot"] is not None
    snapshot["dropoff_detected"] = snap["dropoff"] is not None
    snapshot["pickup_detected"] = snap["pickup"] is not None
    snapshot["balls_detected"] = len(snap["balls"])
    snapshot["geometry"] = dict(robot_geometry)
    snapshot["pickup_range"] = active_gate()
    snapshot["pickup_ranges"] = {p: range_summary(p) for p in PICKUP_PROFILES}
    return jsonify({"ok": True, "auto": snapshot})


@app.post("/api/auto/start")
def start_auto_sort():
    with auto_lock:
        if auto_state["running"]:
            return jsonify({"ok": False, "error": "Autonomous sort is already running."}), 409

    with serial_lock:
        if not serial_conn or not serial_conn.is_open:
            return jsonify({"ok": False, "error": "Connect the Arduino first."}), 409

    if not camera_running:
        return jsonify({"ok": False, "error": "Start the camera first."}), 409

    # The Arduino brakes on the READY window of the range in use
    ok, msg = sync_pickup_gate()
    if not ok:
        return jsonify({"ok": False, "error": f"Couldn't set the pickup distance: {msg}"}), 503

    auto_stop_event.clear()
    _set_auto(
        running=True,
        step="init",
        progress=2,
        slot=1,
        color=saved_plan[0],
        message=f"Starting autonomous sort (pickup range by ultrasonic: {_windows_text()})...",
        error=None
    )

    worker = run_phone_auto_worker if vision_settings.get("camera_mode") == "phone" else run_auto_sort_worker
    threading.Thread(target=worker, daemon=True).start()
    return jsonify({"ok": True, "started": True, "mode": vision_settings.get("camera_mode")})


@app.post("/api/auto/stop")
def stop_auto_sort():
    auto_stop_event.set()
    try:
        send_serial_raw("STOP")
    except Exception:
        pass
    _set_auto(running=False, message="Stopping autonomous sort...")
    return jsonify({"ok": True})

@app.post("/api/shutdown")
def shutdown_pi():
    try:
        send_serial_raw("STOP")
    except Exception:
        pass

    try:
        result = subprocess.run(
            ["sudo", "-n", "/bin/systemctl", "poweroff"],
            capture_output=True,
            text=True,
            timeout=5
        )
        if result.returncode != 0:
            err = (result.stderr or "Permission denied for passwordless shutdown.").strip()
            return jsonify({"ok": False, "error": err}), 500

        return jsonify({
            "ok": True,
            "message": "Raspberry Pi is shutting down. Wait 15 seconds before unplugging power."
        })
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 500


# =====================================================
# ULTRASONIC RULER CALIBRATION
# =====================================================
# Place the ball at distances measured with a ruler (sensor front face to the
# nearest point of the ball), record each, then apply: a straight-line fit
# actual = raw * scale + offset is sent to the Arduino, which stores it and
# uses it for its pickup stop.

ucal_points = []          # [{"actual": cm, "raw": median raw cm, "spread": cm, "missing": 0..1, "n": int}]


def _load_ucal_points():
    global ucal_points
    try:
        data = json.loads(ULTRASONIC_CAL_FILE.read_text())
        ucal_points = list(data.get("points", []))
    except Exception:
        ucal_points = []


def _save_ucal(fit=None):
    data = {"points": ucal_points}
    if fit is not None:
        data["fit"] = fit
    ULTRASONIC_CAL_FILE.write_text(json.dumps(data, indent=2))


def _ucal_fit(points):
    xs = np.array([p["raw"] for p in points], dtype=float)
    ys = np.array([p["actual"] for p in points], dtype=float)
    if len(points) >= 2 and np.ptp(xs) > 0.5:
        scale, offset = np.polyfit(xs, ys, 1)
    else:
        scale, offset = 1.0, float(np.mean(ys - xs))
    resid = ys - (xs * scale + offset)
    return {
        "scale": round(float(scale), 4),
        "offset": round(float(offset), 3),
        "max_error_cm": round(float(np.abs(resid).max()), 2),
        "errors_cm": [round(float(r), 2) for r in resid],
    }


def _ucal_status():
    with telemetry_lock:
        raw = telemetry_state["raw_cm"]
        dist = telemetry_state["distance_cm"]
        status = telemetry_state["pickup_status"]
        fresh = time.time() - telemetry_state["distance_updated_at"] <= 1.0
        ucal = telemetry_state["ucal"]
        ugate = telemetry_state["ugate"]
    return {
        "ok": True,
        "connected": bool(serial_conn and serial_conn.is_open),
        "firmware_supports_raw": raw is not None,
        "raw_cm": raw if fresh else None,
        "distance_cm": dist if fresh else None,
        "status": status if fresh else "NO_SIGNAL",
        "arduino_cal": {"scale": ucal[0], "offset": ucal[1]} if ucal else None,
        # Window the Arduino holds right now (= the active range's once synced)
        "arduino_gate": {"target_cm": ugate[0], "tolerance_cm": ugate[1]} if ugate else None,
        "pickup_gate": active_gate(),
        "active_profile": active_profile(),
        "brake_profile": _brake_profile(),
        "detected_range": range_for_distance(dist) if fresh else None,
        "ranges": {p: range_summary(p) for p in PICKUP_PROFILES},
        "points": ucal_points,
        "preview_fit": _ucal_fit(ucal_points) if ucal_points else None,
    }


@app.get("/api/ultrasonic/cal")
def ucal_get():
    # Ask the Arduino for its stored calibration (answer arrives as UCAL,...)
    with telemetry_lock:
        need_cal = telemetry_state["ucal"] is None
        need_gate = telemetry_state["ugate"] is None
    if (need_cal or need_gate) and serial_conn and serial_conn.is_open:
        try:
            if need_cal:
                send_serial_raw("UCAL?")
            if need_gate:
                send_serial_raw("UGATE?")
            time.sleep(0.3)
        except Exception:
            pass
    return jsonify(_ucal_status())


@app.post("/api/ultrasonic/gate")
def ugate_set():
    """Set the ball distance at which the robot is READY TO PICK UP, for one
    pickup range ("profile": close / long). The Arduino gets the nearer one."""
    data = request.get_json(silent=True) or {}
    prof = normalize_profile(data.get("profile"), active_profile())
    try:
        target = float(data.get("target_cm"))
        tol = float(data.get("tolerance_cm"))
    except (TypeError, ValueError):
        return jsonify({"ok": False, "error": "Enter the pickup distance and tolerance in cm."}), 400
    if not (1.0 <= target <= 40.0):
        return jsonify({"ok": False, "error": "Pickup distance must be between 1 and 40 cm."}), 400
    if not (0.05 <= tol <= 5.0):
        return jsonify({"ok": False, "error": "Tolerance must be between 0.05 and 5 cm."}), 400
    pickup_ranges[prof]["target_cm"] = round(target, 2)
    pickup_ranges[prof]["tolerance_cm"] = round(tol, 2)
    _save_pickup_ranges()
    apply_profile_geometry()      # an estimated grasp point depends on the distances
    ok, msg = sync_pickup_gate()
    out = _ucal_status()
    out["profile"] = prof
    out["message"] = msg
    if not ok and serial_conn and serial_conn.is_open:
        out["ok"] = False
        out["error"] = f"Saved, but {msg[0].lower()}{msg[1:]}"
        return jsonify(out), 503
    return jsonify(out)


@app.post("/api/ultrasonic/cal/sample")
def ucal_sample():
    data = request.get_json(silent=True) or {}
    try:
        actual = float(data.get("actual_cm"))
    except (TypeError, ValueError):
        return jsonify({"ok": False, "error": "Enter the ruler distance in cm."}), 400
    if not (1.0 <= actual <= 100.0):
        return jsonify({"ok": False, "error": "Ruler distance must be between 1 and 100 cm."}), 400
    if not (serial_conn and serial_conn.is_open):
        return jsonify({"ok": False, "error": "Connect the Arduino first."}), 409
    if auto_state.get("running"):
        return jsonify({"ok": False, "error": "Stop the automatic run first."}), 409

    try:
        send_serial_raw("STOP")      # the robot must stand still while measuring
    except Exception:
        pass
    start = time.time()
    time.sleep(2.5)
    with telemetry_lock:
        samples = [cm for (ts, cm) in raw_distance_history if ts >= start]
    if not samples:
        return jsonify({
            "ok": False,
            "error": "No raw readings received. Upload the new firmware and reconnect."
        }), 409
    arr = np.array(samples, dtype=float)
    good = arr[arr < 400.0]
    missing = 1.0 - len(good) / len(arr)
    if len(good) < 3:
        return jsonify({
            "ok": False,
            "error": f"The sensor got no echo from the ball at {actual:g} cm "
                     f"({len(arr) - len(good)} of {len(arr)} readings empty). "
                     "Too close for this sensor, or not aimed at the ball."
        }), 422
    point = {
        "actual": round(actual, 2),
        "raw": round(float(np.median(good)), 2),
        "spread": round(float(np.percentile(good, 90) - np.percentile(good, 10)), 2),
        "missing": round(missing, 2),
        "n": int(len(arr)),
    }
    ucal_points[:] = [p for p in ucal_points if abs(p["actual"] - actual) > 0.05] + [point]
    ucal_points.sort(key=lambda p: p["actual"])
    _save_ucal()
    out = _ucal_status()
    out["point"] = point
    return jsonify(out)


@app.post("/api/ultrasonic/cal/delete")
def ucal_delete():
    data = request.get_json(silent=True) or {}
    try:
        actual = float(data.get("actual_cm"))
    except (TypeError, ValueError):
        return jsonify({"ok": False, "error": "Missing actual_cm."}), 400
    ucal_points[:] = [p for p in ucal_points if abs(p["actual"] - actual) > 0.05]
    _save_ucal()
    return jsonify(_ucal_status())


@app.post("/api/ultrasonic/cal/clear")
def ucal_clear():
    ucal_points.clear()
    _save_ucal()
    return jsonify(_ucal_status())


@app.post("/api/ultrasonic/cal/apply")
def ucal_apply():
    if len(ucal_points) < 2:
        return jsonify({"ok": False, "error": "Record at least 2 distances (3 or more is better)."}), 400
    fit = _ucal_fit(ucal_points)
    if not (0.5 <= fit["scale"] <= 1.5 and -5.0 <= fit["offset"] <= 5.0):
        return jsonify({
            "ok": False,
            "error": f"The readings don't fit a sensible correction (scale {fit['scale']}, "
                     f"offset {fit['offset']} cm). Check the ruler values and that the sensor "
                     "really sees the ball, then record again."
        }), 422
    try:
        with telemetry_lock:
            telemetry_state["ucal"] = None
        send_serial_raw(f"UCAL,{fit['scale']:.4f},{fit['offset']:.3f}")
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 503
    deadline = time.time() + 1.5
    while time.time() < deadline:
        with telemetry_lock:
            if telemetry_state["ucal"] is not None:
                break
        time.sleep(0.05)
    _save_ucal(fit)
    out = _ucal_status()
    out["fit"] = fit
    if out["arduino_cal"] is None:
        out["ok"] = False
        out["error"] = "The Arduino didn't confirm. Upload the new firmware and try again."
        return jsonify(out), 503
    return jsonify(out)


@app.post("/api/ultrasonic/cal/reset")
def ucal_reset():
    try:
        with telemetry_lock:
            telemetry_state["ucal"] = None
        send_serial_raw("UCAL,RESET")
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 503
    time.sleep(0.4)
    return jsonify(_ucal_status())


_load_ucal_points()


# =====================================================
# DEMONSTRATION RECORDER
# Records what the operator does in Semi/Manual (every command sent to the
# Arduino) together with what the robot senses (camera + ultrasonic), 10x a
# second, into recordings/run_<time>.jsonl. learn_from_recordings.py turns
# those runs into auto-mode settings (learned_settings.json).
# =====================================================
RECORDINGS = ROOT / "recordings"
REC_HZ = 10.0


def _rec_write(obj):
    with _rec_lock:
        f = _rec["file"]
        if f is None:
            return
        obj["t"] = round(time.time() - _rec["started"], 3)
        f.write(json.dumps(obj) + "\n")


def _rec_command(cmd):
    """Called for every command sent to the Arduino while recording."""
    if cmd.startswith("M,"):
        try:
            _, l, r = cmd.split(",")
            _rec["last_m"] = (int(l), int(r))
        except ValueError:
            pass
    elif cmd == "STOP":
        _rec["last_m"] = (0, 0)
    _rec["commands"] += 1
    _rec_write({"type": "cmd", "cmd": cmd})


def _rec_target_ball(snap, robot):
    """The ball the operator is most likely going for: the expected colour
    first, then the one nearest the gripper's grasp point (in front)."""
    g = robot_geometry
    want = saved_plan[current_slot_index] if 0 <= current_slot_index < len(saved_plan) else None
    best = None
    for b in snap["balls"]:
        f, s = _rel(robot, b["x"], b["y"])
        if f < -0.5:
            continue
        d = math.hypot(f - g["grasp_forward"], s - g["grasp_side"])
        key = (0 if b["color"] == want else 1, d)
        if best is None or key < best[0]:
            best = (key, b, f, s)
    if best is None:
        return None
    _, b, f, s = best
    return {"color": b["color"], "radius_px": b.get("radius"),
            "f": round(f, 3), "s": round(s, 3),
            "e_f": round(f - g["grasp_forward"], 3), "e_s": round(s - g["grasp_side"], 3),
            "bearing": round(_bearing(f, s, g["grasp_side"]), 4)}


def _rec_zone(robot, zone):
    if zone is None:
        return None
    f, s = _rel(robot, zone["x"], zone["y"])
    return {"f": round(f, 3), "s": round(s, 3), "bearing": round(math.atan2(s, f), 4)}


def _rec_sample():
    snap = _get_vision_snapshot()
    robot = snap["robot"]
    telem = get_telemetry_snapshot()
    with semi_lock:
        semi = {"step": semi_state.get("step"), "busy": semi_state.get("busy"),
                "holding": semi_state.get("holding"), "slot": semi_state.get("slot")}
    sample = {
        "type": "sample",
        "motors": list(_rec["last_m"]),
        "us_cm": telem.get("distance_cm"),
        "us_status": telem.get("pickup_status"),
        "us_status_raw": telem.get("pickup_status_raw"),
        "gate": list(_gate_cm()),
        "semi": semi,
        "arm": list(_arm_angles),
        "robot": None, "ball": None, "pickup": None, "dropoff": None, "edge": None,
        "n_balls": len(snap["balls"]),
        "mode": vision_settings.get("camera_mode"),
        # Green guide line as the camera sees it (offset -1..1, angle deg)
        # Share of arena mat (inside only) left / centre / right ahead
        "arena": None if snap.get("arena") is None else {
            k: snap["arena"][k] for k in ("left", "center", "right")},
        "line": None if snap.get("line") is None else {
            k: snap["line"][k] for k in ("offset", "far_offset", "angle_deg", "area_frac")},
        # Nearest-to-centre ball in picture terms, usable without the robot marker
        "ball_img": None,
    }
    # Zones as seen in the picture (no robot marker needed): where the
    # pick-up / drop-off boxes are, for teaching the drop-off approach
    for key in ("pickup", "dropoff"):
        z = snap.get(key)
        if z is not None:
            sample[key + "_img"] = {"x": z.get("x"), "y": z.get("y"), "bbox": z.get("bbox")}
    sample["balls_low"] = [
        {"color": b["color"], "norm_x": b.get("norm_x"), "y": b.get("y"), "radius": b.get("radius")}
        for b in snap["balls"][:6]]
    if snap["balls"]:
        b0 = snap["balls"][0]
        sample["ball_img"] = {"color": b0["color"], "norm_x": b0.get("norm_x"),
                              "y": b0.get("y"), "radius": b0.get("radius")}
    if robot is not None:
        sample["robot"] = {"x": robot["x"], "y": robot["y"],
                           "heading": robot["heading_rad"], "marker_px": robot["marker_px"],
                           "age": round(snap["now"] - snap["robot_seen_at"], 3)}
        sample["ball"] = _rec_target_ball(snap, robot)
        sample["pickup"] = _rec_zone(robot, snap["pickup"])
        sample["dropoff"] = _rec_zone(robot, snap["dropoff"])
        d = ball_detector.arena_edge_distance(robot["x"], robot["y"])
        sample["edge"] = None if d is None else round(d / float(robot["marker_px"]), 3)
    _rec_write(sample)
    _rec["samples"] += 1


def _rec_worker():
    period = 1.0 / REC_HZ
    while _rec["active"]:
        t0 = time.time()
        try:
            _rec_sample()
        except Exception as exc:          # never let a bad sample stop the recording
            _rec_write({"type": "error", "error": str(exc)})
        time.sleep(max(0.0, period - (time.time() - t0)))


def _rec_status():
    return {"active": _rec["active"],
            "file": _rec["path"].name if _rec["path"] else None,
            "seconds": round(time.time() - _rec["started"], 1) if _rec["active"] else 0,
            "samples": _rec["samples"], "commands": _rec["commands"], "marks": _rec["marks"],
            "saved_runs": len(list(RECORDINGS.glob("run_*.jsonl"))) if RECORDINGS.exists() else 0}


@app.get("/api/record/status")
def record_status():
    return jsonify({"ok": True, **_rec_status()})


@app.post("/api/record/start")
def record_start():
    if _rec["active"]:
        return jsonify({"ok": False, "error": "Already recording."}), 409
    if auto_state.get("running"):
        return jsonify({"ok": False, "error": "Stop auto mode first: record what YOU do."}), 409
    RECORDINGS.mkdir(exist_ok=True)
    path = RECORDINGS / time.strftime("run_%Y%m%d_%H%M%S.jsonl")
    with _rec_lock:
        _rec.update(file=open(path, "w", encoding="utf-8"), path=path, started=time.time(),
                    samples=0, commands=0, marks=0, last_m=(0, 0))
    _rec_write({"type": "meta", "plan": saved_plan, "slot": current_slot_index + 1,
                "geometry": {k: v for k, v in robot_geometry.items()},
                "drive": DRIVE, "poses_profile": active_profile(),
                "camera_lag_s": _camera_lag(), "hz": REC_HZ,
                "camera_mode": vision_settings.get("camera_mode")})
    _rec["active"] = True
    threading.Thread(target=_rec_worker, daemon=True).start()
    return jsonify({"ok": True, **_rec_status()})


@app.post("/api/record/mark")
def record_mark():
    """Operator marks the last grab as worked / missed (the learner only
    copies grabs that worked)."""
    if not _rec["active"]:
        return jsonify({"ok": False, "error": "Not recording."}), 409
    data = request.get_json(silent=True) or {}
    ok = bool(data.get("ok", True))
    _rec_write({"type": "mark", "grab_ok": ok})
    _rec["marks"] += 1
    return jsonify({"ok": True, **_rec_status()})


@app.post("/api/record/stop")
def record_stop():
    data = request.get_json(silent=True) or {}
    keep = bool(data.get("keep", True))
    if not _rec["active"]:
        return jsonify({"ok": False, "error": "Not recording."}), 409
    _rec["active"] = False
    time.sleep(1.0 / REC_HZ + 0.05)       # let the sampler finish its last line
    with _rec_lock:
        f, path = _rec["file"], _rec["path"]
        _rec["file"] = None
    if f is not None:
        f.close()
    if not keep and path is not None and path.exists():
        path.unlink()
        _rec["path"] = None
    return jsonify({"ok": True, "kept": keep, **_rec_status()})


# ---------------------------------------------------------------------------
# Terranova look-away. No camera: the moves are timed by hand to the song.
# Lower the arm, swing the base 180 degrees end to end, then settle low and
# slightly off-centre. Servo 1 only travels 0-180, so the "180" is a full
# swing from one end to the other.
# ---------------------------------------------------------------------------
TERRANOVA = {
    "sweep_step_deg": 30,     # bigger than ARM_POWER steps = faster swing
    "sweep_step_s": 0.02,
    "side_offset_deg": 20,    # settle at 90 + offset (left) or 90 - offset (right)
}
_terranova_cancel = threading.Event()
_terranova_thread = None


def _terranova_sweep_base(target):
    """Swing servo 1 to target in big steps. Returns False if cancelled."""
    step = TERRANOVA["sweep_step_deg"]
    pos = _arm_angles[0] if _arm_angles[0] is not None else 90
    while pos != target:
        if _terranova_cancel.is_set():
            return False
        if target > pos:
            pos = min(target, pos + step)
        else:
            pos = max(target, pos - step)
        send_serial_raw(f"S,1,{pos}")
        time.sleep(TERRANOVA["sweep_step_s"])
    return True


def _terranova_run(side, start_delay_s, hold_s):
    try:
        if _terranova_cancel.wait(start_delay_s):
            return
        home = poses_config["home"]
        base_now = _arm_angles[0] if _arm_angles[0] is not None else home[0]
        grip_now = _arm_angles[3] if _arm_angles[3] is not None else home[3]
        # 1. Lower the arm to the low (home) pose, base and gripper unchanged
        send_arm_pose([base_now, home[1], home[2], grip_now], delay_after=0.2)
        if _terranova_cancel.is_set():
            return
        # 2. Swing the base end to end (0 -> 180)
        if not _terranova_sweep_base(0):
            return
        if not _terranova_sweep_base(180):
            return
        # 3. Settle low and slightly to one side of centre
        off = TERRANOVA["side_offset_deg"]
        final_base = 90 + off if side == "left" else 90 - off
        _terranova_sweep_base(final_base)
        _terranova_cancel.wait(hold_s)
    except Exception as exc:
        print(f"[terranova] stopped: {exc}")


@app.post("/api/terranova")
def api_terranova():
    global _terranova_thread
    data = request.get_json(silent=True) or {}
    side = str(data.get("side", "left")).lower()
    if side not in ("left", "right"):
        return jsonify({"ok": False, "error": "side must be left or right"}), 400
    try:
        start_delay_s = max(0.0, float(data.get("start_delay_s", 0)))
        hold_s = max(0.0, float(data.get("hold_s", 3.0)))
    except (TypeError, ValueError):
        return jsonify({"ok": False, "error": "delays must be numbers"}), 400
    if not serial_conn or not serial_conn.is_open:
        return jsonify({"ok": False, "error": "Arduino is not connected."}), 400
    # A new run replaces any run still going
    _terranova_cancel.set()
    if _terranova_thread and _terranova_thread.is_alive():
        _terranova_thread.join(timeout=2.0)
    _terranova_cancel.clear()
    _terranova_thread = threading.Thread(
        target=_terranova_run, args=(side, start_delay_s, hold_s), daemon=True
    )
    _terranova_thread.start()
    return jsonify({"ok": True, "side": side, "start_delay_s": start_delay_s, "hold_s": hold_s})


@app.post("/api/terranova/stop")
def api_terranova_stop():
    _terranova_cancel.set()
    return jsonify({"ok": True})


@app.get("/<path:path>")
def static_files(path):
    return send_from_directory(WEB, path)


if __name__ == "__main__":
    print("\nMEXERINGHOY HAND CONTROLLER")
    print("Open http://127.0.0.1:5000 in your browser")

    app.run(
        host="0.0.0.0",
        port=5000,
        threaded=True,
        debug=False
    )