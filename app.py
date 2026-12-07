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
    "active_profile": "ground",
    "profiles": {
        "ground": {
            "hover": [90, 75, 40, 30],
            "grasp_open": [90, 105, 65, 30]
        },
        "rack": {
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
    "error": None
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
    "error": None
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


def get_telemetry_snapshot():
    now = time.time()
    with telemetry_lock:
        speed_stale = (now - telemetry_state["updated_at"] > 1.2)
        dist_stale = (now - telemetry_state["distance_updated_at"] > 1.0)

        return {
            "left_rpm": 0.0 if speed_stale else telemetry_state["left_rpm"],
            "right_rpm": 0.0 if speed_stale else telemetry_state["right_rpm"],
            "avg_rpm": 0.0 if speed_stale else telemetry_state["avg_rpm"],
            "mps": 0.0 if speed_stale else telemetry_state["mps"],
            "distance_cm": None if dist_stale else telemetry_state["distance_cm"],
            "pickup_status": "NO_SIGNAL" if dist_stale else telemetry_state["pickup_status"]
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


def get_active_pickup_poses():
    profile = poses_config.get("active_profile", "ground")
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
        if data.get("active_profile") in ("ground", "rack"):
            merged["active_profile"] = data["active_profile"]

        for key in ("home", "hover", "grasp_open", "grasp_close", "lift", "place_approach", "place_drop"):
            if isinstance(data.get(key), list) and len(data[key]) == 4:
                merged[key] = [int(v) for v in data[key]]

        merged["profiles"]["ground"]["hover"] = list(merged["hover"])
        merged["profiles"]["ground"]["grasp_open"] = list(merged["grasp_open"])

        if isinstance(data.get("profiles"), dict):
            for prof in ("ground", "rack"):
                pdata = data["profiles"].get(prof)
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
    prof = profile if profile in ("ground", "rack") else poses_config.get("active_profile", "ground")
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


@app.post("/api/poses/profile")
def set_pickup_profile():
    data = request.get_json(silent=True) or {}
    profile = str(data.get("profile", "")).strip().lower()
    if profile not in ("ground", "rack"):
        return jsonify({"ok": False, "error": "Profile must be 'ground' or 'rack'."}), 400
    poses_config["active_profile"] = profile
    save_poses_to_disk()
    return jsonify({"ok": True, "active_profile": profile, "poses": poses_config})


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
    prof = profile if profile in ("ground", "rack") else poses_config.get("active_profile", "ground")

    try:
        if pose_key in ("hover", "grasp_open"):
            poses_config["profiles"][prof][pose_key] = clamped
            if prof == "ground":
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

        for color in ("orange", "white"):
            if isinstance(data.get(color), dict):
                merged[color].update(data[color])

        for key in (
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


def send_serial_raw(cmd):
    with serial_lock:
        if not serial_conn or not serial_conn.is_open:
            raise RuntimeError("Arduino is not connected.")
        serial_conn.write((cmd + "\n").encode("ascii"))

    if cmd in ("STOP", "HOME", "M,0,0"):
        reset_telemetry()


def send_arm_pose(angles, delay_after=0.45):
    for axis_idx, angle in enumerate(angles, start=1):
        clamped = max(0, min(180, int(angle)))
        send_serial_raw(f"S,{axis_idx},{clamped}")
        time.sleep(0.12)
    time.sleep(delay_after)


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
        time.sleep(2)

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
    if command in {"STOP", "HOME"}:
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
        "M,left,right, or S,axis,angle."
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
        with detections_lock:
            latest_detections[:] = detections
            if ball_detector.latest_robot is not None:
                latest_scene["robot"] = deepcopy(ball_detector.latest_robot)
                latest_scene["robot_seen_at"] = now_ts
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

        ok, encoded = cv2.imencode(
            ".jpg",
            output,
            [cv2.IMWRITE_JPEG_QUALITY, 75]
        )
        if ok:
            with stream_cond:
                latest_jpeg = encoded.tobytes()
                latest_jpeg_id += 1
                stream_cond.notify_all()


def generate_frames():
    # Each viewer always gets the newest frame; a slow browser skips frames
    # instead of falling further and further behind.
    last_sent = -1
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
        "profile": poses_config.get("active_profile", "ground"),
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


def run_semi_phase_worker(slot_num, target_color, phase="pickup"):
    global current_slot_index

    delay = poses_config.get("step_delay", 0.45)
    _, hover_pose, grasp_open_pose = get_active_pickup_poses()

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

    if is_holding and not pickup_only:
        phase = "place"
    else:
        phase = "pickup"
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

    worker = threading.Thread(
        target=run_semi_phase_worker,
        args=(slot_num, expected_color, phase),
        daemon=True
    )
    worker.start()

    return jsonify({
        "ok": True,
        "started": True,
        "phase": phase,
        "slot": slot_num,
        "color": expected_color
    })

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
    "fwd_min": 115,           # PWM: slowest reliable forward speed
    "fwd_max": 150,           # PWM: cruise speed far from the target
    "turn_min": 118,          # PWM: slowest reliable spin
    "turn_max": 160,
    "reverse": 120,
    "turn_in_place_rad": 0.40,   # heading error above this: spin on the spot
    "kp_steer": 90.0,            # PWM per rad of heading error while driving
    "ki_trim": 12.0,             # PWM per rad*s: learns motor imbalance
    "trim_max": 45.0,
    "loop_s": 0.10,
    "turn_pulse_s": 0.09,        # short spin, then re-measure (camera lag)
    "creep_max_s": 0.7,          # blind final creep when the ball hides in the jaws
    # Final approach to a ball: within this many marker widths the robot
    # stops driving continuously and inches forward in short pulses
    # (move -> stop -> re-measure) so it never hits the ball at speed.
    "slow_within": 1.8,
    "creep_pwm": 112,
    "creep_pulse_min_s": 0.05,
    "creep_pulse_max_s": 0.11,
    "creep_settle_s": 0.12,
}

# Final check before grabbing a ball (auto mode). Once the gripper is close,
# the robot only grabs when ALL of these agree:
#   1. orientation: the robot points at the ball and the ball is centred
#      between the jaws (camera),
#   2. surroundings: no other ball in the jaws' path or right beside the
#      target (camera),
#   3. the ultrasonic sensor reports READY_TO_PICKUP (calibrated window).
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

auto_pose_info = {"waiting_for": None}


def _strip_zone(zone):
    if zone is None:
        return None
    return {k: v for k, v in zone.items() if k not in ("text_mask", "quad", "_bbox_f")}


def load_robot_geometry():
    global robot_geometry
    merged = deepcopy(DEFAULT_ROBOT_GEOMETRY)
    merged["drive_trim"] = 0.0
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
        }


def _wait_fresh_pose(after_ts, timeout=0.35):
    """Wait until the camera has produced a robot pose newer than after_ts."""
    deadline = time.time() + timeout
    while time.time() < deadline and not auto_stop_event.is_set():
        with detections_lock:
            if latest_scene["robot_seen_at"] > after_ts:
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


def _motors(left, right):
    left = int(max(-255, min(255, round(left))))
    right = int(max(-255, min(255, round(right))))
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


def _approach(get_target, goal_f, goal_s, tol_f, tol_s, label,
              use_ultrasonic=False, blind_finish=False, timeout_s=60.0, gentle=False):
    """
    Drive until the robot point (goal_f, goal_s) - e.g. the gripper's grasp
    point - sits on the target returned by get_target(snapshot).

    gentle=True (ball pickup): slows down early, inches forward in short
    pulses for the last DRIVE["slow_within"] marker widths, and never spins
    with the jaws right next to the ball (it backs off and re-aims instead).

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
            us_alive = (status in ("READY_TO_PICKUP", "TOO_CLOSE", "APPROACHING")
                        and us_dist is not None and us_dist < 400)

            if status == "TOO_CLOSE":
                show("too close (ultrasonic) - backing up a little")
                _timed_motion(-DRIVE["reverse"], -DRIVE["reverse"], 0.14)
                _wait_fresh_pose(time.time())
                continue

            snap = _get_vision_snapshot()
            robot = snap["robot"]
            target = get_target(snap) if robot is not None else None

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
                    # Sensor working but not READY yet: inch on (the Arduino
                    # itself refuses to drive into the pickup window)
                    show("ball between the jaws - creeping until the ultrasonic says READY")
                    pulse = DRIVE["creep_pulse_min_s"]
                    _timed_motion(DRIVE["creep_pwm"], DRIVE["creep_pwm"], pulse)
                    confirm_creep += pulse
                    time.sleep(DRIVE["creep_settle_s"])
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
                _timed_motion(-DRIVE["reverse"], -DRIVE["reverse"], 0.3)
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
                    pulse = DRIVE["creep_pulse_min_s"]
                    _timed_motion(DRIVE["creep_pwm"], DRIVE["creep_pwm"], pulse)
                    time.sleep(0.08)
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
                        _timed_motion(-DRIVE["reverse"], -DRIVE["reverse"], 0.18)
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
                                                     "f": bf, "s": bs, "color": b["color"]})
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
                                _timed_motion(-DRIVE["reverse"], -DRIVE["reverse"], 0.25)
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
                        _timed_motion(-DRIVE["reverse"], -DRIVE["reverse"], 0.15)
                        _wait_fresh_pose(time.time())
                        continue
                    if kind == "confirm_creep":
                        show(verdict["msg"])
                        pulse = DRIVE["creep_pulse_min_s"]
                        if confirm_creep < FINAL["confirm_creep_s"]:
                            _timed_motion(DRIVE["creep_pwm"], DRIVE["creep_pwm"], pulse)
                            confirm_creep += pulse
                            time.sleep(DRIVE["creep_settle_s"])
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
                        _timed_motion(-DRIVE["reverse"], -DRIVE["reverse"], 0.3)
                        _wait_fresh_pose(time.time())
                        continue
                    if kind == "vision_only":
                        _stop()
                        show(verdict["msg"])
                        return True
                    # kind == "steer": close, still lining up -> normal driving below
                    show(verdict["msg"])
            elif abs(e_f) <= tol_f and abs(e_s) <= tol_s:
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

            # Target behind the gripper, or too close to the pivot to turn
            # onto it: back up straight to make room, then re-aim
            too_close_to_turn = gentle and e_f < 0.6 and abs(e_s) > tol_s
            if e_f < -tol_f or (dist < reach * 0.8 and abs(e_s) > tol_s) or too_close_to_turn:
                _timed_motion(-DRIVE["reverse"], -DRIVE["reverse"], 0.15)
                _wait_fresh_pose(time.time())
                continue

            # Heading error that puts the target on the line through the
            # grasp point (accounts for a gripper that is off-centre)
            alpha = math.atan2(s, d_f)
            offset = math.asin(max(-0.9, min(0.9, goal_s / max(dist, 1e-3))))
            phi = _wrap_angle_rad(alpha - offset)

            if abs(phi) > DRIVE["turn_in_place_rad"] or (e_f < 0.35 and abs(e_s) > tol_s):
                if gentle and e_f < DRIVE["slow_within"]:
                    # Near the ball: slow, short spins only
                    sign = 1.0 if phi > 0 else -1.0
                    _timed_motion(sign * DRIVE["turn_min"], -sign * DRIVE["turn_min"],
                                  DRIVE["creep_pulse_min_s"])
                    _wait_fresh_pose(time.time())
                    continue
                # Spin on the spot. Small errors: short pulse then re-measure,
                # so camera latency can't make it overshoot.
                pwm = DRIVE["turn_min"] + (DRIVE["turn_max"] - DRIVE["turn_min"]) * min(1.0, abs(phi) / 1.5)
                sign = 1.0 if phi > 0 else -1.0
                if abs(phi) < 0.9:
                    _timed_motion(sign * pwm, -sign * pwm, DRIVE["turn_pulse_s"])
                    _wait_fresh_pose(time.time())
                else:
                    _motors(sign * pwm, -sign * pwm)
                    time.sleep(DRIVE["loop_s"])
                continue

            # Drive forward with PI steering. The integral ("trim") learns the
            # left/right motor imbalance so the robot holds a straight line.
            if gentle and e_f < DRIVE["slow_within"]:
                # Final approach: inch forward. Shorter pulses the closer it is.
                if creep_prev_ef is not None:
                    progress = creep_prev_ef - e_f
                    creep_stalls = creep_stalls + 1 if progress < 0.03 else 0
                    if creep_stalls >= 2:
                        creep_stalls = 0
                        creep_extra_s = min(0.08, creep_extra_s + 0.015)
                        creep_extra_pwm = min(18.0, creep_extra_pwm + 4.0)
                    elif progress > 0.30:
                        creep_extra_s = max(0.0, creep_extra_s - 0.02)
                        creep_extra_pwm = max(0.0, creep_extra_pwm - 6.0)
                frac = max(0.0, min(1.0, e_f / DRIVE["slow_within"]))
                pulse = DRIVE["creep_pulse_min_s"] + (
                    DRIVE["creep_pulse_max_s"] - DRIVE["creep_pulse_min_s"]) * frac + creep_extra_s
                pwm = DRIVE["creep_pwm"] + creep_extra_pwm
                steer = max(-40.0, min(40.0, DRIVE["kp_steer"] * phi + g.get("drive_trim", 0.0)))
                _timed_motion(pwm + steer, pwm - steer, pulse)
                # Let the robot settle and the camera catch up (stream delay)
                # before measuring again
                time.sleep(DRIVE["creep_settle_s"])
                _wait_fresh_pose(time.time())
                creep_prev_ef = e_f
                continue
            creep_prev_ef = None

            # Decelerate over the last 3 marker widths before the slow zone
            ramp = 3.0 if gentle else 2.0
            start = DRIVE["slow_within"] if gentle else 0.0
            speed_scale = min(1.0, max(0.0, (e_f - start) / ramp))
            base = DRIVE["fwd_min"] + (DRIVE["fwd_max"] - DRIVE["fwd_min"]) * speed_scale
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


def _choose_ball(snap, color, avoid=None):
    """Pick the ball of the wanted colour that lies inside the (visible)
    pickup zone, closest to the gripper. `avoid`: [(x, y, r_px)] areas to skip
    (e.g. a ball crowded by another one)."""
    robot = snap["robot"]
    if robot is None or snap["pickup"] is None:
        return None
    g = robot_geometry
    pickup, dropoff = snap["pickup"], snap["dropoff"]
    margin = float(robot["marker_px"]) * 0.15
    cands = []
    for b in snap["balls"]:
        if b["color"] != color:
            continue
        if avoid and any(math.hypot(b["x"] - ax, b["y"] - ay) < ar for ax, ay, ar in avoid):
            continue
        if dropoff is not None and _in_zone(b["x"], b["y"], dropoff):
            continue
        f, s = _rel(robot, b["x"], b["y"])
        if not _in_zone(b["x"], b["y"], pickup, margin):
            continue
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
            if d <= 1.2 and (best is None or d < best[0]):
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


def run_auto_sort_worker():
    global current_slot_index

    try:
        g = robot_geometry

        # 1. SYSTEM INITIALIZATION - only the robot needs to be visible.
        # START zone is never needed again from here on
        ball_detector.disable_start_zone()
        _focus("robot")
        _set_auto(step="init", progress=5, message="Checking Arduino, camera, and ArUco tag...")
        send_serial_raw("STOP")
        send_arm_pose(poses_config["home"])   # the saved HOME pose, same as between balls
        time.sleep(0.6)
        if not _wait_for(lambda s: s["robot"] is not None,
                         "Waiting for the robot ArUco marker - point the camera at the robot. Waiting..."):
            raise _Stopped()

        # 2. OBJECT DETECTION - first the pickup zone, nothing else needed
        _focus("robot", "pickup")
        _set_auto(step="detect", progress=12, message="Looking for the PICKUP ZONE...")
        if not _wait_for(
            lambda s: s["pickup"] is not None,
            "Looking for the PICKUP ZONE - point the camera at it. Waiting..."
        ):
            raise _Stopped()

        # 3 & 4. CLASSIFICATION & PLAN (balls inside the pickup zone only)
        _focus("robot", "pickup", "pickup_only", "balls:orange", "balls:white")
        time.sleep(0.4)
        balls = _get_vision_snapshot()["balls"]
        _set_auto(
            step="classify",
            progress=18,
            message=f"Classified {sum(b['color']=='orange' for b in balls)} orange, "
                    f"{sum(b['color']=='white' for b in balls)} white."
        )
        time.sleep(0.3)
        _set_auto(step="plan", progress=22,
                  message=f"Sort order: {' -> '.join(c.upper() for c in saved_plan)}")
        time.sleep(0.3)

        _, hover_pose, grasp_open_pose = get_active_pickup_poses()
        grasp_close_pose = list(poses_config["grasp_close"])
        grasp_close_pose[0:3] = grasp_open_pose[0:3]

        lift_pose = list(poses_config["lift"])
        lift_pose[0:3] = hover_pose[0:3]

        fallback_slot = poses_config.get("slots", {}).get("1", {})
        place_approach = poses_config.get("place_approach") or fallback_slot.get("approach", lift_pose)
        place_drop = poses_config.get("place_drop") or fallback_slot.get("drop", place_approach)

        # 5. PICK & PLACE LOOP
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

                # Step A: pickup zone + the needed ball inside it; nothing else
                _focus("robot", "pickup", "pickup_only", f"balls:{target_color}")
                _wait_for(lambda s: s["pickup"] is not None,
                          f"{tag} Looking for the PICKUP ZONE - point the camera at it. Waiting...")
                chosen = _wait_for(
                    lambda s: _choose_ball(s, target_color),
                    f"{tag} No {target_color.upper()} ball in the pickup zone yet. Waiting..."
                )
                if not chosen:
                    break

                _set_auto(message=f"{tag} Driving gripper to {target_color.upper()} ball...")
                # Close up, the zone may drop out of view: keep the ball
                # visible then (still limited to the pickup zone when seen).
                # Both colours: the final check must see a different-coloured
                # ball sitting next to the target.
                _focus("robot", "pickup", "balls:orange", "balls:white")
                lock = _BallLock(chosen)
                reached = _approach(
                    lock, g["grasp_forward"], g["grasp_side"],
                    tol_f=0.22, tol_s=0.16, label=f"{target_color} ball",
                    use_ultrasonic=True, blind_finish=True, timeout_s=90.0, gentle=True
                )
                if not reached or auto_stop_event.is_set():
                    break

                _set_auto(progress=base_prog + 6, message=f"{tag} Grasping {target_color.upper()} ball...")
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
                time.sleep(0.25)  # let the tracker settle on the new view

                if _grasp_missed(target_color, (lock.x, lock.y)):
                    _set_auto(message=f"{tag} Missed the ball - retrying...")
                    send_arm_pose(hover_pose, 0.3)
                    continue
                picked = True
                break

            if auto_stop_event.is_set():
                break
            if not picked:
                raise RuntimeError(f"Could not pick up the {target_color} ball after 3 attempts.")

            # Step B: ball collected -> now look for the drop-off zone only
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
                use_ultrasonic=False, blind_finish=False, timeout_s=60.0
            )
            if not arrived or auto_stop_event.is_set():
                break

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

        # 6 & 7. VERIFICATION & FINISH
        _focus(None)
        _set_auto(step="verify", progress=95, message="Verifying sorted balls in Drop-Off Zone...")
        time.sleep(0.5)
        send_serial_raw("STOP")
        send_arm_pose(poses_config["home"])

        _set_auto(
            running=False,
            step="finish",
            progress=100,
            message=f"Mission complete! All {len(saved_plan)} balls sorted into Drop-Off Zone."
        )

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
        _focus(None)   # back to showing everything for manual mode


class _Stopped(Exception):
    pass


load_robot_geometry()


@app.post("/api/auto/calibrate_grasp")
def calibrate_grasp():
    """
    Put an ORANGE ball between the open gripper jaws (robot and ball in view),
    then call this. Measures where the grasp point is relative to the ArUco
    marker and how big a ball looks next to the marker.
    """
    if not camera_running:
        return jsonify({"ok": False, "error": "Start the camera first."}), 409

    # Let the detector see the area right in front of the robot body
    ball_detector.body_front_override = robot_geometry["pivot_forward"]
    try:
        samples = []
        deadline = time.time() + 2.5
        while time.time() < deadline and len(samples) < 8:
            time.sleep(0.12)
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
            "error": "Need the robot marker and a ball between the open jaws in view. Try again."
        }), 409

    arr = sorted(samples)
    mid = arr[len(arr) // 2]
    robot_geometry["grasp_forward"] = round(float(mid[0]), 3)
    robot_geometry["grasp_side"] = round(float(sorted(x[1] for x in samples)[len(samples) // 2]), 3)
    ratio = float(sorted(x[2] for x in samples)[len(samples) // 2])
    if 0.10 <= ratio <= 0.5:
        robot_geometry["ball_radius_ratio"] = round(ratio, 3)
    save_robot_geometry()

    return jsonify({"ok": True, "geometry": robot_geometry, "samples": len(samples)})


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

    auto_stop_event.clear()
    _set_auto(
        running=True,
        step="init",
        progress=2,
        slot=1,
        color=saved_plan[0],
        message="Starting autonomous sort...",
        error=None
    )

    threading.Thread(target=run_auto_sort_worker, daemon=True).start()
    return jsonify({"ok": True, "started": True})


@app.post("/api/auto/stop")
def stop_auto_sort():
    auto_stop_event.set()
    try:
        send_serial_raw("STOP")
    except Exception:
        pass
    _set_auto(running=False, message="Stopping autonomous sort...")
    return jsonify({"ok": True})

def _merge_vision_settings(data):
    """Merge posted settings into the current ones (keeps zone/other keys)."""
    updated = deepcopy(vision_settings)
    for color in ("orange", "white"):
        if isinstance(data.get(color), dict):
            updated[color] = {**updated.get(color, {}), **data[color]}
    for key in ("min_area", "max_area", "min_circularity", "min_solidity", "roi_top", "blur", "view"):
        if key in data:
            updated[key] = data[key]
    return updated


@app.get("/api/vision/settings")
def get_vision_settings():
    return jsonify({"ok": True, "settings": vision_settings,
                    "defaults": DEFAULT_SETTINGS, "rotation": camera_rotation})


@app.post("/api/vision/settings")
def set_vision_settings():
    global vision_settings
    data = request.get_json(silent=True) or {}
    try:
        updated = _merge_vision_settings(data)
        validate_vision_settings(updated)
        with camera_lock:
            vision_settings = updated
            ball_detector.update_settings(vision_settings)
        return jsonify({"ok": True, "settings": vision_settings})
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400


@app.route("/api/vision/save", methods=["GET", "POST"])
def save_vision_settings():
    try:
        persist_vision_and_rotation()
        return jsonify({"ok": True})
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 500


@app.get("/api/vision/load")
def load_vision_settings():
    global vision_settings, camera_rotation

    try:
        if not VISION_SETTINGS_FILE.exists():
            return jsonify({
                "ok": False,
                "error": "No saved vision settings were found."
            }), 404

        with open(VISION_SETTINGS_FILE, "r", encoding="utf-8") as file:
            data = json.load(file)

        if "camera_rotation" in data:
            saved_rot = int(data["camera_rotation"]) % 360
            if saved_rot in (0, 90, 180, 270):
                camera_rotation = saved_rot

        validate_vision_settings(data)

        updated = deepcopy(DEFAULT_SETTINGS)

        for color in ("orange", "white"):
            updated[color].update(data[color])

        for key in (
            "min_area",
            "max_area",
            "min_circularity",
            "min_solidity",
            "roi_top",
            "blur",
            "view"
        ):
            if key in data:
                updated[key] = data[key]

        with camera_lock:
            vision_settings = updated
            ball_detector.update_settings(vision_settings)

        return jsonify({
            "ok": True,
            "settings": vision_settings,
            "rotation": camera_rotation
        })

    except Exception as exc:
        return jsonify({
            "ok": False,
            "error": str(exc)
        }), 400


@app.get("/api/vision/detections")
def get_detections():
    with detections_lock:
        items = deepcopy(latest_detections)

    return jsonify({
        "ok": True,
        "detections": items,
        "orange": sum(
            item["color"] == "orange" for item in items
        ),
        "white": sum(
            item["color"] == "white" for item in items
        ),
        "total": len(items)
    })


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
        "pickup_gate": {"target_cm": ugate[0], "tolerance_cm": ugate[1]} if ugate else None,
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
    """Set the ball distance at which the robot is READY TO PICK UP."""
    data = request.get_json(silent=True) or {}
    try:
        target = float(data.get("target_cm"))
        tol = float(data.get("tolerance_cm"))
    except (TypeError, ValueError):
        return jsonify({"ok": False, "error": "Enter the pickup distance and tolerance in cm."}), 400
    if not (1.0 <= target <= 40.0):
        return jsonify({"ok": False, "error": "Pickup distance must be between 1 and 40 cm."}), 400
    if not (0.1 <= tol <= 5.0):
        return jsonify({"ok": False, "error": "Tolerance must be between 0.1 and 5 cm."}), 400
    try:
        with telemetry_lock:
            telemetry_state["ugate"] = None
        send_serial_raw(f"UGATE,{target:.2f},{tol:.2f}")
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 503
    deadline = time.time() + 1.5
    while time.time() < deadline:
        with telemetry_lock:
            if telemetry_state["ugate"] is not None:
                break
        time.sleep(0.05)
    out = _ucal_status()
    if out["pickup_gate"] is None:
        out["ok"] = False
        out["error"] = "The Arduino didn't confirm. Upload the new firmware and try again."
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