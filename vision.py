import math
import os
import threading
import time
from copy import deepcopy

# Ask FFmpeg (used by OpenCV for http:// and rtsp:// sources) not to buffer
# incoming frames. Must be set before the first VideoCapture is opened.
os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    "fflags;nobuffer|flags;low_delay|max_delay;0"
)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import zone_text  # noqa: E402


ARENA_W_CM = 120.0
ARENA_H_CM = 80.0

# Physical box dimensions in centimeters
# Start Zone: 30x30 cm | Pickup Zone: 20x20 cm | Drop-Off Zone: 20x20 cm
ZONE_CM = {
    "start": (6.0, 46.0, 36.0, 76.0),     # 30 cm x 30 cm, opposite pickup, same 6 cm / 4 cm border margins
    "pickup": (94.0, 56.0, 114.0, 76.0),  # 20 cm x 20 cm
    "dropoff": (94.0, 4.0, 114.0, 24.0),  # 20 cm x 20 cm
}

DEFAULT_SETTINGS = {
    "orange": {
        "h_min": 4,
        "h_max": 25,
        "s_min": 80,
        "s_max": 255,
        "v_min": 65,
        "v_max": 255
    },
    "white": {
        "h_min": 0,
        "h_max": 179,
        "s_min": 0,
        "s_max": 75,
        "v_min": 132,
        "v_max": 255
    },
    "dropoff": {
        "h_min": 68,
        "h_max": 106,
        "s_min": 28,
        "s_max": 255,
        "v_min": 85,
        "v_max": 245
    },
    "pickup": {
        "h_min": 0,
        "h_max": 179,
        "s_min": 0,
        "s_max": 95,
        "v_min": 5,
        "v_max": 108
    },
    "start_zone": {
        "h_min": 108,
        "h_max": 165,
        "s_min": 30,
        "s_max": 255,
        "v_min": 45,
        "v_max": 240
    },
    "min_area": 14,
    "max_area": 45000,
    "min_circularity": 0.55,
    "min_solidity": 0.78,
    "roi_top": 0.0,
    "roi_bottom": 0.0,
    "blur": 3,
    "view": "annotated",
    "aruco_id": 0,
    # Camera placement: "phone" = camera mounted on the robot (ball + line
    # view, no robot marker / arena work), "birdseye" = overhead camera.
    "camera_mode": "phone",
    # Arena outline (white border) + mat layout estimate. Off for now.
    "arena_lines": False,
    # Green guide line on the mat (lime / yellow-green tape)
    "line_detect": True,
    "line": {
        "h_min": 24, "h_max": 50,
        "s_min": 90, "s_max": 255,
        "v_min": 100, "v_max": 255
    },
    "line_min_area": 120,
    # Arena mat colour (INSIDE only: dark teal tarpaulin). Anything that is not
    # mat, white border or green line counts as outside - the floor around the
    # arena varies (wood, tiles...), so it is never sampled. Measured on the mat:
    # hue 90-103, sat 63-110, val 55-116 (wood outside: hue 11-12).
    # POST /api/vision/arena/learn re-learns it from the mat beside the line.
    "arena_mat": {
        "h_min": 82, "h_max": 112,
        "s_min": 40, "s_max": 170,
        "v_min": 30, "v_max": 160
    },
    "arena_detect": True,
    # A third with at least this share of mat counts as inside (green). The
    # robot drives forward while at least two thirds are green. Shared with app.py.
    "arena_in_frac": 0.05,
    # Phone mode: ignore balls lying outside the arena. A ball counts as inside
    # when at least this share of the floor around/below it is arena surface
    # (mat, green line, pickup / drop-off / start zone colours). Measured: balls
    # outside 0.00, inside 0.13-1.00. Outside colours are never used.
    "ball_inside_only": True,
    "ball_inside_min_frac": 0.08,
    # Phone mode only: balls must be in the lower part of the picture (the
    # recorded pick-up pose is y 89-92% of the height, radius 47-57 px) and
    # big enough to be near. Removes the 10-30 false "balls" per frame and
    # the ball held in the gripper (seen around y 47%).
    "phone_ball_min_y": 0.50,
    "phone_ball_min_radius": 28,          # white (printed letters give r<=25 false hits)
    "phone_ball_min_radius_orange": 20,
    # Optional fixed polygon covering the robot arm while it is in IDLE/HOME.
    # Coordinates are normalized (0.0-1.0): [[x1, y1], [x2, y2], ...].
    # Leave empty until calibrated from an actual phone-camera frame.
    "phone_arm_mask": []
}

# Where the robot's own arm sits in the phone picture (IDLE/HOME), found from
# the recordings: white "balls" at x -0.55..-0.80, y 510-520 px, r 21-29 kept
# showing in 5 of 7 runs (~4000 times, also while driving) = the arm. Traced on
# a live 480x640 frame; its right edge (x 140 px) stays left of the real
# pick-up-pose ball (x ~192) and the ball held in the gripper (x ~173).
# Used when "phone_arm_mask" in the settings is empty.
PHONE_ARM_DEFAULT = [[0.0, 0.676], [0.125, 0.689], [0.23, 0.701], [0.292, 0.725], [0.292, 1.0], [0.0, 1.0]]


# Robot geometry, in units of the ArUco marker's side length as seen by the
# camera (so it scales automatically with camera distance).
#   grasp_forward / grasp_side: where a ball sits when it is between the
#     gripper jaws, measured from the marker centre (+side = robot's right).
#     Set by "Calibrate grip point" (ball held in the open gripper).
#   pivot_forward: point the robot turns around (middle of the drive axle).
#   body_rear / body_half_width / body_front_gap: robot outline used to hide
#     the robot itself (white chassis, grey parts) from ball and zone detection.
#   ball_radius_ratio: ball radius / marker side, used to predict ball size.
DEFAULT_ROBOT_GEOMETRY = {
    "grasp_forward": 2.6,
    "grasp_side": 0.0,
    "pivot_forward": 1.3,
    "body_rear": 0.85,
    "body_half_width": 1.3,
    "body_front_gap": 0.45,
    "ball_radius_ratio": 0.25,
}


class LatestFrameGrabber:
    """
    Drop-in replacement for cv2.VideoCapture with minimal latency.

    A background thread reads the source as fast as it delivers frames and
    keeps only the newest one, so FFmpeg's internal buffer never fills up
    (CAP_PROP_BUFFERSIZE is ignored for http:// / rtsp:// streams, which is
    why a plain VideoCapture lags further and further behind).

    Frames returned by read()/read_new() are shared and must be treated as
    read-only; the grabber never modifies a frame after publishing it.
    """

    def __init__(self, src, backend=None, props=None, reconnect=True):
        self.src = src
        self.backend = backend
        self.props = dict(props or {})
        self.reconnect = reconnect
        self.is_stream = isinstance(src, str) and src.startswith(
            ("http://", "https://", "rtsp://", "rtmp://", "udp://", "tcp://")
        )
        self._cond = threading.Condition()
        self._frame = None
        self._frame_id = 0
        self._frame_ts = 0.0
        self._stopped = False
        self.cap = self._open()
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    def _open(self):
        if self.is_stream:
            # Timeouts keep a dead stream from blocking read()/release() forever
            cap = cv2.VideoCapture(self.src, cv2.CAP_FFMPEG, [
                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000,
                cv2.CAP_PROP_READ_TIMEOUT_MSEC, 3000,
            ])
        elif self.backend is not None:
            cap = cv2.VideoCapture(self.src, self.backend)
        else:
            cap = cv2.VideoCapture(self.src)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        for prop_id, value in self.props.items():
            cap.set(prop_id, value)
        return cap

    def _reader(self):
        fail_count = 0
        while not self._stopped:
            cap = self.cap
            if cap is None or not cap.isOpened():
                if not (self.reconnect and self.is_stream):
                    time.sleep(0.1)
                    continue
                time.sleep(0.5)
                if self._stopped:
                    break
                if cap is not None:
                    cap.release()
                self.cap = self._open()
                continue

            ok, frame = cap.read()
            if ok and frame is not None:
                fail_count = 0
                with self._cond:
                    self._frame = frame
                    self._frame_id += 1
                    self._frame_ts = time.monotonic()
                    self._cond.notify_all()
                continue

            fail_count += 1
            time.sleep(0.01)
            # Stream stalled (Wi-Fi drop, camera reboot): reopen it
            if self.reconnect and self.is_stream and fail_count >= 30 and not self._stopped:
                cap.release()
                self.cap = self._open()
                fail_count = 0

    def isOpened(self):
        cap = self.cap
        return (not self._stopped) and cap is not None and cap.isOpened()

    def wait_first_frame(self, timeout=5.0):
        ok, frame, _ = self.read_new(0, timeout)
        return ok, frame

    def read(self):
        with self._cond:
            if self._frame is None:
                return False, None
            return True, self._frame

    def read_new(self, last_id, timeout=1.0):
        """
        Block until a frame newer than last_id is available.
        Returns (ok, frame, frame_id). Prevents re-processing the same frame.
        """
        deadline = time.monotonic() + timeout
        with self._cond:
            while self._frame_id == last_id and not self._stopped:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False, None, last_id
                self._cond.wait(remaining)
            if self._frame is None or self._stopped:
                return False, None, last_id
            return True, self._frame, self._frame_id

    def frame_age(self):
        with self._cond:
            if self._frame is None:
                return float("inf")
            return time.monotonic() - self._frame_ts

    def set(self, prop_id, value):
        return self.cap.set(prop_id, value) if self.cap is not None else False

    def get(self, prop_id):
        return self.cap.get(prop_id) if self.cap is not None else 0.0

    def release(self):
        self._stopped = True
        with self._cond:
            self._cond.notify_all()
        # Let the reader leave cap.read() before releasing the capture
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=4.0)
        if self.cap is not None:
            self.cap.release()


class BallDetector:
    def __init__(self, settings=None):
        self.settings = deepcopy(DEFAULT_SETTINGS)
        self._tracks = []
        self._next_track_id = 1
        self.latest_robot = None
        self.latest_dropoff = None
        self.latest_pickup = None
        self.latest_start_zone = None
        self._last_pickup = None
        self._pickup_miss_count = 0
        self._last_dropoff = None
        self._dropoff_miss_count = 0
        self._last_start = None
        self._start_miss_count = 0
        self._last_robot_mask = None
        self._robot_miss_count = 0
        self._last_marker_px = None
        self._marker_px_age = 0
        self.robot_geometry = deepcopy(DEFAULT_ROBOT_GEOMETRY)
        self.body_front_override = None   # set during grip-point calibration
        self._frame_idx = 0
        self._zones_checked_at = -1000
        self._last_marker_quad = None
        self.latest_arena = None   # printed area inside the white border (see _update_arena)
        self._arena_miss = 0
        self.latest_line = None    # green guide line (see _detect_line)
        self.latest_arena_side = None   # how much of left / centre / right ahead is mat
        self._mat_samples = []          # HSV of mat pixels beside the line (inside only)
        self._mat_new = 0               # samples since the mat colour was last re-learned
        self.arena_mat_learned = None   # (time, detail) of the last automatic re-learn
        # Zones placed from the arena's outline + the known mat layout
        # (ZONE_CM), used whenever a zone's printed label can't be read
        self.latest_layout = None
        self._layout_shift = None      # which way round the mat lies (0-3)
        self._layout_miss = 0
        self._text_seen = {}           # kind -> (x, y, size) of the last label-read zone
        # What the current task needs to see (None = everything, manual mode).
        # Otherwise a set of: "robot", "pickup", "dropoff", "start",
        # "balls:orange", "balls:white", "pickup_only" (balls only inside
        # the pickup zone; none at all while the zone is not known).
        self.focus = None
        self._pending_focus = None
        self._wb_gains = None   # per-channel light-colour correction (EMA)
        self._cam_ref = None    # tiny view at the last full zone read
        # Switched off for good once auto mode has started: START is not
        # needed after that and its false boxes clutter the view
        # START zone is not used (its outline was unreliable): always off
        self.start_zone_enabled = False

        # Reused every frame instead of being rebuilt per call
        self._clahe = cv2.createCLAHE(clipLimit=1.2, tileGridSize=(6, 6))
        self._k_ell2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        self._k_ell3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

        self._aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        self._aruco_params = cv2.aruco.DetectorParameters()
        self._aruco_params.minMarkerPerimeterRate = 0.012
        self._aruco_params.polygonalApproxAccuracyRate = 0.06
        self._aruco_params.adaptiveThreshWinSizeMin = 3
        self._aruco_params.adaptiveThreshWinSizeMax = 15
        self._aruco_params.adaptiveThreshWinSizeStep = 4
        # Sub-pixel corners: steadier robot position and heading
        self._aruco_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self._aruco_params.cornerRefinementWinSize = 3
        self._aruco_params.cornerRefinementMaxIterations = 20
        self._aruco_params.cornerRefinementMinAccuracy = 0.05
        self._aruco_detector = cv2.aruco.ArucoDetector(
            self._aruco_dict, self._aruco_params
        )

        if settings:
            self.update_settings(settings)

    def reset_tracking(self):
        self._tracks = []
        self._next_track_id = 1
        self.latest_robot = None
        self.latest_dropoff = None
        self.latest_pickup = None
        self.latest_start_zone = None
        self._last_pickup = None
        self._pickup_miss_count = 0
        self._last_dropoff = None
        self._dropoff_miss_count = 0
        self._last_start = None
        self._start_miss_count = 0
        self._last_robot_mask = None
        self._robot_miss_count = 0
        self._last_marker_px = None
        self._marker_px_age = 0
        self._cam_ref = None
        self._zones_checked_at = -1000
        self._last_marker_quad = None
        self.latest_layout = None
        self._layout_shift = None
        self._layout_miss = 0
        self._text_seen = {}
        self.latest_line = None

    def update_settings(self, new_settings):
        merged = deepcopy(DEFAULT_SETTINGS)
        for color in ("orange", "white", "dropoff", "pickup", "start_zone", "line", "arena_mat"):
            if isinstance(new_settings.get(color), dict):
                merged[color].update(new_settings[color])
        for key in (
            "camera_mode",
            "arena_lines",
            "line_detect",
            "line_min_area",
            "arena_detect",
            "arena_in_frac",
            "ball_inside_only",
            "ball_inside_min_frac",
            "phone_ball_min_y",
            "phone_ball_min_radius",
            "phone_ball_min_radius_orange",
            "phone_arm_mask",
            "min_area",
            "max_area",
            "min_circularity",
            "min_solidity",
            "roi_top",
            "roi_bottom",
            "blur",
            "view",
            "aruco_id"
        ):
            if key in new_settings:
                merged[key] = new_settings[key]
        self.settings = merged
        # Colour thresholds may have changed: re-detect zones on the next frame
        self._zones_checked_at = -1000

    def set_robot_geometry(self, geometry):
        merged = deepcopy(DEFAULT_ROBOT_GEOMETRY)
        for key, value in (geometry or {}).items():
            if key in merged:
                merged[key] = float(value)
        self.robot_geometry = merged

    @staticmethod
    def robot_axes(robot):
        """Unit forward vector, unit right vector and marker size (px) of a robot pose."""
        h = float(robot["heading_rad"])
        fwd = (math.cos(h), math.sin(h))
        right = (-math.sin(h), math.cos(h))  # image y points down
        return fwd, right, float(robot["marker_px"])

    def robot_to_image(self, robot, forward, side):
        """Robot-relative point (marker units) -> image pixel."""
        fwd, right, m = self.robot_axes(robot)
        return (
            float(robot["x"]) + (forward * fwd[0] + side * right[0]) * m,
            float(robot["y"]) + (forward * fwd[1] + side * right[1]) * m,
        )

    @staticmethod
    def image_to_robot(robot, x, y):
        """Image pixel -> robot-relative (forward, side) in marker units."""
        fwd, right, m = BallDetector.robot_axes(robot)
        dx, dy = float(x) - float(robot["x"]), float(y) - float(robot["y"])
        return (
            (dx * fwd[0] + dy * fwd[1]) / m,
            (dx * right[0] + dy * right[1]) / m,
        )

    def _robot_body_mask(self, robot, frame_shape):
        """
        Mask (255 = robot) of the robot's footprint, oriented with its
        heading, stopping just short of the grasp point so a ball between
        the jaws is still visible.
        """
        fh, fw = frame_shape[:2]
        if robot is not None:
            g = self.robot_geometry
            front = max(0.5, g["grasp_forward"] - g["body_front_gap"])
            if self.body_front_override is not None:
                front = float(self.body_front_override)
            hw = g["body_half_width"]
            poly = np.array([
                self.robot_to_image(robot, -g["body_rear"], -hw),
                self.robot_to_image(robot, front, -hw),
                self.robot_to_image(robot, front, hw),
                self.robot_to_image(robot, -g["body_rear"], hw),
            ], dtype=np.int32)
            mask = np.zeros((fh, fw), dtype=np.uint8)
            cv2.fillPoly(mask, [poly], 255)
            robot["body_poly"] = poly.tolist()
            self._last_robot_mask = mask
            self._robot_miss_count = 0
            return mask
        if self._last_robot_mask is not None and self._robot_miss_count < 3 \
                and self._last_robot_mask.shape[:2] == (fh, fw):
            self._robot_miss_count += 1
            return self._last_robot_mask
        self._last_robot_mask = None
        return None

    def _phone_arm_mask(self, frame_shape):
        """Return the calibrated, fixed arm-occlusion polygon for phone mode.

        The polygon is configured in normalized image coordinates so it
        remains valid if the camera stream is resized. An empty/invalid
        polygon safely disables this feature rather than guessing where the
        arm appears in the frame.
        """
        points = self.settings.get("phone_arm_mask") or PHONE_ARM_DEFAULT
        if not isinstance(points, (list, tuple)) or len(points) < 3:
            return None

        h, w = frame_shape[:2]
        try:
            pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
        except (TypeError, ValueError):
            return None
        if len(pts) < 3 or not np.isfinite(pts).all():
            return None
        if np.any(pts < 0.0) or np.any(pts > 1.0):
            return None

        poly = np.empty_like(pts, dtype=np.int32)
        poly[:, 0] = np.clip(np.round(pts[:, 0] * (w - 1)), 0, w - 1).astype(np.int32)
        poly[:, 1] = np.clip(np.round(pts[:, 1] * (h - 1)), 0, h - 1).astype(np.int32)
        if abs(cv2.contourArea(poly.reshape(-1, 1, 2))) < 4.0:
            return None

        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mask, [poly], 255)
        return mask

    def _prepare_color_spaces(self, bgr_frame, blur_k):
        """
        CLAHE lighting normalisation + blur, producing BGR, HSV and LAB with
        three colour conversions instead of five.
        """
        lab = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = self._clahe.apply(lab[:, :, 0])
        if blur_k > 1:
            lab = cv2.GaussianBlur(lab, (blur_k, blur_k), 0)
        bgr = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        return bgr, hsv, lab

    def _white_balance(self, frame):
        """Cancel the light's colour cast (warm bulbs, cool daylight) using the
        brightest near-neutral things in view (white tape, labels, white
        balls) as the white reference. Only applied when a really bright,
        nearly neutral reference exists; otherwise left alone. Smoothed so it
        can't flicker."""
        # The light's colour changes slowly and the gains are averaged
        # anyway: measure it on every 4th frame only, apply it every frame
        self._wb_count = getattr(self, "_wb_count", 0) + 1
        if self._wb_gains is not None and self._wb_count % 4:
            return self._apply_wb(frame)
        small = cv2.resize(frame, (160, 120), interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
        px = small.reshape(-1, 3).astype(np.float32)
        chroma = np.abs(lab[:, 1] - 128) + np.abs(lab[:, 2] - 128)
        cand = (chroma <= 60) & (lab[:, 0] >= 165)
        gains = np.ones(3, np.float32)
        if np.count_nonzero(cand) >= 15:
            L = lab[cand, 0]
            ref = px[cand][L >= np.percentile(L, 70)].mean(axis=0)
            gains = np.clip(ref.max() / np.maximum(ref, 1.0), 1.0, 1.6).astype(np.float32)
        if self._wb_gains is None:
            self._wb_gains = gains
        else:
            self._wb_gains = 0.85 * self._wb_gains + 0.15 * gains
        return self._apply_wb(frame)

    def _apply_wb(self, frame):
        g = self._wb_gains
        if np.all(np.abs(g - 1.0) < 0.04):
            return frame
        # 256-entry lookup table per channel: ~10x faster than float maths
        # on the whole frame. Rebuilt only when the gains change noticeably.
        key = tuple(np.round(g, 3))
        if key != getattr(self, "_wb_lut_key", None):
            ramp = np.arange(256, dtype=np.float32)
            self._wb_lut = np.clip(np.stack([ramp * g[0], ramp * g[1], ramp * g[2]], axis=-1) + 0.5,
                                   0, 255).astype(np.uint8).reshape(256, 1, 3)
            self._wb_lut_key = key
        return cv2.LUT(frame, self._wb_lut)

    @staticmethod
    def _grow_from_seeds(seed, loose):
        """Hysteresis: keep the parts of the loose mask that touch a strict
        seed. The seed proves it's a ball colour; the loose mask recovers the
        ball's shadowed side and highlight so its outline stays round."""
        # Only a few pixels around the seed may be added: a loose mask must
        # not leak into a whole grey zone or the floor
        near_seed = cv2.dilate(seed, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        loose = cv2.bitwise_or(cv2.bitwise_and(loose, near_seed), seed)
        num, lbl = cv2.connectedComponents(loose, connectivity=8)
        if num <= 1:
            return seed
        hit = np.zeros(num, np.uint8)
        hit[np.bincount(lbl[seed > 0], minlength=num) > 0] = 255
        hit[0] = 0
        return hit[lbl]

    def _arena_region(self, shape):
        """Where balls may be: the arena found in the last frames (its outline
        includes the white border, so a ball on the border still counts),
        and a thin band along its edge. None when the arena is not known
        (then the whole picture is searched)."""
        # Only when all four sides were fitted (the layout exists): a
        # partly seen border would give too small an area and hide real balls
        arena = self.latest_arena
        layout = self.latest_layout
        if (arena is None or layout is None or self._layout_miss > 0
                or time.time() - arena.get("ts", 0) > 3.0):
            return None
        h, w = shape[:2]
        inside = np.zeros((h, w), np.uint8)
        cv2.fillPoly(inside, [np.round(np.asarray(layout["arena_quad"])).astype(np.int32)], 255)
        band_w = max(3, int(round(0.012 * max(w, h))))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * band_w + 1, 2 * band_w + 1))
        band = cv2.subtract(inside, cv2.erode(inside, k))
        return inside, band

    @staticmethod
    def _drop_edge_slivers(mask, band):
        """Remove shapes lying mostly along the arena's edge: floor that the
        outline didn't quite cut off. Left in, a thin ring of it enclosed
        the whole arena and hid every ball inside it."""
        num, lbl, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if num <= 1:
            return
        on_band = np.bincount(lbl[band > 0].ravel(), minlength=num)
        drop = on_band > 0.45 * stats[:, cv2.CC_STAT_AREA]
        drop[0] = False
        if np.any(drop):
            mask[drop[lbl]] = 0

    @staticmethod
    def _fill_small_holes(mask, hole_max):
        """Fill holes (a white highlight on an orange ball) - but only small
        ones. Filling every hole turned an orange-ish wooden floor that
        surrounds the arena into one solid blob covering every ball."""
        inv = cv2.bitwise_not(mask)
        num, lbl, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
        if num <= 1:
            return
        h, w = mask.shape[:2]
        x, y = stats[:, cv2.CC_STAT_LEFT], stats[:, cv2.CC_STAT_TOP]
        bw, bh = stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]
        small = (stats[:, cv2.CC_STAT_AREA] <= hole_max) & (x > 0) & (y > 0) \
            & (x + bw < w) & (y + bh < h)
        small[0] = False
        if np.any(small):
            mask[small[lbl]] = 255

    def _build_ball_masks(self, bgr_frame, hsv_frame, lab_frame, roi_y_top, roi_y_bot,
                          colors=("orange", "white"), offset=(0, 0), full_shape=None):
        b_ch, g_ch, r_ch = cv2.split(bgr_frame)

        # Scene brightness factor (1.0 = bright, down to 0.55 = dim): the
        # brightness limits of both ball colours follow it (see _white_level)
        k = self._white_level(hsv_frame)

        if "orange" in colors:
            ob = self.settings["orange"]
            # Saved sliders, but never stricter than what an orange ball still
            # shows in dim/cool light (lower saturation and brightness, hue
            # drifting towards yellow)
            hsv_orange = cv2.inRange(
                hsv_frame,
                np.array([ob["h_min"], min(int(ob["s_min"]), self.ORANGE_YELLOW["s_cap"]),
                          int(round(min(int(ob["v_min"]), 90) * k))], dtype=np.uint8),
                np.array([max(int(ob["h_max"]), 26), ob["s_max"], ob["v_max"]], dtype=np.uint8)
            )
            # Yellow-orange: on this camera the ball often looks warm yellow /
            # bright yellow-orange (hue up to ~34). Only accepted when strongly
            # saturated, so a white ball under warm light (pale, low
            # saturation) or the grey/brown floor never counts as orange.
            yo = self.ORANGE_YELLOW
            hsv_orange = cv2.bitwise_or(hsv_orange, cv2.inRange(
                hsv_frame,
                np.array([max(int(ob["h_max"]), 26), yo["s_min"], int(round(yo["v_min"] * k))], np.uint8),
                np.array([yo["h_max"], 255, 255], np.uint8)
            ))
            lab_orange = self._lab_orange(lab_frame, min_l=int(round(55 * k)), min_chroma=16)

            # RGB check relative to the pixel's own brightness: red clearly above
            # blue, green between them. Fixed differences (r-g >= 15) failed in
            # dim light where every difference shrinks.
            r_scaled = cv2.convertScaleAbs(r_ch, alpha=0.25)
            rgb_orange = cv2.bitwise_and(
                cv2.compare(cv2.subtract(r_ch, b_ch), cv2.max(r_scaled, 22), cv2.CMP_GE),
                cv2.bitwise_and(
                    cv2.compare(cv2.subtract(r_ch, g_ch), cv2.max(cv2.convertScaleAbs(r_ch, alpha=0.04), 5),
                                cv2.CMP_GE),
                    cv2.compare(g_ch, b_ch, cv2.CMP_GE)
                )
            )

            orange_mask = cv2.bitwise_and(cv2.bitwise_or(hsv_orange, lab_orange), rgb_orange)

            # Loose orange: shadow side / dim light / highlight edge of the ball
            orange_loose = cv2.bitwise_and(
                cv2.inRange(hsv_frame, np.array([self.ORANGE_YELLOW["loose_h_min"], self.ORANGE_YELLOW["loose_s_min"],
                                                  int(round(40 * k))], np.uint8),
                            np.array([self.ORANGE_YELLOW["h_max"] + 2, 255, 255], np.uint8)),
                cv2.compare(cv2.subtract(r_ch, b_ch), cv2.max(cv2.convertScaleAbs(r_ch, alpha=0.20), 20),
                            cv2.CMP_GE)
            )
            orange_mask = self._grow_from_seeds(orange_mask, orange_loose)

        else:
            orange_mask = np.zeros(bgr_frame.shape[:2], np.uint8)

        if "white" in colors:
            wb = self.settings["white"]
            # White brightness limits follow the scene's white level, so the
            # same setting works in bright and dim light (see _white_level)
            v_min = int(round(wb["v_min"] * k))
            hsv_white = cv2.inRange(
                hsv_frame,
                np.array([wb["h_min"], wb["s_min"], v_min], dtype=np.uint8),
                np.array([wb["h_max"], wb["s_max"], wb["v_max"]], dtype=np.uint8)
            )
            lab_neutral_white = cv2.inRange(
                lab_frame,
                np.array([int(round(136 * k)), 116, 115], dtype=np.uint8),
                np.array([255, 139, 140], dtype=np.uint8)
            )
            max_rgb = cv2.max(cv2.max(r_ch, g_ch), b_ch)
            min_rgb = cv2.min(cv2.min(r_ch, g_ch), b_ch)
            neutral_bgr = cv2.bitwise_and(
                cv2.compare(cv2.subtract(max_rgb, min_rgb), 35, cv2.CMP_LE),
                cv2.compare(cv2.subtract(r_ch, b_ch), 22, cv2.CMP_LE)
            )

            white_mask = cv2.bitwise_and(hsv_white, lab_neutral_white)
            white_mask = cv2.bitwise_and(white_mask, neutral_bgr)

            # Loose white: the ball's shaded half is grey, not white
            white_loose = cv2.bitwise_and(
                cv2.inRange(hsv_frame, np.array([0, 0, int(round(110 * k))], np.uint8),
                            np.array([179, 90, 255], np.uint8)),
                cv2.compare(cv2.subtract(max_rgb, min_rgb), 50, cv2.CMP_LE)
            )
            white_mask = self._grow_from_seeds(white_mask, white_loose)

        else:
            white_mask = np.zeros(bgr_frame.shape[:2], np.uint8)

        # Only inside the arena: the floor around it (wood is orange-brown,
        # tiles and walls are white-ish) is not searched at all
        region = self._arena_region(full_shape or orange_mask.shape)
        if region is not None:
            inside, band = region
            if full_shape is not None:            # working on a crop of the frame
                ox, oy = offset
                mh, mw = orange_mask.shape[:2]
                inside = inside[oy:oy + mh, ox:ox + mw]
                band = band[oy:oy + mh, ox:ox + mw]
            for m in self._active(orange_mask, white_mask, colors):
                cv2.bitwise_and(m, inside, dst=m)
                self._drop_edge_slivers(m, band)

        if roi_y_top > 0:
            orange_mask[:roi_y_top, :] = 0
            white_mask[:roi_y_top, :] = 0
        if roi_y_bot < orange_mask.shape[0]:
            orange_mask[roi_y_bot:, :] = 0
            white_mask[roi_y_bot:, :] = 0

        for mask in self._active(orange_mask, white_mask, colors):
            cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._k_ell2, dst=mask, iterations=1)
            cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._k_ell3, dst=mask, iterations=1)

        # Orange: fill holes (a white highlight punches a hole in the ball)
        h_m, w_m = orange_mask.shape[:2]
        if "orange" in colors:
            self._fill_small_holes(orange_mask, max(60.0, 0.004 * h_m * w_m))
        if "white" in colors:
            self._fill_white_holes(white_mask)

        return orange_mask, white_mask

    @staticmethod
    def _active(orange_mask, white_mask, colors):
        return [m for c, m in (("orange", orange_mask), ("white", white_mask)) if c in colors]

    @staticmethod
    def _lab_orange(lab_frame, min_l=55, min_chroma=16):
        """Orange by the *direction* of the colour in LAB (between red and
        yellow, ~35-85 deg), not by fixed a/b limits. Brightness and the
        light's strength change how strong the colour is, but much less which
        way it points, so this holds in dim, bright and slightly tinted light."""
        a = lab_frame[:, :, 1].astype(np.int16) - 128
        b = lab_frame[:, :, 2].astype(np.int16) - 128
        ok = (a > 0) & (b > 0)
        ok &= (b * 10 >= a * 7)            # angle >= ~35 deg (not red/pink)
        ok &= (b <= a * 11)                # angle <= ~85 deg (not pure yellow)
        ok &= (a * a + b * b) >= (min_chroma * min_chroma)
        ok &= lab_frame[:, :, 0] >= min_l
        return ok.astype(np.uint8) * 255

    # Yellow end of "orange" (OpenCV hue 0-179): the ball looks warm yellow /
    # bright yellow-orange on this camera. Needs strong saturation.
    # The ball measured on this camera: hue 15-27, saturation 185-232 (lit
    # and shadow side). Skin is hue 4-8, saturation ~100-125: kept out by
    # the hue/saturation floors so a hand (or wood) doesn't merge with it.
    ORANGE_YELLOW = {"h_max": 34, "s_min": 120, "v_min": 110,
                     "s_cap": 140,        # strict mask never needs more saturation than this
                     "loose_h_min": 9,    # loose (shadow-side) orange: hue from here
                     "loose_s_min": 120}  # ...and at least this saturated

    WHITE_LEVEL_FULL = 240.0  # white level the WHITE sliders are set for
    WHITE_LEVEL_MIN_K = 0.55  # never scale the white limits below this

    def _white_level(self, hsv_frame):
        """How bright "white" is in this scene, as a factor of full white.
        Taken from the brightest low-saturation things in view (the white
        label letters, tape and balls). Dim light -> factor < 1 -> the white
        brightness limits are lowered by the same factor. Smoothed."""
        sat = hsv_frame[::4, ::4, 1]
        val = hsv_frame[::4, ::4, 2]
        v = val[sat <= 60]
        if v.size >= 50:
            ref = float(np.percentile(v, 99.7))
            k = min(1.0, max(self.WHITE_LEVEL_MIN_K, ref / self.WHITE_LEVEL_FULL))
        else:
            k = 1.0
        prev = getattr(self, "_white_k", None)
        self._white_k = k if prev is None else 0.8 * prev + 0.2 * k
        return self._white_k

    WHITE_HOLE_MAX = 0.12   # hole area / shape area allowed in a white ball
    WHITE_EDGE_MAX = 0.40   # share of sharp-edge pixels allowed inside a white ball
    WHITE_EDGE_GRAD = 120.0 # Sobel magnitude counted as a sharp edge
    WHITE_EDGE_R = 0.55      # measured inside this part of the radius

    @staticmethod
    def _edge_fraction(l_chan, cx, cy, radius, grad=None):
        """Share of pixels inside WHITE_EDGE_R x r with a sharp brightness step.
        grad: edge strength that counts (lower in dim light)."""
        if grad is None:
            grad = BallDetector.WHITE_EDGE_GRAD
        r = max(2.0, radius * BallDetector.WHITE_EDGE_R)
        h, w = l_chan.shape[:2]
        x1, y1 = max(0, int(cx - r) - 1), max(0, int(cy - r) - 1)
        x2, y2 = min(w, int(cx + r) + 2), min(h, int(cy + r) + 2)
        if x2 - x1 < 4 or y2 - y1 < 4:
            return 0.0
        patch = l_chan[y1:y2, x1:x2].astype(np.float32)
        mag = cv2.magnitude(cv2.Sobel(patch, cv2.CV_32F, 1, 0, ksize=3),
                            cv2.Sobel(patch, cv2.CV_32F, 0, 1, ksize=3))
        yy, xx = np.ogrid[y1:y2, x1:x2]
        disk = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
        n = int(np.count_nonzero(disk))
        if n == 0:
            return 0.0
        return float(np.count_nonzero(mag[disk] > grad)) / n

    @staticmethod
    def _fill_white_holes(mask, fill=True):
        """A white ball has no hole, but a printed letter O (or D, P, R, A)
        on the white zone labels does. Filling it would make a solid round
        "ball", so shapes with a big hole are removed; small holes (a logo,
        the gap between touching balls) are filled as before."""
        contours, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hier is None:
            return
        hier = hier[0]

        def child_any(h, i):
            return h[i][2] != -1

        for i, cnt in enumerate(contours):
            if hier[i][3] != -1:            # a hole itself, handled by its parent
                continue
            area = cv2.contourArea(cnt)
            hole = 0.0
            child = hier[i][2]
            while child != -1:
                hole += cv2.contourArea(contours[child])
                child = hier[child][0]
            keep = area > 0 and hole <= BallDetector.WHITE_HOLE_MAX * area
            if not keep:
                cv2.drawContours(mask, [cnt], -1, 0, thickness=cv2.FILLED)
            elif fill and child_any(hier, i):
                cv2.drawContours(mask, [cnt], -1, 255, thickness=cv2.FILLED)

    def _run_aruco(self, gray, target_id, require_target, offset=(0, 0)):
        """Detect markers in gray; returns (corners in gray coords, id) or None."""
        gh, gw = gray.shape[:2]
        if gw < 12 or gh < 12:
            return None
        # Upscale small images 2.5x so 8-12 px ArUco markers decode reliably
        if gw < 360:
            up_factor = 2.5
            up = cv2.resize(gray, None, fx=up_factor, fy=up_factor, interpolation=cv2.INTER_CUBIC)
            blur = cv2.GaussianBlur(up, (3, 3), 0)
            detect_gray = cv2.addWeighted(up, 1.45, blur, -0.45, 0)
        else:
            up_factor = 1.0
            detect_gray = gray

        corners_list, ids, _ = self._aruco_detector.detectMarkers(detect_gray)
        if ids is None or len(ids) == 0:
            return None

        flat_ids = ids.flatten()
        pick = None
        for idx, marker_id in enumerate(flat_ids):
            if int(marker_id) == target_id:
                pick = idx
                break
        if pick is None:
            if require_target:
                return None
            pick = 0

        corners = corners_list[pick][0].astype(np.float32) / up_factor
        corners[:, 0] += offset[0]
        corners[:, 1] += offset[1]
        return corners, int(flat_ids[pick])

    def _detect_aruco_robot(self, gray_frame, scale_to_proc=1.0):
        target_id = int(self.settings.get("aruco_id", 0))
        gh, gw = gray_frame.shape[:2]
        result = None

        # Fast path: the robot moves little between frames, so search only a
        # window around the last marker (a fraction of the full-frame cost).
        if self._last_marker_quad is not None:
            mx, my, mw, mh = cv2.boundingRect(self._last_marker_quad.astype(np.int32))
            pad = int(max(mw, mh) * 1.5) + 10
            x1, y1 = max(0, mx - pad), max(0, my - pad)
            x2, y2 = min(gw, mx + mw + pad), min(gh, my + mh + pad)
            if x2 - x1 >= 12 and y2 - y1 >= 12:
                result = self._run_aruco(
                    gray_frame[y1:y2, x1:x2], target_id, True, offset=(x1, y1)
                )

        if result is None:
            # Only the robot's own marker ID: any other ArUco in view (arena
            # markers, another team's robot) must never be taken as the robot
            result = self._run_aruco(gray_frame, target_id, True)

        if result is None:
            self._last_marker_quad = None
            return None

        corners_gray, detected_id = result
        self._last_marker_quad = corners_gray
        chosen = corners_gray * scale_to_proc

        c0, c1, c2, c3 = chosen[0], chosen[1], chosen[2], chosen[3]
        center = (c0 + c1 + c2 + c3) / 4.0
        front_mid = (c0 + c1) / 2.0
        rear_mid = (c2 + c3) / 2.0

        vec = front_mid - rear_mid
        marker_px = float(np.linalg.norm(vec))
        if marker_px < 1e-3:
            return None

        heading_rad = math.atan2(float(vec[1]), float(vec[0]))

        return {
            "id": detected_id,
            "x": round(float(center[0]), 1),
            "y": round(float(center[1]), 1),
            "front_x": round(float(front_mid[0]), 1),
            "front_y": round(float(front_mid[1]), 1),
            "heading_rad": round(heading_rad, 4),
            "heading_deg": round(math.degrees(heading_rad), 1),
            "marker_px": round(marker_px, 1),
            "corners": [[int(round(pt[0])), int(round(pt[1]))] for pt in chosen]
        }

    def _robot_clipped_ball(self, cnt, mask, radius_ok):
        """A ball touching the robot loses the part that overlaps the robot's
        outline and becomes a half-moon. Fit a circle to the part of its
        outline that is NOT along the robot edge; (cx, cy, r) or None."""
        edge = getattr(self, "_robot_edge", None)
        if edge is None:
            return None
        h, w = mask.shape[:2]
        pts = cnt.reshape(-1, 2)
        xs = np.clip(pts[:, 0], 0, w - 1)
        ys = np.clip(pts[:, 1], 0, h - 1)
        on_robot = edge[ys, xs] > 0
        if not on_robot.any():
            return None                      # not touching the robot: not this case
        free = pts[~on_robot].astype(np.float64)
        if len(free) < 6:
            return None
        # Least-squares circle (x^2 + y^2 + a x + b y + c = 0)
        A = np.column_stack([free[:, 0], free[:, 1], np.ones(len(free))])
        rhs = -(free[:, 0] ** 2 + free[:, 1] ** 2)
        try:
            (a, b, c), *_ = np.linalg.lstsq(A, rhs, rcond=None)
        except np.linalg.LinAlgError:
            return None
        cx, cy = -a / 2.0, -b / 2.0
        r2 = cx * cx + cy * cy - c
        if r2 <= 1.0:
            return None
        r = math.sqrt(r2)
        if not radius_ok(r):
            return None
        resid = np.abs(np.hypot(free[:, 0] - cx, free[:, 1] - cy) - r)
        if float(np.sqrt(np.mean(resid ** 2))) > max(0.8, 0.12 * r):
            return None                      # the free outline isn't an arc
        # The arc must cover a good part of the circle (not a straight edge)
        ang = np.arctan2(free[:, 1] - cy, free[:, 0] - cx)
        bins = np.unique(((ang + math.pi) / (2 * math.pi) * 12).astype(int) % 12)
        if len(bins) < 5:
            return None
        # What is visible of the disk (off the robot) must be filled
        x1, y1 = max(0, int(cx - r)), max(0, int(cy - r))
        x2, y2 = min(w, int(cx + r) + 1), min(h, int(cy + r) + 1)
        if x2 <= x1 + 2 or y2 <= y1 + 2:
            return None
        yy, xx = np.ogrid[y1:y2, x1:x2]
        disk = ((xx - cx) ** 2 + (yy - cy) ** 2 <= (r * 0.9) ** 2) & (edge[y1:y2, x1:x2] == 0)
        n = int(np.count_nonzero(disk))
        if n < 6:
            return None
        if np.count_nonzero(mask[y1:y2, x1:x2][disk]) / float(n) < 0.80:
            return None
        # At least ~40% of the ball must be visible
        full = math.pi * (r * 0.9) ** 2
        if n < 0.40 * full:
            return None
        return float(cx), float(cy), float(r)

    def _ball_contrast_ok(self, cx, cy, radius, mask, l_chan, lab_frame, color_name, ring_bg_only=False):
        """
        The ball must stand out from its immediate surroundings: brighter for
        white, different chroma for orange. With ring_bg_only, ring pixels that
        belong to the mask (e.g. a touching neighbour ball) are ignored.
        """
        h, w = mask.shape[:2]
        pad = max(2, int(round(radius * 0.35)))
        rx1 = max(0, int(round(cx - radius - pad)))
        ry1 = max(0, int(round(cy - radius - pad)))
        rx2 = min(w, int(round(cx + radius + pad + 1)))
        ry2 = min(h, int(round(cy + radius + pad + 1)))
        if rx2 <= rx1 + 2 or ry2 <= ry1 + 2:
            return False

        yy, xx = np.ogrid[ry1:ry2, rx1:rx2]
        d2 = (xx - cx) ** 2 + (yy - cy) ** 2
        inner_disk = d2 <= (radius * 0.85) ** 2
        outer_ring = (d2 >= (radius * 1.12) ** 2) & (d2 <= (radius + pad) ** 2)
        if ring_bg_only:
            outer_ring &= mask[ry1:ry2, rx1:rx2] == 0
        robot_edge = getattr(self, "_robot_edge", None)
        if robot_edge is not None and robot_edge.shape[:2] == (h, w):
            off_robot = robot_edge[ry1:ry2, rx1:rx2] == 0
            outer_ring &= off_robot
            inner_disk &= off_robot

        if np.count_nonzero(inner_disk) < 3 or np.count_nonzero(outer_ring) < 5:
            return False

        if color_name == "white":
            # A ball's inside is smooth (a soft shading gradient); a group of
            # label letters glued together is full of sharp stroke edges
            grad = self.WHITE_EDGE_GRAD * getattr(self, "_white_k", 1.0)
            if self._edge_fraction(l_chan, cx, cy, radius, grad) > self.WHITE_EDGE_MAX:
                return False
            local_l = l_chan[ry1:ry2, rx1:rx2]
            inner_l = float(np.mean(local_l[inner_disk]))
            outer_l = float(np.mean(local_l[outer_ring]))
            return (inner_l - outer_l) >= 9.0

        local_ab = lab_frame[ry1:ry2, rx1:rx2, 1:3].astype(np.float32)
        inner_ab = local_ab[inner_disk].mean(axis=0)
        outer_ab = local_ab[outer_ring].mean(axis=0)
        return float(np.linalg.norm(inner_ab - outer_ab)) >= 12.0

    def _split_touching_blob(self, cnt, ref_r, min_r):
        """
        Two or more touching balls merge into one non-circular blob. Each ball
        centre is a peak of the blob's distance transform, with the peak value
        equal to that ball's radius. Returns [(cx, cy, r), ...].
        """
        bx, by, bw, bh = cv2.boundingRect(cnt)
        blob = np.zeros((bh + 2, bw + 2), dtype=np.uint8)
        cv2.drawContours(blob, [cnt], -1, 255, thickness=cv2.FILLED, offset=(1 - bx, 1 - by))
        dist = cv2.distanceTransform(blob, cv2.DIST_L2, 5)
        r_max = float(dist.max())
        if r_max < min_r:
            return []
        if ref_r is None:
            ref_r = r_max

        k = max(3, int(round(ref_r * 0.9)) | 1)
        # Square window: OpenCV dilates with a rectangle far faster than with
        # an ellipse, and the suppression below spaces the peaks out anyway
        local_max = cv2.dilate(dist, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
        peak_mask = (dist >= local_max - 1e-3) & (dist >= max(min_r, 0.62 * ref_r))
        ys, xs = np.nonzero(peak_mask)
        if xs.size < 2:
            return []

        vals = dist[ys, xs]
        order = np.argsort(-vals)
        circles = []
        for i in order:
            px, py, pr = float(xs[i]), float(ys[i]), float(vals[i])
            # Non-maximum suppression: centres of separate balls are at least
            # ~1.4 radii apart even when squeezed together
            if all(math.hypot(px - qx, py - qy) >= 1.4 * min(pr, qr) for qx, qy, qr in circles):
                circles.append((px, py, pr))
            if len(circles) >= 6:
                break

        if len(circles) < 2:
            return []
        return [(px + bx - 1, py + by - 1, pr) for px, py, pr in circles]

    def _ball_attached_to_blob(self, cnt, mask, l_chan, lab_frame, color_name,
                               min_r, radius_ok, w, h):
        """The ball inside a ragged blob (ball + the white strip / paper it touches):
        the largest disk that fits in the blob, if it is a clean, well-bounded disk."""
        bx, by, bw, bh = cv2.boundingRect(cnt)
        blob = np.zeros((bh + 2, bw + 2), dtype=np.uint8)
        cv2.drawContours(blob, [cnt], -1, 255, thickness=cv2.FILLED, offset=(1 - bx, 1 - by))
        dist = cv2.distanceTransform(blob, cv2.DIST_L2, 5)
        r = float(dist.max())
        if r < max(min_r, 6.0) or not radius_ok(r):
            return None
        py, px = np.unravel_index(int(dist.argmax()), dist.shape)
        cx, cy = float(px + bx - 1), float(py + by - 1)
        # The disk must be (nearly) all inside the mask and a real share of the blob
        if math.pi * r * r < 0.04 * cv2.contourArea(cnt):
            return None
        # A ball stands out of what it touches: a good part of its outline must
        # border non-white (a disk deep inside white paper or a plastic bag doesn't)
        ang = np.linspace(0.0, 2.0 * math.pi, 48, endpoint=False)
        rr = r + max(3.0, 0.12 * r)
        rx = np.clip(np.round(cx + rr * np.cos(ang)).astype(int), 0, w - 1)
        ry = np.clip(np.round(cy + rr * np.sin(ang)).astype(int), 0, h - 1)
        if np.count_nonzero(mask[ry, rx] == 0) < 0.35 * len(ang):
            return None
        if not self._ball_contrast_ok(cx, cy, r, mask, l_chan, lab_frame, color_name, ring_bg_only=True):
            return None
        return cx, cy, r

    TRIM_WORK_PX = 28   # blobs are trimmed at about this size (cheap, same result)

    def _trim_ball_blob(self, cnt, shape):
        """Open (erode then dilate) one blob with a disk ~1/3 of its size:
        thin attachments disappear, the round body survives. Returns the
        biggest remaining contour (full-frame coords) or None.
        Done on a copy shrunk to ~TRIM_WORK_PX: a full-size kernel on every
        odd-shaped blob (floor, wood) cost ~90 ms a frame."""
        x, y, bw, bh = cv2.boundingRect(cnt)
        if min(bw, bh) < 10:
            return None                        # too small to trim safely
        if not (0.5 <= bw / float(bh) <= 2.0):
            return None                        # a long strip, not a ball with a bump
        area = cv2.contourArea(cnt)
        hull_area = cv2.contourArea(cv2.convexHull(cnt))
        if hull_area <= 0 or area / hull_area < 0.6:
            return None                        # very ragged: not one ball
        f = min(1.0, self.TRIM_WORK_PX / float(min(bw, bh)))
        pad = 2
        lw, lh = int(round(bw * f)) + 2 * pad, int(round(bh * f)) + 2 * pad
        local = np.zeros((lh, lw), np.uint8)
        pts = ((cnt.reshape(-1, 2).astype(np.float32) - (x, y)) * f + pad).round().astype(np.int32)
        cv2.fillPoly(local, [pts], 255)
        k = max(3, int(min(bw, bh) * f * 0.33)) | 1
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        opened = cv2.morphologyEx(local, cv2.MORPH_OPEN, kern)
        cnts, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            return None
        best = max(cnts, key=cv2.contourArea)
        # Must keep most of the blob: trimming may only remove attachments
        if cv2.contourArea(best) < 0.6 * cv2.contourArea(pts.reshape(-1, 1, 2)):
            return None
        back = (best.reshape(-1, 2).astype(np.float32) - pad) / f + (x, y)
        return back.round().astype(np.int32).reshape(-1, 1, 2)

    def _find_balls_in_mask(self, mask, l_chan, lab_frame, color_name, frame_shape, res_scale=1.0):
        h, w = frame_shape[:2]
        # A ball 6 px in radius (~110 px area) must always be possible: a
        # bigger saved MIN AREA made far-away balls invisible
        min_area = max(5.0, min(float(self.settings["min_area"]), 110.0) * res_scale)
        max_area = float(self.settings["max_area"])
        min_circ = float(self.settings["min_circularity"])
        min_solid = float(self.settings["min_solidity"])
        min_r = max(1.6, 3.0 * math.sqrt(res_scale))

        # Expected ball size. The ArUco marker is in the same frame, so its
        # size tells how far away the camera is: far camera -> small marker
        # -> accept small balls; close camera -> reject small specks.
        expected_r_px = None
        r_lo, r_hi = 0.45, 1.70
        if self._last_marker_px is not None:
            expected_r_px = self._last_marker_px * self.robot_geometry["ball_radius_ratio"]
            r_lo, r_hi = 0.45, 2.30   # perspective: far/near side of the view
        if expected_r_px is not None:
            # The fixed min_area setting would reject a far-away ball; derive
            # the limit from the expected size instead.
            min_area = max(5.0, min(min_area, 0.30 * math.pi * expected_r_px * expected_r_px))
            min_r = max(1.6, min(min_r, expected_r_px * r_lo))

        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        def radius_ok(r):
            if r < min_r:
                return False
            if expected_r_px is not None:
                return expected_r_px * r_lo <= r <= expected_r_px * r_hi
            return True

        def make_det(cx, cy, radius, area, circ, solid):
            return {
                "color": color_name,
                "x": int(round(cx)),
                "y": int(round(cy)),
                "radius": int(round(radius)),
                "area": int(round(area)),
                "circularity": round(circ, 3),
                "solidity": round(solid, 3),
                "norm_x": round((cx - (w / 2.0)) / (w / 2.0), 3),
                "norm_y": round((cy - (h / 2.0)) / (h / 2.0), 3)
            }

        found = []
        split_queue = []
        attached_queue = []
        for cnt in contours:
            raw_area = cv2.contourArea(cnt)
            if raw_area < min_area:
                continue
            if raw_area > max_area:
                continue

            raw_perim = cv2.arcLength(cnt, True)
            if raw_perim <= 0:
                continue
            raw_circ = (4.0 * math.pi * raw_area) / (raw_perim * raw_perim)

            hull = cv2.convexHull(cnt)
            hull_area = cv2.contourArea(hull)
            if hull_area <= 0:
                continue
            solidity = raw_area / hull_area

            _, _, bw, bh = cv2.boundingRect(cnt)
            aspect = (bw / float(bh)) if bh > 0 else 0.0

            # Small blobs: a pixelated circle's perimeter is overestimated, so
            # judge roundness by how much of its enclosing circle it fills
            (_, _), enc_r = cv2.minEnclosingCircle(cnt)
            disk_fill = raw_area / max(1.0, math.pi * enc_r * enc_r)
            round_enough = raw_circ >= min_circ or (enc_r < 14 and disk_fill >= 0.58)
            if not round_enough or solidity < min_solid or aspect < 0.70 or aspect > 1.42:
                # A ball with a thin bump or tail attached (its own shadow,
                # the fringe of a white letter it touches) fails roundness.
                # Shave off thin parts at the ball's own scale and test again.
                trimmed = self._trim_ball_blob(cnt, mask.shape)
                if trimmed is not None:
                    t_area = cv2.contourArea(trimmed)
                    t_perim = cv2.arcLength(trimmed, True)
                    t_hull = cv2.contourArea(cv2.convexHull(trimmed))
                    _, _, tbw, tbh = cv2.boundingRect(trimmed)
                    if t_area >= min_area and t_perim > 0 and t_hull > 0 and tbh > 0:
                        t_circ = (4.0 * math.pi * t_area) / (t_perim * t_perim)
                        t_solid = t_area / t_hull
                        t_aspect = tbw / float(tbh)
                        if (t_circ >= min_circ and t_solid >= min_solid
                                and 0.70 <= t_aspect <= 1.42):
                            cnt, raw_area, raw_circ, solidity = trimmed, t_area, t_circ, t_solid
                            aspect = t_aspect
                            round_enough = True
            if not round_enough or solidity < min_solid or aspect < 0.70 or aspect > 1.42:
                clipped = self._robot_clipped_ball(cnt, mask, radius_ok)
                if clipped is not None:
                    cx, cy, r = clipped
                    if self._ball_contrast_ok(cx, cy, r, mask, l_chan, lab_frame, color_name):
                        found.append(make_det(cx, cy, r, math.pi * r * r, 1.0, 1.0))
                    continue
                # Possibly several touching balls: try to split it below.
                # A cluster of balls is still fairly compact and convex; long
                # strips (mat border, tape, shadows) are skipped cheaply here.
                (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
                long_side = max(rw, rh)
                short_side = max(1.0, min(rw, rh))
                if (
                    raw_area >= min_area * 1.6
                    and solidity >= 0.72
                    and long_side <= short_side * 3.2
                    and short_side >= 2.0 * min_r
                    and (expected_r_px is None or short_side <= expected_r_px * 2.8)
                ):
                    split_queue.append(cnt)
                elif raw_area >= min_area * 1.6:
                    # A ball touching a bigger white thing (mat border, paper)
                    # merges into a ragged blob: its largest inscribed disk is
                    # still the ball
                    attached_queue.append(cnt)
                continue

            (cx, cy), radius = cv2.minEnclosingCircle(cnt)
            if not radius_ok(radius):
                continue

            x1 = max(0, int(math.floor(cx - radius - 2)))
            y1 = max(0, int(math.floor(cy - radius - 2)))
            x2 = min(w, int(math.ceil(cx + radius + 3)))
            y2 = min(h, int(math.ceil(cy + radius + 3)))
            if x2 <= x1 + 3 or y2 <= y1 + 3:
                continue

            local_mask = mask[y1:y2, x1:x2]
            dist = cv2.distanceTransform(local_mask, cv2.DIST_L2, 3)
            inscribed_r = float(dist.max())
            if inscribed_r < radius * 0.62:
                continue

            if not self._ball_contrast_ok(cx, cy, radius, mask, l_chan, lab_frame, color_name):
                continue

            found.append(make_det(cx, cy, radius, raw_area, raw_circ, solidity))

        for cnt in split_queue:
            if expected_r_px is not None:
                single_area = math.pi * expected_r_px * expected_r_px
                if cv2.contourArea(cnt) > single_area * 6.5:
                    continue
            for cx, cy, r in self._split_touching_blob(cnt, expected_r_px, min_r):
                piece_area = math.pi * r * r
                if piece_area < min_area * 0.8 or not radius_ok(r):
                    continue
                if expected_r_px is not None and not (0.55 * expected_r_px <= r <= 1.6 * expected_r_px):
                    continue
                # The disk must be (almost) entirely inside the mask
                ix1, iy1 = max(0, int(cx - r)), max(0, int(cy - r))
                ix2, iy2 = min(w, int(cx + r) + 1), min(h, int(cy + r) + 1)
                yy, xx = np.ogrid[iy1:iy2, ix1:ix2]
                disk = (xx - cx) ** 2 + (yy - cy) ** 2 <= (r * 0.9) ** 2
                n_disk = int(np.count_nonzero(disk))
                if n_disk < 3:
                    continue
                fill = np.count_nonzero(mask[iy1:iy2, ix1:ix2][disk]) / float(n_disk)
                if fill < 0.88:
                    continue
                if not self._ball_contrast_ok(cx, cy, r, mask, l_chan, lab_frame, color_name, ring_bg_only=True):
                    continue
                found.append(make_det(cx, cy, r, piece_area, 1.0, 1.0))

        for cnt in attached_queue:
            circ = self._ball_attached_to_blob(cnt, mask, l_chan, lab_frame, color_name,
                                               min_r, radius_ok, w, h)
            if circ is not None:
                cx, cy, r = circ
                if all(math.hypot(cx - f["x"], cy - f["y"]) > r for f in found):
                    found.append(make_det(cx, cy, r, math.pi * r * r, 1.0, 1.0))

        found.sort(key=lambda item: item["area"], reverse=True)
        return found

    def _stabilize_detections(self, raw_detections, frame_shape):
        h, w = frame_shape[:2]
        matched_tracks = set()
        updated_tracks = []

        # Globally nearest-first assignment: closest detection/track pairs are
        # matched first, so neighbouring balls don't steal each other's track.
        pairs = []
        for d_idx, det in enumerate(raw_detections):
            gate = max(18.0, det["radius"] * 1.8)
            for t_idx, trk in enumerate(self._tracks):
                if trk["color"] != det["color"]:
                    continue
                dist = math.hypot(det["x"] - trk["x"], det["y"] - trk["y"])
                if dist <= gate:
                    pairs.append((dist, d_idx, t_idx))
        pairs.sort(key=lambda p: p[0])
        det_to_track = {}
        for dist, d_idx, t_idx in pairs:
            if d_idx in det_to_track or t_idx in matched_tracks:
                continue
            det_to_track[d_idx] = t_idx
            matched_tracks.add(t_idx)

        for d_idx, det in enumerate(raw_detections):
            best_idx = det_to_track.get(d_idx)

            if best_idx is not None:
                trk = self._tracks[best_idx]
                # Adaptive smoothing: heavy when still (kills jitter), light
                # when moving (no trailing lag behind a rolling ball)
                move = math.hypot(det["x"] - trk["x"], det["y"] - trk["y"])
                alpha = min(0.9, 0.4 + 0.5 * (move / max(2.0, det["radius"] * 0.5)))
                sx = alpha * det["x"] + (1.0 - alpha) * trk["x"]
                sy = alpha * det["y"] + (1.0 - alpha) * trk["y"]
                sr = 0.3 * det["radius"] + 0.7 * trk["radius"]

                trk.update({
                    "x": sx,
                    "y": sy,
                    "radius": sr,
                    "area": det["area"],
                    "circularity": det["circularity"],
                    "solidity": det["solidity"],
                    "hits": min(10, trk["hits"] + 1),
                    "misses": 0
                })
                updated_tracks.append(trk)
            else:
                updated_tracks.append({
                    "id": self._next_track_id,
                    "color": det["color"],
                    "x": float(det["x"]),
                    "y": float(det["y"]),
                    "radius": float(det["radius"]),
                    "area": det["area"],
                    "circularity": det["circularity"],
                    "solidity": det["solidity"],
                    "hits": 1,
                    "misses": 0
                })
                self._next_track_id += 1

        for idx, trk in enumerate(self._tracks):
            if idx not in matched_tracks:
                trk["misses"] += 1
                if trk["misses"] <= 2:
                    updated_tracks.append(trk)

        self._tracks = updated_tracks

        stable = []
        for trk in self._tracks:
            if trk["hits"] < 2:
                continue
            cx = int(round(trk["x"]))
            cy = int(round(trk["y"]))
            rad = int(round(trk["radius"]))
            stable.append({
                "id": trk["id"],          # same ball keeps the same id frame to frame
                "color": trk["color"],
                "x": cx,
                "y": cy,
                "radius": rad,
                "area": trk["area"],
                "circularity": trk["circularity"],
                "solidity": trk["solidity"],
                "norm_x": round((cx - (w / 2.0)) / (w / 2.0), 3),
                "norm_y": round((cy - (h / 2.0)) / (h / 2.0), 3)
            })

        stable.sort(key=lambda item: item["area"], reverse=True)
        return stable

    ZONE_RECHECK_FRAMES = 2       # camera moving / zones not all found
    ZONE_RECHECK_STATIC = 20      # camera still: confirm the zones now and then
    ZONE_SEARCH_STATIC = 6        # camera still, a zone still missing: look again
    CAMERA_STILL_PX = 1.0         # max view shift (in 160-px-wide pixels)

    def _tiny_gray(self, gray):
        h, w = gray.shape[:2]
        tw = 160
        th = max(8, int(round(h * tw / float(w))))
        small = cv2.resize(gray, (tw, th), interpolation=cv2.INTER_AREA).astype(np.float32)
        if getattr(self, "_hann", None) is None or self._hann.shape != small.shape:
            self._hann = cv2.createHanningWindow((tw, th), cv2.CV_32F)
        return small

    def _set_camera_ref(self, gray):
        self._cam_ref = self._tiny_gray(gray)

    def _camera_static(self, gray):
        """True when the whole view hasn't shifted since the zones were read.
        Phase correlation measures the shift of the picture as a whole, so a
        robot or a hand moving inside the view doesn't count as camera motion."""
        ref = self._cam_ref
        if ref is None:
            return False
        cur = self._tiny_gray(gray)
        if cur.shape != ref.shape:
            self._cam_ref = None
            return False
        (dx, dy), response = cv2.phaseCorrelate(ref, cur, self._hann)
        return response > 0.15 and math.hypot(dx, dy) <= self.CAMERA_STILL_PX
    # Pickup square is neutral grey; floor is blue (LAB b ~117-120)
    PICKUP_MIN_LAB_B = 124
    # Width frames are processed and streamed at (was 480). Higher = sharper
    # video and smaller balls detectable, but more CPU per frame.
    PROCESS_MAX_W = 640

    def set_focus(self, focus):
        """Limit detection + drawing to what the current task step needs.
        None shows everything (manual mode). Thread-safe: applied at the
        start of the next frame."""
        self._pending_focus = (None if focus is None else frozenset(focus),)

    def _apply_focus(self):
        pending, self._pending_focus = self._pending_focus, None
        if pending is None:
            return
        new = pending[0]
        if new == self.focus:
            return
        self.focus = new
        if new is not None:
            # Forget zones that are no longer wanted so they can't reappear
            # (stale) when they are wanted again later
            if "start" not in new:
                self._last_start = None
            if "pickup" not in new:
                self._last_pickup = None
            if "dropoff" not in new:
                self._last_dropoff = None
            self._tracks = []
        self._zones_checked_at = -1000

    def enable_start_zone(self):
        """Look for the START zone again (used once, for the start check)."""
        self.start_zone_enabled = True

    def disable_start_zone(self):
        """Stop looking for the START zone again."""
        self.start_zone_enabled = False

    def _wants(self, name):
        if name == "start" and not self.start_zone_enabled:
            return False
        return self.focus is None or name in self.focus

    def _wanted_ball_colors(self):
        if self.focus is None:
            return ("orange", "white")
        return tuple(c for c in ("orange", "white") if f"balls:{c}" in self.focus)

    @staticmethod
    def _zone_from_quad(quad, extra=None, with_slots=False):
        """Zone dict (same fields as the colour detectors) from an ordered
        tl,tr,br,bl quad - keeps the real, perspective-tilted outline."""
        q = np.asarray(quad, dtype=np.float32).reshape(4, 2)
        x, y, w, h = cv2.boundingRect(np.round(q).astype(np.int32))
        cx, cy = q.mean(axis=0)
        z = dict(extra or {})
        z.update({
            "x": round(float(cx), 1),
            "y": round(float(cy), 1),
            "bbox": [int(x), int(y), int(w), int(h)],
            "poly": np.round(q).astype(int).tolist(),
            "quad": q,
            "area": int(round(abs(cv2.contourArea(q)))),
        })
        if with_slots:
            tl, tr, br, bl = q

            def at(u, v):
                p = (1 - u) * (1 - v) * tl + u * (1 - v) * tr + u * v * br + (1 - u) * v * bl
                return (round(float(p[0]), 1), round(float(p[1]), 1))
            z["slots"] = {1: at(0.30, 0.32), 2: at(0.70, 0.32), 3: at(0.30, 0.68), 4: at(0.70, 0.68)}
        return z

    def _ball_roi(self, w, h):
        """(x1, y1, x2, y2) to search for balls in, or None for the whole
        picture. Only in task mode with the pickup zone known: balls are then
        only accepted in/around it (see the pickup gate). Generous padding so
        a ball on the zone edge and the ring around it are fully inside."""
        if self.focus is None or "pickup" not in self.focus or self._last_pickup is None:
            return None
        q = self._zone_quad(self._last_pickup)
        c = q.mean(axis=0)
        q = c + (q - c) * 1.45
        x1, y1 = q.min(axis=0)
        x2, y2 = q.max(axis=0)
        pad = 0.15 * max(x2 - x1, y2 - y1) + 24
        x1, y1 = int(max(0, x1 - pad)), int(max(0, y1 - pad))
        x2, y2 = int(min(w, x2 + pad)), int(min(h, y2 + pad))
        if x2 - x1 < 32 or y2 - y1 < 32 or (x2 - x1) * (y2 - y1) > 0.7 * w * h:
            return None                       # tiny or most of the picture anyway
        return x1, y1, x2, y2

    @staticmethod
    def _zone_quad(zone):
        if zone.get("quad") is not None:
            return np.asarray(zone["quad"], dtype=np.float32).reshape(4, 2)
        x, y, w, h = zone["bbox"]
        return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=np.float32)

    def _text_zones(self, frame, robot_mask, kinds):
        """Best text-anchored zone per kind (most label letters wins)."""
        if not kinds:
            return {}
        raw_lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)  # no CLAHE: keeps true colours
        last = {"pickup": self._last_pickup, "dropoff": self._last_dropoff, "start": self._last_start}

        def rank(z):
            # Closest to where this zone was last seen wins (zones don't
            # move); then the one with the most label letters
            prev = last.get(z["kind"])
            (zx, zy), _, _ = z["rect"]
            d = 0.0 if prev is None else math.hypot(zx - prev["x"], zy - prev["y"])
            return (d, -z["letters"])

        found = {}
        for z in zone_text.find_text_zones(raw_lab, robot_mask, kinds=tuple(kinds)):
            k = z["kind"]
            if k not in found or rank(z) < rank(found[k]):
                found[k] = z
        out = {}
        for k, z in found.items():
            out[k] = self._zone_from_quad(
                z["quad"],
                {"text_mask": z["text_mask"], "source": "text", "letters": int(z["letters"])},
                with_slots=(k == "dropoff"),
            )
        return out

    def _hold_zones(self, start_zone, pickup, dropoff):
        """Keep the last good zone for a few detection passes when one is missed."""
        if start_zone is not None:
            self._last_start = start_zone
            self._start_miss_count = 0
        elif self._last_start is not None and self._start_miss_count < 8:
            self._start_miss_count += 1
            start_zone = dict(self._last_start, held=self._start_miss_count)
        else:
            self._last_start = None

        if dropoff is not None:
            self._last_dropoff = dropoff
            self._dropoff_miss_count = 0
        elif self._last_dropoff is not None and self._dropoff_miss_count < 8:
            self._dropoff_miss_count += 1
            dropoff = dict(self._last_dropoff, held=self._dropoff_miss_count)
        else:
            self._last_dropoff = None

        if pickup is not None:
            self._last_pickup = pickup
            self._pickup_miss_count = 0
        elif self._last_pickup is not None and self._pickup_miss_count < 10:
            self._pickup_miss_count += 1
            pickup = dict(self._last_pickup, held=self._pickup_miss_count)
        else:
            self._last_pickup = None
        return start_zone, pickup, dropoff

    def _smooth_zone(self, new, old, alpha=0.35):
        """Blend the outline (4 corners) with the previous one to remove jitter
        while the zone hasn't really moved."""
        if new is None or old is None:
            return new
        nq = self._zone_quad(new)
        oq = self._zone_quad(old)
        ob = old["bbox"]
        size = float(max(ob[2], ob[3], 1))
        shift = float(np.linalg.norm(nq.mean(axis=0) - oq.mean(axis=0)))
        corner_change = float(np.mean(np.linalg.norm(nq - oq, axis=1)))
        if shift > 0.2 * size or corner_change > 0.3 * size:
            return new  # genuinely moved (or camera moved): take it as is
        q = alpha * nq + (1.0 - alpha) * oq
        extra = {k: v for k, v in new.items()
                 if k not in ("x", "y", "bbox", "poly", "quad", "area", "slots", "_bbox_f")}
        return self._zone_from_quad(q, extra, with_slots=("slots" in new))

    def process_with_detections(self, frame):
        orig_h, orig_w = frame.shape[:2]
        full_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        max_w = self.PROCESS_MAX_W
        if orig_w > max_w:
            scale = float(max_w) / float(orig_w)
            frame = cv2.resize(
                frame,
                (max_w, int(round(orig_h * scale))),
                interpolation=cv2.INTER_AREA
            )
        else:
            scale = 1.0
        h, w = frame.shape[:2]

        res_scale = max(0.08, float(w * h) / (640.0 * 480.0))

        roi_y_top = int(h * max(0.0, min(0.75, float(self.settings.get("roi_top", 0.0)))))
        roi_y_bot = int(h * (1.0 - max(0.0, min(0.45, float(self.settings.get("roi_bottom", 0.0))))))
        if self.focus is not None:
            # Task mode limits balls to the pickup zone instead; a fixed
            # top/bottom cut-off would hide balls with a hand-held camera
            roi_y_top, roi_y_bot = 0, h

        blur_k = int(self.settings["blur"])
        if blur_k % 2 == 0:
            blur_k += 1
        blur_k = max(1, min(9, blur_k))

        self._frame_idx += 1
        self._apply_focus()
        colors = self._wanted_ball_colors()

        # Ball colour work (white balance, CLAHE, blur, HSV/LAB, masks) is
        # the heaviest part of a frame: only done while balls are wanted.
        # While looking for a zone or the robot nothing of it runs.
        # Task mode with a known pickup zone: balls are only accepted in and
        # around it, so the colour work is done on that part of the picture
        # only (often a quarter of it or less).
        crop = self._ball_roi(w, h) if colors else None
        if colors:
            balanced = self._white_balance(frame)    # gains measured on the whole view
            if crop is not None:
                cx1, cy1, cx2, cy2 = crop
                balanced = balanced[cy1:cy2, cx1:cx2]
            blurred, hsv, lab_c = self._prepare_color_spaces(balanced, blur_k)
            if crop is None:
                lab = lab_c
            else:
                # Full-size LAB for the ball checks (they work in frame coords);
                # outside the crop nothing is ever looked at
                lab = np.zeros((h, w, 3), np.uint8)
                lab[cy1:cy2, cx1:cx2] = lab_c
            l_chan = lab[:, :, 0]
        else:
            blurred = hsv = lab = lab_c = l_chan = None

        if self.settings.get("camera_mode") == "phone":
            robot = None          # camera rides on the robot: it never sees its own marker
        else:
            robot = self._detect_aruco_robot(full_gray, scale_to_proc=scale)
        robot_mask = self._robot_body_mask(robot, frame.shape)
        if robot is not None:
            gx, gy = self.robot_to_image(
                robot, self.robot_geometry["grasp_forward"], self.robot_geometry["grasp_side"]
            )
            robot["grasp_x"] = round(gx, 1)
            robot["grasp_y"] = round(gy, 1)
            # Expected ball size: use the marker's LONGEST side. marker_px is
            # its front-to-back length, which a tilted camera squashes (seen:
            # 70 px vs 95 px across), making real balls look "too big".
            q = np.asarray(robot["corners"], np.float32)
            side = max(float(np.linalg.norm(q[i] - q[(i + 1) % 4])) for i in range(4))
            self._last_marker_px = max(float(robot["marker_px"]), side)
            self._marker_px_age = 0
        elif self._last_marker_px is not None:
            self._marker_px_age += 1
            if self._marker_px_age > 45:
                self._last_marker_px = None

        if colors and crop is not None:
            cx1, cy1, cx2, cy2 = crop
            om, wm = self._build_ball_masks(
                blurred, hsv, lab_c, 0, cy2 - cy1, colors, offset=(cx1, cy1), full_shape=(h, w)
            )
            orange_mask = np.zeros((h, w), np.uint8)
            white_mask = np.zeros((h, w), np.uint8)
            orange_mask[cy1:cy2, cx1:cx2] = om
            white_mask[cy1:cy2, cx1:cx2] = wm
        elif colors:
            orange_mask, white_mask = self._build_ball_masks(
                blurred, hsv, lab, roi_y_top, roi_y_bot, colors
            )
        else:
            orange_mask = np.zeros((h, w), np.uint8)
            white_mask = np.zeros((h, w), np.uint8)
        # In phone-camera mode the ArUco marker/body outline is not visible.
        # Use the calibrated fixed idle-arm polygon as an additional
        # occluder, while retaining the existing robot-body mask in birdseye.
        occlusion_mask = robot_mask
        if self.settings.get("camera_mode") == "phone":
            arm_mask = self._phone_arm_mask(frame.shape)
            if arm_mask is not None:
                if occlusion_mask is None:
                    occlusion_mask = arm_mask
                else:
                    occlusion_mask = cv2.bitwise_or(occlusion_mask, arm_mask)

        if occlusion_mask is not None:
            cv2.subtract(orange_mask, occlusion_mask, dst=orange_mask)
            cv2.subtract(white_mask, occlusion_mask, dst=white_mask)
            # Slightly grown copy: a ball touching the chassis or fixed arm
            # is cut along this edge, not along the ball's own outline.
            self._robot_edge = cv2.dilate(occlusion_mask, self._k_ell3, iterations=1)
        else:
            self._robot_edge = None

        want_start = self._wants("start")
        want_pickup = self._wants("pickup")
        want_dropoff = self._wants("dropoff")
        wanted_kinds = [k for k, on in (("pickup", want_pickup), ("dropoff", want_dropoff),
                                        ("start", want_start)) if on]

        # Zones are fixed on the mat: once all wanted ones are locked,
        # re-check them only every ZONE_RECHECK_FRAMES frames.
        zones_locked = (
            (not want_start or self._last_start is not None)
            and (not want_pickup or self._last_pickup is not None)
            and (not want_dropoff or self._last_dropoff is not None)
        )
        # A camera that hasn't moved can't have moved the zones: then the
        # labels are only re-read now and then (saves CPU, and a label the
        # robot drives over doesn't make its zone flicker)
        any_known = any(z is not None for k, z in (("start", self._last_start),
                                                   ("pickup", self._last_pickup),
                                                   ("dropoff", self._last_dropoff))
                        if k in wanted_kinds)
        static = any_known and self._camera_static(full_gray)
        if static and zones_locked:
            recheck = self.ZONE_RECHECK_STATIC      # all found, nothing moved
        elif static:
            recheck = self.ZONE_SEARCH_STATIC       # look for the missing one
        else:
            recheck = self.ZONE_RECHECK_FRAMES
        run_zones = bool(wanted_kinds) and (
            (self._frame_idx - self._zones_checked_at) >= recheck
        )

        if run_zones:
            self._zones_checked_at = self._frame_idx

            # 1) Text first: the white printed label is found, then the
            #    square around it is outlined (robust to lighting).
            text_found = self._text_zones(frame, robot_mask, wanted_kinds)

            # 2) A zone is only accepted when its printed label was found:
            #    colour alone outlined too many things that aren't zones.
            start_zone = text_found.get("start")
            pickup = text_found.get("pickup")
            dropoff = text_found.get("dropoff")
            for kind, z in (("start", start_zone), ("pickup", pickup), ("dropoff", dropoff)):
                self._note_text_zone(kind, z)

            # 3) No label read for a zone: place it from the arena outline
            #    and the known mat layout (see _update_layout). A label
            #    read now or a moment ago still wins over the estimate.
            layout = self.latest_layout
            if layout is not None:
                def from_layout(kind, found, last, misses):
                    if found is not None:
                        return found
                    if last is not None and last.get("source") == "text" and misses < 3:
                        return None           # let _hold_zones keep the read label a little longer
                    return layout.get(kind)
                start_zone = from_layout("start", start_zone, self._last_start, self._start_miss_count)
                pickup = from_layout("pickup", pickup, self._last_pickup, self._pickup_miss_count)
                dropoff = from_layout("dropoff", dropoff, self._last_dropoff, self._dropoff_miss_count)

            # Average out frame-to-frame jitter of a zone that hasn't moved
            start_zone = self._smooth_zone(start_zone, self._last_start)
            pickup = self._smooth_zone(pickup, self._last_pickup)
            dropoff = self._smooth_zone(dropoff, self._last_dropoff)
            # Reference view for the "camera hasn't moved" test: taken when
            # a wanted zone was really read in this pass
            if any(z is not None for k, z in (("start", start_zone), ("pickup", pickup),
                                              ("dropoff", dropoff)) if k in wanted_kinds):
                self._set_camera_ref(full_gray)
            zones = self._hold_zones(start_zone, pickup, dropoff)
        elif wanted_kinds:
            zones = (self._last_start, self._last_pickup, self._last_dropoff)
        else:
            zones = (None, None, None)
        start_zone, pickup, dropoff = zones
        # Not wanted -> not shown, and not remembered either
        if not want_start:
            start_zone = None
            self._last_start = None
        if not want_pickup:
            pickup = None
            self._last_pickup = None
        if not want_dropoff:
            dropoff = None
            self._last_dropoff = None

        self.latest_start_zone = start_zone
        self.latest_pickup = pickup
        self.latest_dropoff = dropoff

        self.latest_robot = robot
        if self.settings.get("arena_lines") and self.settings.get("camera_mode") != "phone":
            self._update_arena(frame, robot, robot_mask)
        else:
            self.latest_arena = None
            self.latest_layout = None

        for zone in (start_zone, pickup, dropoff):
            if zone is not None and zone.get("text_mask") is not None:
                dilated_text = cv2.dilate(zone["text_mask"], self._k_ell3, iterations=1)
                white_mask = cv2.bitwise_and(white_mask, cv2.bitwise_not(dilated_text))

        for zone in (start_zone, dropoff):
            if zone is not None:
                zgate = np.zeros((h, w), dtype=np.uint8)
                cv2.fillPoly(zgate, [np.round(self._zone_quad(zone)).astype(np.int32)], 255)
                cv2.subtract(orange_mask, zgate, dst=orange_mask)
                cv2.subtract(white_mask, zgate, dst=white_mask)

        # Task focus: only the ball colour(s) needed, and (when asked) only
        # inside the pickup zone - nothing random elsewhere in the picture
        # Pickup-zone limit is applied to ball *centres* (below), not to the
        # mask: clipping the mask cut balls on the zone edge into half-moons
        # that then failed the roundness test.
        pickup_gate = None
        gate_margin = 0.0
        no_balls = False
        if self.focus is not None and colors and "pickup" in self.focus:
            if pickup is not None:
                pq = self._zone_quad(pickup)
                c = pq.mean(axis=0)
                # An estimated (layout) outline can be a few cm off: allow more
                grow = 1.12 if pickup.get("source") == "text" else 1.30
                pickup_gate = (c + (pq - c) * grow).reshape(-1, 1, 2).astype(np.float32)
                bw, bh = pickup["bbox"][2], pickup["bbox"][3]
                gate_margin = 0.06 * max(bw, bh)
            elif "pickup_only" in self.focus:
                no_balls = True

        raw_detections = []
        if "orange" in colors:
            raw_detections += self._find_balls_in_mask(
                orange_mask, l_chan, lab, "orange", frame.shape, res_scale=res_scale)
        if "white" in colors:
            raw_detections += self._find_balls_in_mask(
                white_mask, l_chan, lab, "white", frame.shape, res_scale=res_scale)
        if no_balls:
            raw_detections = []
        elif pickup_gate is not None:
            # A ball lying ON the zone's edge has its centre just outside the
            # outline: accept it when any part of it is over the zone
            raw_detections = [
                d for d in raw_detections
                if cv2.pointPolygonTest(pickup_gate, (float(d["x"]), float(d["y"])), True)
                >= -(float(d.get("radius", 0)) + gate_margin)
            ]

        if self.settings.get("camera_mode") == "phone":
            min_y = float(self.settings.get("phone_ball_min_y", 0.6)) * h
            min_r = {"white": float(self.settings.get("phone_ball_min_radius", 28)),
                     "orange": float(self.settings.get("phone_ball_min_radius_orange", 20))}
            raw_detections = [d for d in raw_detections
                              if d["y"] >= min_y and d.get("radius", 0) >= min_r.get(d["color"], 28)]
            # The robot's own arm is not a ball: drop anything centred on it
            arm = self._phone_arm_mask(frame.shape)
            if arm is not None:
                raw_detections = [d for d in raw_detections
                                  if not arm[min(h - 1, max(0, int(d["y"]))), min(w - 1, max(0, int(d["x"])))]]
            # Balls outside the arena are not looked for
            if self.settings.get("ball_inside_only", True):
                raw_detections = [d for d in raw_detections if self._ball_on_arena(frame, d, arm)]

        detections = self._stabilize_detections(raw_detections, frame.shape)

        if self.settings.get("line_detect", True):
            self._detect_line(frame, detections)
        else:
            self.latest_line = None
        if self.settings.get("arena_detect", True) and self.settings.get("camera_mode") == "phone":
            self._detect_arena_side(frame)
        else:
            self.latest_arena_side = None

        canvas = frame.copy()

        self._draw_overlay(
            canvas, detections, robot, start_zone, pickup, dropoff, roi_y_top, roi_y_bot
        )
        return canvas, detections

    # ---------------- Green guide line ------------------------------------
    LINE_NEAR_ROW = 0.85     # image row (fraction of height) the near offset is read at
    LINE_FAR_ROW = 0.55      # ...and the look-ahead offset

    def _detect_line(self, frame, detections):
        """
        Find the green guide line on the mat and describe where it is
        relative to the camera, for line following / recording:
          offset      -1..1, line position across the picture at the near row
                      (0 = centred, + = line is to the right)
          far_offset  same at the look-ahead row
          angle_deg   line direction vs straight ahead (+ = leans right going away)
        None when no line-shaped green blob is in view.
        """
        h, w = frame.shape[:2]
        lb = self.settings["line"]
        small_w = 320
        k = small_w / float(w) if w > small_w else 1.0
        small = cv2.resize(frame, (int(round(w * k)), int(round(h * k))),
                           interpolation=cv2.INTER_AREA) if k != 1.0 else frame
        sh, sw = small.shape[:2]
        hsv = cv2.cvtColor(cv2.GaussianBlur(small, (5, 5), 0), cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (lb["h_min"], lb["s_min"], lb["v_min"]),
                           (lb["h_max"], lb["s_max"], lb["v_max"]))
        # Balls are round blobs of similar colour: never count them as line
        for d in detections:
            cv2.circle(mask, (int(d["x"] * k), int(d["y"] * k)),
                       int(d["radius"] * k * 1.4) + 2, 0, -1)
        top = int(sh * max(0.0, min(0.75, float(self.settings.get("roi_top", 0.0)))))
        if top:
            mask[:top] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._k_ell2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 9)))
        self._line_mask = mask

        min_area = float(self.settings.get("line_min_area", 120)) * k * k
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best = None
        for c in cnts:
            area = cv2.contourArea(c)
            if area < min_area or len(c) < 5:
                continue
            (cx, cy), (rw, rh), _ = cv2.minAreaRect(c)
            long_side, short_side = max(rw, rh), max(1.0, min(rw, rh))
            if long_side / short_side < 2.5:       # a line is long and thin
                continue
            score = area * min(long_side / short_side, 8.0)
            if best is None or score > best[0]:
                best = (score, c, area)
        if best is None:
            self.latest_line = None
            return
        _, c, area = best
        vx, vy, x0, y0 = [float(v) for v in cv2.fitLine(c, cv2.DIST_L2, 0, 0.01, 0.01).ravel()]
        if abs(vy) < 0.26:                          # lying (nearly) flat across the view: not a guide
            self.latest_line = None
            return
        if vy > 0:                                  # make it point away from the camera (up)
            vx, vy = -vx, -vy

        def x_at(row_frac):
            y = row_frac * sh
            return x0 + vx * (y - y0) / vy

        near, far = x_at(self.LINE_NEAR_ROW), x_at(self.LINE_FAR_ROW)
        half = sw / 2.0
        y_top, y_bot = float(c[:, 0, 1].min()), float(c[:, 0, 1].max())
        self.latest_line = {
            "offset": round(max(-1.5, min(1.5, (near - half) / half)), 3),
            "far_offset": round(max(-1.5, min(1.5, (far - half) / half)), 3),
            "angle_deg": round(math.degrees(math.atan2(vx, -vy)), 1),
            "area_frac": round(area / float(sw * sh), 4),
            "p_top": [round(x_at(y_top / sh) / k), round(y_top / k)],
            "p_bot": [round(x_at(y_bot / sh) / k), round(y_bot / k)],
            "ts": time.time(),
        }

    # ---------------- Which side ahead is arena (phone camera) -------------
    ARENA_BAND = (0.38, 0.72)   # rows looked at: ahead of the robot, above the arm
    MAT_SAMPLES_MAX = 6000
    MAT_RELEARN_EVERY = 1500    # new beside-the-line samples between automatic re-learns

    def _mat_mask(self, hsv):
        mb = self.settings["arena_mat"]
        return cv2.inRange(hsv, (mb["h_min"], mb["s_min"], mb["v_min"]),
                           (mb["h_max"], mb["s_max"], mb["v_max"]))

    def _arena_surface_mask(self, hsv):
        """Everything that is arena surface (inside only): mat, green line and
        the printed zones. Outside floors are never described."""
        m = self._mat_mask(hsv)
        for key in ("line", "pickup", "dropoff", "start_zone"):
            b = self.settings[key]
            m |= cv2.inRange(hsv, (b["h_min"], b["s_min"], b["v_min"]), (b["h_max"], b["s_max"], b["v_max"]))
        return m

    def _ball_on_arena(self, frame, det, arm=None):
        """Is the floor around / below this ball arena surface? Unknown (ring off
        the picture or under the arm) counts as inside."""
        h, w = frame.shape[:2]
        x, y, r = float(det["x"]), float(det["y"]), max(4.0, float(det.get("radius", 10)))
        reach = 1.8 * r + 3
        x1, y1 = max(0, int(x - reach)), max(0, int(y - reach))
        x2, y2 = min(w, int(x + reach) + 1), min(h, int(y + reach) + 1)
        if x2 - x1 < 3 or y2 - y1 < 3:
            return True
        patch = cv2.GaussianBlur(frame[y1:y2, x1:x2], (5, 5), 0)
        surf = self._arena_surface_mask(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV))
        total = inside = 0
        for a in np.linspace(math.radians(20), math.radians(160), 15):    # below the ball
            for k in (1.25, 1.5, 1.8):
                px, py = int(x + k * r * math.cos(a)), int(y + k * r * math.sin(a))
                if not (0 <= px < w and 0 <= py < h):
                    continue
                if arm is not None and arm[py, px]:
                    continue
                total += 1
                inside += surf[py - y1, px - x1] > 0
        if total < 10:
            return True
        return inside / float(total) >= float(self.settings.get("ball_inside_min_frac", 0.08))

    def _detect_arena_side(self, frame):
        """Share of mat (inside) in the left / centre / right thirds of the
        band ahead. The green line counts as inside; white border, floor and
        everything else as outside."""
        h, w = frame.shape[:2]
        k = 160.0 / w if w > 160 else 1.0
        small = cv2.resize(frame, (int(round(w * k)), int(round(h * k))), interpolation=cv2.INTER_AREA)
        sh, sw = small.shape[:2]
        hsv = cv2.cvtColor(cv2.GaussianBlur(small, (3, 3), 0), cv2.COLOR_BGR2HSV)
        lb = self.settings["line"]
        inside = cv2.bitwise_or(self._mat_mask(hsv), cv2.inRange(
            hsv, (lb["h_min"], lb["s_min"], lb["v_min"]), (lb["h_max"], lb["s_max"], lb["v_max"])))
        y1, y2 = int(sh * self.ARENA_BAND[0]), int(sh * self.ARENA_BAND[1])
        band = inside[y1:y2] > 0
        thirds = np.array_split(band, 3, axis=1)
        left, center, right = (round(float(t.mean()), 3) if t.size else 0.0 for t in thirds)
        self.latest_arena_side = {"left": left, "center": center, "right": right, "ts": time.time()}

        # Learn the mat colour only from what is surely inside: right beside the line
        line = self.latest_line
        if line is not None:
            (bx, by), (tx, ty) = line["p_bot"], line["p_top"]
            dx, dy = (tx - bx), (ty - by)
            n = math.hypot(dx, dy)
            if n > 20:
                px, py = -dy / n, dx / n                 # perpendicular (unit)
                pts = []
                for t in np.linspace(0.1, 0.9, 12):
                    cx, cy = bx + dx * t, by + dy * t
                    for side in (-1, 1):
                        for d in (14, 22):
                            x, y = int((cx + side * px * d) * k), int((cy + side * py * d) * k)
                            if 0 <= x < sw and 0 <= y < sh:
                                pts.append(hsv[y, x])
                if pts:
                    self._mat_samples.extend(np.asarray(pts).tolist())
                    del self._mat_samples[:-self.MAT_SAMPLES_MAX]
                    self._mat_new += len(pts)
                    # Keep the mat colour matched to the live camera / light:
                    # re-learn from the inside samples now and then
                    if self._mat_new >= self.MAT_RELEARN_EVERY:
                        self._mat_new = 0
                        rng, why = self.learned_mat_range()
                        if rng is not None:
                            self.settings["arena_mat"] = rng
                            self.arena_mat_learned = (time.time(), why)

    def learned_mat_range(self):
        """HSV range of the mat from samples beside the line, or (None, reason)."""
        if len(self._mat_samples) < 300:
            return None, f"only {len(self._mat_samples)} mat samples - point the camera along the line for a few seconds"
        a = np.asarray(self._mat_samples, np.float32)
        lb = self.settings["line"]
        # Leave out line, white border and glare that slipped into the samples
        keep = ~((a[:, 0] >= lb["h_min"]) & (a[:, 0] <= lb["h_max"]) & (a[:, 1] >= lb["s_min"]))
        keep &= a[:, 1] >= 25
        a = a[keep]
        if len(a) < 200:
            return None, "too few clean mat samples"
        lo = np.percentile(a, 4, axis=0)
        hi = np.percentile(a, 96, axis=0)
        if hi[0] - lo[0] > 45:
            return None, f"mat hue spread {lo[0]:.0f}-{hi[0]:.0f} too wide - is the camera on the mat?"
        rng = {"h_min": int(max(0, lo[0] - 6)), "h_max": int(min(179, hi[0] + 6)),
               "s_min": int(max(0, lo[1] - 15)), "s_max": int(min(255, hi[1] + 20)),
               "v_min": int(max(0, lo[2] - 15)), "v_max": int(min(255, hi[2] + 20))}
        return rng, f"learned from {len(a)} samples beside the line"

    # ---------------- Arena edge (printed tarpaulin, white unprinted border) ----
    ARENA_EVERY = 3          # frames between arena checks
    ARENA_HOLD = 15          # frames to keep the last arena when it isn't found
    ARENA_WORK_W = 320       # width the arena is found at (cheap; edges are big)

    def _detect_arena(self, frame, robot, robot_mask):
        """
        The arena is a printed tarpaulin with a thin white unprinted border.
        Find that border: long, thin white strips (a straight side, a corner,
        or the whole ring). Letters, balls and glare are short or solid and are
        skipped; a robot standing on the border only leaves a gap. The arena is
        the convex shape enclosing the border strips (the tarpaulin is a
        rectangle, so it is convex in the picture).
        Returns (filled mask at ARENA_WORK_W width, scale) or None.
        """
        h0, w0 = frame.shape[:2]
        s = self.ARENA_WORK_W / float(w0)
        small = cv2.resize(frame, (self.ARENA_WORK_W, max(8, int(round(h0 * s)))),
                           interpolation=cv2.INTER_AREA)
        h, w = small.shape[:2]
        lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
        L = lab[:, :, 0]
        a = lab[:, :, 1].astype(np.int16)
        b = lab[:, :, 2].astype(np.int16)
        # "White" is measured against the light in the room, not fixed
        # values: a warm bulb tints the white border yellow-orange and dim
        # light makes it grey. The brightest things in view give the light's
        # colour (the border, labels, white balls), so chroma is taken
        # relative to them, and brightness relative to the scene.
        bright = L >= np.percentile(L, 97)
        a0 = int(np.clip(np.median(a[bright]), 128 - 30, 128 + 30))
        b0 = int(np.clip(np.median(b[bright]), 128 - 30, 128 + 30))
        chroma = np.abs(a - a0) + np.abs(b - b0)
        neutral = chroma <= 24
        sample = L[neutral]
        if sample.size < 200:
            return None
        ref = float(np.percentile(sample, 98))
        if ref < 60 or ref - float(np.median(L)) < 30:
            return None                      # nothing stands out as white: no border in view
        white = (neutral & (L >= max(50.0, 0.72 * ref))).astype(np.uint8) * 255
        if robot_mask is not None:
            rm = cv2.resize(robot_mask, (w, h), interpolation=cv2.INTER_NEAREST)
            white[cv2.dilate(rm, self._k_ell3) > 0] = 0   # the white chassis is not the border
        white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, self._k_ell3)   # bridge dirt/shadow gaps
        # Cut away solid white areas (a wall, paper, glare on the mat): they
        # can touch the border and would then count as part of it. The
        # border is a thin strip, so an opening wider than it keeps only
        # the solid areas, which are then removed.
        kt = max(7, int(round(0.045 * w))) | 1
        solid = cv2.morphologyEx(white, cv2.MORPH_OPEN,
                                 cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kt, kt)))
        white = cv2.subtract(white, cv2.dilate(solid, self._k_ell3, iterations=2))

        num, lbl, stats, _ = cv2.connectedComponentsWithStats(white, connectivity=8)
        min_long = 0.22 * min(w, h)
        keep = []
        for i in range(1, num):
            bw, bh, area = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT], stats[i, cv2.CC_STAT_AREA]
            if max(bw, bh) < min_long or area < 20:
                continue
            pts = cv2.findNonZero((lbl[stats[i, 1]:stats[i, 1] + bh, stats[i, 0]:stats[i, 0] + bw] == i)
                                  .astype(np.uint8))
            (_, _), (rw, rh), _ = cv2.minAreaRect(pts)
            # Thin: a line, an L-shaped corner or the ring covers little of
            # its own rotated box; a glare patch or a white sheet covers most
            if area > 0.35 * max(1.0, rw * rh):
                continue
            keep.append(pts + np.array([[stats[i, 0], stats[i, 1]]], np.int32))
        if len(keep) == 0:
            return None
        hull = cv2.convexHull(np.vstack(keep))
        if cv2.contourArea(hull) < 0.15 * w * h:
            return None                      # a single short strip is not enough to know the arena
        arena = np.zeros((h, w), np.uint8)
        cv2.fillPoly(arena, [hull.reshape(-1, 2)], 255)
        return arena, s, hull.reshape(-1, 2), small

    def _update_arena(self, frame, robot, robot_mask):
        if self._frame_idx % self.ARENA_EVERY:
            return
        found = self._detect_arena(frame, robot, robot_mask)
        if found is None:
            self._arena_miss += 1
            if self._arena_miss > self.ARENA_HOLD:
                self.latest_arena = None
            self._layout_missed()
            return
        arena, s, hull, small = found
        self._arena_miss = 0
        self._update_layout(hull, small, s, robot_mask)
        # Distance to the edge. The picture's own border is NOT an edge (the
        # camera just doesn't see further), so pad with "inside" first.
        padded = cv2.copyMakeBorder(arena, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=255)
        dist = cv2.distanceTransform(padded, cv2.DIST_L2, 3)[1:-1, 1:-1]
        cnts, _ = cv2.findContours(arena, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        outline = None
        if cnts:
            c = max(cnts, key=cv2.contourArea)
            outline = (cv2.approxPolyDP(c, 1.5, True).reshape(-1, 2) / s).astype(np.int32)
        self.latest_arena = {
            "dist": dist,          # px at work scale; 0 outside the printed area
            "scale": s,            # work px per processing px
            "outline": outline,    # processing px
            "ts": time.time(),
        }

    # ---------------- Zones from the arena outline + known mat layout ----------
    # The mat is ARENA_W_CM x ARENA_H_CM with the zones at fixed places
    # (ZONE_CM). Once the four sides of the white border are known, a
    # perspective transform puts every zone in the picture - even when its
    # label is unreadable (glare, steep angle, robot or hand over it).
    LAYOUT_HOLD = 20        # arena checks to keep the layout when the outline is lost
    LAYOUT_MIN_SCORE = 0.10 # colour evidence needed to trust which way round the mat is

    @staticmethod
    def _fit_arena_quad(hull, w, h):
        """Four corners (clockwise in the picture) of the arena from its
        convex outline. Sides lying on the picture's edge are the camera's
        limit, not the arena's, so they are dropped and the four real sides
        are extended: a corner outside the picture is still found."""
        hull = hull.astype(np.float32)
        peri = cv2.arcLength(hull.reshape(-1, 1, 2), True)
        poly = cv2.approxPolyDP(hull.reshape(-1, 1, 2), 0.012 * peri, True).reshape(-1, 2)
        if len(poly) < 4:
            return None
        if cv2.contourArea(poly) < 0:           # make the order clockwise on screen (y down)
            poly = poly[::-1]

        def on_border(p, q):
            m = 3.0
            return ((p[0] <= m and q[0] <= m) or (p[0] >= w - 1 - m and q[0] >= w - 1 - m)
                    or (p[1] <= m and q[1] <= m) or (p[1] >= h - 1 - m and q[1] >= h - 1 - m))

        n = len(poly)
        edges = []   # (start, end) of real sides, in outline order
        for i in range(n):
            p, q = poly[i], poly[(i + 1) % n]
            if on_border(p, q) or np.linalg.norm(q - p) < 4:
                continue
            edges.append([p.copy(), q.copy()])
        # Join neighbouring pieces of the same side (a gap where the robot
        # stands on the border, a slightly bent tarpaulin edge)
        merged = True
        while merged and len(edges) > 4:
            merged = False
            for i in range(len(edges)):
                a, b = edges[i], edges[(i + 1) % len(edges)]
                da, db = a[1] - a[0], b[1] - b[0]
                cosang = float(np.dot(da, db) / (np.linalg.norm(da) * np.linalg.norm(db) + 1e-6))
                if cosang > 0.985:              # within ~10 deg
                    edges[i] = [a[0], b[1]]
                    del edges[(i + 1) % len(edges)]
                    merged = True
                    break
        if len(edges) < 4:
            return None
        if len(edges) > 4:
            order = sorted(range(len(edges)), key=lambda i: -np.linalg.norm(edges[i][1] - edges[i][0]))
            keep = sorted(order[:4])
            edges = [edges[i] for i in keep]

        def intersect(e1, e2):
            p, r = e1[0], e1[1] - e1[0]
            q, t = e2[0], e2[1] - e2[0]
            den = r[0] * t[1] - r[1] * t[0]
            if abs(den) < 1e-6:
                return None
            u = ((q[0] - p[0]) * t[1] - (q[1] - p[1]) * t[0]) / den
            return p + u * r

        corners = []
        for i in range(4):
            c = intersect(edges[i], edges[(i + 1) % 4])
            if c is None:
                return None
            corners.append(c)
        quad = np.array(corners, np.float32)
        # Sanity: convex, not absurdly far outside the picture, and it must
        # actually contain what was seen of the arena
        if not cv2.isContourConvex(quad.reshape(-1, 1, 2).astype(np.float32)):
            return None
        if (np.any(quad[:, 0] < -0.6 * w) or np.any(quad[:, 0] > 1.6 * w)
                or np.any(quad[:, 1] < -0.6 * h) or np.any(quad[:, 1] > 1.6 * h)):
            return None
        q_area = abs(cv2.contourArea(quad))
        h_area = abs(cv2.contourArea(hull))
        if q_area < h_area * 0.95 or h_area < 0.55 * q_area:
            return None
        return quad

    @staticmethod
    def _cm_rect(x1, y1, x2, y2):
        return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float32)

    def _project_zones(self, quad, shift):
        """Zone quads (picture px) for one way of laying the mat on quad."""
        # Mat corners in the order that is clockwise on screen when seen
        # from above (checked against a straight-down view of the mat)
        mat = np.array([[0, 0], [ARENA_W_CM, 0], [ARENA_W_CM, ARENA_H_CM], [0, ARENA_H_CM]], np.float32)
        img = np.roll(quad, -shift, axis=0).astype(np.float32)
        H = cv2.getPerspectiveTransform(mat, img)
        out = {}
        for kind, rect in ZONE_CM.items():
            pts = cv2.perspectiveTransform(self._cm_rect(*rect).reshape(-1, 1, 2), H).reshape(4, 2)
            out[kind] = zone_text._order_quad(pts)
        return out, H

    def _layout_score(self, zones, hsv, robot_small, quad, shift):
        """How well one orientation fits what is seen: zone colours (purple
        START, teal DROP-OFF, dark PICKUP), zones whose label was read, and
        the long side of the mat on the long side of the outline."""
        hh, ww = hsv.shape[:2]
        score = 0.0
        for kind, key, weight in (("start", "start_zone", 1.0), ("dropoff", "dropoff", 1.0),
                                  ("pickup", "pickup", 0.4)):
            rng = self.settings.get(key)
            if rng is None:
                continue
            m = np.zeros((hh, ww), np.uint8)
            cv2.fillPoly(m, [np.round(zones[kind]).astype(np.int32)], 255)
            if robot_small is not None:
                m[robot_small > 0] = 0
            n = cv2.countNonZero(m)
            if n < 12:
                continue                      # out of view or hidden: no evidence either way
            hit = cv2.inRange(hsv, np.array([rng["h_min"], rng["s_min"], rng["v_min"]], np.uint8),
                              np.array([rng["h_max"], rng["s_max"], rng["v_max"]], np.uint8))
            score += weight * cv2.countNonZero(cv2.bitwise_and(hit, m)) / float(n)
        # A label that was read is the strongest evidence
        for kind, (tx, ty, size, seen_at) in self._text_seen.items():
            if self._frame_idx - seen_at > 300:
                continue                      # old: the camera may have moved since
            c = zones[kind].mean(axis=0)
            d = math.hypot(c[0] - tx, c[1] - ty)
            score += 1.5 if d < 0.8 * size else -0.5
        # Mat's long side (120 cm) on the outline's longer pair of sides
        sides = [np.linalg.norm(quad[(i + 1) % 4] - quad[i]) for i in range(4)]
        long_first = (sides[0] + sides[2]) >= (sides[1] + sides[3])
        if long_first == (shift % 2 == 0):
            score += 0.15
        if shift == self._layout_shift:
            score += 0.2                      # don't flip without good reason
        return score

    def _layout_missed(self):
        self._layout_miss += 1
        if self._layout_miss > self.LAYOUT_HOLD:
            self.latest_layout = None

    def _update_layout(self, hull, small, s, robot_mask):
        hh, ww = small.shape[:2]
        quad = self._fit_arena_quad(hull, ww, hh)
        if quad is None:
            self._layout_missed()
            return
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        robot_small = None
        if robot_mask is not None:
            robot_small = cv2.dilate(cv2.resize(robot_mask, (ww, hh), interpolation=cv2.INTER_NEAREST),
                                     self._k_ell3)
        best = None
        for shift in range(4):
            zones, _ = self._project_zones(quad, shift)
            sc = self._layout_score(zones, hsv, robot_small, quad, shift)
            if best is None or sc > best[0]:
                best = (sc, shift, zones)
        sc, shift, zones = best
        if sc < self.LAYOUT_MIN_SCORE + (0.35 if self._layout_shift is None else 0.2):
            self._layout_missed()             # can't tell which way round the mat lies
            return
        self._layout_shift = shift
        self._layout_miss = 0
        inv = 1.0 / s
        layout = {}
        for kind, q in zones.items():
            prev = (self.latest_layout or {}).get(kind)
            z = self._zone_from_quad(q * inv, {"source": "layout"}, with_slots=(kind == "dropoff"))
            layout[kind] = self._smooth_zone(z, prev, alpha=0.3)
        layout["arena_quad"] = (quad * inv).tolist()
        self.latest_layout = layout

    def _note_text_zone(self, kind, zone):
        """Remember where a zone's label was read (arena work scale), so the
        layout is turned the way the labels say."""
        if zone is None or zone.get("source") != "text" or zone.get("held"):
            return
        s = self.ARENA_WORK_W / float(self.PROCESS_MAX_W)
        if self.latest_arena is not None:
            s = self.latest_arena["scale"]
        _, _, bw, bh = zone["bbox"]
        self._text_seen[kind] = (zone["x"] * s, zone["y"] * s, max(bw, bh) * s, self._frame_idx)

    def arena_edge_distance(self, x, y):
        """Distance (processing px) from (x, y) to the arena's white border,
        0 when outside, None when unknown (no arena / point out of view)."""
        arena = self.latest_arena
        if arena is None:
            return None
        s = arena["scale"]
        dist = arena["dist"]
        xi, yi = int(round(x * s)), int(round(y * s))
        hh, ww = dist.shape[:2]
        if not (0 <= xi < ww and 0 <= yi < hh):
            # Out of the picture. If the picture's edge right there is
            # already outside the arena, the point is too (the arena is
            # convex); otherwise the camera just doesn't see that far.
            cx, cy = min(max(xi, 0), ww - 1), min(max(yi, 0), hh - 1)
            return 0.0 if dist[cy, cx] <= 0 else None
        return float(dist[yi, xi]) / s

    def _draw_overlay(
        self, canvas, detections, robot, start_zone, pickup, dropoff, roi_y_top, roi_y_bot
    ):
        h, w = canvas.shape[:2]

        arena = self.latest_arena
        if arena is not None and arena.get("outline") is not None and len(arena["outline"]) >= 3:
            cv2.polylines(canvas, [arena["outline"].reshape(-1, 1, 2)], True, (0, 215, 255), 1, cv2.LINE_AA)
            ax, ay = arena["outline"].min(axis=0)
            cv2.putText(canvas, "ARENA", (int(ax) + 4, int(ay) + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 215, 255), 1, cv2.LINE_AA)

        side = self.latest_arena_side
        if side is not None:
            y1, y2 = int(h * self.ARENA_BAND[0]), int(h * self.ARENA_BAND[1])
            thr = float(self.settings.get("arena_in_frac", 0.05))
            n_in = sum(1 for key in ("left", "center", "right") if side[key] >= thr)
            cv2.putText(canvas, "FORWARD OK" if n_in >= 2 else "NO FORWARD (<2 green)",
                        (6, max(14, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (0, 200, 0) if n_in >= 2 else (0, 0, 255), 1, cv2.LINE_AA)
            for i, key in enumerate(("left", "center", "right")):
                x1, x2 = int(w * i / 3), int(w * (i + 1) / 3)
                ok = side[key] >= thr
                col = (0, 200, 0) if ok else (0, 0, 255)
                cv2.rectangle(canvas, (x1 + 2, y1), (x2 - 2, y2), col, 1)
                cv2.putText(canvas, f"{'IN' if ok else 'OUT'} {side[key]:.2f}", (x1 + 6, y1 + 14),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)

        line = self.latest_line
        if line is not None:
            p1, p2 = tuple(line["p_bot"]), tuple(line["p_top"])
            cv2.line(canvas, p1, p2, (255, 0, 255), 2, cv2.LINE_AA)
            cv2.putText(canvas, f"LINE {line['offset']:+.2f} {line['angle_deg']:+.0f}deg",
                        (max(4, min(p2[0], w - 150)), max(14, p2[1] - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 255), 1, cv2.LINE_AA)

        if roi_y_top > 0:
            cv2.line(canvas, (0, roi_y_top), (w, roi_y_top), (90, 90, 90), 1)
        if roi_y_bot < h:
            cv2.line(canvas, (0, roi_y_bot), (w, roi_y_bot), (90, 90, 90), 1)

        if start_zone is not None:
            s_poly = np.array(start_zone["poly"], dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(canvas, [s_poly], True, (200, 120, 255), 2)
            sx, sy, _, _ = start_zone["bbox"]
            cv2.putText(
                canvas, "START", (sx, max(14, sy - 4)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 120, 255), 1, cv2.LINE_AA
            )

        if pickup is not None:
            p_poly = np.array(pickup["poly"], dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(canvas, [p_poly], True, (220, 90, 220), 2)
            px, py, _, _ = pickup["bbox"]
            cv2.putText(
                canvas, "PICKUP" + (" (est)" if pickup.get("source") == "layout" else ""), (px, max(14, py - 4)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 90, 220), 1, cv2.LINE_AA
            )

        if dropoff is not None:
            d_poly = np.array(dropoff["poly"], dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(canvas, [d_poly], True, (200, 200, 40), 2)
            dx, dy, _, _ = dropoff["bbox"]
            cv2.putText(
                canvas, "DROP-OFF" + (" (est)" if dropoff.get("source") == "layout" else ""), (dx, max(14, dy - 4)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 40), 1, cv2.LINE_AA
            )
            for s_idx, (slx, sly) in dropoff["slots"].items():
                cv2.circle(canvas, (int(slx), int(sly)), 3, (200, 200, 40), -1)

        if robot is not None and robot.get("body_poly"):
            body = np.array(robot["body_poly"], dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(canvas, [body], True, (0, 160, 80), 1)
        if robot is not None and "grasp_x" in robot:
            gx, gy = int(robot["grasp_x"]), int(robot["grasp_y"])
            cv2.drawMarker(canvas, (gx, gy), (0, 255, 255), cv2.MARKER_CROSS, 14, 2)
        if robot is not None:
            pts = np.array(robot["corners"], dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(canvas, [pts], True, (0, 255, 120), 2)
            rx, ry = int(robot["x"]), int(robot["y"])
            fx, fy = int(robot["front_x"]), int(robot["front_y"])
            cv2.arrowedLine(canvas, (rx, ry), (fx, fy), (0, 255, 120), 2, tipLength=0.35)
            cv2.putText(
                canvas,
                f"BOT #{robot['id']} {int(robot['heading_deg'])}deg",
                (max(4, rx - 24), max(14, ry - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (0, 255, 120),
                1,
                cv2.LINE_AA
            )

        for idx, det in enumerate(detections):
            is_orange = det["color"] == "orange"
            bgr = (0, 140, 255) if is_orange else (255, 235, 190)
            x, y, r = det["x"], det["y"], det["radius"]

            cv2.circle(canvas, (x, y), r, bgr, 2)
            cv2.circle(canvas, (x, y), 3, (0, 255, 0) if idx == 0 else bgr, -1)

            cv2.putText(
                canvas,
                det["color"].upper(),
                (max(4, x - r), max(14, y - r - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                bgr,
                1,
                cv2.LINE_AA
            )