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
    "start": (4.0, 46.0, 34.0, 76.0),     # 30 cm x 30 cm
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
    "aruco_id": 0
}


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

    def update_settings(self, new_settings):
        merged = deepcopy(DEFAULT_SETTINGS)
        for color in ("orange", "white", "dropoff", "pickup", "start_zone"):
            if isinstance(new_settings.get(color), dict):
                merged[color].update(new_settings[color])
        for key in (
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
        hit[np.unique(lbl[seed > 0])] = 255
        hit[0] = 0
        return hit[lbl]

    def _build_ball_masks(self, bgr_frame, hsv_frame, lab_frame, roi_y_top, roi_y_bot):
        b_ch, g_ch, r_ch = cv2.split(bgr_frame)

        ob = self.settings["orange"]
        hsv_orange = cv2.inRange(
            hsv_frame,
            np.array([ob["h_min"], ob["s_min"], ob["v_min"]], dtype=np.uint8),
            np.array([ob["h_max"], ob["s_max"], ob["v_max"]], dtype=np.uint8)
        )
        lab_orange = cv2.inRange(
            lab_frame,
            np.array([70, 138, 142], dtype=np.uint8),
            np.array([255, 255, 255], dtype=np.uint8)
        )
        # Saturating uint8 subtraction: negative differences clamp to 0, so
        # "r - g >= 15" etc. can be evaluated without int16 copies.
        rgb_orange = cv2.bitwise_and(
            cv2.compare(cv2.subtract(r_ch, g_ch), 15, cv2.CMP_GE),
            cv2.compare(cv2.subtract(g_ch, b_ch), 11, cv2.CMP_GE)
        )

        orange_mask = cv2.bitwise_and(cv2.bitwise_or(hsv_orange, lab_orange), rgb_orange)

        # Loose orange: shadow side / dim light / highlight edge of the ball
        orange_loose = cv2.bitwise_and(
            cv2.inRange(hsv_frame, np.array([0, 60, 40], np.uint8), np.array([30, 255, 255], np.uint8)),
            cv2.compare(cv2.subtract(r_ch, b_ch), 35, cv2.CMP_GE)
        )
        orange_mask = self._grow_from_seeds(orange_mask, orange_loose)

        wb = self.settings["white"]
        # White brightness limits follow the scene's white level, so the
        # same setting works in bright and dim light (see _white_level)
        k = self._white_level(hsv_frame)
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

        if roi_y_top > 0:
            orange_mask[:roi_y_top, :] = 0
            white_mask[:roi_y_top, :] = 0
        if roi_y_bot < orange_mask.shape[0]:
            orange_mask[roi_y_bot:, :] = 0
            white_mask[roi_y_bot:, :] = 0

        for mask in (orange_mask, white_mask):
            cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._k_ell2, dst=mask, iterations=1)
            cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._k_ell3, dst=mask, iterations=1)

        # Orange: fill holes (a white highlight punches a hole in the ball)
        contours, _ = cv2.findContours(orange_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(orange_mask, contours, -1, 255, thickness=cv2.FILLED)
        self._fill_white_holes(white_mask)

        return orange_mask, white_mask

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
        local_max = cv2.dilate(dist, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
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
            r_lo, r_hi = 0.45, 1.90   # perspective: far/near side of the view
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

    def disable_start_zone(self):
        """Stop looking for the START zone (stays off until restart)."""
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
        found = {}
        for z in zone_text.find_text_zones(raw_lab, robot_mask, kinds=tuple(kinds)):
            k = z["kind"]
            if k not in found or z["letters"] > found[k]["letters"]:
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

        blurred, hsv, lab = self._prepare_color_spaces(self._white_balance(frame), blur_k)
        l_chan = lab[:, :, 0]

        self._frame_idx += 1
        self._apply_focus()

        robot = self._detect_aruco_robot(full_gray, scale_to_proc=scale)
        robot_mask = self._robot_body_mask(robot, frame.shape)
        if robot is not None:
            gx, gy = self.robot_to_image(
                robot, self.robot_geometry["grasp_forward"], self.robot_geometry["grasp_side"]
            )
            robot["grasp_x"] = round(gx, 1)
            robot["grasp_y"] = round(gy, 1)
            self._last_marker_px = float(robot["marker_px"])
            self._marker_px_age = 0
        elif self._last_marker_px is not None:
            self._marker_px_age += 1
            if self._marker_px_age > 45:
                self._last_marker_px = None

        orange_mask, white_mask = self._build_ball_masks(
            blurred, hsv, lab, roi_y_top, roi_y_bot
        )
        if robot_mask is not None:
            cv2.subtract(orange_mask, robot_mask, dst=orange_mask)
            cv2.subtract(white_mask, robot_mask, dst=white_mask)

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
        colors = self._wanted_ball_colors()
        if "orange" not in colors:
            orange_mask[:] = 0
        if "white" not in colors:
            white_mask[:] = 0
        # Pickup-zone limit is applied to ball *centres* (below), not to the
        # mask: clipping the mask cut balls on the zone edge into half-moons
        # that then failed the roundness test.
        pickup_gate = None
        no_balls = False
        if self.focus is not None and colors and "pickup" in self.focus:
            if pickup is not None:
                pq = self._zone_quad(pickup)
                c = pq.mean(axis=0)
                pickup_gate = (c + (pq - c) * 1.12).reshape(-1, 1, 2).astype(np.float32)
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
            raw_detections = [
                d for d in raw_detections
                if cv2.pointPolygonTest(pickup_gate, (float(d["x"]), float(d["y"])), False) >= 0
            ]

        detections = self._stabilize_detections(raw_detections, frame.shape)

        view = self.settings.get("view", "annotated")
        if view == "orange":
            canvas = cv2.bitwise_and(frame, frame, mask=orange_mask)
        elif view == "white":
            canvas = cv2.bitwise_and(frame, frame, mask=white_mask)
        elif view == "masks":
            combined = cv2.bitwise_or(orange_mask, white_mask)
            canvas = cv2.cvtColor(combined, cv2.COLOR_GRAY2BGR)
        else:
            canvas = frame.copy()

        self._draw_overlay(
            canvas, detections, robot, start_zone, pickup, dropoff, roi_y_top, roi_y_bot
        )
        return canvas, detections

    def _draw_overlay(
        self, canvas, detections, robot, start_zone, pickup, dropoff, roi_y_top, roi_y_bot
    ):
        h, w = canvas.shape[:2]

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
                canvas, "PICKUP", (px, max(14, py - 4)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 90, 220), 1, cv2.LINE_AA
            )

        if dropoff is not None:
            d_poly = np.array(dropoff["poly"], dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(canvas, [d_poly], True, (200, 200, 40), 2)
            dx, dy, _, _ = dropoff["bbox"]
            cv2.putText(
                canvas, "DROP-OFF", (dx, max(14, dy - 4)),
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