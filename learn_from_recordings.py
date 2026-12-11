"""
Learn auto-mode settings from recorded demonstrations.

Record runs in the Semi panel (TEACH AUTO MODE -> RECORD, mark every grab as
worked/missed, STOP & SAVE). Then, on the Pi:

    .venv/bin/python learn_from_recordings.py            # report only
    .venv/bin/python learn_from_recordings.py --apply    # also write learned_settings.json

app.py loads learned_settings.json at start-up (restart it after --apply).
Delete that file to go back to the built-in settings.

What is learned, from YOUR driving:
  - where the ball sits relative to the robot when you grab (camera grasp point)
  - the ultrasonic reading when you grab (suggested READY distance/tolerance)
  - the wheel powers you use far from / near the ball, and for turning
  - the lowest power that actually moved the robot
  - how far off-line you still drive forward instead of turning on the spot
  - where you start slowing down
Only grabs you marked as WORKED are used for the grasp point and distance
(unmarked grabs are used only if a run has no marks at all).
"""
import argparse
import json
import math
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RECORDINGS = ROOT / "recordings"
OUT = ROOT / "learned_settings.json"

MIN_N = 8          # samples needed before a value is trusted


def pct(values, p):
    v = sorted(values)
    if not v:
        return None
    i = (len(v) - 1) * p / 100.0
    lo, hi = math.floor(i), math.ceil(i)
    return v[lo] + (v[hi] - v[lo]) * (i - lo)


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def load_run(path):
    meta, samples, marks, cmds = {}, [], [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            kind = row.get("type")
            if kind == "meta":
                meta = row
            elif kind == "sample":
                samples.append(row)
            elif kind == "mark":
                marks.append(row)
            elif kind == "cmd":
                cmds.append(row)
    return meta, samples, marks, cmds


def find_grabs(samples, marks):
    """Each pickup = the moment the arm macro starts while not holding a ball.
    Returns [(index of the last sample before it, worked: True/False/None)]."""
    grabs = []
    for i in range(1, len(samples)):
        prev, cur = samples[i - 1]["semi"], samples[i]["semi"]
        if cur.get("busy") and not prev.get("busy") and not prev.get("holding"):
            grabs.append(i - 1)
    out = []
    for n, gi in enumerate(grabs):
        t0 = samples[gi]["t"]
        t1 = samples[grabs[n + 1]]["t"] if n + 1 < len(grabs) else float("inf")
        m = next((mk for mk in marks if t0 <= mk["t"] < t1), None)
        out.append((gi, None if m is None else bool(m["grab_ok"])))
    return out


def is_forward(m):
    return m[0] > 0 and m[1] > 0


def is_spin(m):
    return m[0] * m[1] < 0


def moved(a, b):
    """Did the robot move between two samples (camera)?"""
    ra, rb = a.get("robot"), b.get("robot")
    if not ra or not rb:
        return None
    mpx = float(ra["marker_px"]) or 1.0
    dpos = math.hypot(rb["x"] - ra["x"], rb["y"] - ra["y"]) / mpx
    dh = abs(math.atan2(math.sin(rb["heading"] - ra["heading"]), math.cos(rb["heading"] - ra["heading"])))
    return dpos > 0.04 or dh > 0.02


def sample_at(samples, i, dt):
    """Index of the first sample at least dt seconds after samples[i]."""
    t = samples[i]["t"] + dt
    for j in range(i + 1, len(samples)):
        if samples[j]["t"] >= t:
            return j
    return None


def find_presses(cmds, samples):
    """Button presses: a run of the same non-zero M command, ended by M,0,0 /
    STOP / another command. Returns [(kind, seconds, pwm, e_f or None, gap_after)]
    where kind is "fwd" or "spin" and e_f is the ball's distance past the grasp
    point (marker widths) when the press started."""
    seq = []
    for c in cmds:
        cmd = c["cmd"]
        if cmd == "STOP":
            seq.append((c["t"], (0, 0)))
        elif cmd.startswith("M,"):
            try:
                _, l, r = cmd.split(",")
                seq.append((c["t"], (int(l), int(r))))
            except ValueError:
                pass
    presses = []
    i = 0
    while i < len(seq):
        t0, m = seq[i]
        if m == (0, 0):
            i += 1
            continue
        j = i
        while j + 1 < len(seq) and seq[j + 1][1] == m:
            j += 1
        if j + 1 >= len(seq):
            break                                   # never released in the recording
        t_end = seq[j + 1][0]
        kind = "fwd" if is_forward(m) else ("spin" if is_spin(m) else None)
        # next press start (for the pause after this one)
        k = j + 1
        while k < len(seq) and seq[k][1] == (0, 0):
            k += 1
        gap = (seq[k][0] - t_end) if k < len(seq) else None
        e_f = None
        for sm in reversed(samples):
            if sm["t"] <= t0:
                if t0 - sm["t"] <= 0.5 and sm.get("ball"):
                    e_f = sm["ball"]["e_f"]
                if sm["semi"].get("busy") or sm["semi"].get("holding"):
                    kind = None                     # arm busy / carrying: not a ball approach
                break
        if kind:
            presses.append((kind, t_end - t0, (abs(m[0]) + abs(m[1])) / 2.0, e_f, gap))
        i = j + 1
    return presses


def analyse(paths):
    grab_f, grab_s, grab_us = [], [], []
    fwd_by_ef, spin_pwm = [], []
    fwd_bearing = []
    steer_pairs = []                 # (heading error to the ball, your left/right steer)
    move_pwm, stall_pwm = [], []
    n_grabs = {"worked": 0, "missed": 0, "unmarked": 0}
    old_geometry = {}
    presses = []
    old_drive = {}
    profiles = []

    for path in paths:
        meta, samples, marks, cmds = load_run(path)
        if not samples:
            continue
        old_geometry = meta.get("geometry") or old_geometry
        old_drive = meta.get("drive") or old_drive
        # pickup range of the run ("ground"/"rack" are the old names of close/long)
        prof = {"ground": "close", "rack": "long"}.get(meta.get("poses_profile"), meta.get("poses_profile"))
        if prof in ("close", "long"):
            profiles.append(prof)
        presses += find_presses(cmds, samples)
        lag = float(meta.get("camera_lag_s", 1.0))
        any_marks = bool(marks)

        for gi, worked in find_grabs(samples, marks):
            key = "unmarked" if worked is None else ("worked" if worked else "missed")
            n_grabs[key] += 1
            if worked is False or (worked is None and any_marks):
                continue
            # ball position: last time it was seen in the second before the grab
            t_g = samples[gi]["t"]
            for j in range(gi, -1, -1):
                if t_g - samples[j]["t"] > 1.0:
                    break
                b = samples[j].get("ball")
                if b:
                    grab_f.append(b["f"])
                    grab_s.append(b["s"])
                    break
            us = [samples[j]["us_cm"] for j in range(max(0, gi - 4), gi + 1)
                  if samples[j].get("us_cm") is not None and samples[j]["us_cm"] < 400]
            if us:
                grab_us.append(st.median(us))

        for i, sm in enumerate(samples):
            m = sm["motors"]
            if sm["semi"].get("busy") or (m[0] == 0 and m[1] == 0):
                continue
            going_for_ball = not sm["semi"].get("holding")
            b = sm.get("ball")
            if is_forward(m) and going_for_ball and b:
                fwd_by_ef.append((b["e_f"], (m[0] + m[1]) / 2.0))
                fwd_bearing.append(abs(b["bearing"]))
                steer_pairs.append((b["bearing"], (m[0] - m[1]) / 2.0))
            if is_spin(m):
                spin_pwm.append((abs(m[0]) + abs(m[1])) / 2.0)
            # Did this power move the robot? Only judged when the robot was
            # still before it and you then held (about) this power for a camera
            # lag + 0.25 s - otherwise a weak command looks "moving" just
            # because the robot was already rolling.
            j0 = sample_at(samples, i, lag)
            j1 = sample_at(samples, j0, 0.25) if j0 is not None else None
            if j1 is not None and i > 0:
                prev_m = samples[i - 1]["motors"]
                started = prev_m[0] == 0 and prev_m[1] == 0
                held = all(abs(samples[k]["motors"][0] - m[0]) <= 5 and abs(samples[k]["motors"][1] - m[1]) <= 5
                           for k in range(i, j1 + 1))
                if started and held:
                    mv = moved(samples[j0], samples[j1])
                    if mv is not None:
                        (move_pwm if mv else stall_pwm).append(min(abs(m[0]), abs(m[1])))

    return {
        "grab_f": grab_f, "grab_s": grab_s, "grab_us": grab_us,
        "fwd_by_ef": fwd_by_ef, "spin_pwm": spin_pwm, "fwd_bearing": fwd_bearing,
        "steer_pairs": steer_pairs,
        "move_pwm": move_pwm, "stall_pwm": stall_pwm, "n_grabs": n_grabs,
        "old_geometry": old_geometry, "presses": presses, "old_drive": old_drive,
        "profiles": profiles,
    }


def learn_steer(pairs, drive, report):
    """How you steer while driving forward: your left/right steer (half the
    difference of the two wheel powers) against the heading error to the ball.
    Auto mode steers the same way (steer = kp_steer * heading error), so the
    slope of that line is the kp_steer you use. Only applied when the fit is
    clear and the slope has the right sign."""
    if len(pairs) < MIN_N:
        report.append(f"steering: only {len(pairs)} forward samples with the ball in view (need {MIN_N})")
        return
    xs = [x for x, _ in pairs]
    ys = [y for _, y in pairs]
    mx, my = st.mean(xs), st.mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    sxy = sum((x - mx) * (y - my) for x, y in pairs)
    if sxx < 0.05 ** 2 * len(xs) or syy <= 0:
        report.append("steering: the ball was always (almost) straight ahead - no correction to learn")
        return
    slope = sxy / sxx
    r = sxy / math.sqrt(sxx * syy)
    report.append(f"steering: {len(pairs)} forward samples, you steer {slope:.1f} PWM per rad "
                  f"of heading error (fit r={r:.2f})")
    if r < 0.3 or slope <= 0:
        report.append("steering: no clear correction in the recording - kp_steer left unchanged")
        return
    drive["kp_steer"] = round(clamp(slope, 30.0, 160.0), 1)


def learn_taps(a, drive, report):
    """Tap lengths -> auto mode's step/pulse lengths. Auto drives slower than
    your buttons, so a tap is stretched by (your power / auto's power) to move
    about the same distance."""
    od = a["old_drive"] or {}
    slow = float(od.get("slow_within", 3.5))
    fwd_near = [(d, p, g) for k, d, p, e, g in a["presses"] if k == "fwd" and e is not None and e < slow]
    fwd_far = [(d, p, g) for k, d, p, e, g in a["presses"] if k == "fwd" and e is not None and e >= slow]
    spins = [(d, p, g) for k, d, p, e, g in a["presses"] if k == "spin"]
    report.append(f"taps: {len(fwd_near)} forward near the ball, {len(fwd_far)} forward further away, "
                  f"{len(spins)} turns")

    def stretch(rows, auto_pwm):
        return [d * (p / float(auto_pwm)) for d, p, _ in rows]

    if len(fwd_near) >= 5:
        near = stretch(fwd_near, od.get("creep_pwm", 112))
        drive["creep_pulse_min_s"] = round(clamp(pct(near, 25), 0.04, 0.30), 3)
        drive["creep_pulse_max_s"] = round(clamp(pct(near, 75), drive["creep_pulse_min_s"], 0.45), 3)
        gaps = [g for _, _, g in fwd_near if g is not None and g < 5.0]
        if len(gaps) >= 5:
            drive["creep_settle_s"] = round(clamp(st.median(gaps), 0.1, 1.5), 2)
        report.append(f"  near the ball you tap ~{st.median([d for d, _, _ in fwd_near]):.2f} s"
                      + (f", wait ~{st.median(gaps):.2f} s" if len(gaps) >= 5 else ""))
    if len(fwd_far) >= 5:
        far = stretch(fwd_far, od.get("ball_fwd_max", 120))
        drive["ball_step_min_s"] = round(clamp(pct(far, 25), 0.08, 0.6), 3)
        drive["ball_step_max_s"] = round(clamp(pct(far, 75), drive["ball_step_min_s"], 0.9), 3)
        report.append(f"  further away you tap ~{st.median([d for d, _, _ in fwd_far]):.2f} s")
    if len(spins) >= 5:
        sp = stretch(spins, od.get("turn_min", 118))
        drive["turn_pulse_s"] = round(clamp(st.median(sp), 0.05, 0.35), 3)
        report.append(f"  turning you tap ~{st.median([d for d, _, _ in spins]):.2f} s")


def learn(a):
    drive, geometry, report, suggest = {}, {}, [], {}

    n = a["n_grabs"]
    report.append(f"grabs: {n['worked']} worked, {n['missed']} missed, {n['unmarked']} unmarked")

    if len(a["grab_f"]) >= 3:
        geometry["grasp_forward"] = round(st.median(a["grab_f"]), 3)
        geometry["grasp_side"] = round(st.median(a["grab_s"]), 3)
        old = a["old_geometry"]
        report.append(f"grasp point: {geometry['grasp_forward']} ahead, {geometry['grasp_side']} side "
                      f"(was {old.get('grasp_forward')}, {old.get('grasp_side')}; "
                      f"{len(a['grab_f'])} grabs)")
    else:
        report.append("grasp point: not enough good grabs with the ball in view (need 3)")

    if len(a["grab_us"]) >= 3:
        med = st.median(a["grab_us"])
        spread = (pct(a["grab_us"], 75) - pct(a["grab_us"], 25)) / 2.0
        tol = round(clamp(spread + 0.2, 0.3, 1.5), 1)
        suggest["ultrasonic READY distance"] = f"{med:.1f} cm +/- {tol} cm"
        report.append(f"ultrasonic at grab: median {med:.1f} cm, spread +/-{spread:.1f} cm "
                      f"-> set READY to {med:.1f} +/- {tol} cm for that pickup range")

    # Drive buttons (simple view) send ONE speed: then the powers say nothing
    # about how to drive - learn how long you pressed and paused instead.
    powers = [round(p) for _, p in a["fwd_by_ef"]] + [round(p) for p in a["spin_pwm"]]
    fixed_speed = bool(powers) and (max(powers) - min(powers) <= 10)
    if fixed_speed:
        report.append(f"you drove with fixed-speed buttons (always ~{st.median(powers):.0f}): "
                      "speeds are NOT learned, tap lengths are")
        learn_taps(a, drive, report)
    fwd = a["fwd_by_ef"] if not fixed_speed else []
    if len(fwd) >= MIN_N:
        near = [p for e, p in fwd if e < 3.5]
        far = [p for e, p in fwd if e >= 3.5]
        if len(far) >= MIN_N:
            drive["fwd_max"] = int(round(clamp(pct(far, 75), 110, 220)))
            drive["ball_fwd_max"] = int(round(clamp(st.median(far), 110, 200)))
        if len(near) >= MIN_N:
            drive["fwd_min"] = int(round(clamp(pct(near, 25), 100, 200)))
            drive["creep_pwm"] = int(round(clamp(pct(near, 10), 100, 200)))
        # where you slow down: first distance bin whose median power drops
        # below halfway between your far and near powers
        if len(far) >= MIN_N and len(near) >= MIN_N:
            mid = (st.median(far) + st.median(near)) / 2.0
            for lo in [x * 0.5 for x in range(14, 2, -1)]:      # 7.0 ... 1.5 marker widths
                bin_p = [p for e, p in fwd if lo - 0.5 <= e < lo]
                if len(bin_p) >= 3 and st.median(bin_p) <= mid:
                    drive["slow_within"] = lo
                    break
        report.append(f"forward driving: {len(fwd)} samples ({len(far)} far, {len(near)} near)")
    elif not fixed_speed:
        report.append(f"forward driving: only {len(fwd)} samples with the ball in view (need {MIN_N})")

    if len(a["spin_pwm"]) >= MIN_N and not fixed_speed:
        drive["turn_min"] = int(round(clamp(pct(a["spin_pwm"], 20), 100, 200)))
        drive["turn_max"] = int(round(clamp(pct(a["spin_pwm"], 85), drive["turn_min"], 230)))
        drive["ball_turn_max"] = int(round(clamp(st.median(a["spin_pwm"]), drive["turn_min"], drive["turn_max"])))
        report.append(f"turning: {len(a['spin_pwm'])} samples")

    if len(a["fwd_bearing"]) >= MIN_N and not fixed_speed:
        drive["turn_in_place_rad"] = round(clamp(pct(a["fwd_bearing"], 90), 0.15, 0.8), 3)
    learn_steer(a["steer_pairs"], drive, report)

    if len(a["move_pwm"]) >= 3:
        lowest = pct(a["move_pwm"], 10)
        stalled = [p for p in a["stall_pwm"] if p >= lowest]
        wm = lowest if len(stalled) < 0.3 * len(a["move_pwm"]) else pct(a["move_pwm"], 25)
        if a["stall_pwm"]:
            wm = max(wm, max(a["stall_pwm"]) + 1)     # above every power that didn't move it
        drive["wheel_min"] = int(round(clamp(wm, 90, 200)))
        report.append(f"lowest power that moved the robot: ~{drive['wheel_min']} "
                      f"({len(a['move_pwm'])} moving, {len(a['stall_pwm'])} stalled samples)")

    # keep the minimums consistent with the wheel floor
    if "wheel_min" in drive:
        for k in ("fwd_min", "creep_pwm", "turn_min"):
            if k in drive:
                drive[k] = max(drive[k], drive["wheel_min"])

    learned = {"DRIVE": drive, "geometry": geometry}
    if geometry:
        # the grasp point belongs to one pickup range: the one most runs used
        profs = a.get("profiles") or []
        if len(set(profs)) > 1:
            report.append(f"note: runs mix pickup ranges ({profs.count('close')} close, {profs.count('long')} long); "
                          "record each range separately for a clean grasp point")
        learned["profile"] = max(("close", "long"), key=profs.count) if profs else "long"
        report.append(f"grasp point is for the {learned['profile'].upper()} range")
    return learned, report, suggest


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true", help="write learned_settings.json")
    ap.add_argument("--geometry-only", action="store_true",
                    help="apply only the grasp point (not the driving settings)")
    ap.add_argument("runs", nargs="*", help="run files (default: all in recordings/)")
    args = ap.parse_args()

    paths = [Path(p) for p in args.runs] or sorted(RECORDINGS.glob("run_*.jsonl"))
    if not paths:
        print("No recordings yet: use TEACH AUTO MODE -> RECORD in the Semi panel.")
        return 1
    print(f"Learning from {len(paths)} run(s):")
    for p in paths:
        print(f"  {p.name}")

    learned, report, suggest = learn(analyse(paths))
    if args.geometry_only:
        learned["DRIVE"] = {}
    print("\nWhat I found:")
    for line in report:
        print(f"  - {line}")
    print("\nLearned settings:")
    if not learned["DRIVE"] and not learned["geometry"]:
        print("  (nothing yet - record more runs)")
    for group in ("DRIVE", "geometry"):
        for k, v in learned[group].items():
            print(f"  {group}.{k} = {v}")
    for k, v in suggest.items():
        print(f"  set by hand: {k} = {v}")

    if args.apply:
        if not learned["DRIVE"] and not learned["geometry"]:
            print("\nNothing to apply.")
            return 1
        OUT.write_text(json.dumps(learned, indent=4), encoding="utf-8")
        print(f"\nWritten to {OUT.name}. Restart app.py to use it (delete the file to undo).")
    else:
        print("\nReport only. Run with --apply to use these in auto mode.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
