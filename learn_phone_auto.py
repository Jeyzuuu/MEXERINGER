"""
Learn the phone-mode auto settings (PHONE_AUTO in app.py) from recorded runs.

    .venv/bin/python learn_phone_auto.py            # report only
    .venv/bin/python learn_phone_auto.py --apply    # also write learned_phone.json

app.py reads learned_phone.json at start-up and overrides the matching keys of
PHONE_AUTO (restart it after --apply; delete the file to go back to defaults).

Only runs recorded in phone mode are used. Learned from YOUR driving:
  pick-up pose (ball x / y / radius when you pressed PICK UP) - grabs marked
      MISSED are left out and reported
  forward burst length by how far the ball is (far / mid / near) and without a ball
  turn burst length vs. how far off-centre the ball is
  the right turn you add after forward bursts (left drift)
  when you turn / go straight along the green line
  how long you turn left after a pick-up, and right after a place
  where the drop-off box is when you press place
"""
import argparse
import glob
import json
import math
import os
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "learned_phone.json"
KIND = {(170, 170): "F", (-170, -170): "B", (170, -170): "R", (-170, 170): "L"}


def med(v, default=None):
    return st.median(v) if v else default


def pct(v, p):
    v = sorted(v)
    if not v:
        return None
    i = (len(v) - 1) * p / 100.0
    lo, hi = math.floor(i), math.ceil(i)
    return v[lo] + (v[hi] - v[lo]) * (i - lo)


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def load(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    return rows


def bursts(cmds):
    """[(t_start, kind, seconds)] of every motor burst (M,l,r ... M,0,0)."""
    out, cur = [], None
    for c in cmds:
        cmd = c["cmd"]
        if not cmd.startswith("M,"):
            continue
        try:
            _, l, r = cmd.split(",")
            lr = (int(l), int(r))
        except ValueError:
            continue
        if lr == (0, 0):
            if cur:
                out.append((cur[0], cur[1], c["t"] - cur[0]))
                cur = None
        elif cur is None:
            cur = (c["t"], KIND.get(lr, "?"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    files = sorted(glob.glob(str(ROOT / "recordings" / "run_*.jsonl")), key=os.path.getmtime)
    picks_ok, picks_bad = [], []
    places = []
    F_by = {"far": [], "mid": [], "near": [], "none": []}
    turn_pts = []                 # (|err|, seconds)
    pair_ratio = []
    carry_left, carry_left_burst, after_place_right = [], [], []
    line_F, line_R, line_L = [], [], []
    runs = 0

    for f in files:
        rows = load(f)
        S = [r for r in rows if r.get("type") == "sample"]
        C = [r for r in rows if r.get("type") == "cmd"]
        M = [r for r in rows if r.get("type") == "mark"]
        if not S or "ball_img" not in S[0] or (rows[0].get("camera_mode") or "phone") != "phone":
            continue
        runs += 1
        T = [s["t"] for s in S]
        import bisect

        def at(t):
            return S[min(len(S) - 1, bisect.bisect_left(T, t))]

        B = bursts(C)
        # --- grabs (arm macro start while not holding) and place starts
        grabs, plc = [], []
        for i in range(1, len(S)):
            a, b = S[i - 1]["semi"], S[i]["semi"]
            if b.get("busy") and not a.get("busy"):
                (plc if a.get("holding") else grabs).append(S[i]["t"])
        for gi, g in enumerate(grabs):
            end = grabs[gi + 1] if gi + 1 < len(grabs) else 1e9
            marks = [m["grab_ok"] for m in M if g <= m["t"] < end]
            s = at(g - 0.25)
            ball = s.get("ball_img")
            if not ball or ball.get("y") is None:
                continue
            rec = (ball["norm_x"], ball["y"], ball["radius"], s.get("us_cm"), Path(f).name, round(g, 1))
            (picks_bad if (marks and not all(marks)) else picks_ok).append(rec)
        for p in plc:
            s = at(p - 0.25)
            d = s.get("dropoff_img")
            if d and d.get("bbox"):
                places.append((d["x"], d["y"], d["bbox"][3], d["bbox"][1]))
        # --- carry: left turns after a pick-up until the first forward burst
        holding_from = []
        for i in range(1, len(S)):
            if S[i]["semi"].get("holding") and not S[i - 1]["semi"].get("holding"):
                holding_from.append(S[i]["t"])
        for h in holding_from:
            tot, n = 0.0, 0
            for t, k, d in B:
                if t < h:
                    continue
                if k == "L" and t - h < 6.0:
                    tot += d
                    n += 1
                    carry_left_burst.append(d) if d <= 0.25 else None
                elif k == "F":
                    break
            if n:
                carry_left.append(tot)
        for p in plc:
            tot = 0.0
            for t, k, d in B:
                if p + 3 < t < p + 14 and k == "R" and d >= 0.3:
                    tot = d
                    break
            if tot:
                after_place_right.append(tot)
        # --- approach bursts
        for j, (t, k, d) in enumerate(B):
            s = at(t - 0.05)
            if s["semi"].get("holding") or s["semi"].get("busy"):
                continue
            ball = s.get("ball_img")
            seen = bool(ball) and ball["y"] >= 384 and ball["radius"] >= 20
            if k == "F" and d < 1.2:
                if not seen:
                    F_by["none"].append(d)
                else:
                    y = ball["y"]
                    F_by["far" if y < 500 else "mid" if y < 550 else "near"].append(d)
                nxt = B[j + 1] if j + 1 < len(B) else None
                if nxt and nxt[1] == "R" and nxt[0] - (t + d) < 1.5 and 0.04 < d < 0.45 and nxt[2] < 0.5:
                    pair_ratio.append(nxt[2] / d)
            if k in ("R", "L") and seen and d < 0.4:
                turn_pts.append((abs(ball["norm_x"] - (-0.17)), d))
            ln = s.get("line")
            if not seen and ln and abs(ln["angle_deg"]) < 60:
                (line_F if k == "F" else line_R if k == "R" else line_L if k == "L" else []).append(ln["offset"])

    print(f"{runs} phone-mode runs")
    print(f"grabs: {len(picks_ok)} kept, {len(picks_bad)} marked MISSED")
    for tag, lst in (("kept", picks_ok), ("MISSED", picks_bad)):
        for r in lst:
            print(f"  {tag:7s} x={r[0]:+.2f} y={r[1]} r={r[2]} us={r[3]}  {r[4]} @{r[5]}s")

    out = {}
    # A grab whose "ball" is a small / high flicker (the sorted-first ball was not the
    # one you grabbed) says nothing about the pose: drop it
    dropped = [r for r in picks_ok if r[2] < 40 or r[1] < 540]
    picks_ok = [r for r in picks_ok if r not in dropped]
    for r in dropped:
        print(f"  ignored grab (not the ball you grabbed): x={r[0]:+.2f} y={r[1]} r={r[2]} {r[4]} @{r[5]}s")
    if len(picks_ok) >= 3:
        xs = [r[0] for r in picks_ok]
        ys = [r[1] for r in picks_ok]
        rs = [r[2] for r in picks_ok]
        out["target_x"] = round(med(xs), 3)
        out["x_tol"] = round(clamp(max(abs(x - med(xs)) for x in xs) * 1.2, 0.08, 0.18), 3)
        out["pose_min_y"] = int(min(ys) - 3)
        bad_low = [r[1] for r in picks_bad if r[1] < min(ys)]
        if bad_low:                       # a grab that missed sat lower than every good one
            out["pose_min_y"] = int(max(out["pose_min_y"], max(bad_low) + 3))
        out["pose_min_r"] = int(min(rs) - 6)
    for name, key in (("far", "fwd_far_s"), ("mid", "fwd_mid_s"), ("near", "fwd_near_s")):
        if len(F_by[name]) >= 5:
            out[key] = round(med(F_by[name]), 2)
    if len(F_by["none"]) >= 5:
        out["line_fwd_s"] = round(clamp(med(F_by["none"]), 0.15, 0.6), 2)
    if len(turn_pts) >= 12:
        xs = [p[0] for p in turn_pts]
        ys = [p[1] for p in turn_pts]
        mx, my = st.mean(xs), st.mean(ys)
        var = sum((x - mx) ** 2 for x in xs)
        slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / var if var > 1e-9 else 0.0
        icpt = my - slope * mx
        out["turn_gain"] = round(clamp(slope, 0.0, 0.5), 3)
        out["turn_min_s"] = round(clamp(icpt, 0.03, 0.08), 3)
        out["turn_max_s"] = round(clamp(pct(ys, 90), 0.08, 0.2), 3)
    if len(pair_ratio) >= 8:
        out["drift_right_ratio"] = round(clamp(med(pair_ratio), 0.1, 0.8), 2)
    if len(line_F) >= 8 and len(line_R) >= 3:
        out["line_right_at"] = round(clamp((pct(line_F, 90) + pct(line_R, 25)) / 2, 0.4, 0.7), 2)
    if len(line_F) >= 8 and len(line_L) >= 3:
        out["line_left_at"] = round(clamp((pct(line_F, 10) + pct(line_L, 75)) / 2, -0.6, -0.2), 2)
    if carry_left:
        out["carry_left_total_s"] = round(clamp(med(carry_left), 0.4, 2.0), 2)
    if len(carry_left_burst) >= 4:
        out["carry_left_burst_s"] = round(clamp(med(carry_left_burst), 0.06, 0.2), 2)
    if after_place_right:
        out["after_place_right_s"] = round(max(0.9, clamp(med(after_place_right), 0.2, 2.0)), 2)
    if len(places) >= 2:
        out["drop_x"] = round(med([p[0] for p in places]), 0)
        out["drop_y"] = round(min(p[1] for p in places), 0)   # app needs BOTH y and h reached
        out["drop_h"] = round(min(p[2] for p in places), 0)
        # Box top edge at the deepest place (the box runs off the picture bottom
        # close up, so its top edge is the distance measure the app stops on)
        out["drop_top"] = round(max(p[3] for p in places), 0)

    print("\nsamples: F bursts far/mid/near/no-ball =", [len(F_by[k]) for k in ("far", "mid", "near", "none")],
          "| turn bursts", len(turn_pts), "| F->R pairs", len(pair_ratio),
          "| line F/R/L", len(line_F), len(line_R), len(line_L),
          "| carry-left", len(carry_left), "| after-place right", len(after_place_right), "| places", len(places))
    print("\nlearned PHONE_AUTO values:")
    for k, v in out.items():
        print(f"  {k:22s} {v}")
    if args.apply:
        OUT.write_text(json.dumps(out, indent=4), encoding="utf-8")
        print(f"\nwritten {OUT.name} - restart app.py")


if __name__ == "__main__":
    main()
