"""
Find the arena's zone squares (PICKUP / DROP-OFF / START) by their printed
white labels, then outline the square around each label.

Why text first: the white, bold label letters are the highest-contrast thing
on a zone and stay visible under almost any lighting, while the zone colours
themselves (dark grey pickup vs. dark blue floor, etc.) are close together
and shift with the light. So:

  1. Find white letter-shaped blobs (top-hat filter: brighter than their
     local surroundings, so it works in dim or uneven light).
  2. Group neighbouring, similar-sized letters into a text block
     ("PICKUP" + "ZONE" -> one block, even when a ball covers a letter).
  3. Sample the zone colour between the letters, and learn - in this frame -
     which nearby pixels have that colour (k-means), giving the square.
  4. Identify the zone from its colour relative to the white letters (white
     balance) and to the floor right outside it.

No OCR library is needed; all of this is plain OpenCV.
"""

import math

import cv2
import numpy as np


def _order_quad(pts):
    """Order 4 points: top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).reshape(-1)
    out = np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], np.float32)
    if len({tuple(p) for p in out.tolist()}) < 4:
        # Degenerate ordering (e.g. a diamond): fall back to angle sorting
        c = pts.mean(axis=0)
        ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
        out = pts[np.argsort(ang)]
        start = int(np.argmin(out.sum(axis=1)))
        out = np.roll(out, -start, axis=0)
    return out


def _union_groups(cx, cy, size, ratio, near, active=None):
    """Union-find over items whose sizes are within `ratio` and whose centres
    are closer than `near` x the larger size. Vectorised pair search."""
    n = len(cx)
    parent = np.arange(n)
    if n < 2:
        return parent

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    dx = cx[:, None] - cx[None, :]
    dy = cy[:, None] - cy[None, :]
    dist = np.hypot(dx, dy)
    smax = np.maximum(size[:, None], size[None, :])
    smin = np.minimum(size[:, None], size[None, :])
    ok = (smax <= ratio * smin) & (dist < near * smax)
    if active is not None:
        ok &= active[:, None] & active[None, :]
    ii, jj = np.nonzero(np.triu(ok, 1))
    for i, j in zip(ii.tolist(), jj.tolist()):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj
    return np.array([find(i) for i in range(n)])


def _lab2bgr(v):
    return cv2.cvtColor(np.array([[v]], np.uint8), cv2.COLOR_LAB2BGR)[0, 0].astype(np.float32)


def _white_balance(color_lab, white_lab):
    """Scale B,G,R so the reference white becomes neutral (like a camera's
    white balance), return the corrected colour in LAB."""
    wb = np.maximum(_lab2bgr(np.clip(white_lab, 0, 255)), 1.0)
    gains = wb.mean() / wb
    c = np.clip(_lab2bgr(np.clip(color_lab, 0, 255)) * gains, 0, 255).astype(np.uint8)
    return cv2.cvtColor(np.array([[c]], np.uint8), cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)


def _classify(bg, outside):
    """Zone type from its (white-balanced) colour, relative to the floor."""
    Lb, ab, bb = bg
    if outside is not None:
        Lo, ao, bo = outside
        if ab <= ao - 6 and ab <= 122:
            return "dropoff"        # clearly greener (teal) than its surroundings
        if ab >= ao + 6 and ab >= 134:
            return "start"          # clearly more purple
        # Pickup: neutral grey or brown, clearly WARMER than what is around it.
        # "Just darker" isn't enough: text printed on the dark board (team
        # names etc.) sits on board colour, which is no warmer than the board.
        if abs(ab - 128) <= 7 and (bb - bo) >= 6:
            return "pickup"
        return "unknown"
    if ab <= 119:
        return "dropoff"
    if ab >= 136:
        return "start"
    if abs(ab - 128) <= 7 and bb >= 124:
        return "pickup"
    return "unknown"


_LAYOUT_DIRS = [(math.cos(t), math.sin(t)) for t in np.deg2rad(np.arange(0, 180, 4))]


def _lines_ok(along, across, s):
    """Check one reading direction: 1-2 straight, evenly spaced text lines."""
    order = np.argsort(across)
    gaps = np.diff(across[order])
    rows = np.split(order, np.nonzero(gaps > 0.6 * s)[0] + 1)
    if len(rows) > 2:
        return None
    rows.sort(key=len, reverse=True)
    if len(rows[0]) < 3:
        return None
    if len(rows) == 2 and len(rows[1]) < 2 and len(rows[0]) < 4:
        return None
    spread = 0.0
    for r in rows:
        sp = float(np.ptp(across[r]))
        if sp > 0.5 * s:                       # letters of a line sit on one baseline
            return None
        spread = max(spread, sp)
        if len(r) >= 2:
            d = np.diff(np.sort(along[r]))
            if d.max() > 2.3 * s or d.min() < 0.35 * s:   # no big holes, no overlaps
                return None
    if len(rows) == 2:
        sep = abs(float(across[rows[0]].mean() - across[rows[1]].mean()))
        if not (0.9 * s <= sep <= 2.4 * s):   # normal line spacing
            return None
        a0, a1 = along[rows[0]], along[rows[1]]
        if a1.mean() < a0.min() - s or a1.mean() > a0.max() + s:
            return None                        # 2nd line under the 1st, not beside it
    return spread


def _layout_ok(cx, cy, sz):
    """Do these blobs look like a printed label? The zone labels are one or
    two straight lines of evenly spaced, same-height capital letters
    ("PICKUP" over "ZONE", "DROP-OFF" over "ZONE"), at any rotation.
    Random white specks, reflections or robot parts don't line up like that."""
    n = len(cx)
    if n < 4 or n > 18:
        return False
    s = float(np.median(sz))
    c = np.stack([cx, cy], axis=1).astype(np.float64)
    c -= c.mean(axis=0)
    for dx, dy in _LAYOUT_DIRS:               # try every reading direction
        along = c[:, 0] * dx + c[:, 1] * dy
        across = -c[:, 0] * dy + c[:, 1] * dx
        if _lines_ok(along, across, s) is not None:
            return True
    return False


def _find_text_blocks(lab, robot_mask):
    fh, fw = lab.shape[:2]
    L = lab[:, :, 0]
    a = lab[:, :, 1].astype(np.int16)
    b = lab[:, :, 2].astype(np.int16)

    # 1. Letters: brighter than their local surroundings (top-hat), whitish
    k = max(9, int(round(min(fh, fw) * 0.05)) | 1)
    th = cv2.morphologyEx(L, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    _, white = cv2.threshold(th, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    whitish = ((np.abs(a - 128) + np.abs(b - 128)) <= 60).astype(np.uint8) * 255
    white = cv2.bitwise_and(white, whitish)
    if robot_mask is not None:
        white = cv2.subtract(white, robot_mask)

    num, lbl, st, cen = cv2.connectedComponentsWithStats(white, 8)
    if num <= 1:
        return [], lbl
    x, y, w, h, area = st[1:, 0], st[1:, 1], st[1:, 2], st[1:, 3], st[1:, 4]
    size = np.maximum(w, h).astype(np.float32)
    fill = area / np.maximum(1, w * h).astype(np.float32)
    keep = (area >= 12) & (size >= 5) & (size <= min(fh, fw) * 0.2) & (fill >= 0.2) & (fill <= 0.95)
    ids = np.nonzero(keep)[0] + 1
    if len(ids) < 4:
        return [], lbl
    if len(ids) > 400:  # pathological clutter: keep the most letter-like sizes
        ids = ids[np.argsort(-area[ids - 1])[:400]]
    cx = cen[ids, 0].astype(np.float32)
    cy = cen[ids, 1].astype(np.float32)
    sz = size[ids - 1]

    # 2. Group letters into words, then words into blocks
    roots = _union_groups(cx, cy, sz, ratio=1.8, near=1.45)
    counts = np.bincount(roots, minlength=len(ids))
    in_word = counts[roots] >= 2
    roots2 = _union_groups(cx, cy, sz, ratio=1.8, near=2.6, active=in_word)
    # items not in a word keep their own group
    final_roots = np.where(in_word, roots2, roots)

    def clean(member_idx, depth=0):
        if len(member_idx) < 4:
            return
        s = sz[member_idx]
        if s.std() / s.mean() <= 0.3:
            yield member_idx
            return
        if depth >= 2:
            return
        # messy group (text chained to robot parts etc.): re-split strictly
        sub = _union_groups(cx[member_idx], cy[member_idx], s, ratio=1.45, near=1.25)
        for r in np.unique(sub):
            yield from clean(member_idx[sub == r], depth + 1)

    blocks = []
    for r in np.unique(final_roots):
        for members in clean(np.nonzero(final_roots == r)[0]):
            if not _layout_ok(cx[members], cy[members], sz[members]):
                continue
            comp_ids = ids[members]
            mask = np.isin(lbl, comp_ids).astype(np.uint8) * 255
            pts = cv2.findNonZero(mask)
            if pts is None:
                continue
            blocks.append({
                "letters": int(len(members)),
                "size": float(np.median(sz[members])),
                "rect": cv2.minAreaRect(pts),
                "mask": mask,
            })
    return blocks, lbl


def _grow_square(lab_full, bl, robot_full):
    fh, fw = lab_full.shape[:2]
    (cx, cy), (rw, rh), ang = bl["rect"]
    size = bl["size"]

    # The label must be fully in view: a cut-off text line could be anything
    # (e.g. the printed instructions along the mat edge)
    tpts = cv2.boxPoints(bl["rect"])
    gap = max(3.0, 0.8 * min(rw, rh) if bl["letters"] < 7 else 3.0)
    if (tpts[:, 0].min() < gap or tpts[:, 1].min() < gap
            or tpts[:, 0].max() > fw - gap or tpts[:, 1].max() > fh - gap):
        return None

    # Work inside a crop around the label (zone search window + ring margin).
    # Big enough for the whole square (the label is >= 0.3 of its side), so a
    # zone colour that reaches the window edge is floor, not a zone.
    half = max(rw, rh) * 1.8 + size
    margin = int(size) + 4
    X1, Y1 = int(max(0, cx - half - margin)), int(max(0, cy - half - margin))
    X2, Y2 = int(min(fw, cx + half + margin)), int(min(fh, cy + half + margin))
    lab = lab_full[Y1:Y2, X1:X2]
    tmask = bl["mask"][Y1:Y2, X1:X2]
    rmask = None if robot_full is None else robot_full[Y1:Y2, X1:X2]
    ch, cw = lab.shape[:2]
    lcx, lcy = cx - X1, cy - Y1

    # Zone colour = pixels around/between the letters that are not letters
    pad = size * 0.6
    box = cv2.boxPoints(((lcx, lcy), (rw + 2 * pad, rh + 2 * pad), ang)).astype(np.int32)
    region = np.zeros((ch, cw), np.uint8)
    cv2.fillPoly(region, [box], 255)
    region = cv2.subtract(region, cv2.dilate(tmask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))))
    if rmask is not None:
        region = cv2.subtract(region, rmask)
    px = lab[region > 0].astype(np.float32)
    if len(px) < 30:
        return None
    bg = np.median(px, axis=0)

    # 3. Adaptive split: pixels roughly like the zone colour are clustered
    # (chroma weighted, brightness mostly ignored because shading changes
    # it); the cluster matching the zone colour wins.
    feat = cv2.GaussianBlur(lab, (5, 5), 0).astype(np.float32)
    feat[:, :, 0] *= 0.15
    bgf = bg.copy()
    bgf[0] *= 0.15
    diff = feat - bgf
    near = np.einsum("ijk,ijk->ij", diff, diff) < 14.0 ** 2
    valid = tmask == 0
    if rmask is not None:
        valid &= rmask == 0
    samples = feat[valid & near]
    if len(samples) < 50:
        return None
    step = max(1, len(samples) // 3000)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.2)
    cv2.setRNGSeed(1234)  # deterministic: the outline doesn't flicker
    _, _, centers = cv2.kmeans(np.ascontiguousarray(samples[::step]), 3, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    zc = int(np.argmin(np.linalg.norm(centers - bgf, axis=1)))
    if min(np.linalg.norm(centers[i] - centers[zc]) for i in range(3) if i != zc) < 2.5:
        return None   # zone not distinguishable from its surroundings here
    dz = None
    best_other = None
    for i, c in enumerate(centers):
        dd = feat - c
        dist2 = np.einsum("ijk,ijk->ij", dd, dd)
        if i == zc:
            dz = dist2
        else:
            best_other = dist2 if best_other is None else np.minimum(best_other, dist2)
    same = (near & (dz < best_other)).astype(np.uint8) * 255
    same = cv2.bitwise_or(same, tmask)
    if rmask is not None:
        same = cv2.subtract(same, rmask)
    k = max(3, int(size * 0.25) | 1)
    same = cv2.morphologyEx(same, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    same = cv2.morphologyEx(same, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (2 * k + 1, 2 * k + 1)))

    # The zone = the region overlapping the sampled zone colour most
    num, lbl, _, _ = cv2.connectedComponentsWithStats(same, 8)
    votes = np.bincount(lbl[region > 0].ravel(), minlength=num)
    votes[0] = 0
    ci = int(votes.argmax())
    if votes[ci] < 0.3 * np.count_nonzero(region):
        return None
    comp = (lbl == ci).astype(np.uint8) * 255
    # A zone is a square of its own colour, closed on every side. If that
    # colour runs on to the search window's edge (where the window isn't the
    # picture's edge), the text is printed on the floor/board itself - e.g.
    # the team names - not on a zone.
    open_side = ((X1 > 0 and comp[:, 0].any()) or (Y1 > 0 and comp[0, :].any())
                 or (X2 < fw and comp[:, -1].any()) or (Y2 < fh and comp[-1, :].any()))
    if open_side:
        return None
    cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.convexHull(max(cnts, key=cv2.contourArea))
    rect = cv2.minAreaRect(hull)
    (qx, qy), (qw, qh), qang = rect
    if min(qw, qh) < 1:
        return None

    # Shape checks: a square (more freedom when cut off by the frame edge),
    # label in its middle, label a sensible fraction of its size
    bx, by, bw, bh = cv2.boundingRect(hull)
    edge = (bx + X1 <= 2 or by + Y1 <= 2 or bx + bw + X1 >= fw - 2 or by + bh + Y1 >= fh - 2)
    if max(qw, qh) / min(qw, qh) > (3.0 if edge else 1.5):
        return None
    if cv2.contourArea(hull) / (qw * qh) < 0.62:
        return None
    if not (0.3 <= max(rw, rh) / max(qw, qh) <= 1.05):
        return None
    if not edge and math.hypot(qx - lcx, qy - lcy) > 0.22 * max(qw, qh):
        return None

    # 4. Identify: zone colour vs. floor just outside, white-balanced on the
    # (white) label so the light's colour cast cancels out
    ring = cv2.dilate(comp, cv2.getStructuringElement(cv2.MORPH_RECT, (int(size) | 1, int(size) | 1)))
    ring = cv2.subtract(ring, cv2.dilate(comp, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))))
    if rmask is not None:
        ring = cv2.subtract(ring, rmask)
    out_px = lab[ring > 0].astype(np.float32)
    outside = np.median(out_px, axis=0) if len(out_px) > 20 else None
    core = cv2.erode(tmask, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    wpx = lab[core > 0].astype(np.float32)
    if len(wpx) < 10:
        wpx = lab[tmask > 0].astype(np.float32)
    ref = np.median(wpx, axis=0)
    kind = _classify(_white_balance(bg, ref), None if outside is None else _white_balance(outside, ref))

    # Outline: 4-corner fit of the hull (follows perspective), else rectangle
    peri = cv2.arcLength(hull, True)
    quad = None
    for eps in (0.02, 0.035, 0.05, 0.07):
        ap = cv2.approxPolyDP(hull, eps * peri, True)
        if len(ap) == 4:
            quad = ap.reshape(4, 2).astype(np.float32)
            break
    if quad is None:
        quad = cv2.boxPoints(rect)
    quad = quad + np.array([X1, Y1], np.float32)

    return {
        "kind": kind,
        "quad": _order_quad(quad),
        "rect": ((qx + X1, qy + Y1), (qw, qh), qang),
        "letters": bl["letters"],
        "text_mask": bl["mask"],
        "text_rect": bl["rect"],
        "edge": edge,
    }


# Which resolution found the labels last time (camera distance rarely changes)
_prefer_full_res = False


def find_text_zones(lab, robot_mask=None, kinds=("pickup", "dropoff", "start")):
    """
    Return labelled zone squares found in a LAB frame:
    [{"kind", "quad" (tl,tr,br,bl float32), "rect", "letters", "text_mask", ...}]
    Only zones whose kind is in `kinds` are returned (others are ignored).

    Half resolution is ~4x faster and enough when the camera is close. With
    the camera far away the letters are only a few pixels tall and run
    together at half size, so full resolution is tried too; the one that
    worked is tried first next time.
    """
    global _prefer_full_res
    full_h, full_w = lab.shape[:2]
    if max(full_h, full_w) <= 400:
        return _find_at_scale(lab, robot_mask, kinds, 1.0)
    order = (1.0, 0.5) if _prefer_full_res else (0.5, 1.0)
    for scale in order:
        zones = _find_at_scale(lab, robot_mask, kinds, scale)
        if zones:
            _prefer_full_res = scale == 1.0
            return zones
    return []


def _find_at_scale(lab, robot_mask, kinds, scale):
    full_h, full_w = lab.shape[:2]
    if scale != 1.0:
        lab = cv2.resize(lab, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        if robot_mask is not None:
            robot_mask = cv2.resize(robot_mask, (lab.shape[1], lab.shape[0]), interpolation=cv2.INTER_NEAREST)

    blocks, _ = _find_text_blocks(lab, robot_mask)
    zones = []
    for bl in blocks:
        z = _grow_square(lab, bl, robot_mask)
        if z is not None and z["kind"] in kinds:
            zones.append(z)

    if scale != 1.0:
        inv = 1.0 / scale
        for z in zones:
            z["quad"] = z["quad"] * inv
            (qx, qy), (qw, qh), qa = z["rect"]
            z["rect"] = ((qx * inv, qy * inv), (qw * inv, qh * inv), qa)
            (tx, ty), (tw, th_), ta = z["text_rect"]
            z["text_rect"] = ((tx * inv, ty * inv), (tw * inv, th_ * inv), ta)
            z["text_mask"] = cv2.resize(z["text_mask"], (full_w, full_h), interpolation=cv2.INTER_NEAREST)
    # Several text blocks can grow the same square: keep the best supported
    zones.sort(key=lambda z: -z["letters"])
    kept = []
    for z in zones:
        (zx, zy), (zw, zh), _ = z["rect"]
        dup = False
        for kz in kept:
            (kx, ky), (kw, kh), _ = kz["rect"]
            inside = cv2.pointPolygonTest(kz["quad"].reshape(-1, 1, 2), (float(zx), float(zy)), False) >= 0 \
                or cv2.pointPolygonTest(z["quad"].reshape(-1, 1, 2), (float(kx), float(ky)), False) >= 0
            if inside or math.hypot(zx - kx, zy - ky) < 0.35 * max(zw, zh, kw, kh):
                dup = True
                break
        if not dup:
            kept.append(z)
    return kept
