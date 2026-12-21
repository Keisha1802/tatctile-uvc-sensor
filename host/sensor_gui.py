"""ONE-SENSOR GUI: everything that can be read from ONE ChromaSense tactile sensor, in one window.

    ./run.sh --script=sensor_gui.py --usb=camera3                      # live, one Pi Zero camera
    ./run.sh --script=sensor_gui.py --usb=camera3 -- --usb-size=512x384 --usb-fps=30 --dis=full gpu
    ./run.sh --script=sensor_gui.py --demo                             # no camera: a synthetic press

The sensor program (run_sensor_dual.py 'single') does the vision; this window shows it and what follows
from it. Everything after '--' goes to the sensor program.

  LEFT   speckle pattern | flow field | depth map, the contact SURFACE in 3-D (XYZ axes; drag = orbit,
         wheel = zoom, buttons Mesh / Reset) and the last 10 s of indentation, load, shear and slip
  RIGHT  contact state . normal load . indentation . contact area . contact centre . shear . twist . slip .
         contact shape (real outline: square / round / line) . object class from the imprint . imprint curvature .
         contact growth . press phase
  TOP    Zero (baseline) . ROI . Record (CSV of every prediction) . Snapshot (PNG + depth grid)

Keys: r baseline (nothing touching!)  d ROI  a arrows  f depth refinement  c save sliders  space pause  q quit
Units: the gel window is --gel=25x32 mm (width x height) unless given; load is RELATIVE (indented volume,
mm^3) until a force calibration is given with --force-gain=N_per_mm3."""
import base64
import collections
import csv
import json
import math
import os
import socket
import subprocess
import sys
import threading
import time

import cv2
import numpy as np

import contact_model as CM

HERE = os.path.dirname(os.path.abspath(__file__))

# ---- theme (BGR): light (white) by default, '--dark' for the old dark theme -----------------------------
DARK = "--dark" in sys.argv
if DARK:
    BG, PANEL, PANEL2 = (33, 22, 14), (44, 30, 20), (54, 38, 27)
    BORDER, GRID, LINE, HEAD = (82, 60, 44), (66, 48, 36), (70, 54, 42), (26, 17, 11)
    TXT, DIM, FAINT = (246, 240, 234), (176, 158, 142), (120, 104, 92)
    TEAL, GOLD, GREEN = (191, 212, 45), (78, 193, 242), (110, 205, 60)
    RED, ORANGE, BLUE, PURPLE = (92, 92, 240), (60, 150, 250), (246, 165, 70), (230, 110, 190)
else:
    BG, PANEL, PANEL2 = (244, 241, 238), (255, 255, 255), (247, 244, 241)
    BORDER, GRID, LINE, HEAD = (222, 214, 206), (226, 220, 214), (232, 226, 220), (255, 255, 255)
    TXT, DIM, FAINT = (52, 36, 24), (120, 106, 94), (165, 155, 146)
    TEAL, GOLD, GREEN = (150, 160, 20), (30, 150, 225), (70, 160, 40)
    RED, ORANGE, BLUE, PURPLE = (60, 60, 215), (30, 120, 235), (200, 120, 30), (190, 70, 160)
ACC = GOLD


def tint(c, a):
    """colour c mixed into the panel colour (a = share of c): pale fills on light, dark fills on dark"""
    return tuple(int(c[i] * a + PANEL[i] * (1 - a)) for i in range(3))


# ---- text: Inter via PIL (crisp, professional), cv2 Hershey only as a fallback ---------------------------
try:
    from PIL import Image, ImageDraw, ImageFont
    _FD = os.path.join(HERE, "fonts")
    _FONTS = {}

    def _font(px, w):
        key = (int(px), w)
        if key not in _FONTS:
            name = {"r": "Inter-Regular.otf", "m": "Inter-Medium.otf", "b": "Inter-SemiBold.otf"}[w]
            try:
                _FONTS[key] = ImageFont.truetype(os.path.join(_FD, name), int(px))
            except OSError:
                _FONTS[key] = ImageFont.truetype("DejaVuSans.ttf", int(px))
        return _FONTS[key]
    _font(12, "r")
    PIL_OK = True
except Exception:                                   # noqa: BLE001 - no Pillow / no font: Hershey
    PIL_OK = False

_TQ = collections.defaultdict(list)                 # id(image) -> queued text


def text(img, t, xy, px=13, c=TXT, w="r", anchor="ls"):
    """queue a text (drawn all at once by flush(img)); px = font size in pixels"""
    if PIL_OK:
        _TQ[id(img)].append((str(t), (int(xy[0]), int(xy[1])), int(px), c, w, anchor))
    else:
        s = px / 30.0
        tw = cv2.getTextSize(str(t), cv2.FONT_HERSHEY_SIMPLEX, s, 1)[0][0]
        x = xy[0] - (tw if anchor[0] == "r" else tw // 2 if anchor[0] == "m" else 0)
        cv2.putText(img, str(t), (int(x), int(xy[1])), cv2.FONT_HERSHEY_SIMPLEX, s, c, 2 if w == "b" else 1,
                    cv2.LINE_AA)


_PATCH = {}


def _patch(t, px, w, c):
    """the text rendered once as a small alpha mask + its anchor offsets (cached)"""
    key = (t, px, w)
    m = _PATCH.get(key)
    if m is None:
        f = _font(px, w)
        x0, y0, x1, y1 = f.getbbox(t, anchor="ls")
        W_, H_ = max(1, x1 - x0 + 2), max(1, y1 - y0 + 2)
        im = Image.new("L", (W_, H_), 0)
        ImageDraw.Draw(im).text((-x0 + 1, -y0 + 1), t, font=f, fill=255, anchor="ls")
        m = (np.asarray(im, np.float32) / 255.0, x0 - 1, y0 - 1, f.getlength(t))
        if len(_PATCH) > 4000:
            _PATCH.clear()
        _PATCH[key] = m
    return m


def flush(img):
    """draw the queued texts: each one is a cached alpha patch blended into the image (fast)"""
    q = _TQ.pop(id(img), None)
    if not q or not PIL_OK:
        return img
    H_, W_ = img.shape[:2]
    for t, (x, y), px, c, w, anchor in q:
        if not t:
            continue
        a_, ox, oy, tl = _patch(t, px, w, c)
        if anchor[0] == "m":
            x -= tl / 2.0
        elif anchor[0] == "r":
            x -= tl
        if len(anchor) > 1 and anchor[1] == "m":
            y += px * 0.36
        X0, Y0 = int(round(x + ox)), int(round(y + oy))
        h_, w_ = a_.shape
        xa, ya, xb, yb = max(0, X0), max(0, Y0), min(W_, X0 + w_), min(H_, Y0 + h_)
        if xb <= xa or yb <= ya:
            continue
        al = a_[ya - Y0:yb - Y0, xa - X0:xb - X0, None]
        roi = img[ya:yb, xa:xb]
        roi[:] = (roi * (1.0 - al) + np.array(c, np.float32)[None, None, :] * al).astype(np.uint8)
    return img


def text_w(t, px=13, w="r"):
    if PIL_OK:
        return int(_font(px, w).getlength(str(t)))
    return cv2.getTextSize(str(t), cv2.FONT_HERSHEY_SIMPLEX, px / 30.0, 1)[0][0]


def rrect(img, p0, p1, c, r=6, fill=True, th=1):
    """rounded rectangle"""
    x0, y0 = int(p0[0]), int(p0[1])
    x1, y1 = int(p1[0]), int(p1[1])
    r = int(max(0, min(r, (x1 - x0) // 2, (y1 - y0) // 2)))
    if fill:
        cv2.rectangle(img, (x0 + r, y0), (x1 - r, y1), c, -1)
        cv2.rectangle(img, (x0, y0 + r), (x1, y1 - r), c, -1)
        for cx, cy in ((x0 + r, y0 + r), (x1 - r, y0 + r), (x0 + r, y1 - r), (x1 - r, y1 - r)):
            cv2.circle(img, (cx, cy), r, c, -1, cv2.LINE_AA)
    else:
        for a, b in (((x0 + r, y0), (x1 - r, y0)), ((x0 + r, y1), (x1 - r, y1)),
                     ((x0, y0 + r), (x0, y1 - r)), ((x1, y0 + r), (x1, y1 - r))):
            cv2.line(img, a, b, c, th, cv2.LINE_AA)
        for (cx, cy), a0 in (((x0 + r, y0 + r), 180), ((x1 - r, y0 + r), 270), ((x0 + r, y1 - r), 90),
                             ((x1 - r, y1 - r), 0)):
            cv2.ellipse(img, (cx, cy), (r, r), 0, a0, a0 + 90, c, th, cv2.LINE_AA)


def panel(img, x, y, w, h, title=None, right=None, border=BORDER):
    rrect(img, (x, y), (x + w, y + h), PANEL, 7)
    rrect(img, (x, y), (x + w, y + h), border, 7, fill=False)
    if title:
        text(img, title, (x + 12, y + 20), 11, DIM, "b")
    if right:
        text(img, right, (x + w - 12, y + 20), 11, FAINT, "r", "rs")


def bar(img, x, y, w, frac, col, h=6, grad=None):
    rrect(img, (x, y), (x + w, y + h), LINE, h // 2)
    fw = int(w * float(np.clip(frac, 0, 1)))
    if fw < 2:
        return
    if grad is None:
        rrect(img, (x, y), (x + fw, y + h), col, h // 2)
    else:                                            # a left-to-right colour gradient (grad = second colour)
        g = np.linspace(0, 1, fw)[:, None] * np.array(grad, np.float32) + \
            (1 - np.linspace(0, 1, fw))[:, None] * np.array(col, np.float32)
        strip = np.repeat(g[None].astype(np.uint8), h, axis=0)
        m = np.zeros((h, fw), np.uint8)
        rrect(m, (0, 0), (fw - 1, h - 1), 255, h // 2)
        roi = img[y:y + h, x:x + fw]
        roi[m > 0] = strip[m > 0]


def pill(img, x, y, t, c, px=11, anchor_right=False):
    tw = text_w(t, px, "b")
    x0 = x - tw - 20 if anchor_right else x
    rrect(img, (x0, y - px - 4), (x0 + tw + 20, y + 6), tint(c, 0.14), 9)
    rrect(img, (x0, y - px - 4), (x0 + tw + 20, y + 6), c, 9, fill=False)
    text(img, t, (x0 + 10, y + 1), px, c, "b")
    return x0


def heat_lut():
    return cv2.applyColorMap(np.arange(256, dtype=np.uint8).reshape(-1, 1), cv2.COLORMAP_TURBO)[:, 0, :]


def opt(args, name, default, typ=str):
    for a in args:
        if a.startswith(f"--{name}="):
            return typ(a.split("=", 1)[1])
    return default


def clean_depth(g, keep=0.15, border_frac=0.6):
    """software clean-up of the ChromaSense depth grid (after the noise floor):
    - light smoothing (the flow-based depth is blocky at the speckle scale)
    - only the CONTACT blob(s) stay: small separate specks (< 15 % of the biggest blob), and blobs that lie
      mostly on the border of the view (edge artefacts of the flow), are removed"""
    if g is None or not np.any(g > 0):
        return g
    g = g.astype(np.float32)
    g = cv2.medianBlur(g, 3)                               # single-cell spikes (flow outliers) out
    # DEEP presses: the speckle flow breaks where the gel deforms most -> holes / dips INSIDE the contact.
    # Fill them from the surrounding contact (the contact blob is closed first, then its holes refilled).
    inside = (g > 1e-4).astype(np.uint8)
    closed = cv2.morphologyEx(inside, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    ff = closed.copy()
    cv2.floodFill(ff, np.zeros((ff.shape[0] + 2, ff.shape[1] + 2), np.uint8), (0, 0), 1)
    blob = (closed | (1 - ff)).astype(bool)                # contact area with its holes filled
    if blob.any():
        pk_ = float(np.percentile(g[blob], 90))
        hole = blob & (g < 0.35 * pk_)
        if hole.any() and hole.sum() < 0.5 * blob.sum():
            g = g.copy()
            nh, lab_h = cv2.connectedComponents(hole.astype(np.uint8), connectivity=8)
            for k in range(1, nh):                         # each hole: a smooth (quadratic) surface fitted to
                hk = lab_h == k                            # the good contact ring around it (keeps a dome's peak)
                ring = cv2.dilate(hk.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool) & blob & ~hole
                ys, xs = np.nonzero(ring)
                if len(ys) < 8:
                    continue
                X = np.column_stack([np.ones(len(ys)), xs, ys, xs * xs, ys * ys, xs * ys]).astype(np.float64)
                coef, *_ = np.linalg.lstsq(X, g[ys, xs].astype(np.float64), rcond=None)
                hy, hx = np.nonzero(hk)
                v = np.column_stack([np.ones(len(hy)), hx, hy, hx * hx, hy * hy, hx * hy]) @ coef
                g[hy, hx] = np.clip(v, 0, 1.3 * g[ys, xs].max()).astype(np.float32)
    g = cv2.bilateralFilter(g, 5, 0.04, 1.5)               # edge-preserving: flat faces stay flat, edges sharp
    g = cv2.GaussianBlur(g, (0, 0), 0.5)
    m = (g > 1e-4).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 2:
        return g
    areas = st[1:, cv2.CC_STAT_AREA]
    big = areas.max()
    R, C = g.shape
    ok = np.zeros(n, bool)
    for i in range(1, n):
        x, y, w, h, a = st[i]
        on_border = x == 0 or y == 0 or x + w >= C or y + h >= R
        ok[i] = a >= keep * big and not (on_border and a < border_frac * big)
    ok[np.argmax(np.r_[0, areas])] = True                 # the biggest blob always stays
    return np.where(ok[lab], g, 0.0).astype(np.float32)


def view_depth(g, gw=25.0, mm=None, iters=8):
    """the depth for the PICTURES (DEPTH tile, 3-D view): the elastic layer above the pattern blurs a dent by
    ~0.6 mm before the camera sees it; Richardson-Lucy deconvolution (depth_deconv.py, the same as the
    sensor program's own DEPTH picture) undoes that -> sharp contours. The numbers keep the plain depth."""
    if mm is None:                                         # same flag as the sensor program: --deconv=MM (0 = off)
        mm = next((float(a.split("=", 1)[1]) for a in sys.argv if a.startswith("--deconv=")), 0.0)   # off by default (yesterday's version)
    if g is None or mm <= 0 or "--no-deconv" in sys.argv or not np.any(g > 1e-3):
        return g
    try:
        import depth_deconv
        return depth_deconv.deconv_depth(g, mm, iters, gel_w_mm=gw)
    except Exception:                                      # noqa: BLE001
        return g


def depth_tile(g, shape, vmin=0.2):
    """the DEPTH tile drawn from the CLEANED depth grid (smooth upsampling, jet colours like the GelSight
    height map) instead of the sensor's raw depth picture (blocky, with edge specks)"""
    h, w = shape[:2]
    if g is None:
        return np.zeros((h, w, 3), np.uint8)
    pk = max(float(np.max(g)), vmin)
    up = cv2.resize(np.clip(g, 0, None).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    return cv2.applyColorMap((np.clip(up / pk, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)


def decode_grid(gd):
    try:
        rows, cols = int(gd["n"][0]), int(gd["n"][1])
        q = np.frombuffer(base64.b64decode(gd["d"]), np.uint8)
        return q.reshape(rows, cols).astype(np.float32) * float(gd["s"]) if q.size == rows * cols else None
    except (KeyError, TypeError, ValueError):
        return None


def polygon_sides(c, sx, sy):
    """number of corners of a CONVEX outline from its radius around the centre, r(angle): a regular
    k-gon has a strong k-th harmonic (pentagon: r varies +-10 %), a circle has none, an ellipse only the
    2nd. -> (k, strength) for k = 3..8, or (0, s) when no clear polygon"""
    h = cv2.convexHull(c)[:, 0, :].astype(np.float64)
    if len(h) < 5:
        return 0, 0.0
    h = np.vstack([h, h[:1]])
    # resample the hull boundary evenly (in mm), then r(theta) around the area centroid
    p = h * [sx, sy]
    seg = np.hypot(*np.diff(p, axis=0).T)
    L = np.concatenate([[0], np.cumsum(seg)])
    u = np.linspace(0, L[-1], 360, endpoint=False)
    q = np.column_stack([np.interp(u, L, p[:, 0]), np.interp(u, L, p[:, 1])])
    m = cv2.moments(np.round(p * 20).astype(np.int32))
    if m["m00"] <= 0:
        return 0, 0.0
    cxy = np.array([m["m10"], m["m01"]]) / m["m00"] / 20.0
    d = q - cxy
    th, r = np.arctan2(d[:, 1], d[:, 0]), np.hypot(d[:, 0], d[:, 1])
    o = np.argsort(th)
    tg = np.linspace(-math.pi, math.pi, 256, endpoint=False)
    rg = np.interp(tg, th[o], r[o], period=2 * math.pi)
    F = np.abs(np.fft.rfft(rg)) / len(rg) * 2 / max(rg.mean(), 1e-6)       # relative amplitude per harmonic
    k = int(np.argmax(F[3:9])) + 3
    others = np.delete(F[3:9], k - 3)
    if F[k] > 0.035 and F[k] > 1.8 * others.max():
        return k, float(F[k])
    # 2nd test for IRREGULAR / stretched polygons (a tilted or partly pressed face): the number of vertices
    # of the simplified hull stays the same over a range of tolerances for a polygon, but keeps changing
    # for a round outline
    hp = (p * 20).astype(np.float32).reshape(-1, 1, 2)
    per = cv2.arcLength(hp, True)
    ar = cv2.contourArea(hp)
    ks = []
    for e in np.linspace(0.02, 0.06, 9):
        ap = cv2.approxPolyDP(hp, e * per, True)
        ks.append(len(ap) if cv2.contourArea(ap) > 0.93 * ar else 0)
    kk = max(set(ks), key=ks.count)
    if 5 <= kk <= 8 and ks.count(kk) >= 6:
        return kk, ks.count(kk) / len(ks)
    return 0, float(F[k])


def outline(g, gw, gh, rel=0.35):
    """the imprint's real OUTLINE (not only its inertia ellipse): contour of depth >= rel x peak on the
    4x up-sampled grid -> shape label (square / rectangle / round / triangle / pentagon / hexagon / line), size (min-area box, mm),
    rectangularity (area / box area: square 1.0, circle 0.785, triangle 0.5) and circularity (4 pi A / P^2)"""
    if g is None:
        return None
    g = np.nan_to_num(np.asarray(g, np.float32))
    pk = float(g.max())
    if pk < 0.04:
        return None
    R, C = g.shape
    up = cv2.resize(cv2.GaussianBlur(g, (0, 0), 0.6), (C * 4, R * 4), interpolation=cv2.INTER_CUBIC)
    m = (up >= rel * pk).astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    a_px = cv2.contourArea(c)
    if a_px < 40:
        return None
    sx, sy = gw / (C * 4), gh / (R * 4)                 # mm per up-sampled pixel
    per = cv2.arcLength(c, True)
    (bx, by), (bw, bh), ang = cv2.minAreaRect(c)
    rect = a_px / max(bw * bh, 1e-6)
    circ = 4 * math.pi * a_px / max(per * per, 1e-6)
    corners = len(cv2.approxPolyDP(c, 0.045 * per, True))
    hull = cv2.convexHull(c)
    solid = a_px / max(cv2.contourArea(hull), 1e-6)       # star / concave shape << 1, convex ~1
    tips = 0
    hi = cv2.convexHull(c, returnPoints=False)
    if len(hi) > 3:
        try:
            dfx = cv2.convexityDefects(c, hi)
        except cv2.error:
            dfx = None
        if dfx is not None:
            tips = int((np.asarray(dfx).reshape(-1, 4)[:, 3] / 256.0 > 0.12 * math.sqrt(a_px)).sum())   # deep notches = valleys
    wmm, hmm = sorted((bw * sx, bh * sy) if abs(ang) < 45 else (bh * sx, bw * sy))[::-1]
    asp = wmm / max(hmm, 1e-6)
    cut = bool(m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any())
    sides, sstr = polygon_sides(c, sx, sy) if solid > 0.85 else (0, 0.0)
    if solid < 0.80 and tips >= 3:
        lab = f"star ({tips} points)"
    elif sides in (5, 6, 7, 8) and asp < 1.6:
        lab = {5: "pentagon", 6: "hexagon", 7: "heptagon", 8: "octagon"}[sides]
    elif asp > 2.3:
        lab = "line / strip"
    elif rect > 0.86 and circ < 0.86:
        lab = "square" if asp < 1.3 else "rectangle"
    elif rect < 0.66 and corners == 3:
        lab = "triangle"
    elif rect < 0.83 and circ > 0.78:
        lab = "round"
    else:
        lab = "rounded square" if rect > 0.8 else "irregular"
    pts = np.array([[(x + 0.5) / (C * 4) * 2 - 1, (y + 0.5) / (R * 4) * 2 - 1] for x, y in c[:, 0, :]], np.float32)
    return dict(label=lab, rect=rect, circ=circ, corners=corners, solid=solid, tips=tips, sides=sides, w=wmm, h=hmm,
                aspect=asp, angle=ang,
                area=a_px * sx * sy, cut=cut, pts=pts)


# ------------------------------------------------------------------------------------------------ analysis
class Analysis:
    """features + depth grid of one frame -> the predictions shown on the right"""

    def __init__(self, gel_w, gel_h, force_gain=None, shear_k=None, shear_gain=None, force_power=None, force_cal=None):
        self.gw, self.gh, self.kf = gel_w, gel_h, force_gain
        self.fp = force_power                             # (a, b): F = a * V^b (MTS calibration)
        self.fc = force_cal                               # per object class {default, classes{...}} (MTS, per indenter)
        self.ks, self.kg = shear_k, shear_gain           # shear force calibration (N/mm^3 or N/mm)
        self.cls_ema = None

    def __call__(self, f, g, now=None):
        A = {}
        c = bool(f.get("contact"))
        A["contact"] = c
        A["slip"] = bool(f.get("slip"))
        A["state"] = "SLIP" if A["slip"] else ("PRESS" if c and f.get("depth_max_mm", 0) > 0.15
                                                 else "TOUCH" if c else "NO CONTACT")
        A["depth"] = float(f.get("depth_max_mm") or 0.0)
        A["fps"] = float(f.get("fps") or 0.0)
        A["E"] = float(f.get("E") or 0.0)
        A["area_mm2"] = float(f.get("area_frac") or 0.0) * self.gw * self.gh
        A["area_frac"] = float(f.get("area_frac") or 0.0)
        # without the gel size the sensor sends cx, cy in -1..1 and shear in px of the working grid
        A["cx_n"], A["cy_n"] = float(f.get("cx") or 0.0), float(f.get("cy") or 0.0)
        A["cx_mm"], A["cy_mm"] = A["cx_n"] * self.gw / 2, A["cy_n"] * self.gh / 2
        px_mm = self.gw / 240.0                               # working grid 240 px wide
        A["shear_x"], A["shear_y"] = float(f.get("shear_x") or 0) * px_mm, float(f.get("shear_y") or 0) * px_mm
        A["shear"] = math.hypot(A["shear_x"], A["shear_y"])
        A["twist"] = math.degrees(float(f.get("twist") or 0.0))
        A["slip_score"] = float(f.get("slip_score") or 0.0)
        # SLIP CLASS from BOTH cues: the slip score (how fast the shear changes, px/s; sensor threshold 6)
        # and the shear / indentation ratio (how hard it is pulled sideways for how deep it is pressed)
        z = A["slip_score"] / 6.0
        sr = A["shear"] / max(A["depth"], 0.05)
        A["shear_ratio"] = sr
        # shear DRIFT since the grip settled and shear RATE over the last 0.8 s (only while the load holds):
        # an object that starts to creep moves the gel sideways slowly, long before the slip score is high
        tn = time.monotonic() if now is None else now
        self.sh = [q for q in getattr(self, "sh", []) if tn - q[0] < 0.8] if c else []
        if c:
            self.sh.append((tn, A["shear_x"], A["shear_y"], float(g.sum()) if g is not None else A["area_frac"]))
        rate = 0.0
        if len(self.sh) >= 8 and self.sh[-1][0] - self.sh[0][0] > 0.3:
            l0, l1 = self.sh[0][3], self.sh[-1][3]
            if l0 > 0 and abs(l1 - l0) / l0 < 0.15:
                a_, b_ = self.sh[:3], self.sh[-3:]          # mean of 3 samples at each end: frame noise averages out
                dx = sum(q[1] for q in b_) / 3 - sum(q[1] for q in a_) / 3
                dy = sum(q[2] for q in b_) / 3 - sum(q[2] for q in a_) / 3
                rate = math.hypot(dx, dy) / (sum(q[0] for q in b_) / 3 - sum(q[0] for q in a_) / 3)
        if not c:
            self.s0 = None
        elif getattr(self, "s0", None) is None and A.get("depth", 0) > 0.05 and \
                abs(float(getattr(self, "load_rate_prev", 0.0))) < 2.0 and len(self.sh) >= 4:
            self.s0 = (A["shear_x"], A["shear_y"])          # grip settled: shear reference
        s0 = getattr(self, "s0", None)
        drift = math.hypot(A["shear_x"] - s0[0], A["shear_y"] - s0[1]) if c and s0 else 0.0
        A["shear_rate"], A["shear_drift"] = rate, drift
        # resting level of the slip score (camera noise at 40 fps): incipient must stand out of it
        self.z_base = getattr(self, "z_base", 0.1)
        # GROSS: the sensor's slip flag, OR a clear slide seen by any cue (score >= half the sensor threshold,
        # shear moving >= 0.35 mm/s, or drifted >= 0.35 mm since the grip settled). Held 0.5 s so it is seen.
        # INCIPIENT: a smaller cue (the earlier thresholds) that lasts >= 0.15 s (one noisy frame is not a slip)
        inc = c and (z > max(0.2, 2.0 * self.z_base) or rate > 0.10 or drift > 0.12)
        self.inc_t = (getattr(self, "inc_t", None) or tn) if inc else None
        if not c:
            A["slip_cls"] = "NO CONTACT"
            self.gross_until = 0.0
        elif A["slip"] or z > 0.5 or rate > 0.35 or drift > 0.35:
            A["slip_cls"] = "GROSS SLIP"
            self.gross_until = tn + 0.5
        elif tn < getattr(self, "gross_until", 0.0):
            A["slip_cls"] = "GROSS SLIP"
        elif inc and tn - self.inc_t >= 0.15:
            A["slip_cls"] = "INCIPIENT SLIP"
        else:
            A["slip_cls"] = "STICK"
        # SlipNet (the trained classifier, if the sensor runs it: --slipnet / host/models/slip.onnx) decides
        # the class; the rules above stay as the fallback. As deltact: p(any) = 1 - p(static) < 0.5 -> static,
        # else the larger of incipient / gross; the most severe class of the last 0.3 s is shown.
        P = f.get("slipnet")
        A["slipnet"] = P
        A["slip_src"] = "SlipNet" if P else "rules"
        if P and c:
            sn = "STICK" if 1.0 - P[0] < 0.5 else ("GROSS SLIP" if P[2] >= P[1] else "INCIPIENT SLIP")
            sev = {"STICK": 0, "INCIPIENT SLIP": 1, "GROSS SLIP": 2}
            self.sn_hist = [q for q in getattr(self, "sn_hist", []) if tn - q[0] <= 0.3] + [(tn, sn)]
            A["slip_cls"] = max((q[1] for q in self.sn_hist), key=sev.get)
        elif not c:
            self.sn_hist = []
        if A["slip_cls"] == "STICK" and c:
            self.z_base = 0.97 * self.z_base + 0.03 * min(z, 0.5)
        # the object holds still again (shear not moving for 0.8 s): that is the new settled grip -> drift 0
        self.still_t = (getattr(self, "still_t", None) or tn) if c and rate < 0.07 else None
        if c and self.still_t is not None and tn - self.still_t > 0.8 and drift > 0.05:
            self.s0 = (A["shear_x"], A["shear_y"])
            self.still_t = tn
        if A["slip_cls"] == "GROSS SLIP" and drift > 0.35 and rate < 0.05:
            self.s0 = (A["shear_x"], A["shear_y"])              # settled again after the slide: new reference
        # load: indented volume (mm^3) from the depth grid (cell area x depth)
        vol = 0.0
        if g is not None:
            vol = float(g.sum()) * (self.gw / g.shape[1]) * (self.gh / g.shape[0])
        A["volume"] = vol
        A["force"] = (self.fp[0] * vol ** self.fp[1] if self.fp and vol > 0 else 0.0 if self.fp
                      else vol * self.kf if self.kf else None)
        A["force_cal"] = None
        # SHEAR FORCE. Thin gel layer: F_t = (G / t) * A * delta  -> --shear-k = G/t (N/mm^3), uses the contact
        # area; or a plain linear gain --shear-gain (N/mm). Without a calibration: None (shown as 'not calibrated')
        if self.ks:
            A["shear_force"] = self.ks * A["area_mm2"] * A["shear"]
        elif self.kg:
            A["shear_force"] = self.kg * A["shear"]
        else:
            A["shear_force"] = None
        # contact shape + object class from the imprint
        P = None
        if g is not None and c:
            P = CM.patch_size(g, self.gw / g.shape[1], self.gh / g.shape[0])
        A["patch"] = P
        O = outline(g, self.gw, self.gh) if (g is not None and c) else None
        A["outline"] = O
        if P is not None:
            ll = dict(CM.moment_ll(P, self.gw, self.gh))
            ll["star"] = -8.0
            if O is not None and not O["cut"]:
                # a concave outline with several points (star, cross, ...): its own class
                ll["star"] = -0.5 * (max(0.0, O["solid"] - 0.78) / 0.04) ** 2 - (0.0 if O["tips"] >= 3 else 4.0)
                if O["solid"] < 0.8 and O["tips"] >= 3:          # concave with points: not a ball / box / line
                    for k_ in ("sphere", "cylinder", "box"):
                        ll[k_] -= 0.5 * ((0.8 - O["solid"]) / 0.04) ** 2
            if O is not None and not O["cut"] and O["aspect"] < 2.3:
                # the OUTLINE decides round vs square: a ball gives a round imprint (rectangularity ~0.79),
                # a flat face / box corner a square or rectangular one (~0.9+), even when it is small
                r_ = O["rect"]
                ll["sphere"] += -0.5 * (max(0.0, r_ - 0.82) / 0.04) ** 2
                ll["box"] = max(ll["box"], -0.5 * (max(0.0, 0.88 - r_) / 0.04) ** 2
                                - 0.5 * (max(0.0, 0.55 - P["flat"]) / 0.08) ** 2)
            if O is not None and not O["cut"] and O.get("sides", 0) >= 5:
                # a pentagon / hexagon outline with corners is a flat polygonal face, not a ball
                ll["box"] = max(ll["box"], ll["sphere"] + 2.0)
            m = max(ll.values())
            p = {k: math.exp(v - m) for k, v in ll.items()}
            s = sum(p.values())
            p = {k: v / s for k, v in p.items()}
            self.cls_ema = p if self.cls_ema is None else {k: 0.7 * self.cls_ema.get(k, 0.0) + 0.3 * p[k] for k in p}
            A["cls"] = self.cls_ema
            A["radius"] = (1.0 / abs(P["kbig"])) if P.get("ok_curv") and abs(P["kbig"]) > 1e-3 else None
        else:
            if not c:
                self.cls_ema = None
            A["cls"] = self.cls_ema
            A["radius"] = None
        # PRESS DYNAMICS: load rate (pressing / holding / releasing) and the CONTACT GROWTH exponent:
        # log(area) vs log(depth) while pressing - point contact (ball, Hertz) ~1, line (cylinder) ~0.5,
        # flat face ~0.2 (it is in contact at once)
        now = time.monotonic() if now is None else now
        self.hist = [h_ for h_ in getattr(self, "hist", []) if now - h_[0] < 1.5]
        if c:
            self.hist.append((now, vol, A["depth"], A["area_frac"]))
        else:
            self.hist = []
        rate = 0.0
        if len(self.hist) >= 4 and self.hist[-1][0] - self.hist[0][0] > 0.2:
            rate = (self.hist[-1][1] - self.hist[0][1]) / (self.hist[-1][0] - self.hist[0][0])
        A["load_rate"] = rate
        self.load_rate_prev = rate
        A["phase"] = ("pressing" if rate > 2.0 else "releasing" if rate < -2.0 else "holding") if c else "-"
        # loading envelope of THIS contact: a point whenever the depth reaches a new maximum (reset on release)
        if not c:
            self.env, self.env_dmax = [], 0.0
        elif A["depth"] > 0.04 and A["area_frac"] > 0.002 and A["depth"] > getattr(self, "env_dmax", 0.0) * 1.02:
            self.env = getattr(self, "env", []) + [(math.log(A["depth"]), math.log(A["area_frac"]))]
            self.env_dmax = A["depth"]
        pts = getattr(self, "env", [])
        k = None
        if len(pts) >= 5:
            x_, y_ = np.array(pts).T
            if x_.max() - x_.min() > math.log(1.3):
                k = float(np.polyfit(x_, y_, 1)[0])
        self.k_growth = k if k is not None else (getattr(self, "k_growth", None) if c else None)
        A["k_growth"] = self.k_growth
        if self.fc and c:
            # force calibration PER OBJECT CLASS (the F(V) relation differs a lot between indenters)
            cl, key = A.get("cls") or {}, "default"
            if cl:
                kb = max(cl, key=cl.get)
                if cl[kb] > 0.6 and kb in self.fc.get("classes", {}):
                    key = kb
            ab = self.fc["classes"][key] if key != "default" else self.fc.get("default")
            if ab:
                A["force"] = ab[0] * vol ** ab[1] if vol > 0 else 0.0
                A["force_cal"] = key
            else:                                  # no MTS curve for this object (e.g. a ball): no N, mm^3
                A["force"], A["force_cal"] = None, None
        elif self.fc:
            A["force"], A["force_cal"] = (0.0, "default") if self.fc.get("default") else (None, None)
        return A


# ------------------------------------------------------------------------------------------------ 3-D view
def surface3d(g, w, h, view, gw=25.0, gh=32.0):
    """the depth grid as a lit 3-D relief (contact depth drawn UP = +Z, coloured by depth), with a floor grid, the gel outline and an XYZ
    axis gizmo; 'mesh' adds the wireframe. Painter's algorithm."""
    img = np.full((h, w, 3), PANEL, np.uint8)
    yaw, pit = math.radians(view["yaw"]), math.radians(view["pitch"])
    cy_, sy_, cp_, sp_ = math.cos(yaw), math.sin(yaw), math.cos(pit), math.sin(pit)
    sc = view["zoom"] * min(w, h * 1.3) * 0.78
    ox, oy = w * 0.47, h * 0.50

    def proj(X, Y, Z):
        xr = X * cy_ - Y * sy_
        yr = X * sy_ + Y * cy_
        return ox + xr * sc, oy + (yr * sp_ - Z * cp_) * sc, -yr * cp_ - Z * sp_   # distance: front + high = near

    # floor grid (Z = -0.12 under the gel), 1.6 x the gel size, lines every 5 mm
    fz = -0.12
    ext = 0.8
    for k in np.arange(-ext, ext + 1e-6, 5.0 / gw):
        for a, b in (((k, -ext), (k, ext)), ((-ext, k), (ext, k))):
            p0, p1 = proj(a[0], a[1], fz), proj(b[0], b[1], fz)
            cv2.line(img, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), GRID, 1, cv2.LINE_AA)
    xe, ye = 0.5, 0.5 * gh / gw
    if g is None:
        g = np.zeros((8, 8), np.float32)
    g = np.clip(cv2.GaussianBlur(np.nan_to_num(g.astype(np.float32)), (0, 0), 0.7), 0, None)
    C = 48
    R = max(8, int(round(C * gh / gw)))
    g = np.clip(cv2.resize(g, (C, R), interpolation=cv2.INTER_CUBIC), 0, None)
    ys, xs = np.mgrid[0:R, 0:C].astype(np.float32)
    X = (xs / (C - 1) - 0.5)
    Y = (ys / (R - 1) - 0.5) * (gh / gw)
    pk = float(g.max())
    Z = g / max(pk, 0.05) * 0.22 * view["ex"]          # imprint drawn upward (relief)
    u, v, zv = proj(X, Y, Z)
    # gel side walls down to the floor (thin slab)
    corners = [(-xe, -ye), (xe, -ye), (xe, ye), (-xe, ye)]
    walls = []
    for i in range(4):
        (x1, y1), (x2, y2) = corners[i], corners[(i + 1) % 4]
        P = [proj(x1, y1, 0), proj(x2, y2, 0), proj(x2, y2, -0.05), proj(x1, y1, -0.05)]
        walls.append((sum(p[2] for p in P) / 4, np.array([[p[0], p[1]] for p in P], np.int32), i))
    for _, pts, i in sorted(walls, key=lambda q: -q[0]):
        cv2.fillConvexPoly(img, pts, tint(DIM, 0.55) if i % 2 else tint(DIM, 0.75), cv2.LINE_AA)
    gy, gx = np.gradient(Z)
    nrm = np.dstack([-gx * (C - 1), -gy * (C - 1), np.ones_like(Z)])
    nrm /= np.linalg.norm(nrm, axis=2, keepdims=True)
    L = np.array([-0.45, -0.6, 0.66]); L /= np.linalg.norm(L)
    shade = np.clip(nrm @ L, 0, 1)
    lut = heat_lut().astype(np.float32)
    gel = np.array([214, 216, 220], np.float32)          # light gel, contact coloured by depth
    # all quads at once (vectorised): corner points, colour; then one fill per quad, far to near
    U = np.stack([u[:-1, :-1], u[:-1, 1:], u[1:, 1:], u[1:, :-1]], -1)
    Vv = np.stack([v[:-1, :-1], v[:-1, 1:], v[1:, 1:], v[1:, :-1]], -1)
    PTS = np.stack([U, Vv], -1).reshape(-1, 4, 2).astype(np.int32)
    tq = ((g[:-1, :-1] + g[:-1, 1:] + g[1:, 1:] + g[1:, :-1]) / 4.0 / max(pk, 1e-6)).ravel()
    sq = ((shade[:-1, :-1] + shade[:-1, 1:] + shade[1:, 1:] + shade[1:, :-1]) / 4.0).ravel()
    aq = np.clip((tq - 0.03) * 5.0, 0, 1) if pk > 0.02 else np.zeros_like(tq)
    COL = (gel[None] * (1 - aq[:, None]) + lut[(np.clip(tq, 0, 1) * 255).astype(int)] * aq[:, None]) \
        * (0.35 + 0.75 * sq[:, None])
    COL = np.clip(COL, 0, 255).astype(np.uint8)
    keys = (zv[:-1, :-1] + zv[1:, 1:]).ravel()
    mesh = view.get("mesh")
    for q in np.argsort(-keys):
        col = (int(COL[q, 0]), int(COL[q, 1]), int(COL[q, 2]))
        cv2.fillConvexPoly(img, PTS[q], col, cv2.LINE_8)
        if mesh:
            r, cc = divmod(int(q), C - 1)
            if r % 2 == 0 and cc % 2 == 0:
                cv2.polylines(img, [PTS[q]], True, (col[0] * 3 // 4, col[1] * 3 // 4, col[2] * 3 // 4), 1, cv2.LINE_AA)
    # XYZ gizmo (bottom right), turns with the view
    gx0, gy0, gl = w - 60, h - 50, 30
    for vec, col, lab in (((1, 0, 0), RED, "X"), ((0, 1, 0), GREEN, "Y"), ((0, 0, 1), BLUE, "Z")):
        xr = vec[0] * cy_ - vec[1] * sy_
        yr = vec[0] * sy_ + vec[1] * cy_
        ex, ey = gx0 + xr * gl, gy0 + (yr * sp_ - vec[2] * cp_) * gl
        cv2.arrowedLine(img, (gx0, gy0), (int(ex), int(ey)), col, 2, cv2.LINE_AA, tipLength=0.22)
        text(img, lab, (ex + 4 * np.sign(ex - gx0), ey + 4), 11, col, "b", "ms")
    cv2.circle(img, (gx0, gy0), 3, TXT, -1, cv2.LINE_AA)
    return img


# ------------------------------------------------------------------------------------------------ widgets
def pad_diagram(img_full, x0, y0, w, h, A, gw, gh):
    """the gel window seen by the camera: polar guides, contact ellipse, centre, shear arrow, twist arc
    (drawn clipped to the window)"""
    img = img_full[y0:y0 + h, x0:x0 + w].copy()
    _pad_draw(img, 0, 0, w - 1, h - 1, A, gw, gh)
    flush(img)                                   # the labels drawn inside the pad (e.g. the shear value)
    m = np.zeros((h, w), np.uint8)
    rrect(m, (0, 0), (w - 1, h - 1), 255, 5)
    roi = img_full[y0:y0 + h, x0:x0 + w]
    roi[m > 0] = img[m > 0]


def _pad_draw(img, x, y, w, h, A, gw, gh):
    rrect(img, (x, y), (x + w, y + h), PANEL2, 5)
    cxp, cyp = x + w // 2, y + h // 2
    for rr in (0.18, 0.33, 0.48):
        cv2.circle(img, (cxp, cyp), int(rr * min(w, h)), GRID, 1, cv2.LINE_AA)
    cv2.line(img, (cxp, y + 4), (cxp, y + h - 4), GRID, 1)
    cv2.line(img, (x + 4, cyp), (x + w - 4, cyp), GRID, 1)
    cx, cy = x + w / 2 * (1 + A.get("cx_n", 0)), y + h / 2 * (1 + A.get("cy_n", 0))
    P, O = A.get("patch"), A.get("outline")
    if A.get("contact") and O is not None:
        poly = np.array([[x + w / 2 * (1 + px_), y + h / 2 * (1 + py_)] for px_, py_ in O["pts"]], np.int32)
        ov = img.copy()
        cv2.fillPoly(ov, [poly], GOLD, cv2.LINE_AA)
        cv2.addWeighted(ov, 0.25, img, 0.75, 0, img)
        cv2.polylines(img, [poly], True, GOLD, 2, cv2.LINE_AA)
    elif A.get("contact") and P is not None:
        ax = (max(2, int(P["len"] / 2 * w / gw)), max(2, int(P["wid"] / 2 * h / gh)))
        cv2.ellipse(img, (int(cx), int(cy)), ax, -P["theta"], 0, 360, GOLD, 2, cv2.LINE_AA)
    if A.get("contact"):
        cv2.circle(img, (int(cx), int(cy)), 4, TXT, -1, cv2.LINE_AA)
        if A["shear"] > 0.02:
            # shear arrow: clean and moderate - 30 % of the pad radius at rest, 60 % at >= 0.3 mm; value at the tip
            ux, uy = A["shear_x"] / A["shear"], A["shear_y"] / A["shear"]
            reach = 0.5 * min(w, h)
            L = reach * (0.30 + 0.30 * float(np.clip(A["shear"] / 0.3, 0.0, 1.0)))
            ex_, ey_ = cx + ux * L, cy + uy * L
            cv2.arrowedLine(img, (int(cx), int(cy)), (int(ex_), int(ey_)), ORANGE, 3, cv2.LINE_AA, tipLength=0.22)
            lab = (f"{A['shear_force']:.2f} N" if A.get("shear_force") is not None else f"{A['shear']:.2f} mm")
            tw_ = text_w(lab, 13, "b") + 14
            lx = int(np.clip(ex_ + (10 if ux >= 0 else -10 - tw_), x + 4, x + w - tw_ - 4))
            ly = int(np.clip(ey_ - 10, y + 4, y + h - 24))
            rrect(img, (lx, ly), (lx + tw_, ly + 20), PANEL, 9)
            rrect(img, (lx, ly), (lx + tw_, ly + 20), ORANGE, 9, fill=False)
            text(img, lab, (lx + tw_ // 2, ly + 15), 13, ORANGE, "b", "ms")
            lab = f"{A['shear']:.2f} mm" + (f" · {A['shear_force']:.2f} N" if A.get("shear_force") is not None
                                            else "")
            text(img, "shear  " + lab, (x + 10, y + h - 10), 12, ORANGE, "b")
        tw = A["twist"]
        if abs(tw) > 0.3:
            cv2.ellipse(img, (int(cx), int(cy)), (20, 20), 0, -90, -90 + float(np.clip(tw * 8, -300, 300)),
                        PURPLE, 2, cv2.LINE_AA)


def plot(img, x, y, w, h, series, cols, labels, t_span=10.0):
    panel(img, x, y, w, h, "REAL-TIME METRICS", "last 10 s")
    now = time.monotonic()
    x1, x2 = x + 120, x + w - 12
    top0, n = y + 30, len(series)
    rh = (h - 40) // n
    for k, (s, c, lab) in enumerate(zip(series, cols, labels)):
        yy = top0 + k * rh
        hh = rh - 6
        rrect(img, (x1, yy), (x2, yy + hh), PANEL2, 3)
        for j in range(1, 10):
            xx = int(x1 + (x2 - x1) * j / 10)
            cv2.line(img, (xx, yy + 2), (xx, yy + hh - 2), GRID, 1)
        pts = [(t, v) for t, v in s if now - t <= t_span]
        top = max([abs(v) for _, v in pts] + [1e-6])
        text(img, lab, (x + 12, yy + hh // 2 - 2), 11, c, "m")
        text(img, f"{pts[-1][1]:.3g}" if pts else "-", (x + 12, yy + hh // 2 + 14), 13, TXT, "b")
        if len(pts) > 1:
            P = np.array([[x2 - (x2 - x1) * (now - t) / t_span, yy + hh - 3 - (hh - 6) * max(0.0, v) / top]
                          for t, v in pts], np.int32)
            fill = np.vstack([P, [[P[-1][0], yy + hh - 1], [P[0][0], yy + hh - 1]]])
            ov = img[yy:yy + hh, x1:x2].copy()
            cv2.fillPoly(img, [fill], tuple(int(v * 0.35) for v in c))
            img[yy:yy + hh, x1:x2] = cv2.addWeighted(img[yy:yy + hh, x1:x2], 0.45, ov, 0.55, 0)
            cv2.polylines(img, [P], False, c, 2, cv2.LINE_AA)


BUTTONS = [("zero", "Zero (r)"), ("roi", "ROI (d)"), ("rec", "Record"), ("snap", "Snapshot")]


FULL = "--full" in sys.argv
NOISE_FLOOR = 0.025                                  # mm: depth below this is camera / gel noise


def draw_simple(img, S, A, W, H, HB):
    """the SIMPLE layout (default): camera tiles + a big 3-D surface on the left; on the right the contact
    state, four numbers, slip (stick / incipient / gross), and the imprint shape with the object class"""
    LW = int(W * 0.60)
    y0 = HB + 10
    tile_w = (LW - 16 - 2 * 8) // 3
    tile_h = int(tile_w * 0.72)
    tiles = S.get("tiles")
    S["tile_boxes"] = [(10 + k * (tile_w + 8) + 6, y0 + 28, tile_w - 12, tile_h - 4) for k in range(3)]
    for k, t in enumerate(["CAMERA", "FLOW", "DEPTH"]):
        x = 10 + k * (tile_w + 8)
        panel(img, x, y0, tile_w, tile_h + 30, t, f"{A.get('depth', 0):.2f} mm" if k == 2 else None)
        if tiles is not None:
            t_ = cv2.resize(tiles[k], (tile_w - 12, tile_h - 4), interpolation=cv2.INTER_AREA)
            img[y0 + 28:y0 + 28 + t_.shape[0], x + 6:x + 6 + t_.shape[1]] = t_
        else:
            text(img, "waiting for the camera ...", (x + tile_w // 2, y0 + 30 + tile_h // 2), 12, FAINT, "r", "ms")
    s_y = y0 + tile_h + 38
    s_h = H - s_y - 36
    panel(img, 10, s_y, LW - 10, s_h, "3-D CONTACT SURFACE", "drag = orbit   wheel = zoom")
    si = S.get("surf_img")
    if si is None or si.shape[:2] != (s_h - 34, LW - 22):
        si = surface3d(S.get("g_view", S.get("g")), LW - 22, s_h - 34, S["view"], S["gw"], S["gh"])
        flush(si)
        S["surf_img"] = si
    img[s_y + 28:s_y + 28 + si.shape[0], 16:16 + si.shape[1]] = si
    pill(img, 22, s_y + 52, f"peak {A.get('depth', 0):.3f} mm", DIM, 11)
    if S.get("twin") is not None:
        twin_inset(img, S, LW - 16, s_y + 36)
    S["surf_box"] = (16, s_y + 28, LW - 6, s_y + s_h)
    S["hit"].pop("mesh", None)
    S["hit"].pop("reset", None)
    # ---- right
    x0, cw = LW + 10, W - LW - 20
    y = y0
    st = A.get("state", "NO CONTACT")
    sc_ = {"NO CONTACT": DIM, "TOUCH": BLUE, "PRESS": TEAL, "SLIP": RED}[st]
    rrect(img, (x0, y), (x0 + cw, y + 64), tint(sc_, 0.10), 8)
    rrect(img, (x0, y), (x0 + cw, y + 64), sc_, 8, fill=False, th=2)
    text(img, "CONTACT", (x0 + 16, y + 22), 12, DIM, "b")
    text(img, st, (x0 + 16, y + 54), 28, sc_, "b")
    ev = "  ·  ".join(S["events"][-3:]) if S["events"] else "no events"
    pill(img, x0 + cw - 14, y + 44, ev, sc_, 11, anchor_right=True)
    y += 72
    third = (cw - 16) // 3
    nums = [("INDENTATION", f"{A.get('depth', 0):.2f} mm"),
            ("CONTACT AREA", f"{A.get('area_mm2', 0):.0f} mm²"),
            ("SHEAR", f"{A.get('shear', 0):.2f} mm" + (f" · {A['shear_force']:.2f} N"
                                                        if A.get("shear_force") is not None else "")),
            ("TWIST", f"{A.get('twist', 0):+.1f}°"),
            ("CENTRE", f"{A.get('cx_mm', 0):+.1f}, {A.get('cy_mm', 0):+.1f} mm")]
    half = (3 * third + 16 - 8) // 2                     # (no LOAD card: the force is not reliable yet)
    tw = S.get("twin")
    if tw is not None:                                    # --twin: normal force from the reverse gel twin
        nums.append(("FORCE (TWIN)", "starting …" if not tw.ready else f"{A.get('twin_F') or 0.0:.2f} N"))
    for i, (t, v) in enumerate(nums):
        if i < 3:
            cx_, cy_, ww = x0 + i * (third + 8), y, third
        elif len(nums) == 6:
            cx_, cy_, ww = x0 + (i - 3) * (third + 8), y + 66, third
        else:
            cx_, cy_, ww = x0 + (i - 3) * (half + 8), y + 66, half
        panel(img, cx_, cy_, ww, 58, t)
        text(img, v, (cx_ + 12, cy_ + 47), 21, TXT, "b")
    y += 2 * 66
    # slip
    scl = A.get("slip_cls", "NO CONTACT")
    panel(img, x0, y, cw, 84, "SLIP")
    if A.get("slipnet"):
        P_ = A["slipnet"]
        text(img, f"SlipNet  ·  static {P_[0]:.2f}  ·  incipient {P_[1]:.2f}  ·  gross {P_[2]:.2f}",
             (x0 + cw - 14, y + 20), 11, TEAL, "m", "rs")
    else:
        text(img, "rules (no SlipNet model)", (x0 + 60, y + 20), 11, FAINT, "m")
        text(img, f"score {A.get('slip_score', 0):.2f} px/s  ·  drift {A.get('shear_drift', 0):.2f} mm  ·  "
                  f"rate {A.get('shear_rate', 0):.2f} mm/s", (x0 + cw - 14, y + 20), 11, DIM, "r", "rs")
    segw = (cw - 24 - 8) // 3
    for k, (lab, key, col) in enumerate([("STICK", "STICK", GREEN), ("INCIPIENT", "INCIPIENT SLIP", ORANGE),
                                         ("GROSS SLIP", "GROSS SLIP", RED)]):
        on = scl == key
        xa = x0 + 12 + k * (segw + 4)
        rrect(img, (xa, y + 34), (xa + segw, y + 70), col if on else PANEL2, 6)
        if not on:
            rrect(img, (xa, y + 34), (xa + segw, y + 70), BORDER, 6, fill=False)
        text(img, lab, (xa + segw // 2, y + 58), 14, PANEL if on else FAINT, "b", "ms")
    y += 92
    # shape + object
    oh = H - y - 36
    panel(img, x0, y, cw, oh, "SHAPE & OBJECT")
    cls_h = 44 + 2 * 50 + 14
    ph = max(120, oh - 44 - cls_h)
    pw = int(ph * S["gw"] / S["gh"])
    pad_diagram(img, x0 + 12, y + 32, pw, ph, A, S["gw"], S["gh"])
    O, P = A.get("outline"), A.get("patch")
    tx = x0 + pw + 28
    if A.get("contact") and O is not None:
        text(img, O["label"], (tx, y + 60), 24, TXT, "b")
        text(img, f"{O['w']:.1f} × {O['h']:.1f} mm", (tx, y + 84), 14, DIM, "m")
        rows = [("orientation", f"{P['theta']:+.0f}°" if P else "–"),
                ("flatness", f"{P['flat']:.2f}  (1 = plateau)" if P else "–"),
                ("rectangularity", f"{O['rect']:.2f}  (□ 1.0 · ○ 0.79)"),
                ("edges", ("crosses the gel" if P.get("crossing") else "cut by the border" if P.get("cut")
                           else "inside") if P else "–")]
        R_, kg, phs = A.get("radius"), A.get("k_growth"), A.get("phase", "-")
        rows += [("", ""),
                 ("press phase", f"{phs}  ({A.get('load_rate', 0):+.1f} mm³/s)" if phs != "-" else "–"),
                 ("contact growth", f"area ~ depth^{kg:.2f}" if kg is not None else "pressing … (needs 1.3× depth)"),
                 ("", "(point 1.0 · line 0.5 · face 0.2)" if kg is not None else ""),
                 ("curvature", f"radius ≈ {R_:.0f} mm" if R_ else "–")]
        for k, (lab, val) in enumerate(rows):
            text(img, lab, (tx, y + 114 + 22 * k), 12, DIM)
            text(img, val, (tx + 112, y + 114 + 22 * k), 12, TEAL if lab == "press phase" and "holding" in val
                 else ORANGE if lab == "press phase" and val != "–" else TXT, "m")
    else:
        text(img, "no contact", (tx, y + 60), 18, FAINT, "m")
    cls = A.get("cls")
    best = max(cls, key=cls.get) if cls else None
    cy0 = y + 32 + ph + 12
    # object class: one compact row of four
    colw = (cw - 24 - 3 * 10) // 4
    for k, (key, lab) in enumerate([("sphere", "ball"), ("cylinder", "cylinder"), ("box", "flat / box"),
                                    ("star", "star")]):
        xx = x0 + 12 + k * (colw + 10)
        pv = cls.get(key, 0.0) if cls else 0.0
        on = key == best
        text(img, lab, (xx, cy0 + 12), 12, TXT if on else DIM, "b" if on else "r")
        text(img, f"{100 * pv:.0f}%", (xx + colw, cy0 + 12), 12, TXT if on else DIM, "b", "rs")
        bar(img, xx, cy0 + 20, colw, pv, TEAL if on else BORDER, h=7)
    # last 10 s: four small sparklines (2 x 2)
    sy0 = cy0 + 40
    cv2.line(img, (x0 + 12, sy0 - 6), (x0 + cw - 12, sy0 - 6), LINE, 1)
    sw_ = (cw - 24 - 12) // 2
    now = time.monotonic()
    for k, (key, lab, col) in enumerate([("depth", "indent mm", GOLD),
                                         ("load", "contact area mm²", GREEN),
                                         ("shear", "shear mm", ORANGE), ("slip", "slip score", RED)]):
        xx, yy = x0 + 12 + (k % 2) * (sw_ + 12), sy0 + (k // 2) * 50
        pts = [(t, v) for t, v in S["hist"][key] if now - t <= 10.0]
        text(img, lab, (xx, yy + 10), 11, col, "m")
        text(img, f"{pts[-1][1]:.3g}" if pts else "–", (xx + sw_, yy + 10), 11, TXT, "b", "rs")
        gx0, gy0, gw_, gh_ = xx, yy + 15, sw_, 28
        rrect(img, (gx0, gy0), (gx0 + gw_, gy0 + gh_), PANEL2, 3)
        if len(pts) > 1:
            top = max(abs(v) for _, v in pts) or 1e-6
            Q = np.array([[gx0 + gw_ - gw_ * (now - t) / 10.0, gy0 + gh_ - 2 - (gh_ - 4) * max(0.0, v) / top]
                          for t, v in pts], np.int32)
            cv2.polylines(img, [Q], False, col, 2, cv2.LINE_AA)


def twin_inset(img, S, x1, y0):
    """small pressure map from the reverse twin, top-right of the 3-D panel (x1 = right edge)"""
    tw = S["twin"]; r = tw.result
    ih = 150; iw = int(ih * S["gw"] / S["gh"])
    x0 = x1 - iw - 12
    rrect(img, (x0 - 8, y0), (x1, y0 + ih + 44), PANEL, 6)
    rrect(img, (x0 - 8, y0), (x1, y0 + ih + 44), BORDER, 6, fill=False)
    p = None if r is None else r.get("p")
    if p is not None and float(p.max()) > 0:
        pk = float(p.max())
        im = cv2.applyColorMap(np.clip(255 * p / pk, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        img[y0 + 22:y0 + 22 + ih, x0:x0 + iw] = cv2.resize(im, (iw, ih), interpolation=cv2.INTER_NEAREST)
        sub = f"{r['Fz']:.2f} N  ·  peak {1000 * pk:.0f} kPa"
    else:
        cv2.rectangle(img, (x0, y0 + 22), (x0 + iw, y0 + 22 + ih), (0, 0, 0), -1)
        sub = tw.err or ("building gel model …" if not tw.ready else "no contact")
    text(img, "PRESSURE (twin)", (x0, y0 + 16), 10, DIM, "b")
    text(img, sub, (x0, y0 + ih + 38), 11, TXT, "m")


def paste_tiles(img, S):
    """between full redraws: only the three camera tiles are refreshed (cheap)"""
    tiles, boxes = S.get("tiles"), S.get("tile_boxes")
    if tiles is None or not boxes:
        return img
    for t_, (x, y, w, h) in zip(tiles, boxes):
        img[y:y + h, x:x + w] = cv2.resize(t_, (w, h), interpolation=cv2.INTER_AREA)
    return img


def draw(S, W, H):
    A = S["A"]
    img = np.full((H, W, 3), BG, np.uint8)
    S["hit"] = {}
    # ---- header
    HB = 50
    cv2.rectangle(img, (0, 0), (W, HB), HEAD, -1)
    cv2.line(img, (0, HB), (W, HB), BORDER, 1)
    text(img, "CHROMASENSE", (16, 23), 16, TXT, "b")
    text(img, "OPTICAL-TACTILE SENSOR", (16 + text_w("CHROMASENSE", 16, "b") + 12, 23), 13, DIM, "m")
    ok = S.get("online", True)
    cv2.circle(img, (20, 37), 4, GREEN if ok else RED, -1, cv2.LINE_AA)
    pf = S.get("perf") or {}
    text(img, f"{'Connected' if ok else 'No sensor data'}  ·  cam {A.get('fps', 0):.0f} fps  ·  "
              f"view {pf.get('view', 0):.0f}  ·  data {pf.get('feat', 0):.0f}  ·  gui {pf.get('gui', 0):.0f} fps  ·  "
              f"draw {pf.get('draw', 0):.0f} ms  ·  {S['src']}", (30, 41), 11, DIM)
    bx = W - 14
    for key, lab in reversed(BUTTONS):
        on = key == "rec" and S.get("rec") is not None
        lab_ = ("● Recording" if on else lab)
        bw = text_w(lab_, 12, "m") + 26
        x0 = bx - bw
        rrect(img, (x0, 12), (bx, 38), tint(RED, 0.15) if on else PANEL2, 6)
        rrect(img, (x0, 12), (bx, 38), RED if on else BORDER, 6, fill=False)
        text(img, lab_, (x0 + 13, 30), 12, RED if on else TXT, "m")
        S["hit"][key] = (x0, 12, bx, 38)
        bx = x0 - 8
    if not FULL:
        draw_simple(img, S, A, W, H, HB)
    else:
        # ---- left column
        LW = int(W * 0.58)
        y0 = HB + 10
        tile_w = (LW - 16 - 2 * 8) // 3
        tile_h = int(tile_w * 0.75)
        titles = ["SPECKLE PATTERN", "FLOW FIELD", "DEPTH MAP"]
        tiles = S.get("tiles")
        for k in range(3):
            x = 10 + k * (tile_w + 8)
            panel(img, x, y0, tile_w, tile_h + 30, titles[k],
                  f"max {A.get('depth', 0):.3f} mm" if k == 2 else None)
            if tiles is not None:
                t_ = cv2.resize(tiles[k], (tile_w - 12, tile_h - 4), interpolation=cv2.INTER_AREA)
                img[y0 + 28:y0 + 28 + t_.shape[0], x + 6:x + 6 + t_.shape[1]] = t_
            else:
                text(img, "waiting for the camera ...", (x + tile_w // 2, y0 + 30 + tile_h // 2), 12, FAINT, "r", "ms")
        plot_h = int(H * 0.23)
        s_y = y0 + tile_h + 38
        s_h = H - s_y - plot_h - 18 - 26
        panel(img, 10, s_y, LW - 10, s_h, "3-D CONTACT SURFACE", None)
        si = S.get("surf_img")
        if si is None or si.shape[:2] != (s_h - 34, LW - 22):
            si = surface3d(S.get("g_view", S.get("g")), LW - 22, s_h - 34, S["view"], S["gw"], S["gh"])
            flush(si)
            S["surf_img"] = si
        img[s_y + 28:s_y + 28 + si.shape[0], 16:16 + si.shape[1]] = si
        pk = A.get("depth", 0.0)
        pill(img, 22, s_y + 52, f"Peak {pk:.3f} mm (height exaggerated)", DIM, 10)
        # 3-D toolbar
        bx = LW - 10
        for key, lab in (("reset", "Reset"), ("mesh", "Mesh")):
            on = key == "mesh" and S["view"].get("mesh")
            bw = text_w(lab, 11, "m") + 20
            rrect(img, (bx - bw, s_y + 8), (bx, s_y + 28), PANEL2, 5)
            rrect(img, (bx - bw, s_y + 8), (bx, s_y + 28), TEAL if on else BORDER, 5, fill=False)
            text(img, lab, (bx - bw + 10, s_y + 23), 11, TEAL if on else TXT, "m")
            S["hit"][key] = (bx - bw, s_y + 8, bx, s_y + 28)
            bx -= bw + 6
        text(img, "drag = orbit   wheel = zoom", (bx - 8, s_y + 23), 11, FAINT, "r", "rs")
        S["surf_box"] = (16, s_y + 28, LW - 6, s_y + s_h)
        plot(img, 10, H - plot_h - 36, LW - 10, plot_h,
             [S["hist"]["depth"], S["hist"]["load"], S["hist"]["shear"], S["hist"]["slip"]],
             [GOLD, GREEN, ORANGE, RED], ["Indent mm", "Load mm³" if A.get("force") is None else "Force N",
                                         "Shear mm", "Slip score"])
        # ---- right column
        x0, cw = LW + 10, W - LW - 20
        y = y0
        st = A.get("state", "NO CONTACT")
        sc_ = {"NO CONTACT": DIM, "TOUCH": BLUE, "PRESS": TEAL, "SLIP": RED}[st]
        glow = img.copy()
        rrect(glow, (x0 - 3, y - 3), (x0 + cw + 3, y + 78), sc_, 10)
        img[:] = cv2.addWeighted(glow, 0.18, img, 0.82, 0)
        rrect(img, (x0, y), (x0 + cw, y + 75), tint(sc_, 0.10), 8)
        rrect(img, (x0, y), (x0 + cw, y + 75), sc_, 8, fill=False, th=2)
        text(img, "CONTACT STATE", (x0 + 14, y + 22), 11, DIM, "b")
        text(img, st, (x0 + 14, y + 60), 30, sc_, "b")
        ev = "  ·  ".join(S["events"][-3:]) if S["events"] else "no events"
        pill(img, x0 + cw - 14, y + 52, ev, sc_, 11, anchor_right=True)
        y += 87
        half = (cw - 8) // 2
        rows = [
            ("NORMAL LOAD", (f"{A['force']:.2f} N" if A.get("force") is not None else f"{A.get('volume', 0):.2f} mm³"),
             "indented volume" + ("" if A.get("force") is None else " × calibration"), min(1, A.get("volume", 0) / 20)),
            ("INDENTATION", f"{A.get('depth', 0):.3f} mm", "deepest point of the gel", A.get("depth", 0) / 1.0),
            ("CONTACT AREA", f"{A.get('area_mm2', 0):.0f} mm²", f"{100 * A.get('area_frac', 0):.0f} % of the gel window",
             A.get("area_frac", 0)),
            ("CONTACT CENTRE", f"{A.get('cx_mm', 0):+.1f}, {A.get('cy_mm', 0):+.1f} mm", "x right, y down", None),
            ("SHEAR", f"{A.get('shear', 0):.2f} mm", f"x {A.get('shear_x', 0):+.2f}, y {A.get('shear_y', 0):+.2f} mm",
             A.get("shear", 0) / 1.0),
            ("TWIST", f"{A.get('twist', 0):+.1f}°", "rotation about the contact normal", abs(A.get("twist", 0)) / 10),
        ]
        ch = 70
        for i, (t, val, sub, fr) in enumerate(rows):
            cx_ = x0 + (i % 2) * (half + 8)
            cy_ = y + (i // 2) * (ch + 8)
            panel(img, cx_, cy_, half, ch, t)
            text(img, val, (cx_ + 12, cy_ + 47), 19, TXT, "b")
            text(img, sub, (cx_ + 12, cy_ + 63), 10, FAINT)
            if fr is not None:
                bar(img, cx_ + half - 92, cy_ + 12, 80, fr, GOLD)
        y += 3 * (ch + 8)
        scl = A.get("slip_cls", "NO CONTACT")
        scol = {"STICK": GREEN, "INCIPIENT SLIP": ORANGE, "GROSS SLIP": RED}.get(scl, DIM)
        panel(img, x0, y, cw, 50, "SLIP STATE  ·  slip score + shear / indentation")
        text(img, f"score {A.get('slip_score', 0):.2f} px/s   ·   shear/indent {A.get('shear_ratio', 0):.2f}",
             (x0 + 12, y + 40), 10, DIM)
        segs = [("STICK", GREEN), ("INCIPIENT", ORANGE), ("GROSS", RED)]
        sx0, sw = x0 + 250, (cw - 250 - 150) // 3
        for k, (lab, col) in enumerate(segs):
            on = scl.startswith(lab)
            xa = sx0 + k * (sw + 4)
            rrect(img, (xa, y + 14), (xa + sw, y + 36), tint(col, 0.85) if on else PANEL2, 5)
            text(img, lab, (xa + sw // 2, y + 30), 11, PANEL if on else FAINT, "b", "ms")
        pill(img, x0 + cw - 14, y + 32, scl, scol, 12, anchor_right=True)
        y += 58
        sh_h = 176
        panel(img, x0, y, cw, sh_h, "CONTACT SHAPE  ·  outline of the imprint")
        ph = sh_h - 42
        pw = int(ph * S["gw"] / S["gh"])
        pad_diagram(img, x0 + 12, y + 32, pw, ph, A, S["gw"], S["gh"])
        P = A.get("patch")
        tx = x0 + pw + 34
        O = A.get("outline")
        if P is not None:
            for k, (lab, val) in enumerate([("outline", (f"{O['label']}   (rect {O['rect']:.2f}, {O['corners']} corners)"
                                                         if O else "–")),
                                           ("size", f"{O['w']:.1f} × {O['h']:.1f} mm" if O else
                                            f"{P['len']:.1f} × {P['wid']:.1f} mm"),
                                           ("orientation", f"{P['theta']:+.0f}°"),
                                           ("flatness", f"{P['flat']:.2f}  (1 = plateau)"),
                                           ("edges", "crosses the gel" if P.get("crossing") else
                                            "cut by the border" if P.get("cut") else "inside")]):
                text(img, lab, (tx, y + 50 + 21 * k), 12, DIM)
                text(img, val, (tx + 110, y + 50 + 21 * k), 12, TXT, "m")
        else:
            text(img, "no contact", (tx, y + 60), 13, FAINT)
        y += sh_h + 8
        oc_h = H - y - 36
        panel(img, x0, y, cw, oc_h, "CONTACT OBJECT CLASSIFICATION  ·  imprint-based")
        cls = A.get("cls")
        best = max(cls, key=cls.get) if cls else None
        for k, (key, lab) in enumerate([("sphere", "ball / round tip"), ("cylinder", "cylinder / edge / line"),
                                        ("box", "flat face / box (square)"), ("star", "star / shaped object")]):
            yy = y + 46 + 24 * k
            pv = cls.get(key, 0.0) if cls else 0.0
            text(img, lab, (x0 + 12, yy + 5), 12, TXT if key == best else DIM, "m" if key == best else "r")
            bar(img, x0 + 190, yy - 3, cw - 260, pv, TEAL if key == best else BORDER, h=8,
                grad=GREEN if key == best else None)
            text(img, f"{100 * pv:.0f}%", (x0 + cw - 14, yy + 5), 12, TXT, "b", "rs")
        cv2.line(img, (x0 + 12, y + 46 + 24 * 4 - 6), (x0 + cw - 12, y + 46 + 24 * 4 - 6), LINE, 1)
        yy = y + 46 + 24 * 4 + 14
        R, kg, phs = A.get("radius"), A.get("k_growth"), A.get("phase", "-")
        for k, (lab, val, col) in enumerate([
                ("imprint curvature", f"radius ≈ {R:.0f} mm  (rough: gel depth ≈ mm)" if R else "–", TXT),
                ("contact growth", f"area ~ depth^{kg:.2f}   (point 1.0 / line 0.5 / face 0.2)" if kg is not None
                 else "press slowly to measure", TXT),
                ("press phase", f"{phs}  ({A.get('load_rate', 0):+.1f} mm³/s)" if phs != "-" else "–",
                 TEAL if phs == "holding" else ORANGE if phs != "-" else FAINT)]):
            text(img, lab, (x0 + 12, yy + 20 * k), 12, DIM)
            text(img, val, (x0 + 190, yy + 20 * k), 12, col, "m")
    # ---- footer
    cv2.line(img, (0, H - 26), (W, H - 26), BORDER, 1)
    text(img, "Hotkeys:  [R] baseline   [D] ROI   [A] arrows   [F] refine   [C] save sliders   [Space] pause   "
              "[Q] quit", (14, H - 9), 11, FAINT)
    rec = S.get("rec")
    text(img, (f"Recording → {os.path.basename(rec[2])}" if rec else S.get("status", "System status: nominal")),
         (W - 14, H - 9), 11, RED if rec else FAINT, "r", "rs")
    return flush(img)


# ------------------------------------------------------------------------------------------------ sources
def free_camera(usb):
    """a camera process left over from an earlier run (Ctrl+C, closed window) keeps the camera open and the
    next run gets 'select() timeout' / 'can't capture by name'. Find every process that has this camera's
    /dev/videoN open (via /proc/*/fd) and stop it."""
    import glob
    import signal
    if not usb:
        return
    devs = glob.glob(f"/dev/v4l/by-id/usb-{usb}_Tactile*video-index*") or glob.glob(f"/dev/v4l/by-id/*{usb}*")
    real = {os.path.realpath(d) for d in devs}
    if not real:
        return
    me, hit = os.getpid(), []
    for fd in glob.glob("/proc/[0-9]*/fd/*"):
        try:
            if os.path.realpath(fd) in real:
                pid = int(fd.split("/")[2])
                if pid != me and pid not in hit:
                    hit.append(pid)
        except (OSError, ValueError):
            pass
    for sig in (signal.SIGTERM, signal.SIGKILL):
        alive = []
        for pid in hit:
            try:
                os.kill(pid, sig)
                alive.append(pid)
            except (ProcessLookupError, PermissionError):
                pass
        if not alive:
            break
        print(f"[GUI] {usb} was still held by an old process {alive}: stopped it", flush=True)
        time.sleep(0.8)
        hit = [p_ for p_ in alive if os.path.exists(f"/proc/{p_}")]


class Live:
    """starts the sensor program for ONE camera and receives its camera panel + features"""

    def __init__(self, usb, extra, grid_n=64):
        self.emb, self.f, self.g, self.events = None, {}, None, collections.deque(maxlen=20)
        self.new_f = False
        self.es = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.fs = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        for s in (self.es, self.fs):
            try:
                s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 << 20)
            except OSError:
                pass
            s.bind(("127.0.0.1", 0))
            s.settimeout(0.5)
        ep, fp = self.es.getsockname()[1], self.fs.getsockname()[1]
        cmd = [sys.executable, os.path.join(HERE, "run_sensor_dual.py"), "single", f"--usb={usb}",
               f"--embed={ep}", "--embed-tiles", "--embed-w=960", f"--udp=127.0.0.1:{fp}", f"--udp-grid={grid_n}"] + extra
        # one camera only: the sensor's 3-camera defaults (display 10 Hz, depth 7.5 Hz) make the view choppy
        if not any(a_.startswith("--display-hz=") for a_ in extra):
            cmd.append("--display-hz=30")
        if not any(a_.startswith("--depth-hz=") for a_ in extra):
            cmd.append("--depth-hz=20")
        # the trained slip classifier: host/models/slip.onnx (or .npz) is used when it is there
        if not any(a_.startswith("--slipnet=") for a_ in extra) and "--no-slipnet" not in sys.argv:
            hm = os.path.expanduser("~")
            for m_ in (os.path.join(HERE, "models", "slip.onnx"), os.path.join(HERE, "models", "slip.npz"),
                       os.path.join(hm, "slip_run4", "slip.onnx"), os.path.join(hm, "slip.onnx"),
                       os.path.join(hm, "Downloads", "slip_run4", "slip.onnx"),
                       os.path.join(hm, "Downloads", "CSI-Camera", "files", "RUN_SENSORv2", "slip_run4", "slip.onnx")):
                if os.path.exists(m_):
                    cmd.append(f"--slipnet={m_}")
                    break
            else:
                print("[SLIPNET] no model found -> slip class from the rules. Copy slip.onnx to "
                      f"{os.path.join(HERE, 'models')}/ (or --slipnet=PATH after '--')", flush=True)
        free_camera(usb)
        print("[SENSOR] starting:", " ".join(cmd[1:]), flush=True)
        # own process group: closing the GUI stops the sensor AND its camera processes together
        self.p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                                  start_new_session=True)
        self.usb = usb
        import atexit
        import signal
        atexit.register(self.close)
        for sg in (signal.SIGTERM, signal.SIGHUP):          # terminal closed / killed: still free the camera
            try:
                signal.signal(sg, lambda *_: sys.exit(0))
            except (ValueError, OSError):
                pass
        self.cmd = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.stop = False
        for fn in (self._rx_emb, self._rx_feat, self._rx_log):
            threading.Thread(target=fn, daemon=True).start()

    def _rx_log(self):
        for line in self.p.stdout:
            print("[SENSOR]", line.rstrip(), flush=True)

    def _rx_emb(self):
        asm = {}
        while not self.stop:
            try:
                d, _ = self.es.recvfrom(65535)
            except socket.timeout:
                continue
            except OSError:
                return
            if d[:3] == b"EMB" and len(d) > 7:
                fid, i, n = int.from_bytes(d[3:5], "big"), d[5], d[6]
                if asm.get("id") != fid:
                    asm = {"id": fid}
                asm[i] = d[7:]
                if not all(j in asm for j in range(n)):
                    continue
                d = b"".join(asm[j] for j in range(n))
                asm = {}
            im = cv2.imdecode(np.frombuffer(d, np.uint8), cv2.IMREAD_COLOR)
            if im is not None:
                self.emb = im
                self.n_emb = getattr(self, "n_emb", 0) + 1

    def _rx_feat(self):
        while not self.stop:
            try:
                d, _ = self.fs.recvfrom(65535)
            except socket.timeout:
                continue
            except OSError:
                return
            try:
                m = json.loads(d.decode())
            except ValueError:
                continue
            self.f = m
            self.g = decode_grid(m.get("grid")) if m.get("grid") else (np.zeros((8, 8), np.float32)
                                                                      if not m.get("contact") else self.g)
            for e in m.get("events") or []:
                self.events.append(e)
            self.n_feat = getattr(self, "n_feat", 0) + 1
            self.new_f = True

    def key(self, ch):
        try:
            self.cmd.sendto(f"key {ch}".encode(), ("127.0.0.1", 9871))
        except OSError:
            pass

    def alive(self):
        return self.p.poll() is None

    def close(self):
        import signal
        self.stop = True
        try:
            pg = os.getpgid(self.p.pid)
        except (ProcessLookupError, OSError):
            pg = None
        for sig, wait in ((signal.SIGTERM, 3), (signal.SIGKILL, 1)):
            try:
                if pg is not None:
                    os.killpg(pg, sig)                 # the sensor + its camera processes
                elif self.p.poll() is None:
                    self.p.send_signal(sig)
            except (ProcessLookupError, PermissionError):
                break
            try:
                self.p.wait(wait)
                time.sleep(0.3)
                if pg is not None:
                    os.killpg(pg, 0)                   # anyone of the group still there?
                else:
                    break
            except (subprocess.TimeoutExpired, ProcessLookupError, PermissionError):
                if sig == signal.SIGKILL:
                    break
                continue
        free_camera(getattr(self, "usb", ""))


class Demo:
    """no camera: a synthetic press of a ball, a cylinder, a flat square punch and a star"""

    def __init__(self, gw, gh):
        self.gw, self.gh, self.t0 = gw, gh, time.monotonic()
        self.events, self.new_f, self.f, self.g, self.emb = collections.deque(maxlen=20), True, {}, None, None
        rng = np.random.default_rng(1)
        pal = rng.integers(40, 255, (60, 80, 3), dtype=np.uint8)          # colour patches like the gel pattern
        self.speck = cv2.GaussianBlur(cv2.resize(pal, (320, 240), interpolation=cv2.INTER_NEAREST), (0, 0), 0.6)
        self.was = False

    def step(self, now=None):
        t = ((time.monotonic() if now is None else now) - self.t0) % 24.0
        cyl, sq, star = 6.0 <= t < 12.0, 12.0 <= t < 18.0, t >= 18.0
        tt = t % 6.0
        press = float(np.clip(min(tt - 0.5, 4.5 - tt), 0, 1.2) / 1.2) if 0.5 < tt < 4.5 else 0.0
        R, C = 40, 32
        yy, xx = np.mgrid[0:R, 0:C].astype(np.float32)
        slide = 0.0 if tt < 2.5 else min(1.0, (tt - 2.5) / 1.2)
        cx, cy = 16 + 3 * slide, 19 - 1.5 * slide
        if star:                                           # a 5-point star stamp
            ang_ = np.arctan2((yy - cy) * 25 / 32 * 32 / 40, (xx - cx))
            rr = np.hypot((xx - cx), (yy - cy) * 32 / 40)
            rmax = 4.0 + 5.5 * (0.5 + 0.5 * np.cos(5 * ang_))
            g = 0.25 * press * cv2.GaussianBlur((rr < rmax).astype(np.float32), (0, 0), 0.8)
        elif sq:                                           # flat square punch, ~11 x 11 mm, slightly tilted
            th = math.radians(10)
            u = (xx - cx) * math.cos(th) + (yy - cy) * math.sin(th)
            v = -(xx - cx) * math.sin(th) + (yy - cy) * math.cos(th)
            box = ((np.abs(u) < 7.0) & (np.abs(v) < 6.0 * 32 / 25 * 0.75)).astype(np.float32)
            g = 0.30 * press * cv2.GaussianBlur(box, (0, 0), 0.9) * (1 + 0.06 * np.sin(xx * 1.7) * np.cos(yy * 1.3))
        elif cyl:
            th = math.radians(25)
            dperp = -(xx - cx) * math.sin(th) + (yy - cy) * math.cos(th)
            g = 0.32 * press * np.exp(-dperp ** 2 / (2 * (0.8 + 3.0 * math.sqrt(press)) ** 2))
        else:
            g = 0.36 * press * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * (1.0 + 4.0 * math.sqrt(press)) ** 2))
        g = (g * (g > 0.02)).astype(np.float32)
        c = press > 0.08
        if c and not self.was:
            self.events.append("touch")
        if self.was and not c:
            self.events.append("release")
        self.was = c
        slip = c and 2.5 < tt < 3.7
        if 2.5 < tt < 2.56 and c:
            self.events.append("slip_start")
        self.f = dict(contact=float(c), area_frac=float((g > 0.3 * max(1e-6, g.max())).mean()),
                      cx=(cx / (C - 1)) * 2 - 1, cy=(cy / (R - 1)) * 2 - 1, depth_max_mm=float(g.max()),
                      shear_x=1.8 * slide * press, shear_y=-0.9 * slide * press,
                      twist=math.radians(4.0 * press * (1 if cyl else -1)), slip_score=9.0 if slip else 1.0 * press,
                      slip=float(slip), E=0.35, fps=30.0)
        self.g = g
        h, w = 240, 320
        gb = cv2.resize(g, (w, h))
        gy, gx = np.gradient(cv2.GaussianBlur(gb, (0, 0), 8))
        fx, fy = -gx * 900 + self.f["shear_x"] * 3, -gy * 900 + self.f["shear_y"] * 3
        mag, ang = cv2.cartToPolar(fx.astype(np.float32), fy.astype(np.float32))
        hsv = np.dstack([(ang * 90 / np.pi).astype(np.uint8), np.full_like(ang, 255, np.uint8),
                         np.clip(mag * 60, 0, 255).astype(np.uint8)])
        flow = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        dep = cv2.applyColorMap((np.clip(gb / 0.4, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        sp = self.speck.copy()
        for yv in range(10, h, 16):
            for xv in range(10, w, 16):
                cv2.arrowedLine(sp, (xv, yv), (int(xv + fx[yv, xv] * 4), int(yv + fy[yv, xv] * 4)), (60, 230, 60), 1,
                                cv2.LINE_AA)
        self.emb = np.hstack([sp, flow, dep])
        self.new_f = True

    def key(self, ch):
        pass

    def alive(self):
        return True

    def close(self):
        pass


# ------------------------------------------------------------------------------------------------ main
REC_KEYS = ["state", "depth", "volume", "force", "shear_force", "area_mm2", "cx_mm", "cy_mm", "shear_x", "shear_y", "twist",
            "slip", "slip_score", "phase", "load_rate", "k_growth", "radius", "twin_F", "twin_area_mm2"]


def make_twin(own, gw, gh):
    """--twin [--twin-gain=1.28] [--twin-dx=0.4]: reverse gel twin (normal force + pressure map), own thread"""
    if "--twin" not in own:
        return None
    import reverse_twin
    return reverse_twin.TwinWorker(gw, gh, dx=opt(own, "twin-dx", 0.4, float),
                                   gain=opt(own, "twin-gain", reverse_twin.DEPTH_GAIN, float))


def twin_update(S, A):
    """put the newest twin result into A (twin_F in N); stale (> 1 s) or off -> None"""
    tw = S.get("twin")
    r = None if tw is None else tw.result
    ok = r is not None and time.monotonic() - r["t"] < 1.0
    A["twin_F"] = r["Fz"] if ok else None
    A["twin_area_mm2"] = r["area_mm2"] if ok else None


def main():
    args = sys.argv[1:]
    own, extra = (args[:args.index("--")], args[args.index("--") + 1:]) if "--" in args else (args, [])
    gw, gh = (float(v) for v in opt(own, "gel", "25x32").lower().split("x"))
    kf = opt(own, "force-gain", None, float)
    ks = opt(own, "shear-k", None, float)
    kgs = opt(own, "shear-gain", None, float)
    globals()["NOISE_FLOOR"] = opt(own, "noise-floor", NOISE_FLOOR, float)
    fpw = opt(own, "force-power", None)
    fpw = tuple(float(v) for v in fpw.split(",")) if fpw else None
    fcal = opt(own, "force-cal", None)
    if fcal:
        fcal = json.load(open(fcal if os.path.isabs(fcal) or os.path.exists(fcal) else os.path.join(HERE, fcal)))
    demo = "--demo" in own
    shot = opt(own, "screenshot", None)
    src = Demo(gw, gh) if demo else Live(opt(own, "usb", "camera1"), extra)
    an = Analysis(gw, gh, kf, ks, kgs, fpw, fcal)
    VIEW0 = dict(yaw=-28.0, pitch=50.0, zoom=0.66, ex=1.0, mesh=False)
    S = dict(view=dict(VIEW0), gw=gw, gh=gh, A={}, f={}, events=[], rec=None,
             hist={k: collections.deque(maxlen=600) for k in ("depth", "load", "shear", "slip")},
             src="DEMO (synthetic)" if demo else opt(own, "usb", "camera1"))
    S["twin"] = make_twin(own, gw, gh)
    W, H = (int(v) for v in opt(own, "size", "1600x900").lower().split("x"))
    logdir = os.path.join(HERE, "grasp_logs")

    def split_tiles(e):
        if e is None:
            return None
        w3 = e.shape[1] // 3
        t = [e[:, k * w3:(k + 1) * w3] for k in range(3)]
        if "--raw-depth" not in sys.argv:              # depth tile from the cleaned grid
            t[2] = depth_tile(S.get("g_view", S.get("g")), t[2].shape)
        return t

    if shot:                                     # a preview without a screen (demo frames)
        for k in range(int(opt(own, "shot-frames", "75"))):
            src.step(src.t0 + k / 25.0 + float(opt(own, "shot-t", "0")))
            S["f"], S["g"] = src.f, src.g
            S["g_view"] = view_depth(src.g, S["gw"])
            S["A"] = an(src.f, src.g, now=k / 25.0)
            if S["twin"] is not None and k == int(opt(own, "shot-frames", "75")) - 1:
                S["twin"].submit(src.g); t_w = time.monotonic()
                while time.monotonic() - t_w < 60 and (S["twin"].result is None or S["twin"].err):
                    time.sleep(0.1)
                twin_update(S, S["A"])
            now = time.monotonic()
            for key_, v_ in (("depth", S["A"]["depth"]), ("load", S["A"]["area_mm2"]), ("shear", S["A"]["shear"]),
                             ("slip", S["A"]["slip_score"])):
                S["hist"][key_].append((now - (75 - k) / 25.0, v_))
            S["events"] = list(src.events)
        S["tiles"] = split_tiles(src.emb)
        S["view"]["mesh"] = "--mesh" in own
        cv2.imwrite(shot, draw(S, W, H))
        print("wrote", shot)
        return
    WIN = "ChromaSense - one sensor"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, W, H)
    drag = {}

    def click(name):
        if name == "zero":
            src.key("r")
        elif name == "roi":
            src.key("d")
        elif name == "rec":
            if S["rec"] is None:
                os.makedirs(logdir, exist_ok=True)
                fn = os.path.join(logdir, time.strftime("sensor_%Y%m%d_%H%M%S.csv"))
                fh = open(fn, "w", newline="")
                wr = csv.writer(fh)
                wr.writerow(["t"] + REC_KEYS)
                S["rec"] = (fh, wr, fn)
                print(f"[REC] recording -> {fn}", flush=True)
            else:
                S["rec"][0].close()
                print(f"[REC] saved {S['rec'][2]}", flush=True)
                S["rec"] = None
        elif name == "snap":
            os.makedirs(logdir, exist_ok=True)
            base = os.path.join(logdir, time.strftime("snapshot_%Y%m%d_%H%M%S"))
            cv2.imwrite(base + ".png", draw(S, W, H))
            if S.get("g") is not None:
                np.save(base + "_depth_mm.npy", S["g"])
            S["status"] = f"Snapshot saved: {os.path.basename(base)}.png"
            print(f"[SNAP] {base}.png", flush=True)
        elif name == "mesh":
            S["view"]["mesh"] = not S["view"].get("mesh")
            S["surf_img"] = None
        elif name == "reset":
            S["view"].update(VIEW0, mesh=S["view"].get("mesh"))
            S["surf_img"] = None

    def on_mouse(ev, x, y, flags, _):
        V = S["view"]
        if ev == cv2.EVENT_LBUTTONDOWN:
            for name, (a, b, c, d) in S.get("hit", {}).items():
                if a <= x <= c and b <= y <= d:
                    click(name)
                    return
            bx = S.get("surf_box")
            if bx and bx[0] <= x <= bx[2] and bx[1] <= y <= bx[3]:
                drag["p"] = (x, y)
        elif ev == cv2.EVENT_LBUTTONUP:
            drag.pop("p", None)
        elif ev == cv2.EVENT_MOUSEMOVE and flags & cv2.EVENT_FLAG_LBUTTON and "p" in drag:
            V["yaw"] += (x - drag["p"][0]) * 0.4
            V["pitch"] = float(np.clip(V["pitch"] + (y - drag["p"][1]) * 0.3, 10, 89))
            drag["p"] = (x, y)
            S["surf_img"] = None
        elif ev == cv2.EVENT_MOUSEWHEEL:
            V["zoom"] = float(np.clip(V["zoom"] * (1.1 if flags > 0 else 1 / 1.1), 0.3, 3.0))
            S["surf_img"] = None
    cv2.setMouseCallback(WIN, on_mouse)
    paused, t_surf, t_feat = False, 0.0, time.monotonic()
    try:
        while True:
            now = time.monotonic()
            if demo:
                src.step()
            if not paused and src.new_f:
                src.new_f = False
                t_feat = now
                S["f"] = dict(src.f)
                g_ = None if src.g is None else src.g.astype(np.float32)
                if g_ is not None:
                    # DE-NOISE the depth grid: temporal average + a noise floor (soft threshold); flat when no contact
                    gp = S.get("_g_ema")
                    g_ = g_ if gp is None or gp.shape != g_.shape else 0.55 * g_ + 0.45 * gp
                    S["_g_ema"] = g_
                    g_ = clean_depth(np.clip(g_ - NOISE_FLOOR, 0, None))
                    if not S["f"].get("contact"):
                        g_ = np.zeros_like(g_)
                S["g"] = g_
                S["g_view"] = view_depth(g_, S["gw"])
                if S["twin"] is not None:
                    S["twin"].submit(g_)
                A = an(S["f"], S["g"])
                twin_update(S, A)
                # smooth the shown numbers a little (the classification inside an() uses the raw values)
                pa = S.get("_A_ema") or {}
                for k_ in ("depth", "volume", "force", "area_mm2", "shear", "shear_force", "twist", "cx_mm", "cy_mm"):
                    if isinstance(A.get(k_), float) and isinstance(pa.get(k_), float) and A.get("contact"):
                        A[k_] = 0.5 * A[k_] + 0.5 * pa[k_]
                S["_A_ema"] = {k_: A.get(k_) for k_ in ("depth", "volume", "force", "area_mm2", "shear", "shear_force",
                                                        "twist", "cx_mm", "cy_mm")}
                S["A"] = A
                for key_, v_ in (("depth", A["depth"]), ("load", A["area_mm2"]),
                                 ("shear", A["shear"]), ("slip", A["slip_score"])):
                    S["hist"][key_].append((now, v_))
                S["events"] = list(src.events)
                if S["rec"] is not None:
                    S["rec"][1].writerow([f"{time.time():.3f}"] + [A.get(k) if not isinstance(A.get(k), float)
                                                                    else f"{A.get(k):.5g}" for k in REC_KEYS])
            S["online"] = now - t_feat < 2.0
            if not paused:
                S["tiles"] = split_tiles(src.emb)
            if now - t_surf > 0.1 or S.get("surf_img") is None:     # the 3-D surface at 10 Hz
                t_surf = now
                S["surf_img"] = None
            emb_id = id(src.emb) if not demo else now
            full = S.get("surf_img") is None or now - S.get("_last_full", 0) > 0.1 or S.get("_base") is None \
                or FULL or demo
            if full or emb_id != S.get("_last_emb"):
                S["_last_emb"], S["_last_draw"] = emb_id, now
                t_d = time.monotonic()
                if full:                                        # everything, at most 10 Hz
                    S["_last_full"] = now
                    S["_base"] = draw(S, W, H)
                    frame = S["_base"]
                else:                                           # new camera frame only: paste the tiles
                    frame = paste_tiles(S["_base"], S)
                cv2.imshow(WIN, frame)
                pc = S.setdefault("_pc", {"t": now, "gui": 0, "draw": 0.0, "emb": 0, "feat": 0})
                pc["gui"] += 1
                pc["draw"] += time.monotonic() - t_d
                if now - pc["t"] >= 2.0:                     # measured rates, every 2 s (header + terminal)
                    dt_ = now - pc["t"]
                    ne, nf = getattr(src, "n_emb", 0), getattr(src, "n_feat", 0)
                    S["perf"] = dict(view=(ne - pc["emb"]) / dt_, feat=(nf - pc["feat"]) / dt_,
                                     gui=pc["gui"] / dt_, draw=1000 * pc["draw"] / max(pc["gui"], 1))
                    print(f"[PERF] cam {S['A'].get('fps', 0) if S.get('A') else 0:.0f} fps | view {S['perf']['view']:.1f} "
                          f"| data {S['perf']['feat']:.1f} | gui {S['perf']['gui']:.1f} fps | draw "
                          f"{S['perf']['draw']:.0f} ms", flush=True)
                    pc.update(t=now, gui=0, draw=0.0, emb=ne, feat=nf)
            k = cv2.waitKey(5) & 0xFF
            if k in (27, ord("q")):
                break
            if k == ord(" "):
                paused = not paused
            elif k in (ord("r"), ord("d"), ord("a"), ord("f"), ord("c"), ord("u")):
                src.key(chr(k))
            if not src.alive():
                print("[SENSOR] the sensor program ended", flush=True)
                break
    finally:
        if S["rec"] is not None:
            S["rec"][0].close()
        src.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
