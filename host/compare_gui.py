"""ChromaSense vs GelSight Mini - one comparison GUI.

    Tab 1  ChromaSense      (the one-sensor view of sensor_gui.py)
    Tab 2  GelSight Mini    (the same view, fed by the GelSight Mini: depth from nnmini.pt)
    Tab 3  Split view       (both side by side + a difference strip)
    Settings                (per-sensor noise floor, depth scale, contact threshold, force curve, view options;
                             'Save' writes compare_gui.json next to this file, loaded at the next start)

Both sensors go through the SAME analysis (sensor_gui.Analysis): contact, indentation, area, load, shear,
slip class, imprint shape and object class, so the numbers can be compared directly.

Run (Jetson):
    python3 host/compare_gui.py --usb=camera1 --force-cal=calib_force_mts.json
    python3 host/compare_gui.py --usb=camera1 --gs-model=~/GelsightMini/nnmini.pt --tab=split
    python3 host/compare_gui.py --demo                     # no hardware: synthetic presses on both
Options:
    --usb=camera1            ChromaSense camera          --no-cs / --no-gs   run with one sensor only
    --gel=25x32              ChromaSense gel (mm)        --force-cal=FILE    ChromaSense force curves (MTS)
    --gs-dev=/dev/videoN     GelSight device (default: found by its name 'GelSight Mini')
    --gs-model=PATH          nnmini.pt (default: ~/GelsightMini/nnmini.pt)
    --gs-remote=IP:8485      the GelSight on another computer (that computer runs gs_stream_sender.py)
    --gs-cores=4,5           CPU core(s) for the GelSight process (default: the last two cores)
    --gs-gpu                 GelSight depth maths on the GPU (CuPy; needs a SciPy that matches NumPy)
    --gs-hz=15               GelSight processing rate (own process, lower priority: the ChromaSense keeps its rate)
    --tab=cs|gs|split        start tab                   --size=1600x900
    -- ...                   everything after '--' goes to run_sensor_dual.py (ChromaSense)
Keys: 1 / 2 / 3 tabs, s settings, r zero both, space pause, q / Esc quit. Drag the 3-D view to orbit."""
import collections
import json
import math
import os
import sys
import time

import cv2
import numpy as np

import sensor_gui as SG
from sensor_gui import (BG, BORDER, DIM, FAINT, GOLD, GREEN, HEAD, LINE, ORANGE, PANEL, PANEL2, RED, TEAL, TXT,
                        BLUE, opt, panel, pill, rrect, text, text_w, tint, bar, surface3d, flush)
import gelsight_mini as GM

HERE = os.path.dirname(os.path.abspath(__file__))
CFG_FILE = os.path.join(HERE, "compare_gui.json")
HB = 76                                                   # header: tabs row + status row
COL_CS, COL_GS = GOLD, BLUE                               # sensor colours (lines, labels)

DEFAULTS = {
    "cs": {"noise_floor": 0.025, "scale": 1.0, "force_cal": True},
    "gs": {"noise_floor": 0.03, "scale": 1.0, "sign": 0, "cmin": 0.10, "rel": 0.30, "edge": 0, "gk": 2.5},
    "view": {"same_z": True, "link": True, "ex": 1.0},
}


def load_cfg():
    cfg = json.loads(json.dumps(DEFAULTS))
    try:
        for k, v in json.load(open(CFG_FILE)).items():
            cfg.setdefault(k, {}).update(v)
    except (OSError, ValueError):
        pass
    return cfg


class Chan:
    """one sensor: its source, its analysis, its GUI state"""

    def __init__(self, key, name, col, src, an, gw, gh, view, label):
        self.key, self.name, self.col, self.src, self.an = key, name, col, src, an
        self.S = dict(view=view, gw=gw, gh=gh, A={}, f={}, events=[], g=None, tiles=None, hit={},
                      hist={k: collections.deque(maxlen=600) for k in ("depth", "load", "shear", "slip")}, src=label)
        self.t_feat, self.n_feat, self.rate = 0.0, 0, 0.0
        self.rate_t, self.rate_n = time.monotonic(), 0

    def update(self, now, cfg, paused=False):
        """new features -> de-noise -> analysis (as sensor_gui's main loop)"""
        S, src, c = self.S, self.src, cfg[self.key]
        if paused or not getattr(src, "new_f", False):
            return False
        src.new_f = False
        self.t_feat = now
        self.n_feat += 1
        if self.key == "gs":
            return self._update_gs(now, c)
        f = dict(src.f)
        sc = float(c.get("scale", 1.0))
        if "depth_max_mm" in f and f["depth_max_mm"] is not None:
            f["depth_max_mm"] = float(f["depth_max_mm"]) * sc
        g = None if src.g is None else src.g.astype(np.float32) * sc
        if g is not None:
            gp = S.get("_g_ema")
            g = g if gp is None or gp.shape != g.shape else 0.8 * g + 0.2 * gp
            S["_g_ema"] = g
            g = SG.clean_depth(np.clip(g - float(c.get("noise_floor", 0.0)), 0, None))
            if not f.get("contact"):
                g = np.zeros_like(g)
        S["f"], S["g"] = f, g
        S["g_view"] = SG.view_depth(g, S["gw"])               # sharper picture (deconvolution), numbers keep g
        if not c.get("force_cal", True):
            kept = self.an.fc, self.an.fp
            self.an.fc, self.an.fp = None, None
        A = self.an(f, g)
        if not c.get("force_cal", True):
            self.an.fc, self.an.fp = kept
        pa = S.get("_A_ema") or {}
        keys = ("depth", "volume", "force", "area_mm2", "shear", "shear_force", "twist", "cx_mm", "cy_mm")
        for k in keys:
            if isinstance(A.get(k), float) and isinstance(pa.get(k), float) and A.get("contact"):
                A[k] = 0.5 * A[k] + 0.5 * pa[k]
        S["_A_ema"] = {k: A.get(k) for k in keys}
        S["A"] = A
        for k, v in (("depth", A["depth"]), ("load", A["area_mm2"]),
                     ("shear", A["shear"]), ("slip", A["slip_score"])):
            S["hist"][k].append((now, v))
        S["events"] = list(src.events)[-20:]
        return True

    def _update_gs(self, now, c):
        """GelSight Mini: its own numbers (height map + markers), not the ChromaSense analysis"""
        S, src = self.S, self.src
        sc = float(c.get("scale", 1.0))
        A = dict(src.A)
        for k in ("peak", "mean", "min", "std"):
            A[k] = A.get(k, 0.0) * sc
        A["depth"] = A["peak"] if A.get("contact") else 0.0
        A["state"] = "PRESS" if A.get("contact") else "NO CONTACT"
        g = None if src.g is None else src.g.astype(np.float32) * sc
        if g is not None:
            gp = S.get("_g_ema")
            g = g if gp is None or gp.shape != g.shape else 0.55 * g + 0.45 * gp
            S["_g_ema"] = g
            g = np.clip(g - float(c.get("noise_floor", 0.0)), 0, None)
            if not A.get("contact"):
                g = np.zeros_like(g)
        pa = S.get("_A_ema") or {}
        keys = ("peak", "mean", "std", "area_mm2", "disp_mean", "disp_max", "twist", "cx_mm", "cy_mm")
        for k in keys:
            if isinstance(A.get(k), float) and isinstance(pa.get(k), float):
                A[k] = 0.5 * A[k] + 0.5 * pa[k]
        S["_A_ema"] = {k: A.get(k) for k in keys}
        S["g"], S["A"] = g, A
        for k, v in (("depth", A["peak"]), ("load", A.get("area_mm2", 0.0)), ("shear", A.get("disp_mean", 0.0)),
                     ("slip", A.get("twist", 0.0))):
            S["hist"][k].append((now, v))
        S["events"] = list(src.events)[-20:]
        return True

    def tiles(self):
        e = self.src.emb
        if e is None:
            return None
        w3 = e.shape[1] // 3
        gv = self.S.get("g_view", self.S.get("g"))
        key = getattr(self, "_tkey", None)              # the SAME objects as last time? (kept referenced, so
        if key is not None and key[0] is e and key[1] is gv:   # a new frame can never reuse their memory / id)
            return self._tiles
        key = (e, gv)
        t = [e[:, k * w3:(k + 1) * w3] for k in range(3)]
        if self.key == "cs":                           # ChromaSense depth tile from the cleaned grid
            t[2] = SG.depth_tile(gv, t[2].shape)
        self._tkey, self._tiles = key, t
        return t

    def status(self, now):
        if now - self.rate_t >= 1.0:
            self.rate = (self.n_feat - self.rate_n) / (now - self.rate_t)
            self.rate_t, self.rate_n = now, self.n_feat
        ok = now - self.t_feat < 2.0
        st = getattr(self.src, "status", None)
        return ok, f"{'Connected' if ok else 'No data'}  ·  cam {self.S['A'].get('fps', 0):.0f} fps  ·  " \
                   f"data {self.rate:.0f}/s  ·  {self.S['src']}" + (f"  ·  {st}" if st else "")


# ------------------------------------------------------------------------------------------------ drawing
TABS = [("cs", "ChromaSense"), ("gs", "GelSight Mini"), ("split", "Split view")]
BTNS = [("settings", "Settings (s)"), ("zero", "Zero (r)"), ("rec", "Record"), ("snap", "Snapshot")]


def draw_header(img, W, G, chans, now):
    cv2.rectangle(img, (0, 0), (W, HB), HEAD, -1)
    cv2.line(img, (0, HB), (W, HB), BORDER, 1)
    text(img, "TACTILE COMPARE", (16, 31), 16, TXT, "b")
    x = 16 + text_w("TACTILE COMPARE", 16, "b") + 24
    for k, (key, lab) in enumerate(TABS):
        on = G["tab"] == key
        lab_ = f"{k + 1}  {lab}"
        bw = text_w(lab_, 13, "b") + 30
        col = COL_CS if key == "cs" else COL_GS if key == "gs" else TEAL
        rrect(img, (x, 12), (x + bw, 42), tint(col, 0.16) if on else PANEL2, 8)
        rrect(img, (x, 12), (x + bw, 42), col if on else BORDER, 8, fill=False, th=2 if on else 1)
        text(img, lab_, (x + 15, 32), 13, TXT if on else DIM, "b" if on else "m")
        G["hit"]["tab_" + key] = (x, 12, x + bw, 42)
        x += bw + 8
    bx = W - 14
    for key, lab in reversed(BTNS):
        on = (key == "rec" and G.get("rec") is not None) or (key == "settings" and G.get("settings"))
        lab_ = "● Recording" if key == "rec" and on else lab
        bw = text_w(lab_, 12, "m") + 26
        x0 = bx - bw
        c_ = RED if key == "rec" else TEAL
        rrect(img, (x0, 14), (bx, 40), tint(c_, 0.15) if on else PANEL2, 6)
        rrect(img, (x0, 14), (bx, 40), c_ if on else BORDER, 6, fill=False)
        text(img, lab_, (x0 + 13, 32), 12, c_ if on else TXT, "m")
        G["hit"][key] = (x0, 14, bx, 40)
        bx = x0 - 8
    # status row: one entry per sensor
    x = 16
    for ch in chans:
        ok, s = ch.status(now)
        cv2.circle(img, (x + 4, 61), 4, GREEN if ok else RED, -1, cv2.LINE_AA)
        text(img, ch.name, (x + 14, 65), 11, ch.col, "b")
        xx = x + 14 + text_w(ch.name, 11, "b") + 8
        text(img, s, (xx, 65), 11, DIM)
        x = xx + text_w(s, 11, "r") + 30
    pf = G.get("perf")
    if pf:
        text(img, f"gui {pf['gui']:.0f} fps  ·  draw {pf['draw']:.0f} ms" + ("  ·  PAUSED" if G.get("paused") else ""),
             (W - 16, 65), 11, FAINT, "r", "rs")


def draw_half(img, ch, x0, y0, w, h, zref):
    """a compact one-sensor column for the split view"""
    S, A = ch.S, ch.S["A"]
    rrect(img, (x0, y0), (x0 + w, y0 + h), tint(ch.col, 0.05), 10)
    rrect(img, (x0, y0), (x0 + w, y0 + h), tint(ch.col, 0.5), 10, fill=False)
    text(img, ch.name.upper(), (x0 + 14, y0 + 26), 15, ch.col, "b")
    st = A.get("state", "NO CONTACT")
    sc_ = {"NO CONTACT": DIM, "TOUCH": BLUE, "PRESS": TEAL, "SLIP": RED}.get(st, DIM)
    pill(img, x0 + w - 14, y0 + 26, st, sc_, 12, anchor_right=True)
    gel = f"gel {S['gw']:.1f} × {S['gh']:.1f} mm"
    text(img, gel, (x0 + 14 + text_w(ch.name.upper(), 15, "b") + 12, y0 + 25), 11, DIM)
    # camera tiles
    y = y0 + 40
    tw = (w - 28 - 2 * 6) // 3
    th = int(tw * 0.70)
    tiles = S.get("tiles")
    S["tile_boxes"] = []
    for k, t in enumerate(["CAMERA", "FLOW", "DEPTH"]):
        x = x0 + 14 + k * (tw + 6)
        panel(img, x, y, tw, th + 26, t, f"{A.get('depth', 0):.2f} mm" if k == 2 else None)
        box = (x + 5, y + 24, tw - 10, th - 2)
        S["tile_boxes"].append(box)
        if tiles is not None:
            img[box[1]:box[1] + box[3], box[0]:box[0] + box[2]] = cv2.resize(tiles[k], (box[2], box[3]),
                                                                              interpolation=cv2.INTER_AREA)
        else:
            text(img, "waiting ...", (x + tw // 2, y + 26 + th // 2), 12, FAINT, "r", "ms")
    y += th + 34
    # numbers (3 x 2), slip row and shape row: fixed; the 3-D view gets the rest
    num_h = 2 * 60 + 2
    slip_h, shp_h = 46, 48
    s_h = y0 + h - 12 - shp_h - slip_h - num_h - 16 - y
    panel(img, x0 + 14, y, w - 28, s_h, "3-D CONTACT SURFACE",
          "same height scale as the other sensor" if zref else "own height scale")
    si = S.get("surf_img")
    sw_, sh_ = w - 40, s_h - 32
    if si is None or si.shape[:2] != (sh_, sw_):
        si = surf(S.get("g_view", S.get("g")), sw_, sh_, S["view"], S["gw"], S["gh"], zref)
        flush(si)
        S["surf_img"] = si
    img[y + 26:y + 26 + sh_, x0 + 20:x0 + 20 + sw_] = si
    pill(img, x0 + 26, y + 50, f"peak {A.get('depth', 0):.3f} mm", DIM, 11)
    S["surf_box"] = (x0 + 20, y + 26, x0 + 20 + sw_, y + 26 + sh_)
    y += s_h + 8
    third = (w - 28 - 16) // 3
    nums = [("INDENTATION", f"{A.get('depth', 0):.2f} mm"),
            ("CONTACT AREA", f"{A.get('area_mm2', 0):.0f} mm²"),
            ("SHEAR", f"{A.get('shear', 0):.2f} mm" + (f" · {A['shear_force']:.2f} N"
                                                        if A.get("shear_force") is not None else "")),
            ("TWIST", f"{A.get('twist', 0):+.1f}°"),
            ("CENTRE", f"{A.get('cx_mm', 0):+.1f}, {A.get('cy_mm', 0):+.1f} mm")]
    half = (3 * third + 16 - 8) // 2                     # (no LOAD card: the force is not reliable yet)
    for i, (t, v) in enumerate(nums):
        if i < 3:
            cx_, cy_, ww = x0 + 14 + i * (third + 8), y, third
        else:
            cx_, cy_, ww = x0 + 14 + (i - 3) * (half + 8), y + 62, half
        panel(img, cx_, cy_, ww, 56, t)
        text(img, v, (cx_ + 12, cy_ + 45), 19, TXT, "b")
    y += num_h + 6
    # slip
    scl = A.get("slip_cls", "NO CONTACT")
    text(img, "SLIP", (x0 + 16, y + 27), 11, DIM, "b")
    segw = (w - 28 - 52 - 8) // 3
    for k, (lab, key, col) in enumerate([("STICK", "STICK", GREEN), ("INCIPIENT", "INCIPIENT SLIP", ORANGE),
                                         ("GROSS SLIP", "GROSS SLIP", RED)]):
        on = scl == key
        xa = x0 + 66 + k * (segw + 4)
        rrect(img, (xa, y + 8), (xa + segw, y + 40), col if on else PANEL2, 6)
        if not on:
            rrect(img, (xa, y + 8), (xa + segw, y + 40), BORDER, 6, fill=False)
        text(img, lab, (xa + segw // 2, y + 29), 13, PANEL if on else FAINT, "b", "ms")
    y += slip_h + 4
    # shape + object class in one row
    O, cls = A.get("outline"), A.get("cls")
    text(img, "SHAPE", (x0 + 16, y + 20), 11, DIM, "b")
    if A.get("contact") and O is not None:
        text(img, O["label"], (x0 + 66, y + 21), 15, TXT, "b")
        text(img, f"{O['w']:.1f} × {O['h']:.1f} mm", (x0 + 66, y + 40), 11, DIM, "m")
    else:
        text(img, "no contact", (x0 + 66, y + 21), 14, FAINT, "m")
    # object: only the most likely class as a word; "(unsure)" when it is below 60 %
    xc = x0 + 66 + 170
    text(img, "OBJECT", (xc, y + 20), 11, DIM, "b")
    if A.get("contact") and cls:
        best = max(cls, key=cls.get)
        name = {"sphere": "ball", "cylinder": "cylinder", "box": "flat / box", "star": "star"}.get(best, best)
        text(img, name, (xc + 62, y + 21), 15, TXT, "b")
        if cls[best] < 0.6:
            text(img, "(unsure)", (xc + 62 + text_w(name, 15, "b") + 8, y + 21), 12, ORANGE, "m")
    else:
        text(img, "–", (xc + 62, y + 21), 14, FAINT, "m")


def card(img, x, y, w, h, title, val, sub=None, px=21):
    panel(img, x, y, w, h, title)
    text(img, val, (x + 12, y + h - 13 - (12 if sub else 0)), px, TXT, "b")
    if sub:
        text(img, sub, (x + 12, y + h - 9), 11, DIM)


def gs_tiles(img, ch, x, y, tw, th, which=(0, 2), gap=8):
    """GelSight pictures: 0 camera with the marker arrows, 1 difference to the zeroed gel, 2 height map"""
    S, A = ch.S, ch.S["A"]
    tiles = S.get("tiles")
    S["tile_boxes"] = []
    labs = {0: ("CAMERA  ·  MARKERS ×5" if len(which) == 3 else "CAMERA  ·  MARKERS (arrows ×5)",
                f"{A.get('n_markers', 0)}/{A.get('n_ref', 0)}"),
            1: ("DIFFERENCE", "vs zeroed gel"),
            2: ("HEIGHT MAP", f"{max(A.get('peak', 0), 0.2):.2f} mm")}
    for k, idx in enumerate(which):
        if idx is None:                                     # an empty slot (the GelSight has no flow)
            S["tile_boxes"].append(None)
            continue
        t, r = labs[idx]
        xx = x + k * (tw + gap)
        panel(img, xx, y, tw, th + (26 if len(which) == 3 else 30), t, r)
        box = (xx + (5 if len(which) == 3 else 6), y + 24 if len(which) == 3 else y + 26,
               tw - (10 if len(which) == 3 else 12), th - 2)
        S["tile_boxes"].append(box)
        if tiles is not None:
            img[box[1]:box[1] + box[3], box[0]:box[0] + box[2]] = cv2.resize(tiles[idx], (box[2], box[3]),
                                                                              interpolation=cv2.INTER_AREA)
        else:
            text(img, "waiting ...", (xx + tw // 2, y + 30 + th // 2), 12, FAINT, "r", "ms")
    if len(which) == 2:                                     # keep tile index -> box (paste_tiles zips them)
        b = S["tile_boxes"]
        S["tile_boxes"] = [b[0], None, b[1]]
    elif len(which) == 3:                                   # -> tile index order (0 camera, 1 -, 2 height map)
        b = dict(zip(which, S["tile_boxes"]))
        S["tile_boxes"] = [b.get(0), None, b.get(2)]


def gs_surface(img, ch, x, y, w, h, zref, right="drag = orbit   wheel = zoom"):
    S, A = ch.S, ch.S["A"]
    panel(img, x, y, w, h, "3-D HEIGHT MAP", right)
    si = S.get("surf_img")
    sw_, sh_ = w - 12, h - 32
    if si is None or si.shape[:2] != (sh_, sw_):
        si = surf(S.get("g_view", S.get("g")), sw_, sh_, S["view"], S["gw"], S["gh"], zref)
        flush(si)
        S["surf_img"] = si
    img[y + 26:y + 26 + sh_, x + 6:x + 6 + sw_] = si
    pill(img, x + 12, y + 50, f"peak {A.get('peak', 0):.3f} mm", DIM, 11)
    S["surf_box"] = (x + 6, y + 26, x + 6 + sw_, y + 26 + sh_)


def gs_numbers(A):
    return [("PEAK HEIGHT", f"{A.get('peak', 0):.3f} mm"), ("MEAN", f"{A.get('mean', 0):+.3f} mm"),
            ("STD", f"{A.get('std', 0):.3f} mm"), ("MIN", f"{A.get('min', 0):+.3f} mm"),
            ("CONTACT AREA", f"{A.get('area_mm2', 0):.0f} mm²"),
            ("CENTRE", f"{A.get('cx_mm', 0):+.1f}, {A.get('cy_mm', 0):+.1f} mm")]


def gs_markers(A):
    if not A.get("n_ref"):
        return [("MARKER DISPLACEMENT", "no markers", "none found on this gel"), ("SHIFT  x, y", "–", ""),
                ("ROTATION", "–", "")]
    return [("MARKER DISPLACEMENT", f"{A.get('disp_mean', 0):.3f} mm", f"max {A.get('disp_max', 0):.3f} mm"),
            ("SHIFT  x, y", f"{A.get('shift_x', 0):+.3f}, {A.get('shift_y', 0):+.3f}", "mm, mean of all markers"),
            ("ROTATION", f"{A.get('twist', 0):+.2f}°", "fit of all markers")]


def draw_gs_full(img, ch, W, H):
    """GelSight Mini tab: what the GelSight is used for - height map + marker tracking"""
    S, A = ch.S, ch.S["A"]
    LW = int(W * 0.60)
    y0 = HB + 10
    tw = (LW - 10 - 8) // 2
    th = int(tw * 0.75)
    gs_tiles(img, ch, 10, y0, tw, th, which=(0, 2))
    sy = y0 + th + 38
    gs_surface(img, ch, 10, sy, LW - 10, H - sy - 14, None)
    x0, cw = LW + 10, W - LW - 20
    y = y0
    st = A.get("state", "NO CONTACT")
    sc_ = TEAL if st == "PRESS" else DIM
    rrect(img, (x0, y), (x0 + cw, y + 64), tint(sc_, 0.10), 8)
    rrect(img, (x0, y), (x0 + cw, y + 64), sc_, 8, fill=False, th=2)
    text(img, "CONTACT", (x0 + 16, y + 22), 12, DIM, "b")
    text(img, st, (x0 + 16, y + 54), 28, sc_, "b")
    ev = "  ·  ".join(S["events"][-3:]) if S["events"] else "no events"
    pill(img, x0 + cw - 14, y + 44, ev, sc_, 11, anchor_right=True)
    y += 76
    text(img, "HEIGHT MAP", (x0 + 2, y + 10), 12, COL_GS, "b")
    y += 18
    third = (cw - 16) // 3
    for i, (t, v) in enumerate(gs_numbers(A)):
        card(img, x0 + (i % 3) * (third + 8), y + (i // 3) * 66, third, 58, t, v)
    y += 2 * 66 + 10
    text(img, "MARKER TRACKING", (x0 + 2, y + 10), 12, COL_GS, "b")
    text(img, f"{A.get('n_markers', 0)} of {A.get('n_ref', 0)} markers tracked from the zeroed gel",
         (x0 + cw, y + 10), 11, DIM, "r", "rs")
    y += 18
    for i, (t, v, sub) in enumerate(gs_markers(A)):
        card(img, x0 + i * (third + 8), y, third, 70, t, v, sub, 19)
    y += 82
    # last 10 s
    panel(img, x0, y, cw, H - y - 14, "LAST 10 s")
    sw_ = (cw - 24 - 12) // 2
    now = time.monotonic()
    for k, (key, lab, col) in enumerate([("depth", "peak height mm", GOLD), ("shear", "marker displacement mm", ORANGE)]):
        xx, yy = x0 + 12 + k * (sw_ + 12), y + 34
        pts = [(t, v) for t, v in S["hist"][key] if now - t <= 10.0]
        text(img, lab, (xx, yy + 10), 11, col, "m")
        text(img, f"{pts[-1][1]:.3g}" if pts else "–", (xx + sw_, yy + 10), 11, TXT, "b", "rs")
        gx0, gy0, gw_, gh_ = xx, yy + 16, sw_, H - 14 - (yy + 16) - 12
        rrect(img, (gx0, gy0), (gx0 + gw_, gy0 + gh_), PANEL2, 3)
        if len(pts) > 1:
            top = max(abs(v) for _, v in pts) or 1e-6
            Q = np.array([[gx0 + gw_ - gw_ * (now - t) / 10.0, gy0 + gh_ - 2 - (gh_ - 4) * max(0.0, v) / top]
                          for t, v in pts], np.int32)
            cv2.polylines(img, [Q], False, col, 2, cv2.LINE_AA)


def draw_gs_half(img, ch, x0, y0, w, h, zref):
    S, A = ch.S, ch.S["A"]
    rrect(img, (x0, y0), (x0 + w, y0 + h), tint(ch.col, 0.05), 10)
    rrect(img, (x0, y0), (x0 + w, y0 + h), tint(ch.col, 0.5), 10, fill=False)
    text(img, ch.name.upper(), (x0 + 14, y0 + 26), 15, ch.col, "b")
    text(img, f"gel {S['gw']:.1f} × {S['gh']:.1f} mm  ·  height map + markers",
         (x0 + 14 + text_w(ch.name.upper(), 15, "b") + 12, y0 + 25), 11, DIM)
    st = A.get("state", "NO CONTACT")
    pill(img, x0 + w - 14, y0 + 26, st, TEAL if st == "PRESS" else DIM, 12, anchor_right=True)
    # SAME layout as the ChromaSense column (draw_half): 3 tiles, same 3-D panel height, same bottom block
    y = y0 + 40
    tw = (w - 28 - 2 * 6) // 3
    th = int(tw * 0.70)
    gs_tiles(img, ch, x0 + 14, y, tw, th, which=(0, 2, None), gap=6)   # side by side; 3rd slot empty
    y += th + 34
    bottom = 12 + 48 + 46 + (2 * 60 + 2) + 16             # = the ChromaSense numbers + slip + shape rows
    s_h = y0 + h - bottom - y
    gs_surface(img, ch, x0 + 14, y, w - 28, s_h, zref,
               "same height scale as the other sensor" if zref else "own height scale")
    y += s_h + 8
    # the SAME five numbers as the ChromaSense column, in the same places
    third = (w - 28 - 16) // 3
    half = (3 * third + 16 - 8) // 2
    nums = [("INDENTATION", f"{A.get('depth', 0):.2f} mm"),
            ("CONTACT AREA", f"{A.get('area_mm2', 0):.0f} mm²"),
            ("SHEAR", f"{math.hypot(A.get('shift_x', 0), A.get('shift_y', 0)):.2f} mm"),
            ("TWIST", f"{A.get('twist', 0):+.1f}°"),
            ("CENTRE", f"{A.get('cx_mm', 0):+.1f}, {A.get('cy_mm', 0):+.1f} mm")]
    for i, (t, v) in enumerate(nums):
        if i < 3:
            cx_, cy_, ww = x0 + 14 + i * (third + 8), y, third
        else:
            cx_, cy_, ww = x0 + 14 + (i - 3) * (half + 8), y + 62, half
        panel(img, cx_, cy_, ww, 56, t)
        text(img, v, (cx_ + 12, cy_ + 45), 19, TXT, "b")


def paste_tiles(img, S):
    """between full redraws: only the camera tiles (boxes may be None = tile not shown)"""
    tiles, boxes = S.get("tiles"), S.get("tile_boxes")
    if tiles is None or not boxes:
        return img
    for t_, b in zip(tiles, boxes):
        if b is not None:
            x, y, w, h = b
            img[y:y + h, x:x + w] = cv2.resize(t_, (w, h), interpolation=cv2.INTER_AREA)
    return img


def surf(g, w, h, view, gw, gh, zref=None):
    """sensor_gui.surface3d (unchanged) - with zref, both sensors' reliefs get the same height scale
    (surface3d scales the relief to its own peak, so the view's exaggeration is scaled instead)"""
    if zref and g is not None:
        pk = max(float(np.max(g)), 0.05)
        view = dict(view, ex=view["ex"] * pk / max(float(zref), 0.05))
    return surface3d(g, w, h, view, gw, gh)


def fmt(v, f="{:.2f}"):
    return "–" if v is None else f.format(v)


def draw_diff(img, chans, x0, y0, w, h):
    """the strip under the split view: only the 3 quantities both sensors measure, as two bars each
    (ChromaSense orange, GelSight blue) with one value per bar - no extra numbers"""
    a, b = chans[0].S["A"], chans[1].S["A"]
    rows = [("INDENTATION", "mm", "{:.2f}", a.get("depth") or 0.0, b.get("depth") or 0.0),
            ("CONTACT AREA", "mm²", "{:.0f}", a.get("area_mm2") or 0.0, b.get("area_mm2") or 0.0),
            ("SHEAR", "mm", "{:.2f}", a.get("shear") or 0.0, math.hypot(b.get("shift_x", 0), b.get("shift_y", 0)))]
    n = len(rows)
    cw = (w - (n - 1) * 10) // n
    for i, (lab, u, f, va, vb) in enumerate(rows):
        x = x0 + i * (cw + 10)
        panel(img, x, y0, cw, h, lab)
        top = max(abs(va), abs(vb), 1e-6)
        bw = cw - 24 - 92
        for k, (v, col, nm) in enumerate(((va, COL_CS, "CS"), (vb, COL_GS, "GS"))):
            yy = y0 + 32 + k * 19
            text(img, nm, (x + 12, yy + 9), 11, col, "b")
            bar(img, x + 36, yy, bw - 12, abs(v) / top, col, h=10)
            text(img, f"{f.format(v)} {u}", (x + cw - 12, yy + 10), 13, TXT, "b", "rs")


SETTINGS = [  # (section, cfg key, field, label, kind, step, lo, hi)
    ("ChromaSense", "cs", "noise_floor", "noise floor (mm)", "num", 0.005, 0.0, 0.2),
    ("ChromaSense", "cs", "scale", "depth scale (×)", "num", 0.05, 0.2, 5.0),
    ("ChromaSense", "cs", "force_cal", "force curve (MTS)", "bool", None, None, None),
    ("GelSight Mini", "gs", "noise_floor", "3-D view noise floor (mm)", "num", 0.005, 0.0, 0.2),
    ("GelSight Mini", "gs", "scale", "depth scale (×)", "num", 0.05, 0.2, 5.0),
    ("GelSight Mini", "gs", "sign", "depth sign (auto / normal / flipped)", "sign", None, None, None),
    ("GelSight Mini", "gs", "cmin", "contact threshold (mm)", "num", 0.01, 0.01, 0.5),
    ("GelSight Mini", "gs", "rel", "contact area cut (× peak)", "num", 0.05, 0.05, 0.9),
    ("GelSight Mini", "gs", "gk", "slope noise cut (× pixel noise)", "num", 0.5, 0.0, 6.0),
    ("GelSight Mini", "gs", "edge", "edge mask (px, 0 = off)", "num", 2, 0, 60),
    ("View", "view", "same_z", "split: same 3-D height scale", "bool", None, None, None),
    ("View", "view", "link", "split: orbit both views together", "bool", None, None, None),
    ("View", "view", "ex", "3-D height exaggeration", "num", 0.1, 0.3, 3.0),
]


def draw_settings(img, G, cfg, W, H):
    pw, x0, y0 = 470, W - 470 - 14, HB + 8
    ph = H - y0 - 14
    shade = img[y0:y0 + ph, x0 - 6:x0 + pw + 6]
    shade[:] = (shade * 0.6 + np.array(BG) * 0.4).astype(np.uint8)
    rrect(img, (x0, y0), (x0 + pw, y0 + ph), PANEL, 10)
    rrect(img, (x0, y0), (x0 + pw, y0 + ph), TEAL, 10, fill=False, th=2)
    text(img, "SETTINGS", (x0 + 18, y0 + 30), 15, TXT, "b")
    text(img, "applied live", (x0 + pw - 18, y0 + 30), 11, FAINT, "r", "rs")
    y, sec = y0 + 48, None
    for i, (s, ck, fld, lab, kind, step, lo, hi) in enumerate(SETTINGS):
        if s != sec:
            sec = s
            y += 12
            col = COL_CS if ck == "cs" else COL_GS if ck == "gs" else TEAL
            text(img, s.upper(), (x0 + 18, y + 10), 12, col, "b")
            cv2.line(img, (x0 + 18, y + 18), (x0 + pw - 18, y + 18), LINE, 1)
            y += 26
        v = cfg[ck].get(fld)
        text(img, lab, (x0 + 22, y + 19), 13, TXT, "m")
        if kind == "num":
            vs = f"{v:.3f}" if step < 0.01 else f"{v:.2f}"
            xb = x0 + pw - 18
            for sym, dv in (("+", step), ("−", -step)):
                rrect(img, (xb - 28, y + 2), (xb, y + 28), PANEL2, 6)
                rrect(img, (xb - 28, y + 2), (xb, y + 28), BORDER, 6, fill=False)
                text(img, sym, (xb - 14, y + 20), 15, TXT, "b", "ms")
                G["hit"][f"set:{i}:{dv}"] = (xb - 28, y + 2, xb, y + 28)
                xb -= 34
            text(img, vs, (xb - 8, y + 20), 14, TXT, "b", "rs")
        else:
            on = (v != 0) if kind == "sign" else bool(v)
            lab_v = {0: "auto", 1: "normal", -1: "flipped"}.get(v, "auto") if kind == "sign" else ("on" if on else "off")
            xb = x0 + pw - 18
            rrect(img, (xb - 78, y + 2), (xb, y + 28), tint(TEAL, 0.2) if on else PANEL2, 13)
            rrect(img, (xb - 78, y + 2), (xb, y + 28), TEAL if on else BORDER, 13, fill=False)
            text(img, lab_v, (xb - 39, y + 20), 12, TEAL if on else DIM, "b", "ms")
            G["hit"][f"set:{i}:t"] = (xb - 78, y + 2, xb, y + 28)
        y += 34
    y += 14
    for key, lab in (("save", "Save settings"), ("defaults", "Defaults"), ("gszero", "Re-zero GelSight")):
        bw = text_w(lab, 12, "m") + 26
        rrect(img, (x0 + 18, y), (x0 + 18 + bw, y + 30), PANEL2, 6)
        rrect(img, (x0 + 18, y), (x0 + 18 + bw, y + 30), BORDER, 6, fill=False)
        text(img, lab, (x0 + 31, y + 20), 12, TXT, "m")
        G["hit"][key] = (x0 + 18, y, x0 + 18 + bw, y + 30)
        x0 += bw + 8
    if G.get("msg"):
        text(img, G["msg"], (W - 14 - 470 + 18, y + 54), 11, DIM)
    G["settings_box"] = (W - 470 - 14, y0, W - 14, y0 + ph)


def draw_all(G, chans, W, H, cfg, now):
    img = np.full((H, W, 3), BG, np.uint8)
    G["hit"] = {}
    for ch in chans:
        ch.S["hit"] = {}
        ch.S.pop("surf_box", None)
        ch.S["view"]["ex"] = cfg["view"]["ex"]
    draw_header(img, W, G, chans, now)
    by = {ch.key: ch for ch in chans}
    if G["tab"] in ("cs", "gs"):
        ch = by.get(G["tab"])
        if ch is None:
            text(img, f"{dict(TABS)[G['tab']]} is off (started with --no-{G['tab']})", (W // 2, H // 2), 18, FAINT,
                 "m", "ms")
        else:
            if ch.key == "gs":
                draw_gs_full(img, ch, W, H)
            else:
                SG.draw_simple(img, ch.S, ch.S["A"], W, H, HB)
    else:
        diff_h = 0                                     # no comparison strip (asked: none under the split view)
        hw = (W - 30) // 2
        zref = None
        if cfg["view"]["same_z"] and len(chans) == 2:
            zref = max(0.05, max(float(c.S["g"].max()) if c.S.get("g") is not None else 0 for c in chans))
        for k, ch in enumerate(chans):
            (draw_gs_half if ch.key == "gs" else draw_half)(img, ch, 10 + k * (hw + 10), HB + 10, hw,
                                                              H - HB - 20 - (diff_h + 10 if diff_h else 0), zref)
        if diff_h:
            draw_diff(img, chans, 10, H - 10 - diff_h, W - 20, diff_h)
    if G.get("settings"):
        flush(img)                                     # the texts under the panel first, then the panel on top
        draw_settings(img, G, cfg, W, H)
    return flush(img)


# ------------------------------------------------------------------------------------------------ main
REC_KEYS = ["state", "depth", "volume", "force", "shear_force", "area_mm2", "cx_mm", "cy_mm", "shear_x", "shear_y",
            "twist", "slip", "slip_cls", "slip_score",
            "peak", "mean", "min", "std", "n_markers", "disp_mean", "disp_max", "shift_x", "shift_y"]   # GelSight


def main():
    args = sys.argv[1:]
    own, extra = (args[:args.index("--")], args[args.index("--") + 1:]) if "--" in args else (args, [])
    cfg = load_cfg()
    demo = "--demo" in own
    gw, gh = (float(v) for v in opt(own, "gel", "25x32").lower().split("x"))
    fcal = opt(own, "force-cal", None)
    if fcal:
        fcal = json.load(open(fcal if os.path.isabs(fcal) or os.path.exists(fcal) else os.path.join(HERE, fcal)))
    view0 = dict(yaw=-28.0, pitch=50.0, zoom=0.66, ex=cfg["view"]["ex"], mesh=False)
    views = {"cs": dict(view0), "gs": dict(view0)}
    if cfg["view"]["link"]:
        views["gs"] = views["cs"]
    chans = []
    cs_src = None
    if "--no-cs" not in own:
        cs_src = SG.Demo(gw, gh) if demo else SG.Live(opt(own, "usb", "camera1"), extra)
        chans.append(Chan("cs", "ChromaSense", COL_CS, cs_src, SG.Analysis(gw, gh, None, opt(own, "shear-k", None, float),
                                                                           None, None, fcal),
                          gw, gh, views["cs"], "demo (synthetic)" if demo else opt(own, "usb", "camera1")))
    if "--no-gs" not in own:
        if demo:
            gs_src = GM.GelSightDemo(cs_src if cs_src is not None else SG.Demo(gw, gh), gw, gh)
        else:
            gs_dev = opt(own, "gs-dev", None)
            if opt(own, "gs-remote", None):                    # GelSight on another computer (gs_stream_sender.py)
                gs_dev = "tcp:" + opt(own, "gs-remote", None)
            gs_src = GM.GelSightProcess(hz=opt(own, "gs-hz", 15.0, float), dev=gs_dev,   # no compromise: full rate
                                        cores=opt(own, "gs-cores", None), gpu="--gs-gpu" in own,
                                        model=os.path.expanduser(opt(own, "gs-model", "") or "") or None,
                                        sign=cfg["gs"]["sign"], rel=cfg["gs"]["rel"])
            gs_src.set("cmin", cfg["gs"]["cmin"])
            gs_src.set("edge", cfg["gs"]["edge"])
            gs_src.set("gk", cfg["gs"].get("gk", 2.5))
        ggw, ggh = gs_src.gw, gs_src.gh
        chans.append(Chan("gs", "GelSight Mini", COL_GS, gs_src, None,
                          ggw, ggh, views["gs"], "demo" if demo else str(gs_src.dev)))
    G = dict(tab=opt(own, "tab", "split" if len(chans) == 2 else chans[0].key if chans else "split"),
             hit={}, settings="--settings" in own, rec=None, paused=False)
    W, H = (int(v) for v in opt(own, "size", "1600x900").lower().split("x"))
    logdir = os.path.join(HERE, "grasp_logs")

    def step_demo(t):
        if cs_src is not None:
            cs_src.step(t)
        for ch in chans:
            if ch.key == "gs" and demo:
                if cs_src is None:
                    ch.src.cs.step(t)
                ch.src.step(t)

    shot = opt(own, "screenshot", None)
    if shot:                                          # preview without a screen (demo frames)
        t0 = (cs_src or chans[0].src).t0 if demo else time.monotonic()
        nfr = int(opt(own, "shot-frames", "75"))
        for k in range(nfr):
            if demo:
                step_demo(t0 + k / 25.0 + float(opt(own, "shot-t", "0")))
            for ch in chans:
                ch.update(time.monotonic() - (nfr - k) / 25.0, cfg)
                ch.t_feat = time.monotonic()
                ch.n_feat = 0
        for ch in chans:
            ch.S["tiles"] = ch.tiles()
        cv2.imwrite(shot, draw_all(G, chans, W, H, cfg, time.monotonic()))
        print("wrote", shot)
        return

    WIN = "ChromaSense vs GelSight Mini"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, W, H)
    drag = {}

    def set_val(i, how):
        s, ck, fld, lab, kind, step, lo, hi = SETTINGS[i]
        if kind == "num":
            cfg[ck][fld] = round(float(np.clip(cfg[ck][fld] + float(how), lo, hi)), 4)
        elif kind == "sign":
            cfg[ck][fld] = {0: 1, 1: -1, -1: 0}.get(cfg[ck][fld], 0)
        else:
            cfg[ck][fld] = not cfg[ck][fld]
        # push to the sources / views
        for ch in chans:
            if ch.key == "gs":
                for a in ("sign", "rel", "cmin", "edge", "gk"):
                    if hasattr(ch.src, "set"):
                        ch.src.set(a, cfg["gs"][a])
                    else:
                        setattr(ch.src, a, cfg["gs"][a])
            ch.S["surf_img"] = None
        if fld == "link" and len(chans) == 2:
            chans[1].S["view"] = chans[0].S["view"] if cfg["view"]["link"] else dict(chans[0].S["view"])
        G["msg"] = f"{s}: {lab} = {cfg[ck][fld]}"

    def click(name):
        if name.startswith("tab_"):
            G["tab"] = name[4:]
            for ch in chans:
                ch.S["surf_img"] = None
        elif name == "settings":
            G["settings"] = not G.get("settings")
        elif name.startswith("set:"):
            _, i, how = name.split(":")
            set_val(int(i), how)
        elif name == "save":
            json.dump(cfg, open(CFG_FILE, "w"), indent=1)
            G["msg"] = f"saved -> {os.path.basename(CFG_FILE)}"
        elif name == "defaults":
            for k, v in json.loads(json.dumps(DEFAULTS)).items():
                cfg[k].update(v)
            G["msg"] = "defaults restored (not saved)"
        elif name == "gszero":
            for ch in chans:
                if ch.key == "gs":
                    ch.src.key("r")
            G["msg"] = "GelSight: zeroing - do not touch"
        elif name == "zero":
            for ch in chans:
                ch.src.key("r")
        elif name == "rec":
            if G["rec"] is None:
                os.makedirs(logdir, exist_ok=True)
                fn = os.path.join(logdir, time.strftime("compare_%Y%m%d_%H%M%S.csv"))
                fh = open(fn, "w", newline="")
                import csv
                wr = csv.writer(fh)
                wr.writerow(["t", "sensor"] + REC_KEYS)
                G["rec"] = (fh, wr, fn)
                print(f"[REC] recording -> {fn}", flush=True)
            else:
                G["rec"][0].close()
                print(f"[REC] saved {G['rec'][2]}", flush=True)
                G["rec"] = None
        elif name == "snap":
            os.makedirs(logdir, exist_ok=True)
            base = os.path.join(logdir, time.strftime("compare_%Y%m%d_%H%M%S"))
            cv2.imwrite(base + ".png", draw_all(G, chans, W, H, cfg, time.monotonic()))
            for ch in chans:
                if ch.S.get("g") is not None:
                    np.save(f"{base}_{ch.key}_depth_mm.npy", ch.S["g"])
            G["msg"] = f"snapshot {os.path.basename(base)}.png"
            print(f"[SNAP] {base}.png", flush=True)

    def surf_at(x, y):
        for ch in chans:
            bx = ch.S.get("surf_box")
            if bx and bx[0] <= x <= bx[2] and bx[1] <= y <= bx[3]:
                return ch
        return None

    def on_mouse(ev, x, y, flags, _):
        if ev == cv2.EVENT_LBUTTONDOWN:
            for name, (a, b, c, d) in G.get("hit", {}).items():
                if a <= x <= c and b <= y <= d:
                    click(name)
                    G["dirty"] = True
                    return
            sb = G.get("settings_box")
            if G.get("settings") and sb and sb[0] <= x <= sb[2] and sb[1] <= y <= sb[3]:
                return
            ch = surf_at(x, y)
            if ch is not None:
                drag["p"], drag["ch"] = (x, y), ch
        elif ev == cv2.EVENT_LBUTTONUP:
            drag.pop("p", None)
        elif ev == cv2.EVENT_MOUSEMOVE and flags & cv2.EVENT_FLAG_LBUTTON and "p" in drag:
            V = drag["ch"].S["view"]
            V["yaw"] += (x - drag["p"][0]) * 0.4
            V["pitch"] = float(np.clip(V["pitch"] + (y - drag["p"][1]) * 0.3, 10, 89))
            drag["p"] = (x, y)
            for ch in chans:
                ch.S["surf_img"] = None
        elif ev == cv2.EVENT_MOUSEWHEEL:
            ch = surf_at(x, y)
            if ch is not None:
                V = ch.S["view"]
                V["zoom"] = float(np.clip(V["zoom"] * (1.1 if flags > 0 else 1 / 1.1), 0.3, 3.0))
                for c_ in chans:
                    c_.S["surf_img"] = None
    cv2.setMouseCallback(WIN, on_mouse)

    t_surf, base, last_full = 0.0, None, 0.0
    pc = {"t": time.monotonic(), "gui": 0, "draw": 0.0}
    try:
        while True:
            now = time.monotonic()
            if demo:
                step_demo(now)
            for ch in chans:
                if ch.update(now, cfg, G["paused"]) and G["rec"] is not None:
                    A = ch.S["A"]
                    G["rec"][1].writerow([f"{time.time():.3f}", ch.key] +
                                         [f"{A.get(k):.5g}" if isinstance(A.get(k), float) else A.get(k)
                                          for k in REC_KEYS])
                if not G["paused"]:
                    ch.S["tiles"] = ch.tiles()
            if now - t_surf > 0.1:                         # 3-D surfaces at 10 Hz
                t_surf = now
                for ch in chans:
                    ch.S["surf_img"] = None
            t_d = time.monotonic()
            if base is None or now - last_full > 0.1 or G.pop("dirty", False) or G.get("settings"):
                last_full = now
                base = draw_all(G, chans, W, H, cfg, now)
                frame = base
            else:                                          # between full redraws: only the camera tiles
                frame = base
                vis = [c for c in chans if G["tab"] in ("split", c.key)]
                for ch in vis:
                    frame = paste_tiles(frame, ch.S)
            cv2.imshow(WIN, frame)
            pc["gui"] += 1
            pc["draw"] += time.monotonic() - t_d
            if now - pc["t"] >= 2.0:
                G["perf"] = dict(gui=pc["gui"] / (now - pc["t"]), draw=1000 * pc["draw"] / max(pc["gui"], 1))
                parts = []
                for c in chans:
                    ne = getattr(c.src, "n_emb", 0)
                    view = (ne - pc.get("emb_" + c.key, ne)) / (now - pc["t"])
                    pc["emb_" + c.key] = ne
                    parts.append(f"{c.name} cam {c.S['A'].get('fps', 0) or 0:.0f} fps, data {c.rate:.0f}/s"
                                 + (f", view {view:.0f}/s" if c.key == "cs" else ""))
                print(f"[PERF] gui {G['perf']['gui']:.1f} fps | draw {G['perf']['draw']:.0f} ms | " + " | ".join(parts),
                      flush=True)
                pc.update(t=now, gui=0, draw=0.0)
            k = cv2.waitKey(5) & 0xFF
            if k in (27, ord("q")):
                break
            if k in (ord("1"), ord("2"), ord("3")):
                click("tab_" + TABS[k - ord("1")][0])
            elif k == ord("s"):
                click("settings")
            elif k == ord("r"):
                click("zero")
            elif k == ord(" "):
                G["paused"] = not G["paused"]
            for ch in chans:                           # ChromaSense: restart its sensor program if it stopped
                if ch.key == "cs" and not demo and not ch.src.alive() and now - G.get("cs_retry", 0) > 4.0:
                    G["cs_retry"] = now
                    G["cs_restarts"] = G.get("cs_restarts", 0) + 1
                    print(f"[ChromaSense] the sensor program ended - restart #{G['cs_restarts']}", flush=True)
                    try:
                        ch.src.close()
                    except Exception:
                        pass
                    ch.src = SG.Live(opt(own, "usb", "camera1"), extra)
                    ch.S["src"] = f"{opt(own, 'usb', 'camera1')}  ·  restarts {G['cs_restarts']}"
    finally:
        if G["rec"] is not None:
            G["rec"][0].close()
        for ch in chans:
            ch.src.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
