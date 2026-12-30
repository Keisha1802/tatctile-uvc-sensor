#!/usr/bin/env python3
"""ChromaSense + gel twin: your usual one-sensor GUI (sensor_gui's own layout, depth tile and 3-D view, unchanged),
with the gel twin beside the 3-D view: contact pressure map, normal force, contact area, the model's own gel surface
and the force over the last 10 s. sensor_gui.py itself is not changed; this script reuses it.

    ./run.sh --script=twin_gui.py --usb=camera4 --force-cal=calib_force_mts.json --shear-k=0.025 -- \
             --usb-size=512x384 --usb-fps=40 --dis=full gpu

The twin works on the sensor's RAW DOT FLOW with a gel model checked against FEBio (flow_twin.py). The picture shows
the 18 x 24 mm pattern area, so the twin uses that size, not the 25 x 32 mm gel (--twin-win=18x24).
Force = a * Fz^b * area^c (flow_twin.CALS): one calibration for every shape, from a square, star, cylinder, half round
and pentagon on weights (camera4, 30 Dec 2026, 100 g - 1 kg): mean error ~8 %, a new shape ~10 %. Another sensor or
gel: calibrate again.
Options before --:  --cal=a,b[,c] (or --cal=none)   --twin-dx=0.6 (model grid, mm)   --no-creep (show the slow gel as it is)   --auto-ref (keep the sensor's
automatic re-referencing; default here OFF so a static load stays until Zero / r)
The sensor runs with ALL its usual filters (flow deadzone, depth gate, speck filter), so every tile looks as
always; with --udp-flow=48 it also sends its flow from BEFORE the deadzone, which is what the twin uses.
Snapshot button: also saves the flow (snapshot_*_flow.npz) and prints the twin force; then
    python3 twin_snapshots.py "grasp_logs/snapshot_*_flow.npz" --weights=100,200,...
"""
import os, sys, time
import numpy as np
import cv2
import sensor_gui as SG
import flow_twin as FT

TWIN = None
MAP_FROM_DEPTH = False        # --map=depth: pressure map shaped by the depth grid (default: from the flow)


class FlowLive(SG.Live):
    """SG.Live + the raw dot-flow grid (sensor started with --udp-flow): self.flow = (fx_px, fy_px, W_px)"""
    flow = None
    last_flow = None                                  # newest flow of any instance (for the Snapshot hook)

    def _rx_feat(self):
        import json, socket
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
            self.g = SG.decode_grid(m.get("grid")) if m.get("grid") else (np.zeros((8, 8), np.float32)
                                                                         if not m.get("contact") else self.g)
            if m.get("flow"):
                self.flow = FlowLive.last_flow = decode_flow(m["flow"])
                if TWIN is not None and self.flow is not None:
                    g_ = self.g if MAP_FROM_DEPTH and m.get("contact") and self.g is not None else None
                    if g_ is not None:                     # cleaned like sensor_gui's depth (map shape only)
                        g_ = SG.clean_depth(np.clip(g_.astype(np.float32) - SG.NOISE_FLOOR, 0, None))
                    TWIN.submit(self.flow, bool(m.get("contact")), g_)
            for e in m.get("events") or []:
                self.events.append(e)
            self.n_feat = getattr(self, "n_feat", 0) + 1
            self.new_f = True


def decode_flow(fd):
    """flow grid (--udp-flow) -> (fx, fy, W) in px of the sensor's working grid, or None"""
    import base64
    try:
        r, c = int(fd["n"][0]), int(fd["n"][1]); s = float(fd["s"])
        fx = np.frombuffer(base64.b64decode(fd["x"]), np.int8).reshape(r, c).astype(np.float32) * s
        fy = np.frombuffer(base64.b64decode(fd["y"]), np.int8).reshape(r, c).astype(np.float32) * s
        return fx, fy, int(fd["w"])
    except (KeyError, TypeError, ValueError):
        return None



class TwinAnalysis(SG.Analysis):
    """sensor_gui's analysis + the newest twin result (twin_F / twin_Fx / twin_Fy in N, also in the Record CSV)"""
    def __call__(self, f, g, now=None):
        A = super().__call__(f, g, now)
        r = None if TWIN is None else TWIN.result
        ok = r is not None and time.monotonic() - r["t"] < 1.0
        A["twin_F"], A["twin_Fx"], A["twin_Fy"] = ((r["Fz"], r["Fx"], r["Fy"]) if ok else (None, None, None))
        return A


def _up(a, w, h, sigma):
    """the coarse model map -> a smooth picture"""
    a = cv2.resize(np.asarray(a, np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    return cv2.GaussianBlur(np.clip(a, 0, None), (0, 0), sigma)


TWIN_VIEW = dict(yaw=-28.0, pitch=48.0, zoom=0.66, ex=1.8, mesh=False)
MIN_N = 0.2                                            # below ~20 g: shown as no contact (noise / leftovers)
WIN_MM = FT.WINDOW                                     # the area the picture shows (--twin-win)
FULL_SCALE = 12.0                                      # N, right end of the force bar
HIST = []                                              # (time, N) of the last 10 s
_JET = cv2.applyColorMap(np.arange(256, dtype=np.uint8).reshape(-1, 1), cv2.COLORMAP_JET)


def _pressure_tile(p, r, w, h):
    """pressure map with outline, contact centre, sideways-force arrow and a 5 mm scale"""
    k = w / WIN_MM[0]                                  # px per mm
    im = np.full((h, w, 3), (128, 0, 0), np.uint8)
    if p is not None:
        # drawn at twice the size, then reduced: clean edges
        W2, H2 = 2 * w, 2 * h
        pm = _up(p, W2, H2, 0.45 * k)
        pk = max(float(pm.max()), 1e-9)
        big = cv2.applyColorMap(np.clip(255 * pm / pk, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
        cs, _ = cv2.findContours((pm > 0.35 * pk).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(big, cs, -1, (255, 255, 255), 3, cv2.LINE_AA)
        cx, cy = (r["centre"][0] + WIN_MM[0] / 2) * 2 * k, (r["centre"][1] + WIN_MM[1] / 2) * 2 * k
        c = (int(cx), int(cy))
        cv2.circle(big, c, 6, (255, 255, 255), -1, cv2.LINE_AA)
        n = float(np.hypot(r["Fx"], r["Fy"]))
        if n > max(0.15, 0.04 * r["Fz"]):              # arrow: 4 mm at 1 N, at most 7 mm
            L = min(7.0, 4.0 * n) * 2 * k / n
            cv2.arrowedLine(big, c, (int(cx + r["Fx"] * L), int(cy + r["Fy"] * L)), (255, 255, 255), 4, cv2.LINE_AA,
                            tipLength=0.28)
        im = cv2.resize(big, (w, h), interpolation=cv2.INTER_AREA)
    y, x = h - 12, 10
    cv2.line(im, (x, y), (x + int(round(5 * k)), y), (255, 255, 255), 2, cv2.LINE_AA)
    SG.text(im, "5 mm", (x, y - 6), 10, (255, 255, 255), "m")
    return SG.flush(im)


def _trace(img, x, y, w, h):
    """the twin force over the last 10 s"""
    now = time.monotonic()
    pts = [(t, v) for t, v in HIST if now - t <= 10.0]
    top = max([v for _, v in pts] + [2.0]) * 1.15
    SG.rrect(img, (x, y), (x + w, y + h), SG.PANEL2, 4)
    step = next(s_ for s_ in (1, 2, 5, 10, 20, 50, 100) if top / s_ <= 4)
    for v in np.arange(step, top, step):
        yy = int(y + h - 2 - (h - 4) * v / top)
        cv2.line(img, (x + 24, yy), (x + w - 4, yy), SG.GRID, 1)
        SG.text(img, f"{v:g}", (x + 18, yy + 4), 10, SG.FAINT, "r", "rs")
    if len(pts) > 1:
        x0, ww = x + 24, w - 28
        P = np.array([[x0 + ww - ww * (now - t) / 10.0, y + h - 2 - (h - 4) * v / top] for t, v in pts], np.float32)
        P = np.round(P * 8).astype(np.int32)
        cv2.polylines(img, [P], False, SG.TEAL, 2, cv2.LINE_AA, shift=3)


def twin_card(w, h):
    """GEL TWIN card: pressure map and force, below it the model's gel surface and the last 10 s"""
    r = None if TWIN is None else TWIN.result
    fresh = r is not None and time.monotonic() - r["t"] < 1.0
    p = r.get("p") if fresh and r["Fz"] >= MIN_N else None
    if p is not None and float(p.max()) <= 0:
        p = None
    img = np.full((h, w, 3), SG.PANEL, np.uint8)
    SG.panel(img, 0, 0, w - 1, h - 1, "GEL TWIN")
    if TWIN is None or TWIN.err:
        st, col = (TWIN.err if TWIN else "off"), SG.RED
    elif not TWIN.ready:
        st, col = "starting ...", SG.DIM
    elif not fresh:
        st, col = "waiting for the dot flow", SG.DIM
    else:
        st, col = f"live  {TWIN.rate:.0f} Hz" if TWIN.rate else "live", SG.GREEN
    SG.text(img, st, (w - 12, 20), 11, col, "m", "rs")
    low = 150 if h >= 440 else 0                       # room for the second row
    mh = h - 32 - 12 - (low + 26 if low else 0)
    mw = int(mh * WIN_MM[0] / WIN_MM[1])
    if mw > w * 0.56:
        mw = int(w * 0.56); mh = int(mw * WIN_MM[1] / WIN_MM[0])
    x, y = 12, 32
    img[y:y + mh, x:x + mw] = _pressure_tile(p, r, mw, mh)
    # colour scale
    bx = x + mw + 8
    img[y:y + mh, bx:bx + 8] = cv2.resize(_JET[::-1], (8, mh), interpolation=cv2.INTER_LINEAR)
    SG.text(img, f"{1000 * float(p.max()):.0f} kPa" if p is not None else "kPa", (bx + 14, y + 9), 10, SG.DIM)
    SG.text(img, "0", (bx + 14, y + mh), 10, SG.DIM)
    # numbers
    tx, tw = bx + 26, w - bx - 38
    yy = y + 40
    f = r["Fz"] if p is not None else 0.0
    SG.text(img, "Normal force", (tx, yy), 12, SG.DIM)
    SG.text(img, f"{f:.2f} N" if fresh else "-", (tx, yy + 34), 30, SG.TXT, "b")
    lo, hi = FT.CAL_RANGE
    SG.bar(img, tx, yy + 46, tw, f / FULL_SCALE, SG.TEAL if f <= hi else SG.ORANGE, h=7)
    for v in (lo, hi):                                 # the calibrated range
        xx = int(tx + tw * v / FULL_SCALE)
        cv2.line(img, (xx, yy + 56), (xx, yy + 61), SG.FAINT, 1)
        SG.text(img, f"{v:g}", (xx, yy + 73), 10, SG.FAINT, "r", "ms")
    note = "" if p is None else "light press: rough value" if f < lo else "above the calibrated range" if f > hi else ""
    SG.text(img, note, (tx, yy + 91), 11, SG.ORANGE, "m")
    yy += 122
    a = r.get("area_mm2") or 0.0 if p is not None else 0.0
    SG.text(img, "Contact area", (tx, yy), 12, SG.DIM)
    SG.text(img, f"{a:.0f} mm²" if a else "-", (tx, yy + 21), 18, SG.TXT, "b")
    if a:
        SG.text(img, f"as a circle: {2 * np.sqrt(a / np.pi):.1f} mm", (tx, yy + 38), 11, SG.DIM)
    if yy + 106 < h - 4:
        yy += 66
        SG.text(img, "Sideways x, y", (tx, yy), 12, SG.DIM)
        SG.text(img, f"{r['Fx']:+.1f}, {r['Fy']:+.1f} N" if p is not None else "-", (tx, yy + 21), 18, SG.TXT, "b")
        SG.text(img, "not calibrated", (tx, yy + 38), 11, SG.FAINT)
    if low:
        y2 = y + mh + 26; h2 = h - y2 - 12; w3 = int((w - 34) * 0.5)
        cv2.line(img, (12, y + mh + 7), (w - 13, y + mh + 7), SG.LINE, 1)
        SG.text(img, "Gel surface (model)", (12, y2 - 4), 11, SG.DIM)
        SG.text(img, "Force, last 10 s (N)", (12 + w3 + 10, y2 - 4), 11, SG.DIM)
        uz = r.get("uz") if p is not None else None
        g = np.zeros((32, 24), np.float32) if uz is None else _up(uz, 48, int(48 * WIN_MM[1] / WIN_MM[0]), 1.0)
        si = SG.flush(SG.surface3d(g, w3 + 150, h2, TWIN_VIEW, *WIN_MM))
        k = int(0.47 * (w3 + 150) - 0.5 * w3)              # the middle part: without the axis arrows
        img[y2:y2 + h2, 12:12 + w3] = si[:, k:k + w3]
        _trace(img, 12 + w3 + 10, y2 + 2, w - 12 - (12 + w3 + 10), h2 - 2)
    return SG.flush(img)


def split_view(S):
    """sensor_gui's 3-D view drawn narrower, so the twin card stands next to it and covers nothing"""
    x0, y0, x1, y1 = S["surf_box"]
    w, h = x1 - x0, y1 - y0 - 6
    cw = min(int(w * 0.5), 450)
    if S.get("surf_img") is None or S["surf_img"].shape[:2] != (h, w):
        full = np.full((h, w, 3), SG.PANEL, np.uint8)
        full[:, :w - cw - 6] = SG.flush(SG.surface3d(S.get("g_view", S.get("g")), w - cw - 6, h, S["view"], S["gw"],
                                                     S["gh"]))
        S["surf_img"] = full
    return cw


def main():
    global TWIN, MAP_FROM_DEPTH, WIN_MM
    args = sys.argv[1:]
    own, extra = (args[:args.index("--")], args[args.index("--") + 1:]) if "--" in args else (args, [])
    add = ["--udp-flow=48"] + ([] if "--auto-ref" in own else ["--no-rebase", "--aref=off"])
    extra = extra + [a for a in add if not any(e.startswith(a.split("=")[0]) for e in extra)]
    MAP_FROM_DEPTH = SG.opt(own, "map", "flow") == "depth"
    cal = SG.opt(own, "cal", None)
    WIN_MM = tuple(float(v) for v in SG.opt(own, "twin-win", "18x24").lower().split("x"))
    cal = None if cal == "none" else (tuple(float(v) for v in cal.split(",")) if cal else FT.cal_for(*WIN_MM))
    TWIN = FT.FlowProc(*WIN_MM, max_hz=SG.opt(own, "twin-hz", 8.0, float), dx=SG.opt(own, "twin-dx", 0.6, float), cal=cal,
                       creep="--no-creep" not in own)
    # reuse sensor_gui as it is: its Live source gets the flow, its analysis gets the twin numbers, its drawing gets
    # the TWIN panel; everything else (layout, depth tile, 3-D view, buttons, recording) is sensor_gui's own.
    SG.Live, SG.Analysis = FlowLive, TwinAnalysis
    for k in ("twin_F", "twin_Fx", "twin_Fy"):
        if k not in SG.REC_KEYS:
            SG.REC_KEYS.append(k)
    SG.draw = wrap_draw(SG.draw)
    sys.argv = [sys.argv[0]] + own + ["--"] + extra
    try:
        SG.main()
    finally:
        TWIN.close()


def wrap_draw(orig_draw):
    """sensor_gui's draw + the twin card next to the 3-D view"""
    def draw(S, W, H):
        cw = split_view(S) if S.get("surf_box") else None
        img = orig_draw(S, W, H)
        if cw is None:                                     # first picture: the box is known only now
            S["surf_img"] = None; cw = split_view(S); img = orig_draw(S, W, H)
        r = TWIN.result if TWIN is not None else None
        now = time.monotonic()
        if r is not None and r is not S.get("_twin_last"):
            S["_twin_last"] = r
            HIST.append((r["t"], r["Fz"] if r["Fz"] >= MIN_N else 0.0))
            del HIST[:max(0, len(HIST) - 400)]
        x0, y0, x1, y1 = S["surf_box"]
        c = S.get("_twin_card")                            # the card is redrawn at most 8 times a second
        if c is None or now - c[0] > 0.12:
            c = S["_twin_card"] = (now, twin_card(cw, y1 - y0 - 6))
        img[y0:y0 + c[1].shape[0], x1 - cw - 2:x1 - 2] = c[1]
        st = S.get("status") or ""                         # Snapshot button pressed -> save the flow too
        if st.startswith("Snapshot saved:") and st != S.get("_twin_snap"):
            S["_twin_snap"] = st
            src_flow = FlowLive.last_flow
            base = os.path.join(SG.HERE, "grasp_logs", st.split(":", 1)[1].strip().rsplit(".png", 1)[0])
            if src_flow is not None:
                np.savez(base + "_flow.npz", fx=src_flow[0], fy=src_flow[1], w=src_flow[2])
            r = TWIN.result
            print(f"[SNAP] twin: Fz {r['Fz']:.3f} N  Fx {r['Fx']:+.3f}  Fy {r['Fy']:+.3f}" if r else "[SNAP] twin: -",
                  flush=True)
        return img
    return draw


if __name__ == "__main__":
    main()
