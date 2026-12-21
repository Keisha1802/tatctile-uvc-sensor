#!/usr/bin/env python3
"""ChromaSense + gel twin: your usual one-sensor GUI (sensor_gui's own layout, depth tile and 3-D view, unchanged),
with the reverse gel twin on top: a TWIN panel in the 3-D view shows the contact pressure map and the normal and
shear force in N. sensor_gui.py itself is not changed; this script reuses it.

    ./run.sh --script=twin_gui.py --usb=camera4 --force-cal=calib_force_mts.json --shear-k=0.025 -- \
             --usb-size=512x384 --usb-fps=40 --dis=full gpu

The twin works on the sensor's RAW DOT FLOW (flow_twin.py: c1 = 1.37 x datasheet, dots at the skin / Solaris
interface), calibrated on weights: F = a * Fz^b (flow_twin.CAL, mean ~10 %, max ~20 % over 1-10 N on camera4).
Options before --:  --cal=a,b (or --cal=none)   --twin-dx=0.8 (model grid, mm)   --auto-ref (keep the sensor's
automatic re-referencing; default here OFF so a static load stays until Zero / r)
The sensor runs with ALL its usual filters (flow deadzone, depth gate, speck filter), so every tile looks as
always; with --udp-flow=48 it also sends its flow from BEFORE the deadzone, which is what the twin uses (light
touches are kept for the twin only).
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


def _smooth_up(a, w, h, sigma=2.5):
    a = cv2.resize(np.asarray(a, np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    return cv2.GaussianBlur(np.clip(a, 0, None), (0, 0), sigma)


TWIN_VIEW = dict(yaw=-28.0, pitch=50.0, zoom=0.9, ex=1.8, mesh=False)


def twin_panel(img, S, x1, y0):
    """GEL TWIN panel (top-right of the 3-D view): the twin's own gel surface in 3-D (coloured like sensor_gui's
    3-D view), its contact pressure map and the normal / shear force"""
    r = None if TWIN is None else TWIN.result
    fresh = r is not None and time.monotonic() - r["t"] < 1.0
    h3, w3 = 190, 230                                      # 3-D twin surface
    ih = h3; iw = int(ih * S["gw"] / S["gh"])              # pressure map
    pw = 12 + w3 + 10 + iw + 14 + 124
    x0 = x1 - pw
    SG.rrect(img, (x0, y0), (x1, y0 + ih + 52), SG.PANEL, 8)
    SG.rrect(img, (x0, y0), (x1, y0 + ih + 52), SG.BORDER, 8, fill=False)
    SG.text(img, "GEL TWIN  ·  model from the dot flow", (x0 + 12, y0 + 20), 11, SG.DIM, "b")
    by = y0 + 30
    bx3, bxp = x0 + 12, x0 + 12 + w3 + 10
    p = r.get("p") if fresh else None
    if fresh and r["Fz"] < 0.2:                            # below ~20 g: treat as no contact (noise / leftovers)
        p = None
    if p is not None and float(p.max()) > 0:
        uz = r.get("uz")
        g = _smooth_up(uz if uz is not None else p, 64, int(64 * S["gh"] / S["gw"]), 1.2)
        k = S.get("_twin_surf_key")
        if k is None or k[0] is not r:                     # redraw the 3-D only when the twin result is new
            si = SG.surface3d(g, w3, h3, TWIN_VIEW, S["gw"], S["gh"])
            S["_twin_surf_key"] = (r, si)
        img[by:by + h3, bx3:bx3 + w3] = S["_twin_surf_key"][1]
        pm = _smooth_up(p, iw, ih, 3.0)
        im = cv2.applyColorMap(np.clip(255 * pm / max(float(pm.max()), 1e-9), 0, 255).astype(np.uint8),
                               cv2.COLORMAP_JET)
        bg = pm < 0.04 * pm.max()
        im[bg] = (128, 0, 0)
        cs, _ = cv2.findContours((~bg).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(im, cs, -1, (255, 255, 255), 1, cv2.LINE_AA)
        img[by:by + ih, bxp:bxp + iw] = im
        sub = f"peak {1000 * float(p.max()):.0f} kPa"
    else:
        cv2.rectangle(img, (bx3, by), (bx3 + w3, by + h3), SG.PANEL2, -1)
        cv2.rectangle(img, (bxp, by), (bxp + iw, by + ih), (128, 0, 0), -1)
        sub = (TWIN.err if TWIN is not None and TWIN.err else
               "starting ..." if TWIN is not None and not TWIN.ready else "no contact")
    SG.text(img, "3-D", (bx3 + 6, by + 16), 10, SG.FAINT)
    SG.text(img, "pressure", (bxp + 4, by + ih + 14), 10, SG.FAINT)
    tx = bxp + iw + 14
    SG.text(img, "normal force", (tx, by + 16), 11, SG.DIM)
    SG.text(img, f"{r['Fz']:.2f} N" if fresh and p is not None else "0.00 N" if fresh else "-", (tx, by + 48), 26,
            SG.TXT, "b")
    SG.text(img, "shear x, y", (tx, by + 84), 11, SG.DIM)
    SG.text(img, f"{r['Fx']:+.1f}, {r['Fy']:+.1f} N" if fresh and p is not None else "-", (tx, by + 106), 14, SG.TXT,
            "m")
    SG.text(img, sub, (tx, by + 140), 11, SG.DIM)
    SG.text(img, f"{TWIN.rate:.0f} Hz" if TWIN is not None and TWIN.rate else "", (tx, by + 160), 11, SG.FAINT)


def main():
    global TWIN, MAP_FROM_DEPTH
    args = sys.argv[1:]
    own, extra = (args[:args.index("--")], args[args.index("--") + 1:]) if "--" in args else (args, [])
    gw, gh = (float(v) for v in SG.opt(own, "gel", "25x32").lower().split("x"))
    add = ["--udp-flow=48"] + ([] if "--auto-ref" in own else ["--no-rebase", "--aref=off"])
    extra = extra + [a for a in add if not any(e.startswith(a.split("=")[0]) for e in extra)]
    MAP_FROM_DEPTH = SG.opt(own, "map", "flow") == "depth"
    cal = SG.opt(own, "cal", None)
    cal = None if cal == "none" else (tuple(float(v) for v in cal.split(",")) if cal else FT.CAL)
    TWIN = FT.FlowProc(gw, gh, max_hz=SG.opt(own, "twin-hz", 8.0, float), dx=SG.opt(own, "twin-dx", 0.8, float), cal=cal)
    # reuse sensor_gui as it is: its Live source gets the flow, its analysis gets the twin numbers, its drawing gets
    # the TWIN panel; everything else (layout, depth tile, 3-D view, buttons, recording) is sensor_gui's own.
    SG.Live, SG.Analysis = FlowLive, TwinAnalysis
    for k in ("twin_F", "twin_Fx", "twin_Fy"):
        if k not in SG.REC_KEYS:
            SG.REC_KEYS.append(k)
    orig_draw = SG.draw

    def draw(S, W, H):
        img = orig_draw(S, W, H)
        sb = S.get("surf_box")
        if sb:
            twin_panel(img, S, sb[2] - 10, sb[1] + 8)
            SG.flush(img)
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
    SG.draw = draw
    sys.argv = [sys.argv[0]] + own + ["--"] + extra
    try:
        SG.main()
    finally:
        TWIN.close()


if __name__ == "__main__":
    main()
