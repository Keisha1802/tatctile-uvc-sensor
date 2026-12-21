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
                    TWIN.submit(self.flow)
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


def twin_panel(img, S, x1, y0):
    """TWIN panel (top-right of the 3-D view): smooth pressure map + normal / shear force"""
    r = None if TWIN is None else TWIN.result
    fresh = r is not None and time.monotonic() - r["t"] < 1.0
    ih = 170; iw = int(ih * S["gw"] / S["gh"]); pw = iw + 150
    x0 = x1 - pw
    SG.rrect(img, (x0, y0), (x1, y0 + ih + 36), SG.PANEL, 8)
    SG.rrect(img, (x0, y0), (x1, y0 + ih + 36), SG.BORDER, 8, fill=False)
    SG.text(img, "GEL TWIN", (x0 + 12, y0 + 20), 11, SG.DIM, "b")
    bx, by = x0 + 12, y0 + 28
    p = r.get("p") if fresh else None
    if p is not None and float(p.max()) > 0:
        pk = float(p.max())
        pm = cv2.resize(p.astype(np.float32), (iw, ih), interpolation=cv2.INTER_CUBIC)
        pm = cv2.GaussianBlur(np.clip(pm, 0, None), (0, 0), 3)
        im = cv2.applyColorMap(np.clip(255 * pm / max(float(pm.max()), 1e-9), 0, 255).astype(np.uint8),
                               cv2.COLORMAP_JET)
        im[pm < 0.04 * pm.max()] = (128, 0, 0)                 # JET background, like the DEPTH tile
        img[by:by + ih, bx:bx + iw] = im
        sub = f"peak {1000 * pk:.0f} kPa"
    else:
        cv2.rectangle(img, (bx, by), (bx + iw, by + ih), (128, 0, 0), -1)
        sub = (TWIN.err if TWIN is not None and TWIN.err else
               "starting ..." if TWIN is not None and not TWIN.ready else "no contact")
    tx = bx + iw + 14
    SG.text(img, "normal", (tx, by + 16), 11, SG.DIM)
    SG.text(img, f"{r['Fz']:.2f} N" if fresh else "-", (tx, by + 44), 22, SG.TXT, "b")
    SG.text(img, "shear x, y", (tx, by + 76), 11, SG.DIM)
    SG.text(img, f"{r['Fx']:+.1f}, {r['Fy']:+.1f} N" if fresh else "-", (tx, by + 98), 14, SG.TXT, "m")
    SG.text(img, sub, (tx, by + 130), 11, SG.DIM)
    SG.text(img, f"{TWIN.rate:.0f} Hz" if TWIN is not None else "", (tx, by + 150), 11, SG.FAINT)


def main():
    global TWIN
    args = sys.argv[1:]
    own, extra = (args[:args.index("--")], args[args.index("--") + 1:]) if "--" in args else (args, [])
    gw, gh = (float(v) for v in SG.opt(own, "gel", "25x32").lower().split("x"))
    add = ["--udp-flow=48"] + ([] if "--auto-ref" in own else ["--no-rebase", "--aref=off"])
    extra = extra + [a for a in add if not any(e.startswith(a.split("=")[0]) for e in extra)]
    cal = SG.opt(own, "cal", None)
    cal = None if cal == "none" else (tuple(float(v) for v in cal.split(",")) if cal else FT.CAL)
    TWIN = FT.FlowWorker(gw, gh, dx=SG.opt(own, "twin-dx", 0.8, float), cal=cal)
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
