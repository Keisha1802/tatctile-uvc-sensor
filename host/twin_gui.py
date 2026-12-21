#!/usr/bin/env python3
"""Reverse gel twin - TEST GUI (separate from sensor_gui.py, which stays as it is).

Starts the ChromaSense sensor for one camera (same as sensor_gui) and shows:
camera | depth | contact pressure from the gel twin, the twin's normal force (N), peak pressure,
contact area / centre, and a 10 s force plot.

    ./run.sh --script=twin_gui.py --usb=camera4 -- --usb-size=512x384 --usb-fps=40 --dis=full gpu
    Default: the twin works on the sensor's RAW DOT FLOW (normal + shear force; c1 = 1.37 x datasheet,
    dots at the skin / Solaris interface). --depth-twin = the older twin on the depth map.
    --cal=a,b   force = a * twin^b from the weight test (default flow_twin.CAL; --cal=none = raw model force)
    options (before --): --gel=25x32  --gain=1.28 (depth gain)  --dx=0.4 (twin grid mm)  --demo
                         --floor=0.015 (depth noise floor, mm)  --screenshot=FILE (demo preview, no window)
                         --auto-ref   keep the sensor's automatic re-referencing and its depth cut-offs
                                      (default here: re-referencing OFF, depth_min 0.005 mm, no speck filter, flow deadzone 0, so
                                      a light static weight is not absorbed or cut away; zero with [r])

Keys: [s] snapshot (depth .npy + picture + twin numbers -> grasp_logs/twin_*)   [c] record CSV on/off
      [r] zero the sensor   [q] quit
Weight test: put weights on the indenter, [s] at each one, then
    python3 twin_snapshots.py "grasp_logs/twin_*_depth_mm.npy" --weights=20,50,100,200,500
"""
import os, sys, time, csv, collections
import numpy as np
import cv2
import sensor_gui as SG
import reverse_twin as RT
import flow_twin as FT

T_SPAN = 10.0


class FlowLive(SG.Live):
    """SG.Live + the raw dot-flow grid (sensor started with --udp-flow): self.flow = (fx_px, fy_px, W_px)"""
    flow = None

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
                self.flow = decode_flow(m["flow"])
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


def prep_depth(S, g):
    """de-noising like sensor_gui (EMA, noise floor, clean-up) but NOT zeroed when the sensor reports no
    contact: a light static weight barely moves the dots, so the contact flag can stay off"""
    if g is None:
        return None
    g = g.astype(np.float32)
    gp = S.get("_g_ema")
    g = g if gp is None or gp.shape != g.shape else 0.55 * g + 0.45 * gp
    S["_g_ema"] = g
    return SG.clean_depth(np.clip(g - S.get("floor", 0.015), 0, None))


def draw(S, W, H):
    img = np.full((H, W, 3), SG.BG, np.uint8)
    HB = 48
    cv2.rectangle(img, (0, 0), (W, HB), SG.HEAD, -1)
    cv2.line(img, (0, HB), (W, HB), SG.BORDER, 1)
    SG.text(img, "CHROMASENSE  ·  GEL TWIN (test)", (16, 22), 16, SG.TXT, "b")
    tw = S["twin"]; ok = S.get("online", True)
    cv2.circle(img, (20, 36), 4, SG.GREEN if ok else SG.RED, -1, cv2.LINE_AA)
    SG.text(img, f"{'Connected' if ok else 'No sensor data'}  ·  {S['src']}  ·  gel {S['gw']:.0f} x {S['gh']:.0f} mm"
                 f"  ·  depth gain {tw.gain:.2f}  ·  floor {S['floor']:.3f} mm  ·  auto-ref {S.get('aref', 'off')}"
                 f"  ·  twin from {S.get('mode', 'depth')} {tw.rate:.0f} Hz", (30, 40), 11, SG.DIM)
    rec = S.get("rec")
    SG.text(img, ("● Recording " + os.path.basename(rec[2])) if rec else "[s] snapshot   [c] record   [r] zero   [q] quit",
            (W - 16, 30), 12, SG.RED if rec else SG.DIM, "m", "rs")
    # three tiles
    y0, gap = HB + 10, 10
    tw_ = (W - 20 - 2 * gap) // 3
    th = int(tw_ * S["gh"] / S["gw"]) if S["gh"] / S["gw"] < 1.0 else int(tw_ * 0.75)
    th = min(th, int(H * 0.52))
    r = tw.result
    tiles = S.get("tiles")
    titles = ["CAMERA", "DEPTH (sensor)", "PRESSURE (twin)"]
    for k in range(3):
        x = 10 + k * (tw_ + gap)
        SG.panel(img, x, y0, tw_, th + 34, titles[k],
                 f"{(S.get('g').max() if S.get('g') is not None else 0):.2f} mm" if k == 1 else
                 (f"peak {1000 * float(r['p'].max()):.0f} kPa" if k == 2 and r is not None and r.get('p') is not None
                  else None))
        box = (x + 6, y0 + 28, tw_ - 12, th)
        im = None
        if k == 0 and tiles is not None:
            im = tiles[0]
        elif k == 1 and S.get("g") is not None:
            im = SG.depth_tile(S["g"], (th, tw_ - 12, 3))
        elif k == 2 and r is not None and r.get("p") is not None and float(r["p"].max()) > 0:
            p = r["p"]
            im = cv2.applyColorMap(np.clip(255 * p / float(p.max()), 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        if im is not None:
            img[box[1]:box[1] + box[3], box[0]:box[0] + box[2]] = cv2.resize(im, (box[2], box[3]),
                                                                              interpolation=cv2.INTER_NEAREST if k == 2 else cv2.INTER_AREA)
        else:
            cv2.rectangle(img, (box[0], box[1]), (box[0] + box[2], box[1] + box[3]), (0, 0, 0) if k == 2 else SG.PANEL2, -1)
            msg = (tw.err or ("building gel model …" if not tw.ready else "no contact")) if k == 2 else "waiting …"
            SG.text(img, msg, (box[0] + box[2] // 2, box[1] + box[3] // 2), 12, SG.FAINT, "r", "ms")
    # numbers
    y = y0 + th + 44
    fresh = r is not None and time.monotonic() - r["t"] < 1.0
    F = r["Fz"] if fresh else None
    nums = [("NORMAL FORCE (twin)", f"{F:.2f} N" if F is not None else "–"),
            (("SHEAR FORCE (twin)", f"{r['Fx']:+.2f}, {r['Fy']:+.2f} N" if fresh else "–") if S.get("mode") == "flow" else
             ("PEAK PRESSURE", f"{1000 * float(r['p'].max()):.0f} kPa" if fresh and r.get("p") is not None else "–")),
            ("CONTACT AREA", f"{r['area_mm2']:.0f} mm²" if fresh else "–"),
            ("CONTACT CENTRE", f"{r['centre'][0]:+.1f}, {r['centre'][1]:+.1f} mm" if fresh and F else "–")]
    cw = (W - 20 - 3 * gap) // 4
    for i, (t, v) in enumerate(nums):
        x = 10 + i * (cw + gap)
        SG.panel(img, x, y, cw, 76, t)
        SG.text(img, v, (x + 14, y + 60), 30 if i == 0 else 24, SG.TXT, "b")
    # force history
    y += 86
    ph = H - y - 12
    SG.panel(img, 10, y, W - 20, ph, f"NORMAL FORCE (twin), last {T_SPAN:.0f} s")
    now = time.monotonic()
    pts = [(t, v) for t, v in S["hist"] if now - t <= T_SPAN]
    gx, gy, gw, gh = 22, y + 32, W - 44, ph - 44
    SG.rrect(img, (gx, gy), (gx + gw, gy + gh), SG.PANEL2, 4)
    top = max([v for _, v in pts] + [1.0])
    for frac in (0.5, 1.0):
        yy = int(gy + gh - frac * (gh - 4))
        cv2.line(img, (gx, yy), (gx + gw, yy), SG.LINE, 1)
        SG.text(img, f"{frac * top:.1f} N", (gx + 6, yy - 4), 10, SG.FAINT)
    if len(pts) > 1:
        Q = np.array([[gx + gw - gw * (now - t) / T_SPAN, gy + gh - 2 - (gh - 4) * max(0.0, v) / top] for t, v in pts],
                     np.int32)
        cv2.polylines(img, [Q], False, SG.GOLD, 2, cv2.LINE_AA)
    st = S.get("status")
    if st:
        SG.text(img, st, (W - 24, y + 20), 11, SG.DIM, "r", "rs")
    return SG.flush(img)


def main():
    args = sys.argv[1:]
    own, extra = (args[:args.index("--")], args[args.index("--") + 1:]) if "--" in args else (args, [])
    gw, gh = (float(v) for v in SG.opt(own, "gel", "25x32").lower().split("x"))
    demo = "--demo" in own
    shot = SG.opt(own, "screenshot", None)
    if "--auto-ref" not in own:                          # static loads: no automatic re-referencing
        extra = extra + [a for a in ("--no-rebase", "--aref=off", "--depth-min=0.005", "--depth-open=0", "--deadzone=0")
                         if not any(e.startswith(a.split("=")[0]) for e in extra)]
    mode = "depth" if (demo or "--depth-twin" in own) else "flow"
    if mode == "flow" and not any(e.startswith("--udp-flow") for e in extra):
        extra = extra + ["--udp-flow=48"]                 # the sensor sends its raw dot flow
    src = SG.Demo(gw, gh) if demo else FlowLive(SG.opt(own, "usb", "camera1"), extra)
    if mode == "flow":                                   # twin from the raw dot flow (normal + shear force)
        cal = SG.opt(own, "cal", None)
        cal = None if cal == "none" else (tuple(float(v) for v in cal.split(",")) if cal else FT.CAL)
        twin = FT.FlowWorker(gw, gh, dx=SG.opt(own, "dx", 0.8, float), gain=SG.opt(own, "gain", 1.0, float), cal=cal)
    else:                                                # twin from the sensor's depth map
        twin = RT.TwinWorker(gw, gh, dx=SG.opt(own, "dx", 0.4, float), gain=SG.opt(own, "gain", RT.DEPTH_GAIN, float))
    S = dict(gw=gw, gh=gh, f={}, g=None, twin=twin, rec=None, floor=SG.opt(own, "floor", 0.015, float), hist=collections.deque(maxlen=2000),
             src="DEMO (synthetic)" if demo else SG.opt(own, "usb", "camera1"))
    S["aref"] = "on" if "--auto-ref" in own else "off"
    S["mode"] = mode
    W, H = (int(v) for v in SG.opt(own, "size", "1280x800").lower().split("x"))
    logdir = os.path.join(SG.HERE, "grasp_logs")

    def tiles_of(e):
        if e is None:
            return None
        w3 = e.shape[1] // 3
        return [e[:, k * w3:(k + 1) * w3] for k in range(3)]

    if shot:                                              # demo preview without a screen
        for k in range(75):
            src.step(src.t0 + k / 25.0 + float(SG.opt(own, "shot-t", "11.3")))
            S["f"] = dict(src.f); S["g"] = prep_depth(S, src.g)
        twin.submit(S["g"]); t0 = time.monotonic()
        while time.monotonic() - t0 < 60 and twin.result is None and not twin.err:
            time.sleep(0.05)
        now = time.monotonic()
        S["hist"].extend((now - 3 + 0.1 * i, twin.result["Fz"] * min(1, i / 15)) for i in range(30))
        S["tiles"] = tiles_of(src.emb)
        cv2.imwrite(shot, draw(S, W, H)); print("wrote", shot); return

    WIN = "ChromaSense - gel twin (test)"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL); cv2.resizeWindow(WIN, W, H)
    t_feat, t_draw, last_r = time.monotonic(), 0.0, None
    try:
        while src.alive():
            now = time.monotonic()
            if demo:
                src.step()
            if src.new_f:
                src.new_f = False; t_feat = now
                S["f"] = dict(src.f); S["g"] = prep_depth(S, src.g)
                if mode == "flow":
                    if getattr(src, "flow", None) is not None:
                        twin.submit(src.flow)
                else:
                    twin.submit(S["g"])
            r = twin.result
            if r is not None and r is not last_r:
                last_r = r; S["hist"].append((r["t"], r["Fz"]))
                if S["rec"] is not None:
                    S["rec"][1].writerow([f"{time.time():.3f}", f"{r['Fz']:.4f}", f"{r['area_mm2']:.2f}",
                                          f"{r['centre'][0]:.3f}", f"{r['centre'][1]:.3f}",
                                          f"{(S['g'].max() if S['g'] is not None else 0):.4f}"])
            S["online"] = now - t_feat < 2.0
            if now - t_draw > 1 / 25:
                t_draw = now
                S["tiles"] = tiles_of(src.emb)
                cv2.imshow(WIN, draw(S, W, H))
            k = cv2.waitKey(5) & 0xFF
            if k in (ord("q"), 27):
                break
            if k == ord("r"):
                src.key("r")
            if k == ord("s"):
                os.makedirs(logdir, exist_ok=True)
                base = os.path.join(logdir, time.strftime("twin_%Y%m%d_%H%M%S"))
                cv2.imwrite(base + ".png", draw(S, W, H))
                if S["g"] is not None:
                    np.save(base + "_depth_mm.npy", S["g"])
                if getattr(src, "flow", None) is not None:      # raw dot flow (px) + working-grid width
                    fx_, fy_, w_ = src.flow
                    np.savez(base + "_flow.npz", fx=fx_, fy=fy_, w=w_)
                F_ = twin.result["Fz"] if twin.result else float("nan")
                if S["rec"] is None and mode == "flow" and twin.result:
                    print(f"[SNAP] shear Fx {twin.result['Fx']:+.3f} Fy {twin.result['Fy']:+.3f} N", flush=True)
                with open(os.path.join(logdir, "twin_snapshots.csv"), "a") as fh:
                    fh.write(f"{os.path.basename(base)},{F_:.4f},{twin.gain:.3f}\n")
                S["status"] = f"snapshot {os.path.basename(base)}  ·  twin {F_:.2f} N"
                print(f"[SNAP] {base}  twin Fz {F_:.3f} N", flush=True)
            if k == ord("c"):
                if S["rec"] is None:
                    os.makedirs(logdir, exist_ok=True)
                    fn = os.path.join(logdir, time.strftime("twin_%Y%m%d_%H%M%S.csv"))
                    fh = open(fn, "w", newline=""); wr = csv.writer(fh)
                    wr.writerow(["t", "twin_F_N", "area_mm2", "cx_mm", "cy_mm", "depth_max_mm"])
                    S["rec"] = (fh, wr, fn); print(f"[REC] {fn}", flush=True)
                else:
                    S["rec"][0].close(); print(f"[REC] saved {S['rec'][2]}", flush=True); S["rec"] = None
    finally:
        if S["rec"] is not None:
            S["rec"][0].close()
        twin.close(); src.close(); cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
