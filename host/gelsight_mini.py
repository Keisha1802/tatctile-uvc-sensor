"""GelSight Mini as a live source for the comparison GUI (compare_gui.py).

Reads the GelSight Mini USB camera, rebuilds depth like gs3drecon.py from the GelsightMini repo
(RGB + pixel position -> surface normal with the nnmini.pt network -> gradients -> Poisson/DCT integration,
x 0.0634 mm/px), and produces the SAME feature dict and depth grid as the ChromaSense sensor, so both go
through the same analysis:
    f = {contact, depth_max_mm, area_frac, cx, cy, shear_x, shear_y (px of a 240-px-wide grid), twist (rad),
         slip_score (px/s), slip, fps, E}
    g = depth grid in mm (rows x cols)
    emb = camera | flow | depth tiles side by side

Differences to gs3drecon.py: no open3d; markers are filled by inpainting the gradients (fast) instead of
griddata; shear / slip / twist come from optical flow (the GelSight repo has none); the network runs on the
model needs NO torch (a colour lookup table, see _Net). The model file is NOT copied here: --gs-model=<path to nnmini.pt> (default: looked
for in ~/GelsightMini, ../GelsightMini, ./nnmini.pt)."""
import io
import math
import os
import threading
import time

import cv2
import numpy as np

MMPP = 0.0634                       # mm per pixel of the 320 x 240 working image (GelsightMini setting)
W_IMG, H_IMG = 320, 240


def find_model(path=None):
    cands = [path] if path else []
    home = os.path.expanduser("~")
    here = os.path.dirname(os.path.abspath(__file__))
    cands += [os.path.join(home, "GelsightMini", "nnmini.pt"), os.path.join(home, "gelsightmini", "nnmini.pt"),
              os.path.join(here, "..", "..", "GelsightMini", "nnmini.pt"), os.path.join(here, "nnmini.pt"),
              "nnmini.pt"]
    for c in cands:
        if c and os.path.isfile(c):
            return os.path.abspath(c)
    return None


def find_device(name="GelSight Mini"):
    """/dev/videoN of the GelSight Mini (by its V4L2 name); None if not found"""
    best = None
    try:
        for d in sorted(os.listdir("/sys/class/video4linux")):
            try:
                n = open(f"/sys/class/video4linux/{d}/name").read().strip()
            except OSError:
                continue
            if name.lower() in n.lower():
                k = int("".join(ch for ch in d if ch.isdigit()) or 0)
                if best is None or k < best[0]:
                    best = (k, f"/dev/{d}")
    except OSError:
        pass
    return best[1] if best else None


def crop_mini(img):
    """as gsdevice.resize_crop_mini: drop 1/7 of the border, resize to 320 x 240"""
    bx, by = int(img.shape[0] / 7), int(np.floor(img.shape[1] / 7))
    img = img[bx + 2:img.shape[0] - bx, by:img.shape[1] - by]
    return cv2.resize(img, (W_IMG, H_IMG))


def poisson_dct(gx, gy):
    """2-D integration with Neumann boundaries (as gs3drecon.poisson_dct_neumaan), with cv2.dct"""
    gxx = gx[:, list(range(1, gx.shape[1])) + [gx.shape[1] - 1]] - gx[:, [0] + list(range(gx.shape[1] - 1))]
    gyy = gy[list(range(1, gx.shape[0])) + [gx.shape[0] - 1], :] - gy[[0] + list(range(gx.shape[0] - 1)), :]
    f = gxx + gyy
    b = np.zeros(gx.shape)
    b[0, 1:-2], b[-1, 1:-2] = -gy[0, 1:-2], gy[-1, 1:-2]
    b[1:-2, 0], b[1:-2, -1] = -gx[1:-2, 0], gx[1:-2, -1]
    b[0, 0] = (1 / np.sqrt(2)) * (-gy[0, 0] - gx[0, 0])
    b[0, -1] = (1 / np.sqrt(2)) * (-gy[0, -1] + gx[0, -1])
    b[-1, -1] = (1 / np.sqrt(2)) * (gy[-1, -1] + gx[-1, -1])
    b[-1, 0] = (1 / np.sqrt(2)) * (gy[-1, 0] - gx[-1, 0])
    f[0, 1:-2] -= b[0, 1:-2]
    f[-1, 1:-2] -= b[-1, 1:-2]
    f[1:-2, 0] -= b[1:-2, 0]
    f[1:-2, -1] -= b[1:-2, -1]
    f[0, -1] -= np.sqrt(2) * b[0, -1]
    f[-1, -1] -= np.sqrt(2) * b[-1, -1]
    f[-1, 0] -= np.sqrt(2) * b[-1, 0]
    f[0, 0] -= np.sqrt(2) * b[0, 0]
    fcos = cv2.dct(f.astype(np.float64))
    x, y = np.meshgrid(range(1, f.shape[1] + 1), range(1, f.shape[0] + 1))
    denom = 4 * ((np.sin(0.5 * math.pi * x / f.shape[1])) ** 2 + (np.sin(0.5 * math.pi * y / f.shape[0])) ** 2)
    z = cv2.idct(-fcos / denom)
    return z + z.mean()


def load_pt_state(path):
    """read a PyTorch .pt (zip format) state_dict WITHOUT torch: {name: numpy array}"""
    import pickle
    import zipfile
    z = zipfile.ZipFile(path)
    names = z.namelist()
    root = names[0].split("/")[0]
    DT = {"FloatStorage": np.float32, "DoubleStorage": np.float64, "HalfStorage": np.float16,
          "LongStorage": np.int64, "IntStorage": np.int32}

    class _Storage:
        def __init__(self, kind, key):
            self.dt = DT.get(kind, np.float32)
            self.a = np.frombuffer(z.read(f"{root}/data/{key}"), self.dt)

    def _rebuild(storage, offset, size, stride, *_):
        if not size:
            return storage.a[offset:offset + 1].reshape(()).copy()
        a = np.lib.stride_tricks.as_strided(storage.a[offset:], shape=tuple(size),
                                            strides=tuple(s_ * storage.a.itemsize for s_ in stride))
        return np.array(a)

    class _Typ:
        def __init__(self, name):
            self.name = name

    class _U(pickle.Unpickler):
        def find_class(self, mod, name):
            if name in ("_rebuild_tensor_v2", "_rebuild_tensor"):
                return _rebuild
            if name.endswith("Storage"):
                return _Typ(name)
            if mod == "collections" and name == "OrderedDict":
                import collections
                return collections.OrderedDict
            if mod.startswith("torch"):
                return lambda *a, **k: None
            return super().find_class(mod, name)

        def persistent_load(self, pid):                 # ('storage', storage_type, key, location, numel)
            typ = pid[1]
            kind = typ.name if isinstance(typ, _Typ) else str(typ)
            return _Storage(kind, pid[2])

    obj = _U(io.BytesIO(z.read(f"{root}/data.pkl"))).load()
    return obj["state_dict"] if isinstance(obj, dict) and "state_dict" in obj else obj


class _Net:
    """nnmini.pt (RGB2NormNet 5 -> 64 -> 64 -> 64 -> 2, as in gs3drecon.py) WITHOUT torch.
    gs3drecon feeds the pixel position as 0 (it is written into an integer array), so the network output
    depends on the colour only: it is evaluated once for every colour (7 bits per channel = 2.1 M colours)
    into a lookup table, cached in ~/.cache; a frame is then one table lookup (a few ms, no GPU)."""

    def __init__(self, path, gpu=False):
        self.dev = "lut"
        cache = os.path.join(os.path.expanduser("~"), ".cache", "gelsight_lut.npz")
        st = os.stat(path)
        sig = np.array([st.st_size, int(st.st_mtime), 7], np.int64)
        try:
            c = np.load(cache)
            if np.array_equal(c["sig"], sig):
                self.lut = c["lut"]
                return
        except (OSError, KeyError, ValueError):
            pass
        sd = load_pt_state(path)
        Wt = [(sd[f"fc{k}.weight"].astype(np.float32), sd[f"fc{k}.bias"].astype(np.float32)) for k in (1, 2, 3, 4)]
        q = (np.arange(128, dtype=np.float32) * 2 + 0.5) / 255.0          # 7-bit colour levels (bin centres)
        B, G_, R = np.meshgrid(q, q, q, indexing="ij")                    # index = b<<14 | g<<7 | r  (BGR frame)
        x = np.stack([B.ravel(), G_.ravel(), R.ravel(), np.zeros(B.size, np.float32), np.zeros(B.size, np.float32)], 1)
        out = np.empty((x.shape[0], 2), np.float32)
        for s in range(0, x.shape[0], 32768):
            h = x[s:s + 32768]
            for k, (w, b) in enumerate(Wt):
                h = h @ w.T + b
                if k < 3:
                    np.maximum(h, 0, out=h)
            out[s:s + 32768] = h
        self.lut = out
        try:
            os.makedirs(os.path.dirname(cache), exist_ok=True)
            np.savez(cache, lut=out, sig=sig)
        except OSError:
            pass

    def normals(self, bgr):
        q = (bgr >> 1).astype(np.int32)
        o = self.lut[(q[..., 0] << 14) | (q[..., 1] << 7) | q[..., 2]]
        return o[..., 0], o[..., 1]


def heat(d, vmax):
    v = np.clip(d / max(vmax, 1e-6), 0, 1)
    return cv2.applyColorMap((v * 255).astype(np.uint8), cv2.COLORMAP_TURBO)


def flow_vis(fl, scale=6.0):
    mag, ang = cv2.cartToPolar(fl[..., 0], fl[..., 1])
    hsv = np.zeros(fl.shape[:2] + (3,), np.uint8)
    hsv[..., 0] = (ang * 90 / np.pi).astype(np.uint8)
    hsv[..., 1] = 255
    hsv[..., 2] = np.clip(mag * scale * 40, 0, 255).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


class GelSightLive:
    """the GelSight Mini as a source with the same interface as sensor_gui.Live (emb, f, g, events, new_f)"""

    def __init__(self, dev=None, model=None, gpu=True, sign=0, grid=(30, 40), fps=25, rel=0.3):
        self.emb, self.f, self.g, self.events, self.new_f = None, {}, None, [], False
        self.status = "starting"
        self.sign, self.grid, self.rel = sign, grid, rel
        self.gw, self.gh = W_IMG * MMPP, H_IMG * MMPP      # 20.3 x 15.2 mm
        self.stop = False
        self.dev = dev or find_device()
        self.model = find_model(model)
        self.net = None
        if self.model:
            try:
                self.net = _Net(self.model, gpu)
                self.status = "depth model ok"
            except Exception as e:                             # bad / unreadable model file
                self.status = f"no depth model ({type(e).__name__}: {e})"
        else:
            self.status = "nnmini.pt not found (--gs-model=...)"
        self.fps_req, self.dev_arg, self.cap = fps, dev, None
        self._open()
        print(f"[GELSIGHT] device {self.dev}  model {self.model}  -> {self.status}", flush=True)
        self.zero_req = True
        self.proc_ms, self.n_reconnect = 0.0, 0
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()                     # also without a camera: it keeps looking for it (unplug / replug)

    def _open(self):
        """(re)open the camera; the device is looked up again by name (its /dev/videoN can change)"""
        try:
            if self.cap is not None:
                self.cap.release()
        except Exception:
            pass
        self.cap = None
        self.dev = self.dev_arg or find_device()
        if self.dev is None:
            self.status = "GelSight Mini not found - plug it in"
            return False
        cap = cv2.VideoCapture(self.dev, cv2.CAP_V4L2) if isinstance(self.dev, str) else cv2.VideoCapture(self.dev)
        cap.set(cv2.CAP_PROP_FPS, self.fps_req)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)                     # always the newest frame (no lag)
        if not cap.isOpened():
            self.status = f"cannot open {self.dev}"
            return False
        self.cap = cap
        return True

    def _read(self):
        """one frame, or None; a broken / unplugged camera is reopened (it re-zeroes after that)"""
        fr = None
        if self.cap is not None:
            try:
                ok, fr = self.cap.read()
                fr = fr if ok and fr is not None and fr.size else None
            except cv2.error:                                     # an empty / broken MJPEG frame
                fr = None
        if fr is not None:
            self._fails = 0
            return fr
        self._fails = getattr(self, "_fails", 0) + 1
        if self._fails >= 15 or self.cap is None:
            self.status = "camera lost - reconnecting ..."
            print(f"[GELSIGHT] camera lost ({self.dev}) - reconnecting", flush=True)
            time.sleep(1.0)
            if self._open():
                self.n_reconnect += 1
                self.zero_req = True
                print(f"[GELSIGHT] reconnected: {self.dev}", flush=True)
            self._fails = 0
        else:
            time.sleep(0.02)
        return None

    # ---- interface used by the GUI
    def key(self, k):
        if k in ("r", "zero"):
            self.zero_req = True

    def close(self):
        self.stop = True
        try:
            if self.cap is not None:
                self.cap.release()
        except Exception:
            pass

    # ---- depth from one 320 x 240 frame (mm, + = pressed in)
    def _depth(self, img):
        nx, ny = self.net.normals(img)
        nz = np.sqrt(np.clip(1 - nx ** 2 - ny ** 2, 1e-6, None))
        gx, gy = (-nx / nz).astype(np.float32), (-ny / nz).astype(np.float32)
        mk = cv2.inRange(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 0, 70)       # dark markers
        mk = cv2.dilate(mk, np.ones((3, 3), np.uint8), iterations=2)
        if mk.any():
            gx = cv2.inpaint(gx, mk, 3, cv2.INPAINT_TELEA)
            gy = cv2.inpaint(gy, mk, 3, cv2.INPAINT_TELEA)
        return poisson_dct(gx, gy)

    def _run(self):
        n_zero, z_acc, ref_gray, t_prev = 0, None, None, None
        score, n_hi, slip, contact = 0.0, 0, False, False
        sh_prev = None
        tq = []
        while not self.stop:
            fr = self._read()
            if fr is None:
                continue
            now = time.monotonic()
            tq = [t for t in tq if now - t < 1.0] + [now]
            t_p = time.monotonic()
            img = crop_mini(fr)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            small = cv2.resize(gray, (160, 120))
            dm = self._depth(img) if self.net is not None else np.zeros((H_IMG, W_IMG))
            if self.zero_req:
                self.zero_req, n_zero, z_acc, ref_gray = False, 0, None, None
                self.status = "zeroing - do not touch"
            if n_zero < 20:                                                  # baseline (no contact)
                z_acc = dm.copy() if z_acc is None else z_acc + dm
                n_zero += 1
                ref_gray = small.copy()
                if n_zero == 20:
                    self.status = "ready" if self.net else "no depth model"
                continue
            d = (dm - z_acc / n_zero) * MMPP
            sg = float(self.sign)
            if sg == 0:                                                      # auto: the press is the bigger side
                sg = 1.0 if d.max() >= -d.min() else -1.0
            d = sg * d
            d = cv2.GaussianBlur(d.astype(np.float32), (0, 0), 1.5)
            pk = float(d.max())
            thr = max(0.03, float(self.rel) * pk)
            was = contact
            cm = float(getattr(self, "cmin", 0.05))
            contact = pk > (cm if not was else 0.7 * cm)
            m = (d > thr) if contact else np.zeros_like(d, bool)
            fl = cv2.calcOpticalFlowFarneback(ref_gray, small, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            ms = cv2.resize(m.astype(np.uint8), (160, 120), interpolation=cv2.INTER_NEAREST).astype(bool)
            f = dict(contact=contact, depth_max_mm=pk if contact else 0.0, fps=len(tq) / max(now - tq[0], 1e-3),
                     E=float(gray.mean()) / 255.0, area_frac=float(m.mean()))
            if contact and ms.sum() > 5:
                yy, xx = np.nonzero(m)
                wts = d[m]
                cxp, cyp = float((xx * wts).sum() / wts.sum()), float((yy * wts).sum() / wts.sum())
                f["cx"], f["cy"] = cxp / W_IMG * 2 - 1, cyp / H_IMG * 2 - 1
                u, v = fl[..., 0][ms], fl[..., 1][ms]
                sx_mm, sy_mm = float(u.mean()) * 2 * MMPP, float(v.mean()) * 2 * MMPP   # 160 -> 320 px -> mm
                f["shear_x"], f["shear_y"] = sx_mm * 240 / self.gw, sy_mm * 240 / self.gw
                ys, xs = np.nonzero(ms)
                rx, ry = xs - cxp / 2, ys - cyp / 2
                r2 = rx ** 2 + ry ** 2 + 1e-6
                f["twist"] = float(np.mean((rx * v - ry * u) / r2))
                sh = (f["shear_x"], f["shear_y"])
                if sh_prev is not None and t_prev is not None and now > t_prev:
                    sp = math.hypot(sh[0] - sh_prev[0], sh[1] - sh_prev[1]) / (now - t_prev)
                    score = 0.6 * score + 0.4 * sp
                sh_prev = sh
            else:
                f.update(cx=0.0, cy=0.0, shear_x=0.0, shear_y=0.0, twist=0.0)
                score, sh_prev = 0.0, None
            n_hi = n_hi + 1 if score > 6.0 else 0
            ev = []
            if contact and not was:
                ev.append("touch")
            if was and not contact:
                ev.append("release")
            if not slip and n_hi >= 3:
                slip = True
                ev.append("slip_start")
            elif slip and score < 3.0:
                slip = False
                ev.append("slip_end")
            f["slip_score"], f["slip"] = score, slip
            t_prev = now
            g = cv2.resize(np.clip(d, 0, None), (self.grid[1], self.grid[0]), interpolation=cv2.INTER_AREA)
            tiles = [img, flow_vis(cv2.resize(fl, (W_IMG, H_IMG)) * 2), heat(np.clip(d, 0, None), max(pk, 0.3))]
            self.emb = np.hstack(tiles)
            self.f, self.g = f, (g if contact else np.zeros_like(g))
            self.events.extend(ev)
            self.proc_ms = 0.8 * self.proc_ms + 0.2 * 1000 * (time.monotonic() - t_p)
            if not self.status.startswith(("zeroing", "camera lost")):
                self.status = ("NO DEPTH MODEL  ·  " if self.net is None else "") + f"proc {self.proc_ms:.0f} ms" + (f"  ·  reconnects {self.n_reconnect}"
                                                                if self.n_reconnect else "")
            self.new_f = True


class GelSightDemo:
    """no GelSight: the SAME synthetic presses as sensor_gui.Demo, seen through the GelSight Mini window
    (the central 20.3 x 15.2 mm of the ChromaSense gel), drawn like a GelSight image (shading + markers).
    Pass the ChromaSense Demo so both tabs show the same object at the same time."""

    def __init__(self, cs_demo, cs_gw=25.0, cs_gh=32.0, grid=(30, 40)):
        self.cs, self.cgw, self.cgh, self.grid = cs_demo, cs_gw, cs_gh, grid
        self.gw, self.gh = W_IMG * MMPP, H_IMG * MMPP
        self.t0 = cs_demo.t0
        self.events, self.f, self.g, self.emb, self.new_f, self.was = [], {}, None, None, False, False
        self.status = None
        yy, xx = np.mgrid[0:H_IMG, 0:W_IMG].astype(np.float32)
        base = np.dstack([150 + 40 * (xx / W_IMG), 140 + 30 * (yy / H_IMG), 120 + 20 * (1 - xx / W_IMG)])
        self.base = base.astype(np.float32)
        self.rng = np.random.default_rng(3)

    def key(self, k):
        pass

    def close(self):
        pass

    def step(self, now=None):
        cs = self.cs                                     # the ChromaSense demo must have been stepped already
        g_cs = cs.g if cs.g is not None else np.zeros((40, 32), np.float32)
        R, C = g_cs.shape
        # GelSight window in ChromaSense mm, centred on the gel
        x0, y0 = (self.cgw - self.gw) / 2, (self.cgh - self.gh) / 2
        mx = (x0 + (np.arange(W_IMG) + 0.5) * MMPP) / self.cgw * C - 0.5
        my = (y0 + (np.arange(H_IMG) + 0.5) * MMPP) / self.cgh * R - 0.5
        MX, MY = np.meshgrid(mx.astype(np.float32), my.astype(np.float32))
        d = cv2.remap(g_cs.astype(np.float32), MX, MY, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)
        d = np.clip(cv2.GaussianBlur(d, (0, 0), 2.0), 0, None) * 1.08           # a slightly stiffer gel reads deeper
        d_s = d.copy()                                                          # smooth copy for the shading / flow
        d = d + self.rng.normal(0, 0.004, d.shape).astype(np.float32)
        pk = float(d.max())
        c = pk > 0.05
        m = d > max(0.03, 0.3 * pk) if c else np.zeros_like(d, bool)
        f = dict(contact=c, depth_max_mm=pk if c else 0.0, area_frac=float(m.mean()), fps=25.0, E=0.6)
        sh_mm = (cs.f.get("shear_x", 0) * self.cgw / 240, cs.f.get("shear_y", 0) * self.cgw / 240)
        if c:
            yy, xx = np.nonzero(m)
            w_ = d[m]
            cxp, cyp = float((xx * w_).sum() / w_.sum()), float((yy * w_).sum() / w_.sum())
            f.update(cx=cxp / W_IMG * 2 - 1, cy=cyp / H_IMG * 2 - 1,
                     shear_x=sh_mm[0] * 240 / self.gw, shear_y=sh_mm[1] * 240 / self.gw,
                     twist=float(cs.f.get("twist", 0)), slip_score=float(cs.f.get("slip_score", 0)) * 0.9,
                     slip=bool(cs.f.get("slip")))
        else:
            f.update(cx=0.0, cy=0.0, shear_x=0.0, shear_y=0.0, twist=0.0, slip_score=0.0, slip=False)
        if c and not self.was:
            self.events.append("touch")
        if self.was and not c:
            self.events.append("release")
        self.was = c
        # a GelSight-like image: base colour + shading from the surface slope + dark markers moved by shear
        gy, gx = np.gradient(d_s / MMPP)
        img = self.base + np.dstack([gx * 900, gy * 900, -(gx + gy) * 500])
        img = np.clip(img, 0, 255).astype(np.uint8)
        sx_px, sy_px = sh_mm[0] / MMPP, sh_mm[1] / MMPP
        for yv in np.arange(18, H_IMG, 30):
            for xv in np.arange(18, W_IMG, 30):
                inside = d[int(yv), int(xv)] > 0.03
                p = (int(xv + (sx_px if inside else 0.25 * sx_px)), int(yv + (sy_px if inside else 0.25 * sy_px)))
                cv2.circle(img, p, 4, (25, 25, 25), -1, cv2.LINE_AA)
        fl = np.zeros((H_IMG, W_IMG, 2), np.float32)
        if c:
            wgt = np.clip(d / max(pk, 1e-6), 0, 1)
            fl[..., 0], fl[..., 1] = wgt * sx_px - gx * 40, wgt * sy_px - gy * 40
        self.emb = np.hstack([img, flow_vis(fl, 1.0), heat(np.clip(d, 0, None), max(pk, 0.3))])
        g = cv2.resize(np.clip(d, 0, None), (self.grid[1], self.grid[0]), interpolation=cv2.INTER_AREA)
        self.f, self.g = f, (g if c else np.zeros_like(g))
        self.new_f = True
