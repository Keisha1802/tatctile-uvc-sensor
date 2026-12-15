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


class RemoteCap:
    """the GelSight from ANOTHER computer (gs_stream_sender.py, or the GelSight GUI's remote sender):
    TCP client to IP:PORT, frames = 4-byte big-endian length + JPEG. Same interface as cv2.VideoCapture."""

    def __init__(self, addr):
        import socket
        host, _, port = addr.rpartition(":")
        self.frame, self.n, self.ok, self.stop = None, 0, False, False
        try:
            self.sock = socket.create_connection((host, int(port)), timeout=3.0)
            self.sock.settimeout(3.0)
            self.ok = True
            threading.Thread(target=self._rx, daemon=True).start()
            print(f"[GELSIGHT] connected to the remote GelSight {addr}", flush=True)
        except OSError as e:
            print(f"[GELSIGHT] remote {addr}: {e}", flush=True)
            self.sock = None

    def _recv(self, k):
        b = b""
        while len(b) < k:
            c = self.sock.recv(k - len(b))
            if not c:
                raise ConnectionError("closed")
            b += c
        return b

    def _rx(self):
        import struct
        try:
            while not self.stop:
                size = struct.unpack(">L", self._recv(4))[0]
                f = cv2.imdecode(np.frombuffer(self._recv(size), np.uint8), cv2.IMREAD_COLOR)
                if f is not None:
                    self.frame, self.n = f, self.n + 1
        except (OSError, ConnectionError, ValueError):
            pass
        self.ok = False

    def isOpened(self):
        return self.ok

    def set(self, *a):
        return False

    def read(self):
        n0, t0 = self.n, time.monotonic()
        while self.ok and self.n == n0 and time.monotonic() - t0 < 1.0:
            time.sleep(0.003)
        return (self.n != n0 and self.frame is not None), self.frame

    def release(self):
        self.stop = True
        try:
            self.sock.close()
        except Exception:
            pass


def find_device(name="GelSight Mini"):
    """the GelSight Mini's capture node: /dev/v4l/by-id/...GelSight...index0 (stable), else /dev/videoN by its
    V4L2 name; None if not found"""
    import glob
    ids = sorted(glob.glob("/dev/v4l/by-id/*GelSight*index0")) or sorted(glob.glob("/dev/v4l/by-id/*Gel*index0"))
    if ids:
        return os.path.realpath(ids[0])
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


def find_markers(img, thr=70):
    """dark marker dots (as gs3drecon.find_marker: gray < 70) -> N x 2 centres (x, y) in px"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    m = (gray < thr).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, _, st, cen = cv2.connectedComponentsWithStats(m, 8)
    keep = (st[1:, cv2.CC_STAT_AREA] >= 6) & (st[1:, cv2.CC_STAT_AREA] <= 400)
    return cen[1:][keep].astype(np.float32)


class GelPost:
    """what the GelSight Mini is used for: the HEIGHT MAP (peak / mean / min / std in mm, contact area) and
    MARKER TRACKING (marker displacement from the zeroed gel, rotation). Sets on the source:
    A (numbers), d (height map mm), emb (camera with marker arrows | height map | -), events, new_f"""

    def __init__(self, grid=(30, 40)):
        self.grid, self.ref_id, self.ref_pts, self.contact = grid, None, None, False

    def __call__(self, src, img, d, now, fps, ref_img):
        if ref_img is not None and id(ref_img) != self.ref_id:
            self.ref_id, self.ref_pts = id(ref_img), find_markers(ref_img)
        pk = float(d.max())
        cm = float(getattr(src, "cmin", 0.05))
        was = self.contact
        self.contact = c = pk > (cm if not was else 0.7 * cm)
        m = d > max(0.03, float(getattr(src, "rel", 0.3)) * pk) if c else np.zeros(d.shape, bool)
        A = dict(contact=c, fps=fps, peak=pk, mean=float(d.mean()), min=float(d.min()), std=float(d.std()),
                 area_mm2=float(m.sum()) * MMPP * MMPP, cx_mm=0.0, cy_mm=0.0)
        if c and m.any():
            yy, xx = np.nonzero(m)
            w = d[m]
            A["cx_mm"] = (float((xx * w).sum() / w.sum()) - W_IMG / 2) * MMPP
            A["cy_mm"] = (float((yy * w).sum() / w.sum()) - H_IMG / 2) * MMPP
        # markers: nearest current marker to every zeroed one (within 15 px)
        cur = find_markers(img)
        cam = img.copy()
        pairs = np.zeros((0, 4), np.float32)
        if self.ref_pts is not None and len(self.ref_pts) and len(cur):
            D = np.linalg.norm(self.ref_pts[:, None, :] - cur[None, :, :], axis=2)
            j = D.argmin(1)
            ok = D[np.arange(len(j)), j] < 15
            pairs = np.hstack([self.ref_pts[ok], cur[j[ok]]])
        A["n_ref"] = 0 if self.ref_pts is None else len(self.ref_pts)
        A["n_markers"] = len(pairs)
        if len(pairs):
            dv = (pairs[:, 2:] - pairs[:, :2]) * MMPP
            mag = np.hypot(dv[:, 0], dv[:, 1])
            A["disp_mean"], A["disp_max"] = float(mag.mean()), float(mag.max())
            A["shift_x"], A["shift_y"] = float(dv[:, 0].mean()), float(dv[:, 1].mean())
            ang = 0.0
            if len(pairs) >= 6:
                try:
                    Mx, _ = cv2.estimateAffinePartial2D(np.ascontiguousarray(pairs[:, None, :2], np.float32),
                                                        np.ascontiguousarray(pairs[:, None, 2:], np.float32),
                                                        method=cv2.RANSAC, ransacReprojThreshold=2.0)
                except cv2.error:
                    Mx = None
                if Mx is not None:
                    ang = math.degrees(math.atan2(Mx[1, 0], Mx[0, 0]))
            A["twist"] = ang
            for x0, y0, x1, y1 in pairs:                                # arrows x5 so small moves are visible
                e = (int(x0 + 5 * (x1 - x0)), int(y0 + 5 * (y1 - y0)))
                cv2.arrowedLine(cam, (int(x0), int(y0)), e, (40, 220, 40), 1, cv2.LINE_AA, tipLength=0.3)
        else:
            A.update(disp_mean=0.0, disp_max=0.0, shift_x=0.0, shift_y=0.0, twist=0.0)
        if was != c:
            src.events.append("touch" if c else "release")
        src.A, src.d = A, d
        hm = cv2.applyColorMap((np.clip(d / max(pk, 0.2), 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
        src.emb = np.hstack([cam, hm, hm])           # camera + marker arrows | (unused) | height map
        # for the 3-D view and the comparison: depth grid + the ChromaSense-style fields
        g = cv2.resize(np.clip(d, 0, None), (self.grid[1], self.grid[0]), interpolation=cv2.INTER_AREA)
        src.g = g if c else np.zeros_like(g)
        src.f = dict(contact=c, depth_max_mm=pk if c else 0.0, area_frac=float(m.mean()), fps=fps)
        src.new_f = True


class _Backend:
    """array maths for the GelSight depth: NumPy + OpenCV on the CPU, or CuPy on the Jetson's GPU (same steps,
    so the GelSight takes no CPU cores away from the ChromaSense). xp-style: xp, blur, dct2, idct2, put, get"""

    def __init__(self, gpu=False):
        self.gpu = False
        if gpu:
            try:
                import cupy as cp
                import cupyx.scipy.ndimage as ndi
                import cupyx.scipy.fft as cfft
                cp.zeros(4).sum()                       # a GPU is really there
                self.xp, self._ndi, self._fft, self.gpu = cp, ndi, cfft, True
            except Exception as e:                      # noqa: BLE001 - no CuPy / no GPU: CPU
                print(f"[GELSIGHT] GPU not used ({type(e).__name__}: {e}) -> CPU", flush=True)
        if not self.gpu:
            self.xp = np

    def put(self, a):
        return self.xp.asarray(a) if self.gpu else a

    def get(self, a):
        return self.xp.asnumpy(a) if self.gpu else a

    def blur(self, a, s):
        if self.gpu:
            return self._ndi.gaussian_filter(a, s, mode="mirror", truncate=3.0)
        return cv2.GaussianBlur(a, (0, 0), s)

    def dct2(self, a):
        return self._fft.dctn(a, type=2, norm="ortho") if self.gpu else cv2.dct(a)

    def idct2(self, a):
        return self._fft.idctn(a, type=2, norm="ortho") if self.gpu else cv2.idct(a)


def poisson_x(B, gx, gy):
    """poisson_dct on either backend (float64 like cv2.dct)"""
    xp = B.xp
    gx, gy = gx.astype(xp.float64), gy.astype(xp.float64)
    H, W = gx.shape
    gxx = gx[:, list(range(1, W)) + [W - 1]] - gx[:, [0] + list(range(W - 1))]
    gyy = gy[list(range(1, H)) + [H - 1], :] - gy[[0] + list(range(H - 1)), :]
    f = gxx + gyy
    b = xp.zeros(gx.shape)
    b[0, 1:-2], b[-1, 1:-2] = -gy[0, 1:-2], gy[-1, 1:-2]
    b[1:-2, 0], b[1:-2, -1] = -gx[1:-2, 0], gx[1:-2, -1]
    r2 = 1 / math.sqrt(2)
    b[0, 0] = r2 * (-gy[0, 0] - gx[0, 0])
    b[0, -1] = r2 * (-gy[0, -1] + gx[0, -1])
    b[-1, -1] = r2 * (gy[-1, -1] + gx[-1, -1])
    b[-1, 0] = r2 * (gy[-1, 0] - gx[-1, 0])
    f[0, 1:-2] -= b[0, 1:-2]
    f[-1, 1:-2] -= b[-1, 1:-2]
    f[1:-2, 0] -= b[1:-2, 0]
    f[1:-2, -1] -= b[1:-2, -1]
    f[0, -1] -= math.sqrt(2) * b[0, -1]
    f[-1, -1] -= math.sqrt(2) * b[-1, -1]
    f[-1, 0] -= math.sqrt(2) * b[-1, 0]
    f[0, 0] -= math.sqrt(2) * b[0, 0]
    fcos = B.dct2(f)
    x, y = xp.meshgrid(xp.arange(1, W + 1), xp.arange(1, H + 1))
    denom = 4 * ((xp.sin(0.5 * math.pi * x / W)) ** 2 + (xp.sin(0.5 * math.pi * y / H)) ** 2)
    z = B.idct2(-fcos / denom)
    return z + z.mean()


class GelSightLive:
    """the GelSight Mini as a source with the same interface as sensor_gui.Live (emb, f, g, events, new_f)"""

    def __init__(self, dev=None, model=None, gpu=True, sign=0, grid=(30, 40), fps=25, rel=0.3):
        self.emb, self.f, self.g, self.events, self.new_f = None, {}, None, [], False
        self.status, self.A, self.d = "starting", {}, None
        self.B = _Backend(gpu)                                # GPU (CuPy) for the depth maths when available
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
                if self.B.gpu:
                    self.lut_x = self.B.put(self.net.lut)       # the colour -> slope table on the GPU
                    print("[GELSIGHT] depth maths on the GPU (CuPy)", flush=True)
            except Exception as e:                             # bad / unreadable model file
                self.status = f"no depth model ({type(e).__name__}: {e})"
        else:
            self.status = "nnmini.pt not found (--gs-model=...)"
        self.fps_req, self.dev_arg, self.cap = fps, dev, None
        self._open()
        print(f"[GELSIGHT] device {self.dev}  model {self.model}  -> {self.status}", flush=True)
        self.zero_req = True
        self.proc_ms, self.n_reconnect = 0.0, 0
        self.post = GelPost(self.grid)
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
        if isinstance(self.dev, str) and self.dev.startswith("tcp:"):          # GelSight on another computer
            cap = RemoteCap(self.dev[4:])
            self.raw = False
            if not cap.isOpened():
                self.status = f"remote {self.dev[4:]} not reachable"
                return False
            self.cap = cap
            return True
        is_file = isinstance(self.dev, str) and self.dev.lower().endswith((".mp4", ".avi", ".mkv"))   # recorded test
        cap = cv2.VideoCapture(self.dev, cv2.CAP_V4L2) if isinstance(self.dev, str) and not is_file \
            else cv2.VideoCapture(self.dev)
        # NO format / fps / buffer settings: like gsdevice.py (the GelSight's own code), the camera is opened
        # as it is (its only mode: 3280x2464 MJPG 25 fps); changing them may upset its firmware
        if os.environ.get("GS_SET_FPS"):
            cap.set(cv2.CAP_PROP_FPS, self.fps_req)
        # take the JPEG bytes and decode them at 1/4 size ourselves (820 x 616): this flag is OpenCV-side only
        self.raw = (not is_file) and bool(cap.set(cv2.CAP_PROP_CONVERT_RGB, 0))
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
                if self.dev and str(self.dev).endswith((".mp4", ".avi", ".mkv")):
                    time.sleep(0.03)                                      # a test file: play at ~25 fps
                fr = fr if ok and fr is not None and fr.size else None
                if fr is not None and (fr.ndim == 1 or fr.shape[0] == 1 or (fr.ndim == 2 and fr.shape[1] == 1)):
                    fr = cv2.imdecode(fr.reshape(-1), cv2.IMREAD_REDUCED_COLOR_4)   # raw JPEG -> 1/4 size
                    if not getattr(self, "_said_raw", False):
                        self._said_raw = True
                        print("[GELSIGHT] JPEG decoded at 1/4 size (fast)", flush=True)
                elif fr is not None and not getattr(self, "_said_raw", False):
                    self._said_raw = True
                    print(f"[GELSIGHT] OpenCV decodes the full {fr.shape[1]}x{fr.shape[0]} frames (slower)", flush=True)
                elif fr is not None and fr.ndim == 2:
                    fr = cv2.cvtColor(fr, cv2.COLOR_GRAY2BGR)
            except cv2.error:                                     # an empty / broken MJPEG frame
                fr = None
        if fr is not None:
            self._fails = 0
            self._good = getattr(self, "_good", 0) + 1
            if self._good > 250:                                              # 10 s fine: back-off reset
                self._wait = 1.0
            return fr
        self._good = 0
        self._fails = getattr(self, "_fails", 0) + 1
        if self._fails >= 15 or self.cap is None:
            self.status = "camera lost - reconnecting ..."
            self._wait = min(8.0, getattr(self, "_wait", 1.0) * 1.5)          # back off: 1.5, 2.3, 3.4 ... 8 s
            print(f"[GELSIGHT] camera lost ({self.dev}) - reconnecting in {self._wait:.1f} s", flush=True)
            time.sleep(self._wait)
            if self._open():
                self.n_reconnect += 1
                # keep the zero baseline (same gel, same light): re-zeroing here would take a pressed gel as
                # "flat" if it reconnects during a press, and the height map would come out wrong / inverted
                if not getattr(self, "_zero_done", False):
                    self.zero_req = True
                self.status = "reconnected"
                print(f"[GELSIGHT] reconnected: {self.dev}" +
                      ("" if self.zero_req else " (keeps the zero baseline; 'Zero' to redo)"), flush=True)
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
    def _grads(self, img):
        """surface slopes (gx, gy) from the network, markers filled from around them (backend arrays)"""
        B, xp = self.B, self.B.xp
        if B.gpu:
            q = (B.put(img) >> 1).astype(xp.int32)
            o = self.lut_x[(q[..., 0] << 14) | (q[..., 1] << 7) | q[..., 2]]
            nx, ny = o[..., 0], o[..., 1]
        else:
            nx, ny = self.net.normals(img)
        nz = xp.sqrt(xp.clip(1 - nx ** 2 - ny ** 2, 1e-6, None))
        gx, gy = (-nx / nz).astype(xp.float32), (-ny / nz).astype(xp.float32)
        mk = cv2.inRange(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 0, 70)       # dark markers (CPU, cheap)
        mk = cv2.dilate(mk, np.ones((3, 3), np.uint8), iterations=2)
        if mk.any():                                   # fill the markers from around them (normalized blur)
            hole = B.put(mk > 0)
            ok = (~hole).astype(xp.float32)
            den = B.blur(ok, 3.0) + 1e-6
            gx = xp.where(hole, B.blur(gx * ok, 3.0) / den, gx).astype(xp.float32)
            gy = xp.where(hole, B.blur(gy * ok, 3.0) / den, gy).astype(xp.float32)
        vm = self._valid()
        if not vm.all():
            vmx = B.put(vm)
            gx, gy = xp.where(vmx, gx, 0).astype(xp.float32), xp.where(vmx, gy, 0).astype(xp.float32)
        return gx, gy

    def _depth(self, img):
        gx, gy = self._grads(img)
        return self.B.get(poisson_x(self.B, gx, gy))

    @staticmethod
    def _detrend(d, vm):
        """remove a tilted plane (a + b x + c y), fitted robustly to the gel AWAY from the contact: a brightness /
        exposure change since zeroing gives a constant slope everywhere, which integrates into a ramp"""
        ys, xs = np.nonzero(vm[::4, ::4])
        z = d[::4, ::4][ys, xs].astype(np.float64)
        X = np.column_stack([np.ones_like(z), xs * 4.0 / W_IMG, ys * 4.0 / H_IMG])
        keep = np.ones(len(z), bool)
        for _ in range(3):                              # drop the contact (and outliers), refit
            coef, *_ = np.linalg.lstsq(X[keep], z[keep], rcond=None)
            r = z - X @ coef
            s_ = 1.4826 * np.median(np.abs(r[keep] - np.median(r[keep]))) + 1e-6
            keep = np.abs(r) < 2.5 * s_
            if keep.sum() < 30:
                break
        yy, xx = np.mgrid[0:H_IMG, 0:W_IMG].astype(np.float32)
        return d - (coef[0] + coef[1] * xx / W_IMG + coef[2] * yy / H_IMG).astype(np.float32)

    def _valid(self):
        """the usable gel area: a rounded rectangle 'edge' px inside the image (the corners of the Mini's
        image are dark and give noisy normals, which the integration spreads into the height map)"""
        e = int(getattr(self, "edge", 0))
        if getattr(self, "_vm_e", None) != e and e <= 0:     # no mask: the whole image
            self._vm, self._vm_e = np.ones((H_IMG, W_IMG), bool), e
        if getattr(self, "_vm_e", None) != e:
            m = np.zeros((H_IMG, W_IMG), np.uint8)
            r = 40
            x0, y0, x1, y1 = e, e, W_IMG - 1 - e, H_IMG - 1 - e
            cv2.rectangle(m, (x0 + r, y0), (x1 - r, y1), 255, -1)
            cv2.rectangle(m, (x0, y0 + r), (x1, y1 - r), 255, -1)
            for cx, cy in ((x0 + r, y0 + r), (x1 - r, y0 + r), (x0 + r, y1 - r), (x1 - r, y1 - r)):
                cv2.circle(m, (cx, cy), r, 255, -1)
            self._vm, self._vm_e = m > 0, e
        return self._vm

    def _run(self):
        n_zero, z_acc, ref_img = 0, None, None
        tq = []
        while not self.stop:
            now = time.monotonic()
            due = now - getattr(self, "_t_last", 0.0) >= 1.0 / float(getattr(self, "hz", 10.0))
            if not due and self.zero_req is False and getattr(self, "_zero_done", False) and \
                    self.cap is not None and not isinstance(self.cap, RemoteCap):
                # rate cap WITHOUT decoding: grab() only takes the frame off the camera (the Mini's 8-Mpx JPEG
                # decoding of every frame took a whole CPU core from the ChromaSense)
                try:
                    if not self.cap.grab():
                        self._read()                       # let the failure / reconnect logic see it
                except cv2.error:
                    pass
                continue
            fr = self._read()
            if fr is None:
                continue
            now = time.monotonic()
            self._t_last = now
            tq = [t for t in tq if now - t < 1.0] + [now]
            t_p = time.monotonic()
            img = fr if fr.shape[:2] == (H_IMG, W_IMG) else crop_mini(fr)   # the sender may crop already
            B, xp = self.B, self.B.xp
            if self.net is not None:
                gx, gy = self._grads(img)
            else:
                gx = gy = xp.zeros((H_IMG, W_IMG), xp.float32)
            if self.zero_req:
                self.zero_req, n_zero, z_acc, ref_img = False, 0, None, None
                self.status = "zeroing - do not touch"
            if n_zero < 20:                    # baseline (no contact): mean AND noise of every pixel's slope
                if z_acc is None:
                    z_acc = [xp.zeros(gx.shape, xp.float64) for _ in range(4)]
                z_acc[0] += gx
                z_acc[1] += gy
                z_acc[2] += gx.astype(xp.float64) ** 2
                z_acc[3] += gy.astype(xp.float64) ** 2
                n_zero += 1
                ref_img = img.copy()
                if n_zero == 20:
                    m_x, m_y = z_acc[0] / 20, z_acc[1] / 20
                    s_x = xp.sqrt(xp.clip(z_acc[2] / 20 - m_x ** 2, 0, None))
                    s_y = xp.sqrt(xp.clip(z_acc[3] / 20 - m_y ** 2, 0, None))
                    # noise per pixel (smoothed a little): the dark corners are noisier -> cut more there,
                    # without masking anything out
                    s_ = B.blur(xp.maximum(s_x, s_y).astype(xp.float32), 4.0)
                    self._g0 = (m_x.astype(xp.float32), m_y.astype(xp.float32), s_ + 1e-3)
                    self._zero_done = True
                    self.status = "ready" if self.net else "no depth model"
                continue
            m_x, m_y, s_ = self._g0
            k = float(getattr(self, "gk", 2.5))
            dgx, dgy = gx - m_x, gy - m_y
            if k > 0:                          # slope changes smaller than k x the pixel's own noise = noise.
                t2 = (k * s_) ** 2                 # non-negative garrote: zero below k*noise, almost no bias on
                dgx = xp.where(dgx * dgx > t2, dgx - t2 / xp.where(dgx == 0, 1, dgx), 0).astype(xp.float32)
                dgy = xp.where(dgy * dgy > t2, dgy - t2 / xp.where(dgy == 0, 1, dgy), 0).astype(xp.float32)
            d = poisson_x(B, dgx, dgy) * MMPP
            sg = float(self.sign)
            if sg == 0:                                                      # auto: the press is the bigger side
                sg = 1.0 if float(d.max()) >= -float(d.min()) else -1.0
            d = B.get(B.blur((sg * d).astype(xp.float32), 1.5))      # back to the CPU (detrend: small)
            vm = self._valid()
            d = self._detrend(d, vm)                    # the flat (untouched) gel at 0: no tilt / ramp
            d[~vm] = 0.0
            dp = getattr(self, "_d_ema", None)          # light temporal smoothing (camera noise)
            d = d if dp is None or dp.shape != d.shape else 0.6 * d + 0.4 * dp
            self._d_ema = d
            self.post(self, img, d, now, len(tq) / max(now - tq[0], 1e-3), ref_img)
            self.proc_ms = 0.8 * self.proc_ms + 0.2 * 1000 * (time.monotonic() - t_p)
            if not self.status.startswith(("zeroing", "camera lost")):
                self.status = ("NO DEPTH MODEL  ·  " if self.net is None else "") + f"proc {self.proc_ms:.0f} ms" + \
                    (f"  ·  reconnects {self.n_reconnect}" if self.n_reconnect else "")


class GelSightDemo:
    """no GelSight: the SAME synthetic presses as sensor_gui.Demo, seen through the GelSight Mini window
    (the central 20.3 x 15.2 mm of the ChromaSense gel), drawn like a GelSight image (shading + markers),
    then through the same GelPost as the real sensor. Pass the ChromaSense Demo (stepped first)."""

    def __init__(self, cs_demo, cs_gw=25.0, cs_gh=32.0, grid=(30, 40)):
        self.cs, self.cgw, self.cgh, self.grid = cs_demo, cs_gw, cs_gh, grid
        self.gw, self.gh = W_IMG * MMPP, H_IMG * MMPP
        self.t0 = cs_demo.t0
        self.events, self.f, self.g, self.emb, self.new_f, self.A, self.d = [], {}, None, None, False, {}, None
        self.status, self.cmin, self.rel = None, 0.05, 0.3
        yy, xx = np.mgrid[0:H_IMG, 0:W_IMG].astype(np.float32)
        self.base = np.dstack([150 + 40 * (xx / W_IMG), 140 + 30 * (yy / H_IMG),
                               120 + 20 * (1 - xx / W_IMG)]).astype(np.float32)
        self.rng = np.random.default_rng(3)
        self.post = GelPost(grid)
        self.ref = self._image(np.zeros((H_IMG, W_IMG), np.float32), 0, 0)

    def key(self, k):
        pass

    def close(self):
        pass

    def _image(self, d_s, sx_px, sy_px):
        gy, gx = np.gradient(d_s / MMPP)
        img = np.clip(self.base + np.dstack([gx * 900, gy * 900, -(gx + gy) * 500]), 0, 255).astype(np.uint8)
        for yv in np.arange(18, H_IMG, 30):
            for xv in np.arange(18, W_IMG, 30):
                w = float(np.clip(d_s[int(yv), int(xv)] / 0.1, 0, 1))
                p = (int(xv + sx_px * (0.3 + 0.7 * w) - gx[int(yv), int(xv)] * 30),
                     int(yv + sy_px * (0.3 + 0.7 * w) - gy[int(yv), int(xv)] * 30))
                cv2.circle(img, p, 4, (25, 25, 25), -1, cv2.LINE_AA)
        return img

    def step(self, now=None):
        cs = self.cs
        g_cs = cs.g if cs.g is not None else np.zeros((40, 32), np.float32)
        R, C = g_cs.shape
        x0, y0 = (self.cgw - self.gw) / 2, (self.cgh - self.gh) / 2
        mx = (x0 + (np.arange(W_IMG) + 0.5) * MMPP) / self.cgw * C - 0.5
        my = (y0 + (np.arange(H_IMG) + 0.5) * MMPP) / self.cgh * R - 0.5
        MX, MY = np.meshgrid(mx.astype(np.float32), my.astype(np.float32))
        d = cv2.remap(g_cs.astype(np.float32), MX, MY, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)
        d_s = np.clip(cv2.GaussianBlur(d, (0, 0), 2.0), 0, None) * 1.08
        d = d_s + self.rng.normal(0, 0.004, d.shape).astype(np.float32)
        sx = cs.f.get("shear_x", 0) * self.cgw / 240 / MMPP
        sy = cs.f.get("shear_y", 0) * self.cgw / 240 / MMPP
        img = self._image(d_s, sx, sy)
        self.post(self, img, d, time.monotonic() if now is None else now, 25.0, self.ref)


# ------------------------------------------------------------------------------------------------ own process
def _worker(q_out, q_cmd, kw):
    """runs GelSightLive in its OWN process (lower priority): the GelSight's camera decoding and depth
    reconstruction then never slow down the GUI or the ChromaSense"""
    try:
        os.nice(int(kw.pop("nice", 5)))
    except (OSError, AttributeError):
        pass
    # its OWN CPU core(s): OpenCV would otherwise spread the decoding / integration over all cores and slow
    # the ChromaSense camera process; default = the last two cores
    cores = kw.pop("cores", None)
    try:
        n = os.cpu_count() or 1
        cs = {int(c) for c in str(cores).split(",")} if cores else ({n - 2, n - 1} if n >= 4 else {n - 1})
        os.sched_setaffinity(0, cs)
        cv2.setNumThreads(len(cs))
        print(f"[GELSIGHT] own process on CPU core(s) {sorted(cs)} of {n}", flush=True)
    except (AttributeError, OSError, ValueError):
        cv2.setNumThreads(1)
    hz = kw.pop("hz", 15.0)
    src = GelSightLive(**kw)
    src.hz = hz
    last_st = 0.0
    while True:
        while not q_cmd.empty():
            c = q_cmd.get()
            if c[0] == "quit":
                src.close()
                return
            if c[0] == "key":
                src.key(c[1])
            elif c[0] == "set":
                setattr(src, c[1], c[2])
        now = time.monotonic()
        if src.new_f:
            src.new_f = False
            ev, src.events = list(src.events), []
            msg = dict(A=src.A, g=src.g, f=src.f, emb=src.emb, events=ev, status=src.status, dev=src.dev)
            if q_out.full():
                try:
                    q_out.get_nowait()                     # drop the older one: always the newest
                except Exception:
                    pass
            q_out.put(msg)
            last_st = now
        elif now - last_st > 0.5:                          # status only (zeroing / reconnecting)
            if not q_out.full():
                q_out.put(dict(status=src.status, dev=src.dev))
            last_st = now
        time.sleep(0.005)


class GelSightProcess:
    """the GelSight Mini in a separate process; same attributes as GelSightLive for the GUI"""

    def __init__(self, hz=15.0, **kw):
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        self.q_out, self.q_cmd = ctx.Queue(maxsize=2), ctx.Queue()
        self.p = ctx.Process(target=_worker, args=(self.q_out, self.q_cmd, dict(kw, hz=hz)), daemon=True)
        self.p.start()
        self.gw, self.gh = W_IMG * MMPP, H_IMG * MMPP
        self.emb, self.f, self.g, self.A, self.events, self.new_f = None, {}, None, {}, [], False
        self.status, self.dev = "starting", kw.get("dev") or find_device()
        self.stop = False
        threading.Thread(target=self._rx, daemon=True).start()

    def _rx(self):
        while not self.stop:
            try:
                m = self.q_out.get(timeout=0.5)
            except Exception:
                continue
            self.status, self.dev = m.get("status", self.status), m.get("dev", self.dev)
            if "A" in m:
                self.A, self.g, self.f, self.emb = m["A"], m["g"], m["f"], m["emb"]
                self.events.extend(m["events"])
                del self.events[:-40]
                self.new_f = True

    def key(self, k):
        self.q_cmd.put(("key", k))

    def set(self, name, val):
        self.q_cmd.put(("set", name, val))

    def close(self):
        self.stop = True
        try:
            self.q_cmd.put(("quit",))
            self.p.join(2.0)
        except Exception:
            pass
        if self.p.is_alive():
            self.p.terminate()
