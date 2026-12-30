"""Gel twin from the RAW DOT FLOW (in-plane displacement of the dot layer), no depth needed.
Model: tractions on the top surface (normal p >= 0, shear t = alpha * p, i.e. shear follows the pressure,
alpha = (Fx/Fz, Fy/Fz)); observed: in-plane displacement at the dot layer z_obs (default 3.0 mm = the
skin / Solaris interface the camera looks at). Unknowns: p map + alpha (2 numbers)."""
import numpy as np
from gel_layer import GelLayer, LAYERS_DATASHEET
from reverse_twin import _cg

C1_SCALE = 1.37          # fine-mesh FEBio + MTS (21 Dec 2026): c1 = 1.37 x datasheet
# WINDOW: the working picture (240 x 320 px) shows the 18 x 24 mm pattern area, not the whole 25 x 32 mm gel. With
# 25 x 32 every length was ~1.4 x too long (a 7 mm cylinder came out 13.5 mm wide; with 18 x 24: 7.6 mm at 1 kg).
WINDOW = (18.0, 24.0)
# force calibration F = a * Fz_twin ** b (b < 1: the real flow grows faster than the linear gel model).
#  25 x 32: fitted on weights (camera4, 7 mm cylinder, 100 g - 1 kg, two runs, 21 Dec 2026): mean error 9 %, max 17 %
#  18 x 24: camera4, 30 Dec 2026, one calibration for every shape: F = a * Fz_twin ** b * area ** c (area = contact area
#           in mm2): a flat face moves the dots more per N than a small round tip. Square, star, cylinder, half round and
#           pentagon, 100 g - 1 kg, 60 snapshots: mean error 8 %; a shape left out of the fit: 10 %
CALS = {(25.0, 32.0): (1.480, 0.600), (18.0, 24.0): (2.637, 1.000, -0.306)}
AREA_LIM = (12.0, 110.0)                               # mm2, the areas the correction was checked on, roughly
CAL_RANGE = (1.0, 10.0)                                # N, the loads the calibration covers


def cal_for(gw, gh):
    """calibration of this window; another size: scaled from 18 x 24 (twin force grows with the window area)"""
    k = (float(gw), float(gh))
    if k in CALS:
        return CALS[k]
    a, b, c = CALS[WINDOW]
    q = WINDOW[0] * WINDOW[1] / (k[0] * k[1])
    return a * q ** (b + c), b, c


def calibrated(Fz, cal, area=None, toe=0.23):
    """twin force -> N. Below toe (the lightest press of the calibration) a straight line to 0: the power law alone is
    very steep there and turns leftovers of a few hundredths of a px into 1 - 2 N"""
    if not cal or Fz <= 0:
        return max(Fz, 0.0)
    a, b = cal[:2]
    if len(cal) > 2 and area:
        a *= float(np.clip(area, *AREA_LIM)) ** cal[2]
    return a * Fz ** b if Fz >= toe else a * toe ** b * Fz / toe


def no_drift(fx, fy):
    """flow minus the whole-gel shift seen on a ring near the window edge"""
    R, C = fx.shape; ring = np.zeros((R, C), bool); ring[2:6, 2:-2] = ring[-6:-2, 2:-2] = True
    ring[2:-2, 2:6] = ring[2:-2, -6:-2] = True
    return fx - float(np.median(fx[ring])), fy - float(np.median(fy[ring]))


def contact_area(p, dx, rel=0.35, up=4):
    """contact area (mm2) of a pressure map: where p > rel x peak. The map is a little blurred, so its foot is wider
    than the contact; rel = 0.35 gives the true area within ~30 % for cylinders, bars and squares (simulated presses)"""
    import cv2
    p = np.asarray(p, np.float32)
    if p.max() <= 0:
        return 0.0
    P = cv2.resize(p, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
    return float((P > rel * P.max()).sum() * (dx / up) ** 2)


class FlowTwin:
    def __init__(self, gel_w=24.0, gel_h=18.0, dx=0.4, z_obs=3.0, scale=C1_SCALE):
        self.gw, self.gh, self.dx = gel_w, gel_h, dx
        self.m = GelLayer([(h, c1 * scale) for h, c1 in LAYERS_DATASHEET], z_obs=z_obs)
        self.nx, self.ny = int(round(gel_w / dx)), int(round(gel_h / dx))
        Ny, Nx = 2 * self.ny, 2 * self.nx
        kx = 2 * np.pi * np.fft.fftfreq(Nx, dx); ky = 2 * np.pi * np.fft.fftfreq(Ny, dx)
        KX, KY = np.meshgrid(kx, ky); K = np.hypot(KX, KY); Kn = np.where(K > 0, K, 1)
        c, s = np.where(K > 0, KX / Kn, 1.0), np.where(K > 0, KY / Kn, 0.0)
        Czz, Czl, Clz, Cll, Ctt = self.m.transfer(K)
        # in-plane displacement (x, y) from (tx, ty, p)
        self.Gxp, self.Gyp = Clz * c, Clz * s
        self.Gxx = Cll * c * c + Ctt * s * s; self.Gyy = Cll * s * s + Ctt * c * c; self.Gxy = (Cll - Ctt) * c * s
        self.Gzp = Czz
        self.sh = (Ny, Nx)
        for k in ("Gxp", "Gyp", "Gxx", "Gyy", "Gxy", "Gzp"):       # real maps: half of the spectrum is enough (2x faster)
            setattr(self, k, getattr(self, k)[:, : Nx // 2 + 1])

    def _f(self, a):
        return np.fft.rfft2(a, self.sh)

    def _i(self, A):
        return np.fft.irfft2(A, self.sh)[: self.ny, : self.nx]

    def forward(self, p, tx=None, ty=None):
        P = self._f(p); TX = self._f(0 * p if tx is None else tx); TY = self._f(0 * p if ty is None else ty)
        ux = self._i(self.Gxp * P + self.Gxx * TX + self.Gxy * TY)
        uy = self._i(self.Gyp * P + self.Gxy * TX + self.Gyy * TY)
        uz = self._i(self.Gzp * P)
        return ux, uy, uz

    def _A(self, p, al):                       # p -> (ux, uy) with t = al * p
        P = self._f(p)
        return (self._i((self.Gxp + al[0] * self.Gxx + al[1] * self.Gxy) * P),
                self._i((self.Gyp + al[0] * self.Gxy + al[1] * self.Gyy) * P))

    def _AT(self, rx, ry, al):
        RX, RY = self._f(rx), self._f(ry)
        return self._i(np.conj(self.Gxp + al[0] * self.Gxx + al[1] * self.Gxy) * RX
                       + np.conj(self.Gyp + al[0] * self.Gxy + al[1] * self.Gyy) * RY)

    def _resample(self, a):
        import cv2
        return cv2.resize(np.asarray(a, np.float32), (self.nx, self.ny), interpolation=cv2.INTER_AREA).astype(float)

    def solve(self, ux_mm, uy_mm, mask=None, iters=80, reg=1e-3, outer=6, border_mm=1.6, sup_frac=0.1, smooth=0.0,
              shear=True):
        """ux/uy: dot-layer displacement maps (mm) over the gel window. The outer border_mm of the window is not
        fitted (the sensor's soft boundary mask distorts the flow there). Contact support = where the smoothed
        flow divergence (a press pushes the dots OUTWARD: positive divergence over the contact) is above
        sup_frac x its peak (all patches), slightly grown; or the given mask."""
        import cv2
        ux, uy = self._resample(ux_mm), self._resample(uy_mm)
        b = max(1, int(round(border_mm / self.dx)))
        w = np.zeros((self.ny, self.nx)); w[b:-b, b:-b] = 1.0
        ux, uy = ux * w, uy * w
        lam = reg * float(np.max(np.abs(self.Gxp)) ** 2)
        if mask is None:
            dv = np.gradient(ux, self.dx, axis=1) + np.gradient(uy, self.dx, axis=0)
            dv = cv2.GaussianBlur(dv.astype(np.float32), (0, 0), 1.0 / self.dx) * w
            sup = dv > sup_frac * max(float(dv.max()), 1e-12)
            # every contact patch counts, not only the largest: a star or a tilted square touches with several, and
            # keeping one of them lost up to half of the force (30 Dec 2026, weights on three shapes)
            sup = cv2.dilate(sup.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        else:
            sup = self._resample(mask.astype(float)) > 0.5
        al = np.zeros(2)
        p = np.zeros((self.ny, self.nx))
        Aw = lambda q, al: tuple(a * w for a in self._A(q, al))
        for _ in range(outer if shear else 1):              # alternate: p on the support (p >= 0), then alpha
            m = sup.copy()
            for _a in range(3):
                n = int(m.sum())
                if n == 0:
                    break
                def AtA(v, m=m, al=al):
                    q = np.zeros_like(p); q[m] = v
                    out = self._AT(*Aw(q, al), al)[m] + lam * v
                    if smooth > 0:                          # smoothness prior: penalise the Laplacian of p
                        L = cv2.Laplacian(q.astype(np.float64), cv2.CV_64F)
                        out = out + smooth * lam * cv2.Laplacian(L, cv2.CV_64F)[m]
                    return out
                v = _cg(AtA, self._AT(ux, uy, al)[m], p[m], iters)
                p = np.zeros_like(p); p[m] = v
                if (v >= 0).all():
                    break
                m = m & (p > 0)
            p = np.maximum(p, 0)
            if not shear or p.max() <= 0:
                break
            P = self._f(p)
            bx = self._i(self.Gxx * P) * w, self._i(self.Gxy * P) * w
            by = self._i(self.Gxy * P) * w, self._i(self.Gyy * P) * w
            r0 = (ux - self._i(self.Gxp * P) * w, uy - self._i(self.Gyp * P) * w)
            M = np.array([[np.sum(bx[0] ** 2 + bx[1] ** 2), np.sum(bx[0] * by[0] + bx[1] * by[1])],
                          [np.sum(bx[0] * by[0] + bx[1] * by[1]), np.sum(by[0] ** 2 + by[1] ** 2)]])
            rhs = np.array([np.sum(bx[0] * r0[0] + bx[1] * r0[1]), np.sum(by[0] * r0[0] + by[1] * r0[1])])
            al = np.clip(np.linalg.solve(M + 1e-12 * np.eye(2), rhs), -1.5, 1.5)
        a = self.dx ** 2; Fz = float(p.sum() * a)
        fit = Aw(p, al); res = float(np.sqrt(np.sum((fit[0] - ux) ** 2 + (fit[1] - uy) ** 2) /
                                            max(np.sum(ux ** 2 + uy ** 2), 1e-12)))
        return dict(Fz=Fz, Fx=float(al[0] * Fz), Fy=float(al[1] * Fz), p=p, alpha=al, support=sup, residual=res)


class Creep:
    """The gel is slow: after a load only a third of its movement comes at once, a third within a second and the last third
    over ~20 s, and it goes back as slowly. This works the load out of that: u = J0 F + sum(c), dc/dt = (J F - c) / tau.
    Constants from the release of a 500 g weight (camera4, 30 Dec 2026), the slow part a little milder: hand presses creep less."""
    J, TAU = (0.31, 0.33), (0.53, 8.0)
    SCALE = 0.95                      # the weights of CALS were read ~10 s after the touch, before the gel was at rest

    def __init__(self):
        self.c, self.t, self.c0 = np.zeros(2), None, 0.0

    def rest(self, t):
        """no contact: the gel goes back; what is left at the next touch is already in the zero of that touch"""
        if self.t is not None:
            self.c *= np.exp(-max(t - self.t, 0.0) / np.array(self.TAU))
        self.t, self.c0 = t, float(self.c.sum())

    def load(self, u, t):
        dt = 0.07 if self.t is None else min(max(t - self.t, 1e-3), 1.0)
        J, a = np.array(self.J), 1.0 - np.exp(-dt / np.array(self.TAU))
        left = self.c * (1.0 - a)
        f = max((u + self.c0 - float(left.sum())) / (1.0 - J.sum() + float((a * J).sum())), 0.0)
        self.c, self.t = left + a * J * f, t
        return f * self.SCALE


class FlowWorker:
    """runs FlowTwin in its own thread on the newest flow grid. submit((fx_px, fy_px, W_px)) ->
    .result = dict(Fz, Fx, Fy, p, alpha, support, t) or None."""
    def __init__(self, gel_w, gel_h, dx=0.6, gain=1.0, min_px=0.05, cal="auto", outer=2, iters=25,
                 smooth_in=0.5, smooth_out=0.25, smooth=300.0, creep=True):
        import threading
        cal = cal_for(gel_w, gel_h) if cal == "auto" else cal
        self.args, self.gain, self.min_px, self.cal, self.outer, self.iters = (gel_w, gel_h, dx), gain, min_px, cal, outer, iters
        self.result, self.rate, self.ready, self.err = None, 0.0, False, None
        # steadiness: EMA on the incoming flow (weight of the new frame), a median of the last 3 forces
        # (kills single-frame spikes) and an EMA on the shown forces. All of it steps aside while the press changes
        # (see _adapt), so a new load is shown at once and only a held one is smoothed
        self.smooth_in, self.smooth_out = smooth_in, smooth_out
        self.smooth = smooth      # smoothness prior on the pressure map (round, even map; force -4 % at 1 kg)
        self._fprev, self._hist, self._out, self._contact, self._depth, self._p = None, [], None, None, None, None
        # contact gate: no contact for hold_s -> 0 N. The flow left just before a touch (the gel relaxes for seconds after
        # a press) is the zero of that touch: the quietest frame of the last 1.5 s
        self.hold_s, self._quiet, self._base, self._t_contact = 0.2, [], None, -1e9
        self.creep, self._shown = Creep() if creep else None, None
        self.idle_px = 0.6        # without the sensor's contact flag, a press must move some dots > 0.6 px
        self._f, self._ev, self._stop = None, threading.Event(), False
        threading.Thread(target=self._run, daemon=True).start()

    @staticmethod
    def _adapt(w, change, small, big):
        """weight of the newest value: w for a change up to small (noise), 1 from big on"""
        return w + (1.0 - w) * float(np.clip((change - small) / (big - small), 0.0, 1.0))

    def submit(self, f, contact=None, depth=None):
        """f = (fx_px, fy_px, W_px); contact = the sensor's own contact flag (None = unknown); depth = the sensor's
        (cleaned) depth grid in mm, optional: then the pressure MAP follows the depth shape (contact problem on the
        depth, like the depth twin) and is scaled to the flow twin's calibrated force"""
        self._f, self._contact, self._depth = f, contact, depth; self._ev.set()

    def close(self):
        self._stop = True; self._ev.set()

    def _run(self):
        import time
        try:
            gw, gh, dx = self.args
            T = FlowTwin(gw, gh, dx=dx)
        except Exception as e:
            self.err = f"flow twin: {e}"; return
        self.ready = True; n, t0 = 0, time.monotonic()
        while not self._stop:
            self._ev.wait(0.5); self._ev.clear()
            f = self._f
            if f is None:
                continue
            fx, fy, W = f
            # drift / creep removal: the whole-gel shift seen on a ring near the window edge (no contact there)
            fx, fy = no_drift(fx, fy)
            c, now = self._contact, time.monotonic()
            if c is False:
                self._quiet = [q for q in self._quiet if now - q[0] < 1.5] + [(now, float(np.hypot(fx, fy).max()), fx, fy)]
                if now - self._t_contact < self.hold_s:         # a dropout of the flag: keep the last result
                    continue
                self._base = self._fprev = None
            elif c:
                self._t_contact = now
                if self._base is None:
                    q = min(self._quiet, key=lambda v: v[1]) if self._quiet else None
                    self._base = (q[2], q[3]) if q is not None and q[2].shape == fx.shape else (0 * fx, 0 * fy)
                    self._quiet = []
                fx, fy = fx - self._base[0], fy - self._base[1]
            if self._fprev is not None and self._fprev[0].shape == fx.shape:
                dif = float(np.sqrt(np.mean((fx - self._fprev[0]) ** 2 + (fy - self._fprev[1]) ** 2)))
                lev = float(np.sqrt(np.mean(fx ** 2 + fy ** 2)))
                a_ = self._adapt(self.smooth_in, dif, 0.12 + 0.03 * lev, 0.24 + 0.10 * lev)
                fx = a_ * fx + (1 - a_) * self._fprev[0]; fy = a_ * fy + (1 - a_) * self._fprev[1]
            self._fprev = (fx, fy)
            mx = float(np.hypot(fx, fy).max())
            if mx < self.min_px or c is False or (c is None and mx < self.idle_px):   # noise / release leftovers
                self._hist, self._out, self._p, self._shown = [], None, None, None
                if self.creep is not None:
                    self.creep.rest(now)
                self.result = dict(Fz=0.0, Fx=0.0, Fy=0.0, p=None, alpha=np.zeros(2), support=None,
                                   area_mm2=0.0, centre=(0.0, 0.0), t=time.monotonic())
                continue
            mm = self.args[0] / float(W) * self.gain                # px of the working grid -> mm
            r = T.solve(fx * mm, fy * mm, outer=self.outer, iters=self.iters, smooth=self.smooth)   # ~40 ms (8x faster than 0.5 mm / 80 it)
            r["Fz_raw"] = r["Fz"]
            r["uz"] = T.forward(r["p"])[2]                    # the twin's own gel surface (for the 3-D view)
            p = r["p"]; a = T.dx ** 2; ps = max(float(p.sum()), 1e-12)
            r["area_mm2"] = contact_area(p, T.dx)
            if self.cal and r["Fz"] > 0:                       # weight calibration
                k = calibrated(r["Fz"], self.cal, r["area_mm2"]) / r["Fz"]
                r["Fz"], r["Fx"], r["Fy"] = r["Fz"] * k, r["Fx"] * k, r["Fy"] * k
            yy, xx = np.mgrid[0:T.ny, 0:T.nx]
            r["centre"] = (float(((p * (xx + .5)).sum() / ps) * T.dx - T.gw / 2),
                           float(((p * (yy + .5)).sum() / ps) * T.dx - T.gh / 2))
            self._hist = (self._hist + [(r["Fz"], r["Fx"], r["Fy"])])[-3:]
            med = np.median(np.array(self._hist), axis=0)
            if self._out is None or med[0] < 0.05:
                self._out = med
            else:
                b_ = self._adapt(self.smooth_out, float(np.abs(med - self._out).max()), 0.04 + 0.02 * med[0],
                                 0.10 + 0.06 * med[0])
                self._out = b_ * med + (1 - b_) * self._out
            r["Fz_frame"] = r["Fz"]
            r["Fz"], r["Fx"], r["Fy"] = (float(v) for v in self._out)
            if self.creep is not None and r["Fz"] > 0:         # the load behind the slow gel
                f_ = self.creep.load(r["Fz"], now)
                if self._shown is not None:
                    w_ = self._adapt(0.35, abs(f_ - self._shown), 0.06 + 0.03 * f_, 0.15 + 0.08 * f_)
                    f_ = w_ * f_ + (1 - w_) * self._shown
                self._shown = f_; k = f_ / r["Fz"]
                r["Fz_gel"] = r["Fz"]
                r["Fz"], r["Fx"], r["Fy"] = f_, r["Fx"] * k, r["Fy"] * k
            # the shown map: half of the last one kept (no flicker), and its total = the force shown
            if p.sum() > 0:
                sh_ = p / (p.sum() * a)
                w_ = 1.0 if self._p is None else self._adapt(0.5, float(np.abs(sh_ - self._p).sum()) * a, 0.10, 0.30)
                self._p = sh_ if self._p is None else w_ * sh_ + (1 - w_) * self._p
                r["p"] = self._p * (r["Fz"] / (self._p.sum() * a))
            d = self._depth
            if d is not None and float(np.max(d)) > 0.02 and r["Fz"] > 0:
                try:                                       # pressure MAP from the depth shape, total = twin force
                    if getattr(self, "_rt", None) is None:
                        from reverse_twin import ReverseTwin
                        self._rt = ReverseTwin(self.args[0], self.args[1], dx=0.5)
                    rt = self._rt; uzd = rt._resample(d)
                    ps = rt.contact_solve(uzd, uzd > max(0.35 * uzd.max(), 0.02), cg_iters=120)
                    tot = float(ps.sum()) * rt.dx ** 2
                    if tot > 0:
                        r["p"] = ps * (r["Fz"] / tot); r["uz"] = rt.forward(ps)[0]   # model surface (no edge stripes)
                except Exception:
                    pass
            r["t"] = time.monotonic(); self.result = r
            n += 1
            if time.monotonic() - t0 > 2.0:
                self.rate, n, t0 = n / (time.monotonic() - t0), 0, time.monotonic()


def _proc_main(conn, args, kw, max_hz):
    """child process: FlowWorker on the newest flow from the pipe; results back at most max_hz"""
    import os, time
    try:
        os.nice(10)                                       # the sensor and the GUI come first
    except OSError:
        pass
    w = FlowWorker(*args, **kw)
    last, t_send = None, 0.0
    while True:
        got = None
        while conn.poll(0.02):                            # drain: keep only the newest flow (+ depth)
            m = conn.recv()
            if m is None:
                w.close(); return
            got = m
        if got is not None:
            w.submit(*got)
        r = w.result
        now = time.monotonic()
        if (r is not last and now - t_send >= 1.0 / max_hz) or (w.ready and t_send == 0.0):
            last, t_send = r, now
            msg = dict(ready=w.ready, err=w.err, rate=w.rate)
            if r is not None:
                msg.update({k: r.get(k) for k in ("Fz", "Fx", "Fy", "area_mm2", "centre")})
                for k in ("p", "uz"):
                    v = r.get(k)
                    msg[k] = None if v is None else np.asarray(v, np.float32)
            conn.send(msg)


class FlowProc:
    """FlowWorker in its OWN PROCESS (one thread, nice 10, results at most max_hz): the GUI process and its GIL
    stay free, so the camera / GUI frame rates are not pulled down. Same interface as FlowWorker."""
    def __init__(self, gel_w, gel_h, max_hz=8.0, **kw):
        import multiprocessing as mp, os, threading
        self.result, self.rate, self.ready, self.err = None, 0.0, False, None
        self.gain = kw.get("gain", 1.0)
        ctx = mp.get_context("spawn")
        self._c, child = ctx.Pipe()
        old = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
        for k in old:
            os.environ[k] = "1"                           # one core for the twin
        self._p = ctx.Process(target=_proc_main, args=(child, (gel_w, gel_h), kw, max_hz), daemon=True)
        self._p.start()
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        threading.Thread(target=self._rx, daemon=True).start()

    def _rx(self):
        import time
        while True:
            try:
                m = self._c.recv()
            except (EOFError, OSError):
                return
            self.ready, self.err, self.rate = m["ready"], m["err"], m["rate"]
            if "Fz" in m:
                self.result = dict(Fz=m["Fz"], Fx=m["Fx"], Fy=m["Fy"], p=m["p"], uz=m["uz"],
                                   area_mm2=m["area_mm2"], centre=m["centre"], t=time.monotonic())

    def submit(self, f, contact=None, depth=None):
        try:
            self._c.send((f, contact, depth))
        except (OSError, ValueError):
            pass

    def close(self):
        try:
            self._c.send(None)
        except (OSError, ValueError):
            pass
