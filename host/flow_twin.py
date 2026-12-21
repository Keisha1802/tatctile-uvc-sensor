"""Gel twin from the RAW DOT FLOW (in-plane displacement of the dot layer), no depth needed.
Model: tractions on the top surface (normal p >= 0, shear t = alpha * p, i.e. shear follows the pressure,
alpha = (Fx/Fz, Fy/Fz)); observed: in-plane displacement at the dot layer z_obs (default 3.0 mm = the
skin / Solaris interface the camera looks at). Unknowns: p map + alpha (2 numbers)."""
import numpy as np
from gel_layer import GelLayer, LAYERS_DATASHEET
from reverse_twin import _cg

C1_SCALE = 1.37          # fine-mesh FEBio + MTS (21 Dec 2026): c1 = 1.37 x datasheet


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

    def _f(self, a):
        return np.fft.fft2(a, self.sh)

    def _i(self, A):
        return np.real(np.fft.ifft2(A))[: self.ny, : self.nx]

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

    def solve(self, ux_mm, uy_mm, mask=None, iters=60, reg=1e-3, outer=8):
        """ux/uy: dot-layer displacement maps (mm) over the gel window. mask: contact support (bool map,
        any size) - if None it is found from a first unconstrained pass."""
        ux, uy = self._resample(ux_mm), self._resample(uy_mm)
        al = np.zeros(2)
        mx, my = float(ux.mean()), float(uy.mean())
        lam = reg * float(np.max(np.abs(self.Gxp)) ** 2)
        if mask is None:
            b = self._AT(ux, uy, al)
            # support from the flow with its net translation (= shear) removed: a press is a radial pattern
            ux0, uy0 = ux - mx, uy - my
            b = self._AT(ux0, uy0, al)
            p0 = _cg(lambda v: self._AT(*self._A(v.reshape(b.shape), al), al).ravel() + lam * v,
                     b.ravel(), np.zeros(b.size), iters).reshape(b.shape)
            sup = p0 > 0.25 * p0.max() if p0.max() > 0 else np.zeros_like(p0, bool)
        else:
            sup = self._resample(mask.astype(float)) > 0.5
        p = np.zeros((self.ny, self.nx))
        for _ in range(outer):                               # alternate: p on the support (p >= 0), then alpha
            m = sup.copy()
            for _a in range(3):
                n = int(m.sum())
                if n == 0:
                    break
                def AtA(v, m=m):
                    q = np.zeros_like(p); q[m] = v
                    return self._AT(*self._A(q, al), al)[m] + lam * v
                v = _cg(AtA, self._AT(ux, uy, al)[m], p[m], iters)
                p = np.zeros_like(p); p[m] = v
                if (v >= 0).all():
                    break
                m = m & (p > 0)
            p = np.maximum(p, 0)
            # alpha: least squares for the shear part given p
            P = self._f(p)
            bx = self._i(self.Gxx * P), self._i(self.Gxy * P)        # d(ux,uy)/d alpha_x
            by = self._i(self.Gxy * P), self._i(self.Gyy * P)        # d(ux,uy)/d alpha_y
            r0 = (ux - self._i(self.Gxp * P), uy - self._i(self.Gyp * P))
            M = np.array([[np.sum(bx[0] * bx[0] + bx[1] * bx[1]), np.sum(bx[0] * by[0] + bx[1] * by[1])],
                          [np.sum(bx[0] * by[0] + bx[1] * by[1]), np.sum(by[0] * by[0] + by[1] * by[1])]])
            rhs = np.array([np.sum(bx[0] * r0[0] + bx[1] * r0[1]), np.sum(by[0] * r0[0] + by[1] * r0[1])])
            al = np.linalg.solve(M + 1e-12 * np.eye(2), rhs) if p.max() > 0 else np.zeros(2)
        a = self.dx ** 2; Fz = float(p.sum() * a)
        return dict(Fz=Fz, Fx=float(al[0] * Fz), Fy=float(al[1] * Fz), p=p, alpha=al, support=sup)


class FlowWorker:
    """runs FlowTwin in its own thread on the newest flow grid. submit((fx_px, fy_px, W_px)) ->
    .result = dict(Fz, Fx, Fy, p, alpha, support, t) or None."""
    def __init__(self, gel_w, gel_h, dx=0.5, gain=1.0, min_px=0.05):
        import threading
        self.args, self.gain, self.min_px = (gel_w, gel_h, dx), gain, min_px
        self.result, self.rate, self.ready, self.err = None, 0.0, False, None
        self._f, self._ev, self._stop = None, threading.Event(), False
        threading.Thread(target=self._run, daemon=True).start()

    def submit(self, f):
        self._f = f; self._ev.set()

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
            if float(np.hypot(fx, fy).max()) < self.min_px:        # nothing above the camera noise
                self.result = dict(Fz=0.0, Fx=0.0, Fy=0.0, p=None, alpha=np.zeros(2), support=None,
                                   area_mm2=0.0, centre=(0.0, 0.0), t=time.monotonic())
                continue
            mm = self.args[0] / float(W) * self.gain                # px of the working grid -> mm
            r = T.solve(fx * mm, fy * mm)
            p = r["p"]; a = T.dx ** 2; ps = max(float(p.sum()), 1e-12)
            yy, xx = np.mgrid[0:T.ny, 0:T.nx]
            r["area_mm2"] = float((p > 0.05 * p.max()).sum() * a) if p.max() > 0 else 0.0
            r["centre"] = (float(((p * (xx + .5)).sum() / ps) * T.dx - T.gw / 2),
                           float(((p * (yy + .5)).sum() / ps) * T.dx - T.gh / 2))
            r["t"] = time.monotonic(); self.result = r
            n += 1
            if time.monotonic() - t0 > 2.0:
                self.rate, n, t0 = n / (time.monotonic() - t0), 0, time.monotonic()
