"""Reverse gel twin: measured surface displacement -> contact tractions -> force, contact patch, shape.

    twin = ReverseTwin(gel_w=24, gel_h=18)             # gel window in mm (what the depth grid covers)
    r = twin.solve(depth_mm_grid, shear_x_mm=None, shear_y_mm=None)
    r["Fz"], r["Fx"], r["Fy"]   (N)   r["p"] (MPa map)   r["contact"] (bool map)   r["centre"] (mm)

Model: linear-elastic layered gel (gel_layer.GelLayer: Solaris 3 mm + Dragon Skin 10 0.5 mm, bonded
to the window). The inverse is a regularised least-squares fit with contact pressure >= 0 (FISTA,
FFT forward/adjoint), so a blurred or noisy depth map gives a smooth, non-negative pressure map.
Stiffness: datasheet c1 x STIFF_SCALE. STIFF_SCALE = 1.18 makes this linear model's 7 mm flat punch
match the MTS cylinder slope (10.3 N/mm above the seating, 0.5-1.0 mm).
DEPTH_GAIN: the ChromaSense depth reads ~22 % low in indented volume on the MTS cylinder (31 vs 40 mm^3
per mm), so the measured depth is multiplied by 1.28 before the twin (sensor-specific; re-fit with weights).
"""
import threading, time
import numpy as np
from gel_layer import GelLayer, LAYERS_DATASHEET

STIFF_SCALE = 1.18
DEPTH_GAIN = 1.28


def _cg(A, b, x0, iters, tol=1e-7):
    """plain conjugate gradient (numpy only; A symmetric positive definite)"""
    x = x0.astype(float).copy(); r = b - A(x); d = r.copy(); rr = r @ r; bb = max(b @ b, 1e-30)
    for _ in range(iters):
        if rr < tol * tol * bb:
            break
        Ad = A(d); a = rr / max(d @ Ad, 1e-30); x += a * d; r -= a * Ad
        rn = r @ r; d = r + (rn / rr) * d; rr = rn
    return x


class ReverseTwin:
    def __init__(self, gel_w=24.0, gel_h=18.0, dx=0.25, scale=STIFF_SCALE, alpha=0.02, iters=150):
        self.gw, self.gh, self.dx, self.alpha, self.iters = gel_w, gel_h, dx, alpha, iters
        self.model = GelLayer([(h, c1 * scale) for h, c1 in LAYERS_DATASHEET])
        self.nx, self.ny = int(round(gel_w / dx)), int(round(gel_h / dx))
        Ny, Nx = 2 * self.ny, 2 * self.nx
        kx = 2 * np.pi * np.fft.fftfreq(Nx, dx); ky = 2 * np.pi * np.fft.fftfreq(Ny, dx)
        KX, KY = np.meshgrid(kx, ky); K = np.hypot(KX, KY); Kn = np.where(K > 0, K, 1)
        self.c, self.s = np.where(K > 0, KX / Kn, 1.0), np.where(K > 0, KY / Kn, 0.0)
        Czz, Czl, Clz, Cll, Ctt = self.model.transfer(K)
        # operator per wavenumber in (x, y, z) components: u = G t,  G 3x3 complex
        c, s = self.c, self.s
        G = np.zeros(K.shape + (3, 3), complex)
        G[..., 2, 2] = Czz
        G[..., 2, 0] = Czl * c; G[..., 2, 1] = Czl * s
        G[..., 0, 2] = Clz * c; G[..., 1, 2] = Clz * s
        G[..., 0, 0] = Cll * c * c + Ctt * s * s; G[..., 1, 1] = Cll * s * s + Ctt * c * c
        G[..., 0, 1] = G[..., 1, 0] = (Cll - Ctt) * c * s
        self.G, self.GH = G, np.conj(np.swapaxes(G, -1, -2))
        self.L = float(np.max(np.linalg.norm(G, ord=2, axis=(-2, -1))) ** 2)
        self.shape2 = (Ny, Nx)

    def _apply(self, Gm, f):                       # f: (3, ny, nx) real -> (3, ny, nx)
        F = np.stack([np.fft.fft2(a, self.shape2) for a in f], -1)
        U = (Gm @ F[..., None])[..., 0]
        return np.stack([np.real(np.fft.ifft2(U[..., i]))[: self.ny, : self.nx] for i in range(3)])

    def forward(self, p, tx=None, ty=None):
        z = np.zeros_like(p)
        ux, uy, uz = self._apply(self.G, np.stack([z if tx is None else tx, z if ty is None else ty, p]))
        return uz, ux, uy

    def _resample(self, a):
        import cv2
        return cv2.resize(np.asarray(a, np.float32), (self.nx, self.ny), interpolation=cv2.INTER_LINEAR).astype(float)

    def contact_solve(self, uz, mask, cg_iters=400):
        """forward contact problem: prescribed indentation uz inside mask, zero pressure outside,
        p >= 0 by active set (drop cells with tension, re-solve). Well conditioned (like a punch)."""
        m = mask.copy(); p = np.zeros_like(uz)
        for _ in range(4):
            n = int(m.sum())
            if n == 0: return np.zeros_like(uz)
            def A(v, m=m):
                q = np.zeros_like(uz); q[m] = v
                return self._apply(self.G, np.stack([0 * uz, 0 * uz, q]))[2][m]
            v = _cg(A, uz[m], p[m], cg_iters)
            p = np.zeros_like(uz); p[m] = v
            if (v >= 0).all(): break
            m = m & (p > 0)
        return np.maximum(p, 0)

    def solve(self, depth, shear_x_mm=None, shear_y_mm=None, thr=0.35, thr_mm=0.02):
        """depth: indentation map (mm, positive into the gel) on the gel window, any grid size.
        Contact = depth > max(thr x peak, thr_mm). Inside it the measured depth is the indenter shape;
        the normal pressure follows from the layered-gel contact problem (p >= 0, zero outside).
        shear_x/y_mm: tangential surface displacement maps (mm), e.g. the dot flow x mm/px -> tx, ty
        by the regularised inverse (the tangential response is well conditioned)."""
        uz = self._resample(depth)
        mask = uz > max(thr * uz.max(), thr_mm)
        p = self.contact_solve(uz, mask)
        tx = ty = np.zeros_like(uz)
        if shear_x_mm is not None or shear_y_mm is not None:
            ux = self._resample(shear_x_mm) if shear_x_mm is not None else np.zeros_like(uz)
            uy = self._resample(shear_y_mm) if shear_y_mm is not None else np.zeros_like(uz)
            base = self._apply(self.G, np.stack([0 * uz, 0 * uz, p]))         # in-plane part caused by p
            G2 = self.G[..., 0:2, 0:2]; G2H = np.conj(np.swapaxes(G2, -1, -2))
            R = np.stack([np.fft.fft2(a, self.shape2) for a in (ux - base[0], uy - base[1])], -1)
            Tq = np.linalg.solve(G2H @ G2 + 1e-4 * self.L * np.eye(2), (G2H @ R[..., None]))[..., 0]
            tx, ty = (np.real(np.fft.ifft2(Tq[..., i]))[: self.ny, : self.nx] for i in range(2))
        a = self.dx * self.dx
        Fz, Fx, Fy = float(p.sum() * a), float(tx.sum() * a), float(ty.sum() * a)
        contact = p > 0
        yy, xx = np.mgrid[0:self.ny, 0:self.nx]; ps = max(p.sum(), 1e-12)
        cx = float(((p * (xx + .5)).sum() / ps) * self.dx - self.gw / 2)
        cy = float(((p * (yy + .5)).sum() / ps) * self.dx - self.gh / 2)
        return dict(Fz=Fz, Fx=Fx, Fy=Fy, p=p, tx=tx, ty=ty, contact=contact, area_mm2=float(contact.sum() * a),
                    centre=(cx, cy), shape_mm=np.where(contact, uz, 0.0))


class TwinWorker:
    """runs the twin in its own thread on the newest depth grid (never blocks the GUI; drops old frames).
    w.submit(depth_grid)  ->  w.result (dict or None), w.rate (solves per second). Model build in the thread."""
    def __init__(self, gel_w, gel_h, dx=0.4, gain=DEPTH_GAIN, scale=STIFF_SCALE, min_depth=0.02):
        self.args = (gel_w, gel_h, dx, scale); self.gain, self.min_depth = gain, min_depth
        self.result, self.rate, self.ready, self.err = None, 0.0, False, None
        self._g, self._ev, self._stop = None, threading.Event(), False
        threading.Thread(target=self._run, daemon=True).start()

    def submit(self, g):
        self._g = None if g is None else np.asarray(g, np.float32)
        self._ev.set()

    def close(self):
        self._stop = True; self._ev.set()

    def _run(self):
        try:
            gw, gh, dx, scale = self.args
            T = ReverseTwin(gw, gh, dx=dx, scale=scale)
        except Exception as e:                       # e.g. no scipy
            self.err = f"twin: {e}"; return
        self.ready = True; n, t0 = 0, time.monotonic()
        while not self._stop:
            self._ev.wait(0.5); self._ev.clear()
            g = self._g
            if g is None:
                continue
            if float(g.max()) * self.gain < self.min_depth:
                self.result = dict(Fz=0.0, Fx=0.0, Fy=0.0, p=None, area_mm2=0.0, centre=(0.0, 0.0), t=time.monotonic())
                continue
            r = T.solve(g * self.gain); r["t"] = time.monotonic(); self.result = r
            n += 1
            if time.monotonic() - t0 > 2.0:
                self.rate, n, t0 = n / (time.monotonic() - t0), 0, time.monotonic()
