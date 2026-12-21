"""Linear-elastic layered gel model in Fourier space (the 'gel twin' core).

Layers (bottom -> top), bonded to a rigid base, traction on the top surface.
For each wavenumber k the 3-D field splits into an in-plane P-SV mode (normal traction p and
tangential traction t along k) and an SH mode (tangential traction across k). Each is solved
with a 1-D finite-element column in z (quadratic elements, selective integration of the
bulk term so near-incompressible layers do not lock). Result: surface transfer functions
    [uz, ul] = [[Czz, Czl], [Clz, Cll]] @ [pz, tl]       (P-SV, l = along k)
     ut      = Ctt * tt                                  (SH,   t = across k)
in mm per MPa, tabulated on a k grid and interpolated.
"""
import numpy as np

# fitted on the MTS cylinder (FEBio runs C/D, 21 Dec 2026): neo-Hookean c1, mu = 2 c1, K = 1000 c1
LAYERS_FIT = [(3.0, 0.086), (0.5, 0.076)]          # (thickness mm, c1 MPa), bottom -> top
LAYERS_DATASHEET = [(3.0, 0.049), (0.5, 0.043)]


def _lame(c1, kratio=1000.0):
    mu = 2 * c1; K = kratio * c1
    return K - 2 * mu / 3, mu                         # lambda, mu


def _nodez(zs):
    z = [zs[0]]
    for a, b in zip(zs[:-1], zs[1:]):
        z += [(a + b) / 2, b]
    return z


def _column(k, layers, ne_per_mm=30, z_obs=None):
    """1-D quadratic FE column; returns (Czz, Czl, Clz, Cll, Ctt) at wavenumber k (rad/mm)."""
    zs, mats = [0.0], []
    for h, c1 in layers:
        n = max(4, int(np.ceil(h * ne_per_mm)))
        for i in range(n):
            zs.append(zs[-1] + h / n); mats.append(_lame(c1))
    ne = len(mats); nn = 2 * ne + 1
    g3 = [(-np.sqrt(0.6), 5 / 9), (0, 8 / 9), (np.sqrt(0.6), 5 / 9)]
    g2 = [(-1 / np.sqrt(3), 1.0), (1 / np.sqrt(3), 1.0)]
    # P-SV: dofs (U, W) per node, mode exp(i k x); SH: dof V
    K1 = np.zeros((2 * nn, 2 * nn), complex); K2 = np.zeros((nn, nn), complex)   # numpy only (no SciPy)
    for e in range(ne):
        z0, z1 = zs[e], zs[e + 1]; L = z1 - z0; lam, mu = mats[e]
        idx = [2 * e, 2 * e + 1, 2 * e + 2]
        def sh(xi):
            N = np.array([xi * (xi - 1) / 2, 1 - xi * xi, xi * (xi + 1) / 2])
            dN = np.array([xi - 0.5, -2 * xi, xi + 0.5]) * 2 / L
            return N, dN
        Ke = np.zeros((6, 6), complex); Ks = np.zeros((3, 3), complex)
        for xi, w in g3:                                    # shear terms, full integration
            N, dN = sh(xi); J = w * L / 2
            # eps = [exx, ezz, 2exz]; dofs order U0..U2, W0..W2
            Bs = np.concatenate([dN, 1j * k * N])           # 2exz = U' + ik W
            Bxx = np.concatenate([1j * k * N, 0 * N]); Bzz = np.concatenate([0 * N, dN])
            Ke += J * mu * (np.outer(Bs.conj(), Bs) + 2 * np.outer(Bxx.conj(), Bxx) + 2 * np.outer(Bzz.conj(), Bzz))
            Ks += J * mu * (np.outer(dN, dN) + k * k * np.outer(N, N))
        for xi, w in g2:                                    # bulk term, reduced integration
            N, dN = sh(xi); J = w * L / 2
            Bv = np.concatenate([1j * k * N, dN])
            Ke += J * lam * np.outer(Bv.conj(), Bv)
        gi = [2 * i for i in idx] + [2 * i + 1 for i in idx]
        K1[np.ix_(gi, gi)] += Ke; K2[np.ix_(idx, idx)] += Ks
    free = np.arange(2, 2 * nn); top = nn - 1
    A = K1[np.ix_(free, free)]
    F = np.zeros((2 * nn, 2), complex); F[2 * top + 1, 0] = -1.0; F[2 * top, 1] = 1.0   # pz (downward +), tl
    X = np.linalg.solve(A, F[free]); u = np.zeros((2 * nn, 2), complex); u[free] = X
    if z_obs is not None:                                  # observe at the node nearest z_obs (e.g. the dot layer)
        top = int(np.argmin(np.abs(np.array(_nodez(zs)) - z_obs)))
    Wz = -u[2 * top + 1]; Ul = u[2 * top]                  # uz positive INTO the gel (indentation)
    fr = np.arange(1, nn); f2 = np.zeros(nn, complex); f2[nn - 1] = 1.0
    v = np.zeros(nn, complex); v[fr] = np.linalg.solve(K2[np.ix_(fr, fr)], f2[fr])
    return Wz[0], Wz[1], Ul[0], Ul[1], v[top]


class GelLayer:
    """Surface compliance of the layered gel. All lengths mm, tractions MPa (N/mm^2), forces N."""
    def __init__(self, layers=LAYERS_FIT, kmax=60.0, nk=200, cache=True, z_obs=None):
        import os, hashlib
        self.layers, self.z_obs = layers, z_obs           # z_obs: observe displacement at this height (mm from base)
        self.kk = np.r_[0.0, np.geomspace(1e-3, kmax, nk)]
        key = hashlib.md5(repr((layers, kmax, nk, z_obs)).encode()).hexdigest()[:12]
        fn = os.path.join(os.path.expanduser("~/.cache"), f"gel_layer_{key}.npy")
        T = None
        if cache and os.path.exists(fn):
            try:
                T = np.load(fn)
            except Exception:
                T = None
        if T is None:
            T = np.array([_column(max(k, 1e-6), layers, z_obs=z_obs) for k in self.kk])
            if cache:
                try:
                    os.makedirs(os.path.dirname(fn), exist_ok=True); np.save(fn, T)
                except OSError:
                    pass
        self.Czz = T[:, 0].real; self.Czl = T[:, 1]; self.Clz = T[:, 2]; self.Cll = T[:, 3].real; self.Ctt = T[:, 4].real

    def transfer(self, k):
        i = lambda a: np.interp(k, self.kk, a.real) + 1j * np.interp(k, self.kk, a.imag)
        return i(self.Czz).real, i(self.Czl), i(self.Clz), i(self.Cll).real, i(self.Ctt).real

    # ---- maps on a regular grid (dx mm); fields are real 2-D arrays
    def _grid(self, shape, dx, pad=2):
        ny, nx = shape; Ny, Nx = ny * pad, nx * pad
        kx = 2 * np.pi * np.fft.fftfreq(Nx, dx); ky = 2 * np.pi * np.fft.fftfreq(Ny, dx)
        KX, KY = np.meshgrid(kx, ky); K = np.hypot(KX, KY)
        c, s = np.where(K > 0, KX / np.where(K > 0, K, 1), 1.0), np.where(K > 0, KY / np.where(K > 0, K, 1), 0.0)
        return (Ny, Nx), K, c, s

    def forward(self, pz, tx=None, ty=None, dx=0.25):
        """traction maps -> surface displacement maps (uz into the gel, ux, uy)"""
        tx = np.zeros_like(pz) if tx is None else tx; ty = np.zeros_like(pz) if ty is None else ty
        (Ny, Nx), K, c, s = self._grid(pz.shape, dx)
        P, TX, TY = (np.fft.fft2(a, (Ny, Nx)) for a in (pz, tx, ty))
        Czz, Czl, Clz, Cll, Ctt = self.transfer(K)
        TL = c * TX + s * TY; TT = -s * TX + c * TY
        # i factor: a mode exp(ik x) with tl real gives in-phase U; Czl/Clz carry the i of the coupling
        UZ = Czz * P + Czl * TL; UL = Clz * P + Cll * TL; UT = Ctt * TT
        UX = c * UL - s * UT; UY = s * UL + c * UT
        ny, nx = pz.shape
        return tuple(np.real(np.fft.ifft2(a))[:ny, :nx] for a in (UZ, UX, UY))

    def inverse(self, uz, ux=None, uy=None, dx=0.25, alpha=1e-3):
        """surface displacement maps -> traction maps (Tikhonov-regularised, per wavenumber 2x2 + 1x1)."""
        ux = np.zeros_like(uz) if ux is None else ux; uy = np.zeros_like(uz) if uy is None else uy
        (Ny, Nx), K, c, s = self._grid(uz.shape, dx)
        UZ, UX, UY = (np.fft.fft2(a, (Ny, Nx)) for a in (uz, ux, uy))
        UL = c * UX + s * UY; UT = -s * UX + c * UY
        Czz, Czl, Clz, Cll, Ctt = self.transfer(K)
        a0 = alpha * Czz.max()
        # 2x2 Tikhonov: (C^H C + a^2 I)^-1 C^H u
        C = np.stack([np.stack([Czz + 0j, Czl], -1), np.stack([Clz, Cll + 0j], -1)], -2)
        CH = np.conj(np.swapaxes(C, -1, -2)); M = CH @ C + (a0 ** 2) * np.eye(2)
        rhs = CH @ np.stack([UZ, UL], -1)[..., None]
        x = np.linalg.solve(M, rhs)[..., 0]; P, TL = x[..., 0], x[..., 1]
        TT = Ctt * UT / (Ctt ** 2 + a0 ** 2)
        TX = c * TL - s * TT; TY = s * TL + c * TT
        ny, nx = uz.shape
        return tuple(np.real(np.fft.ifft2(a))[:ny, :nx] for a in (P, TX, TY))
