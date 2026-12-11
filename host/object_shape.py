"""OBJECT SHAPE + SIZE from touch alone ("like picking up a pen with the eyes closed").

Two kinds of evidence are fused, exactly as a hand does it:

 1. PROPRIOCEPTION (where the pads ARE): forward kinematics of every finger (palm radius, finger length,
    flexion + rotation angle) puts each touching pad, its contact point (cx, cy on the pad, gel depth) and its
    inward normal into ONE 3-D hand frame in mm. The object surface touches every pad there, so its centre
    lies along each pad normal at the same distance R:   c = p_i + R * n_i   (least squares over the pads).
      - sphere   : c is a 3-D point                     (fits round objects: ball, egg)
      - cylinder : c is a line along the object axis A   (A from the elongated contact patches, see
                   object_tilt.py) -> the fit is done in the plane normal to A  (pen, bottle, handle)
    The fit residual tells which model explains the pads better.

 2. TOUCH (what each gel FEELS): the depth map of every pad is the object's surface pressed into the gel.
      - patch shape: long + narrow = a line contact (cylinder / edge), round = a point contact (sphere /
        corner), large + flat-topped = a flat face (box)
      - curvature: z(x, y) = quadratic fit over the contact; the object's local radius R ~ 1 / curvature,
        and for a line contact also R ~ a^2 / (2 d) (half width a, depth d) -> small objects (pens, wires)
        are measured by the gel far better than by the finger angles
    Each pad votes for a kind (line / point / flat) and a local radius.

    TACTILE MEMORY: every gel point of the whole grasp is kept (hand frame, merged in 1 mm voxels, a voxel felt
    in more frames counts more), so the surface RECONSTRUCTS while the object is held - new contacts (fingers
    closing further, a regrasp, the object turned by hand) add to it. The fits run on this memory. When the
    grasp ends it is saved as grasp_logs/recon_YYYYmmdd_HHMMSS.ply (x y z nx ny nz weight finger).

    GEL POINT CLOUD (the main fit): every cell of every touching gel becomes a 3-D surface point in the hand
    frame (pad pose + cell position - gel depth along the pad normal), with the object's surface normal from
    the depth gradient. All pads together, kept over the last 1.5 s of the grasp -> a few hundred points:
      - cylinder axis = the direction all surface normals are perpendicular to (or from the line patches:
        the axis lies in every pad's plane of (patch direction, pad normal)), then a circle fit around it
      - sphere = c = s - R * normal over all points
      the smaller robust residual (nudged by the patch votes) picks the model.
    A patch cut off by the pad border (object at the pad edge) adds its points with a low weight but no
    shape vote / direction / curvature (those describe the border); only pad edges touching -> "[pad edges
    only]", lower confidence.

    R = inverse-variance mix of the proprioceptive radius (good for big objects) and the gel radius (good
    for small ones), smoothed over the grasp (contacts accumulate while the fingers close, like exploring).

GEOMETRY (mm; --hand-mm=PALM_R,FINGER_L  --pad-mm=W,H; default 40,40 and 20,15): PALM_R = palm centre to a
finger's flexion axis, FINGER_L = flexion axis to the centre of the gel pad. The defaults are a guess - CALIBRATE with a known
object: grasp a cylinder of known diameter with --known-mm=D, press y in HOLD (one sample per press). One
sample fits the flexion offset, two or more (different diameters) also its scale; the gel radius gets its own
factor. Saved in host/object_shape_calib.json, used on every start.

    python3 object_shape.py        (self-test with synthetic grasps)
"""
import json
import math
import os

import numpy as np

from contact_model import moment_ll, patch_ll, patch_size, surf_vec
from grasp_cues import GraspCues
from object_library import MATCH

CALIB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "object_shape_calib.json")
PHI_OPEN, PHI_CLOSED = -25.0, 35.0          # deg from vertical (+ = inwards) at the taught open / closed pose


class Geom:
    def __init__(self, palm_r=40.0, finger_l=40.0, pad_w=20.0, pad_h=15.0, gel=4.0):
        self.palm_r, self.finger_l, self.pad_w, self.pad_h, self.gel = palm_r, finger_l, pad_w, pad_h, gel
        self.dphi, self.scale, self.k_loc = 0.0, 1.0, 1.0        # calibration
        self.ref = {}                                             # finger id -> (open_deg, closed_deg)
        self.model = None                                         # hand_model.HandModel: the real linkage (CAD)

    def phi(self, fid, servo_deg):
        """physical flexion from vertical, deg (+ = towards the palm centre)"""
        o, c = self.ref.get(fid, (0.0, -60.0))
        u = (servo_deg - o) / (c - o) if abs(c - o) > 1e-6 else 0.0
        return PHI_OPEN + (PHI_CLOSED - PHI_OPEN) * self.scale * u + self.dphi

    def pad(self, fid, servo_deg, th_deg, rot_deg):
        """pad centre on the gel surface, finger axis fa, inward normal n, across u (hand frame, mm)"""
        if self.model is not None:                                # the real DG6 linkage (STEP file)
            cad = float(self.model.cad_servo.get(fid, 0.0))
            s_eff = cad - ((cad - servo_deg) * self.scale + self.dphi)     # calibration: crank scale / offset
            c, n, u, v = self.model.finger(fid, s_eff, th_deg, rot_deg)["pad"]
            return c, v, n, u
        th = math.radians(th_deg)
        base = self.palm_r * np.array([math.cos(th), math.sin(th), 0.0])
        a = th + math.pi + math.radians(rot_deg or 0.0)
        d = np.array([math.cos(a), math.sin(a), 0.0])
        ph = math.radians(self.phi(fid, servo_deg))
        z = np.array([0.0, 0.0, 1.0])
        fa = math.sin(ph) * d + math.cos(ph) * z
        n = math.cos(ph) * d - math.sin(ph) * z
        u = np.cross(d, z)
        return base + self.finger_l * fa + self.gel * n, fa, n, u


def local_shape(g, pad_w, pad_h, min_depth=0.06):
    """one pad's depth map (rows x cols, mm) -> dict(kind line|point|flat, r_mm local radius, elong,
    axis_img (theta deg, 0 = image x, + ccw with y up), area (0..1), peak mm) or None"""
    if g is None:
        return None
    g = np.asarray(g, np.float32)
    peak = float(g.max()) if g.size else 0.0
    if peak < min_depth:
        return None
    rows, cols = g.shape
    cw, ch = pad_w / cols, pad_h / rows
    m = g >= 0.25 * peak
    n = int(m.sum())
    if n < 6:
        return None
    ys, xs = np.nonzero(m)
    X = (xs - (cols - 1) / 2.0) * cw
    Y = -(ys - (rows - 1) / 2.0) * ch                    # y up
    Z = g[ys, xs].astype(np.float64)
    W = Z - 0.25 * peak
    sw = float(W.sum()) or 1.0
    mx, my = float((W * X).sum() / sw), float((W * Y).sum() / sw)
    cxx = float((W * (X - mx) ** 2).sum() / sw)
    cyy = float((W * (Y - my) ** 2).sum() / sw)
    cxy = float((W * (X - mx) * (Y - my)).sum() / sw)
    tr, det = cxx + cyy, cxx * cyy - cxy * cxy
    disc = math.sqrt(max(0.0, tr * tr / 4 - det))
    l1, l2 = tr / 2 + disc, max(1e-6, tr / 2 - disc)
    elong = math.sqrt(l1 / l2)
    theta = 0.5 * math.degrees(math.atan2(2 * cxy, cxx - cyy))
    # curvature: quadratic fit z = c0 + c1 x + c2 y + c3 x^2 + c4 xy + c5 y^2 over the contact
    A = np.stack([np.ones_like(X), X, Y, X * X, X * Y, Y * Y], 1)
    try:
        c = np.linalg.lstsq(A * np.sqrt(W)[:, None], Z * np.sqrt(W), rcond=None)[0]
        H = np.array([[2 * c[3], c[4]], [c[4], 2 * c[5]]])
        k = np.sort(-np.linalg.eigvalsh(H))[::-1]         # convex object -> positive curvatures, k[0] >= k[1]
    except np.linalg.LinAlgError:
        k = np.array([0.0, 0.0])
    area = n / float(rows * cols)
    # CUT patch: it runs into the pad's border (the object touches the pad edge / beyond it) -> its shape,
    # direction and curvature describe the border, not the object (it still adds 3-D surface points)
    # (a line ACROSS the whole pad touches two opposite borders: that is a long object, not a cut)
    # a long line CROSSING the pad (in at one border, out at another) is the object's axis, not a cut;
    # touching only ONE border (an end / a corner) or a short patch at the borders is cut
    tb, bb, lb, rb = bool(m[:2, :].any()), bool(m[-2:, :].any()), bool(m[:, :2].any()), bool(m[:, -2:].any())
    sides = int(tb) + int(bb) + int(lb) + int(rb)
    th_r = math.radians(theta)                           # a sliver lying ALONG a border = the pad's edge
    along = ((max(float(m[0].mean()), float(m[-1].mean())) > 0.35 and abs(math.cos(th_r)) > 0.8)
             or (max(float(m[:, 0].mean()), float(m[:, -1].mean())) > 0.35 and abs(math.sin(th_r)) > 0.8))
    short = 4.0 * math.sqrt(l1) < 0.5 * min(pad_w, pad_h)  # a crossing line is long; a corner bit is not
    cut = sides == 1 or (sides >= 2 and (elong < 2.0 or short)) or along
    # a patch whose CENTRE sits near the pad's edge (log 4 Dec: all at the top edge, cy -0.74) is a partial
    # contact too - unless it is a line crossing the whole pad
    crossing = sides >= 2 and elong >= 2.0 and not short
    near_edge = abs(mx) > 0.6 * pad_w / 2.0 or abs(my) > 0.6 * pad_h / 2.0
    cut = cut or (near_edge and not crossing)
    # how much a patch can be trusted for its SHAPE: a firm press over some area (0.10 mm over a few cells
    # is a light kiss of the gel: round whatever the object)
    quality = float(np.clip((peak - 0.08) / 0.22, 0.0, 1.0) * np.clip(n / (0.04 * rows * cols), 0.0, 1.0))
    flat_top = float((Z >= 0.85 * peak).sum()) / n        # a flat face presses a plateau
    # half width across the patch (minor axis, 2 sigma ~ the edge of a parabolic profile)
    a_minor = 2.0 * math.sqrt(l2)
    r_width = a_minor * a_minor / (2.0 * peak)
    if elong >= 1.6 and k[0] > 1.0 / 80.0:
        kind = "line"                                     # line contact: the radius ACROSS the patch
        r = 1.0 / k[0] if k[0] > 1.0 / 200.0 else r_width
    elif area > 0.30 and flat_top > 0.35 and k[0] < 1.0 / 60.0:
        kind, r = "flat", 1e3
    elif elong >= 1.6:
        kind = "line"
        r = 1.0 / k[0] if k[0] > 1.0 / 200.0 else r_width
    else:
        kind = "point"
        km = 0.5 * (k[0] + k[1])
        r = 1.0 / km if km > 1.0 / 200.0 else r_width
    return dict(kind=kind, r_mm=float(min(r, 1e3)), elong=float(elong), theta=float(theta), area=float(area), cut=bool(cut),
                quality=quality,
                peak=peak, k=[float(k[0]), float(k[1])], cx_mm=mx, cy_mm=my)


def fit_center(P, N, A=None):
    """contact points P (k x 3), inward normals N, optional axis A -> (centre, R, rms) of c = p + R n"""
    P, N = np.asarray(P, float), np.asarray(N, float)
    along = float(np.mean(P @ (A / np.linalg.norm(A)))) if A is not None else 0.0
    if A is not None:                                      # cylinder: work in the plane normal to the axis
        A = A / np.linalg.norm(A)
        Pr = P - np.outer(P @ A, A)
        Nr = N - np.outer(N @ A, A)
        nn = np.linalg.norm(Nr, axis=1, keepdims=True)
        Nr = Nr / np.maximum(nn, 1e-6)
        P, N = Pr, Nr
    k = len(P)
    M = np.zeros((3 * k, 4))
    b = np.zeros(3 * k)
    for i in range(k):
        M[3 * i:3 * i + 3, :3] = np.eye(3)
        M[3 * i:3 * i + 3, 3] = -N[i]
        b[3 * i:3 * i + 3] = P[i]
    if A is not None:                                      # the centre's component along the axis is free
        M = np.vstack([M, np.r_[A, 0.0][None, :]])
        b = np.r_[b, 0.0]                                  # (solved in the plane, then put at the pads' height)
    sol = np.linalg.lstsq(M, b, rcond=None)[0]
    c, R = sol[:3], float(sol[3])
    res = M[:3 * k] @ sol - b[:3 * k]
    if A is not None:
        c = c - (c @ A) * A + along * A
    return c, R, float(np.sqrt(np.mean(res ** 2)))


def pad_cloud(G, p, g, pad_map="", rel=0.3, step=2):
    """ONE PAD'S GEL AS 3-D SURFACE POINTS: every depth-map cell in the contact (>= rel x peak) is a point of
    the object's surface in the hand frame (mm): pad centre + x * across + y * along - depth * pad normal; its
    outward object normal from the depth gradient. -> (points k x 3, normals k x 3, weights k) or None"""
    if g is None:
        return None
    g = np.asarray(g, np.float32)
    peak = float(g.max()) if g.size else 0.0
    if peak < 0.06:
        return None
    rows, cols = g.shape
    cw, ch = G.pad_w / cols, G.pad_h / rows
    c0, fa, n, u = G.pad(p["id"], p["servo"], p["th"], p["rot"])
    av, au = fa, u                                       # image rows -> along the finger, columns -> across
    if "swap" in pad_map:
        av, au = au, av
    if "flipx" in pad_map:
        au = -au
    if "flipy" in pad_map:
        av = -av
    zx = np.gradient(g, cw, axis=1)
    zy = -np.gradient(g, ch, axis=0)                     # y up (row 0 = towards the fingertip)
    ys, xs = np.nonzero(g >= rel * peak)
    sel = ((ys % step) == 0) & ((xs % step) == 0)
    if sel.sum() >= 12:                                  # thin out big patches, keep every cell of small ones
        ys, xs = ys[sel], xs[sel]
    if len(xs) < 3:
        return None
    X = (xs - (cols - 1) / 2.0) * cw
    Y = -(ys - (rows - 1) / 2.0) * ch
    Z = g[ys, xs]
    pts = c0 + X[:, None] * au + Y[:, None] * av - Z[:, None] * n
    sx = au[None, :] - zx[ys, xs][:, None] * n           # surface tangents
    sy = av[None, :] - zy[ys, xs][:, None] * n
    nr = np.cross(sx, sy)
    nr /= np.maximum(np.linalg.norm(nr, axis=1, keepdims=True), 1e-9)
    nr[(nr @ -n) < 0] *= -1.0                            # outward from the object = towards the pad
    return pts, nr, (Z / peak).astype(np.float64)


def fit_sphere_cloud(P, Nout, w):
    """c = s - R * nout over all surface points (weighted) -> centre, R, robust residual (mm)"""
    k = len(P)
    M = np.zeros((3 * k, 4))
    M[:, :3] = np.tile(np.eye(3), (k, 1))
    M[:, 3] = Nout.reshape(-1)
    sw = np.repeat(np.sqrt(w), 3)
    sol = np.linalg.lstsq(M * sw[:, None], P.reshape(-1) * sw, rcond=None)[0]
    c, R = sol[:3], float(sol[3])
    res = np.abs(np.linalg.norm(P - c, axis=1) - abs(R))
    return c, abs(R), float(np.median(res))


def fit_cylinder_cloud(P, Nout, w, A=None):
    """axis = the direction every surface normal is perpendicular to (smallest eigenvector of the normal
    scatter) unless given; then the circle in the plane normal to it -> centre (on the axis, at the points'
    mean height), R, axis, robust residual, normal-scatter ratio (~0 = a true cylinder)"""
    C = (Nout * w[:, None]).T @ Nout / max(1e-9, float(w.sum()))
    ev, evec = np.linalg.eigh(C)
    if A is None:
        A = evec[:, 0]
    A = np.asarray(A, float) / np.linalg.norm(A)
    flat = float(ev[0] / max(1e-9, ev[2]))
    Pp = P - np.outer(P @ A, A)
    Np = Nout - np.outer(Nout @ A, A)
    Np /= np.maximum(np.linalg.norm(Np, axis=1, keepdims=True), 1e-9)
    c, R, _ = fit_sphere_cloud(Pp, Np, w)
    c = c - (c @ A) * A + float(np.average(P @ A, weights=w)) * A
    d_ax = np.linalg.norm(np.cross(P - c, A), axis=1)
    return c, R, A, float(np.median(np.abs(d_ax - R))), flat


def label(shape, d_mm):
    if shape == "cylinder":
        return ("thin rod / wire" if d_mm < 6 else "pen / marker" if d_mm < 16 else "tube / handle"
                if d_mm < 35 else "bottle / can" if d_mm < 90 else "large cylinder")
    if shape == "sphere":
        return "small ball / marble" if d_mm < 20 else "ball / egg / fruit" if d_mm < 70 else "large ball"
    if shape == "box":
        return "box / flat faces"
    if shape == "edge":
        return "edge / corner"
    return ""


class ObjectShape:
    def __init__(self, geom=None, log=print, tau=0.25):
        self.G, self.log, self.tau = geom or Geom(), log, tau
        self.on_release = None                           # callback(self) when a grasp ends (save the memory)
        self.library = None                              # object_library.TouchLibrary: recognise known objects
        self.surf = None                                 # contact_model.SurfaceClasses: learned surface classes
        self.samples = []
        self.load()
        self.reset()

    # ---- calibration ---------------------------------------------------------------------------------
    def load(self):
        try:
            d = json.load(open(CALIB))
        except (OSError, ValueError):
            return
        self.G.dphi, self.G.scale, self.G.k_loc = d.get("dphi", 0.0), d.get("scale", 1.0), d.get("k_loc", 1.0)
        self.samples = d.get("samples", [])
        self.log(f"[SHAPE] calibration loaded: flex offset {self.G.dphi:+.1f} deg, scale {self.G.scale:.2f}, "
                 f"gel radius x{self.G.k_loc:.2f} ({len(self.samples)} sample(s))")

    def _save(self):
        try:
            json.dump(dict(dphi=self.G.dphi, scale=self.G.scale, k_loc=self.G.k_loc, samples=self.samples),
                      open(CALIB, "w"), indent=1)
        except OSError as e:
            self.log(f"[SHAPE] calibration not saved: {e}")

    def add_sample(self, d_mm):
        """the object now held is a CYLINDER of diameter d_mm: store the pads, refit the geometry"""
        if not self.last_pads or len(self.last_pads) < 2:
            self.log("[SHAPE] calibration: need >= 2 touching pads in HOLD")
            return False
        self.samples.append(dict(d=float(d_mm), pads=self.last_pads, axis=self.last_axis))
        self._fit()
        self._save()
        return True

    def _fit(self):
        best = None
        scales = [1.0] if len({s["d"] for s in self.samples}) < 2 else np.linspace(0.6, 1.6, 21)
        for sc in scales:
            for dp in np.linspace(-30, 30, 121):
                self.G.scale, self.G.dphi = float(sc), float(dp)
                err = 0.0
                for s in self.samples:
                    P, N = self._pads3d(s["pads"])
                    A = np.array(s["axis"], float) if s.get("axis") is not None else None
                    _, R, _ = fit_center(P, N, A)
                    err += (R - s["d"] / 2.0) ** 2
                if best is None or err < best[0]:
                    best = (err, float(sc), float(dp))
        _, self.G.scale, self.G.dphi = best
        rl = [s["d"] / 2.0 / p["loc"]["r_mm"] for s in self.samples for p in s["pads"]
              if p.get("loc") and p["loc"]["kind"] == "line" and p["loc"]["r_mm"] < 100]
        self.G.k_loc = float(np.median(rl)) if rl else 1.0
        rms = math.sqrt(best[0] / len(self.samples))
        self.log(f"[SHAPE] calibrated from {len(self.samples)} object(s): flex offset {self.G.dphi:+.1f} deg, "
                 f"scale {self.G.scale:.2f}, gel radius x{self.G.k_loc:.2f}  (radius error {rms:.1f} mm)")

    # ---- estimate ------------------------------------------------------------------------------------
    VOX = 1.0                                            # mm
    MEM_MAX = 20000

    def _mem_add(self, now, P, Nn, W, fid):
        keys = np.floor(P / self.VOX).astype(np.int64)
        for k_, p_, n_, w_ in zip(map(tuple, keys), P, Nn, W):
            v = self.mem.get(k_)
            if v is None:
                if len(self.mem) >= self.MEM_MAX:
                    continue
                self.mem[k_] = [p_ * w_, n_ * w_, float(w_), 1, int(fid), now]
            else:
                v[0] = v[0] + p_ * w_
                v[1] = v[1] + n_ * w_
                v[2] += float(w_)
                v[3] += 1
                v[5] = now

    def _mem_carve(self, fid, c0, fa, n, u, depth_mm):
        """FREE-SPACE CARVING: the volume a pad now occupies (and everything behind its face, the finger)
        cannot hold the object. While a finger closes, the memory got gel points at every earlier pad position
        (a smear along the closing direction, not the object): every memory voxel that lies BEHIND the pad's
        current face, inside its footprint, is removed. Only when the pad moved (> 0.7 mm), so HOLD costs nothing."""
        last = self._pad_last.get(fid)
        if last is not None and float(np.linalg.norm(c0 - last)) < 0.7:
            return 0
        self._pad_last[fid] = np.array(c0, float)
        if not self.mem:
            return 0
        keys = list(self.mem.keys())
        V = self.mem.values()
        P = np.array([v[0] for v in V]) / np.maximum(np.array([v[2] for v in V])[:, None], 1e-9)
        d = P - c0
        behind = d @ n                                   # < 0: behind the face (towards the finger)
        hw, hh = 0.5 * self.G.pad_w + 2.0, 0.5 * self.G.pad_h + 2.0
        kill = ((behind < -(depth_mm + 1.0)) & (behind > -60.0)
                & (np.abs(d @ u) < hw) & (np.abs(d @ fa) < hh))
        for i in np.nonzero(kill)[0]:
            del self.mem[keys[i]]
        return int(kill.sum())

    def signature(self):
        """this grasp's touch signature (object_library) or None (no HOLD frames yet)"""
        if self.sig_n < 3:
            return None
        return {k: v / self.sig_n for k, v in self.sig_sum.items()}

    def mem_points(self):
        """the reconstructed surface: (points k x 3, unit normals k x 3, weights k, finger ids k)"""
        if not self.mem:
            return None
        V = list(self.mem.values())
        W = np.array([v[2] for v in V])
        P = np.array([v[0] for v in V]) / np.maximum(W[:, None], 1e-9)
        Nn = np.array([v[1] for v in V])
        Nn /= np.maximum(np.linalg.norm(Nn, axis=1, keepdims=True), 1e-9)
        # a voxel felt in many frames is surer: weight grows with its count (saturating)
        cnt = np.array([v[3] for v in V], float)
        return P, Nn, (W / cnt) * np.minimum(1.0, cnt / 5.0), np.array([v[4] for v in V])

    def save_memory(self, path):
        """the grasp's reconstructed surface as a PLY point cloud (x y z nx ny nz finger), hand frame mm"""
        mp = self.mem_points()
        if mp is None or len(mp[0]) < 20:
            return None
        P, Nn, W, F = mp
        with open(path, "w") as fh:
            fh.write("ply\nformat ascii 1.0\n")
            fh.write(f"comment tactile reconstruction, hand frame mm, object {self.out().get('text', '')}\n")
            fh.write(f"element vertex {len(P)}\nproperty float x\nproperty float y\nproperty float z\n"
                     "property float nx\nproperty float ny\nproperty float nz\nproperty float weight\n"
                     "property uchar finger\nend_header\n")
            for p_, n_, w_, f_ in zip(P, Nn, W, F):
                fh.write(f"{p_[0]:.2f} {p_[1]:.2f} {p_[2]:.2f} {n_[0]:.3f} {n_[1]:.3f} {n_[2]:.3f} {w_:.3f} {int(f_)}\n")
        return path

    @staticmethod
    def _profile_llr(mp_, c_sph, R_sph, min_span=6.0):
        """log-likelihood ratio cylinder : sphere from the memory points' horizontal radius vs height (about a
        vertical axis through the fitted centre). None when the memory spans < min_span mm of height."""
        if mp_ is None or R_sph is None or R_sph <= 1.0:
            return None
        P, _, W, _ = mp_
        z = P[:, 2]
        if len(P) < 20 or float(np.percentile(z, 90) - np.percentile(z, 10)) < min_span:
            return None
        r = np.hypot(P[:, 0] - c_sph[0], P[:, 1] - c_sph[1])
        rc = float(np.average(r, weights=W))                      # cylinder: r = const
        e_cyl = float(np.average((r - rc) ** 2, weights=W))
        zc = float(c_sph[2])
        rs = np.sqrt(np.maximum(0.0, R_sph ** 2 - (z - zc) ** 2))    # sphere: r = sqrt(R^2 - (z - zc)^2)
        e_sph = float(np.average((r - rs) ** 2, weights=W))
        sig2 = 0.8 ** 2                                           # ~0.8 mm per point (gel + kinematics)
        return 0.5 * (e_sph - e_cyl) / sig2 / max(1.0, len(P) / 50.0)

    def reset(self):
        self.est, self.t_last, self.last_pads, self.last_axis, self.said = None, None, None, None, ""
        self.clp = {k: 0.0 for k in ("cylinder", "sphere", "box", "edge", "unknown")}   # class log-posterior
        self.rcls = {}                                   # smoothed radius per class
        self._llr = None
        self.cloud = []                                  # [(t, points, normals, weights, finger id)] of the grasp
        # TACTILE MEMORY of the whole grasp: every gel point ever felt, in the hand frame, merged in 1 mm voxels
        # (sum of points / normals / weights per voxel) -> the object surface reconstructs while it is held
        self.mem = {}                                    # voxel -> [p_sum(3), n_sum(3), w_sum, count, fid, t_last]
        self.cues = GraspCues()
        self.sig_sum, self.sig_n = {}, 0                 # touch signature of this grasp (HOLD frames)
        self._width = None
        self.surf_vecs = []                              # this grasp's pad imprint features (HOLD) for teaching
        self._pad_last = {}                              # finger id -> pad centre at the last carving
        self._pad_prev = {}                              # finger id -> pad centre in the previous frame
        self._carve_err = False
        self.carved = 0

    def _pads3d(self, pads):
        P, N = [], []
        for p in pads:
            c, fa, n, u = self.G.pad(p["id"], p["servo"], p["th"], p["rot"])
            # contact point: the patch centre on the pad, pushed back by the gel depth
            c = c + p["cy_mm"] * fa + p["cx_mm"] * u - p["depth"] * n
            P.append(c)
            N.append(n)
        return np.array(P), np.array(N)

    def _pad_axes(self, p, pad_map=""):
        """(along = image 'up', across = image x, n) of a pad, with the sensor-image orientation on the pad"""
        _, fa, n_, u = self.G.pad(p["id"], p["servo"], p["th"], p["rot"])
        av, au = fa, u
        if "swap" in pad_map:
            av, au = au, av
        if "flipx" in pad_map:
            au = -au
        if "flipy" in pad_map:
            av = -av
        return av, au, n_

    def update(self, now, S, grids, tilt_axis=None, keep_s=1.5, theta_map=None, learn=True):
        """theta_map = {finger id: (sign, offset deg)}: how each camera image lies on its pad (object_tilt's
        learned map) - applied to the patch directions."""
        theta_map = theta_map or {}
        pmap = S.get("pad_map") or ""
        """S = the twin state (fingers, layout), grids = {finger id: depth map mm} of the touching pads."""
        fingers = S.get("fingers") or []
        layout = S.get("layout") or [90, 210, 330]
        for k, f in enumerate(fingers):
            if f.get("open_deg") is not None and f["id"] not in self.G.ref:
                self.G.ref[f["id"]] = (f["open_deg"], f["closed_deg"])
        pads = []
        for k, f in enumerate(fingers):
            g_f = grids.get(f["id"])
            shows = g_f is not None and float(np.max(g_f)) >= 0.05 if g_f is not None and np.size(g_f) else False
            # the gel's imprint counts even when the grasp's contact flag is off (its depth is TARED: the
            # imprint at the start of the squeeze is subtracted; 4 Dec 04:07 ID1 'depth 0.01' with a clear blob)
            if not (f.get("contact") or shows) or f.get("flex_deg") is None:
                continue
            loc = local_shape(grids.get(f["id"]), self.G.pad_w, self.G.pad_h)
            cx_mm = float(np.clip(f.get("cx") or 0.0, -1, 1)) * self.G.pad_w / 2.0
            cy_mm = float(np.clip(f.get("cy") or 0.0, -1, 1)) * self.G.pad_h / 2.0
            pads.append(dict(id=f["id"], servo=float(f["flex_deg"]), th=float(layout[k % len(layout)]),
                             rot=float(f.get("rot_deg") or 0.0), cx_mm=cx_mm, cy_mm=-cy_mm,
                             depth=float(f.get("depth") or 0.0), loc=loc, area=float(f.get("area") or 0.0),
                             load=float(f.get("load") or 0.0), closed=float(f.get("closed") or 0.0),
                             offpad=bool(f.get("offpad"))))
        if not pads:
            if self.est is not None and self.t_last is not None and now - self.t_last > 0.6:
                if self.on_release:                      # the grasp is over: keep its reconstruction
                    try:
                        self.on_release(self)
                    except Exception as e_:              # noqa: BLE001 - saving must never stop the grasp
                        self.log(f"[SHAPE] reconstruction not saved: {e_}")
                self.reset()
            return self.out()
        self.t_last = now
        # GRASP CUES (finger positions + PID contact growth + contact place on each pad + grip type)
        if learn:
            self.cues.add(now, pads, self.G, S.get("grip"))
        P, N = self._pads3d(pads)
        locs = [p["loc"] for p in pads if p["loc"] and not p["loc"].get("cut")]   # whole patches only
        votes = {"line": 0.0, "point": 0.0, "flat": 0.0}
        for L in locs:                                   # weighted by how firm / big the patch is
            votes[L["kind"]] += L.get("quality", 1.0) * (1.0 + (min(L["elong"], 4.0) - 1.6 if L["kind"] == "line" else 0.0))
        q_tot = min(1.0, sum(L.get("quality", 1.0) for L in locs))
        # the object axis: fused by object_tilt, else from the pads' long patch axes
        A = None
        if tilt_axis is not None:
            A = np.asarray(tilt_axis, float)
        else:
            # each line patch says: the axis lies in the plane of (its direction on the pad, the pad normal)
            # -> A is perpendicular to m = v x n of every pad; A = the least-squares common direction
            Mm = np.zeros((3, 3))
            vsum = np.zeros(3)
            for p, n_p in zip(pads, N):
                L = p["loc"]
                if L and L["kind"] == "line" and not L.get("cut"):
                    fa, u, n_ = self._pad_axes(p, pmap)
                    s_, o_ = theta_map.get(p["id"], (1.0, 0.0))
                    a_ = math.radians(s_ * L["theta"] + o_)
                    v = math.cos(a_) * u + math.sin(a_) * fa
                    m = np.cross(v, n_)
                    wl = min(L["elong"], 4.0) - 1.0
                    Mm += wl * np.outer(m, m)
                    vsum += wl * (v if vsum @ v >= 0 else -v)
            n_line = sum(1 for p in pads if p["loc"] and p["loc"]["kind"] == "line" and not p["loc"].get("cut"))
            if n_line >= 2:
                ev_, evec_ = np.linalg.eigh(Mm)
                A = evec_[:, 0]
                if ev_[1] < 0.15 * max(ev_[2], 1e-9) and np.linalg.norm(vsum) > 1e-9:
                    # parallel pads (the DG6 fingertips stay parallel): every pad allows the same plane ->
                    # the patches' own direction, inside that plane
                    Nsp = evec_[:, :2]
                    A = Nsp @ (Nsp.T @ vsum)
                    A = A / max(1e-9, float(np.linalg.norm(A)))
            elif n_line == 1:                            # one pad: its patch direction
                p = next(p for p in pads if p["loc"] and p["loc"]["kind"] == "line" and not p["loc"].get("cut"))
                fa, u, n_ = self._pad_axes(p, pmap)
                s_, o_ = theta_map.get(p["id"], (1.0, 0.0))
                a_ = math.radians(s_ * p["loc"]["theta"] + o_)
                A = math.cos(a_) * u + math.sin(a_) * fa
        r_loc = {k_: [self.G.k_loc * L["r_mm"] for L in locs if L["kind"] == k_ and L["r_mm"] < 200]
                 for k_ in ("line", "point")}
        # THE GEL SURFACES AS ONE 3-D POINT CLOUD (all cells of all touching pads, kept for keep_s while the
        # grasp goes on: contacts accumulate as the fingers close / the pads move)
        for p in pads:
            # the pad's motion along its normal since the last frame: > 0 = closing, < 0 = OPENING
            opening = False
            try:
                c0_, fa_, n_, u_ = (np.asarray(a_, float) for a_ in self.G.pad(p["id"], p["servo"], p["th"], p["rot"]))
                prev_ = self._pad_prev.get(p["id"])
                self._pad_prev[p["id"]] = c0_
                opening = prev_ is not None and float((c0_ - prev_) @ n_) < -0.15
                g_ = grids.get(p["id"])
                # the space the pad sweeps through (closing) is carved out of the memory
                self.carved += self._mem_carve(p["id"], c0_, fa_, n_, u_,
                                               float(np.max(g_)) if g_ is not None and np.size(g_) else 0.0)
            except (KeyError, TypeError, ValueError, AttributeError) as e_:
                if not self._carve_err:
                    self._carve_err = True
                    self.log(f"[SHAPE] memory carving off: {e_}")
            pc_ = pad_cloud(self.G, p, grids.get(p["id"]), S.get("pad_map") or "")
            if pc_ is not None:                          # a cut patch (pad edge): its gradients are the edge's
                w_ = pc_[2] * (0.25 if (p["loc"] or {}).get("cut") else 1.0)
                self.cloud.append((now, pc_[0], pc_[1], w_, p["id"]))
                # MEMORY only while gripping with the pad still / closing: while it OPENS (release, regrasp) the
                # gel still reads the old press for a moment and would leave a trail outwards
                if learn and not opening:
                    self._mem_add(now, pc_[0], pc_[1], w_, p["id"])
        self.cloud = [c_ for c_ in self.cloud if now - c_[0] <= keep_s][-60:]
        cloud_fit = None
        mp_ = self._mp = self.mem_points()               # fit on the WHOLE grasp's memory, not just the last frames
        if mp_ is not None and len(set(mp_[3].tolist())) >= 2:
            CP, CN, CW, _ = mp_
            sc_, sR, sres = fit_sphere_cloud(CP, CN, CW)
            cc_, cR, cA, cres, flat_ = fit_cylinder_cloud(CP, CN, CW, A)
            cloud_fit = dict(sphere=(sc_, sR, sres), cylinder=(cc_, cR, cA, cres), flat=flat_, n=len(CP))
            if A is None and flat_ < 0.08:
                A = cA                                   # the normals say: a cylinder along this axis
        shape, R_p, rms, cen = "unknown", None, None, None
        if votes["flat"] >= max(votes["line"], votes["point"]) and votes["flat"] > 0:
            shape = "box"
        elif votes["line"] >= votes["point"] and (votes["line"] > 0 or A is not None):
            shape = "cylinder"
        elif votes["point"] > 0:
            shape = "sphere"
        if cloud_fit is not None and shape != "box":
            # model choice: the cloud's residuals, nudged by the patch-shape votes
            sc_, sR, sres = cloud_fit["sphere"]
            cc_, cR, cA, cres = cloud_fit["cylinder"]
            # WHOLE contact patches decide first (line = cylinder, round = sphere: the gel sees that directly);
            # the cloud residuals only decide when no pad shows a whole patch (log 4 Dec: the residuals alone
            # called every pen a sphere)
            s_sph = sres + 0.15
            s_cyl = (cres + 0.15) * (0.7 if cloud_fit["flat"] < 0.08 else 1.0)
            # (NOT used: a radius-vs-height test - the DG6 pads stay vertical, so they always touch a sphere at
            # its equator: its radius looks constant over height, like a cylinder's)
            if max(votes["line"], votes["point"]) < 0.3:
                # NO trustworthy patch (light kisses, contacts at the pad edges): sphere and cylinder both touch
                # three vertical pads the same way -> do not pretend; the fits' residuals only as weak evidence
                shape = "cylinder" if s_cyl <= s_sph else "sphere"
                self._llr = 0.2 * float(np.clip(math.log(max(1e-6, s_sph) / max(1e-6, s_cyl)), -2.0, 2.0))
                self._weak = True
            elif votes["line"] > votes["point"]:
                shape = "cylinder"
                self._llr = 1.0 + min(1.0, votes["line"] - votes["point"])
            elif votes["point"] > votes["line"]:
                shape = "sphere"
                self._llr = -(1.0 + min(1.0, votes["point"] - votes["line"]))
            else:
                shape = "cylinder" if s_cyl <= s_sph else "sphere"
                self._llr = 0.5 * float(np.clip(math.log(max(1e-6, s_sph) / max(1e-6, s_cyl)), -2.0, 2.0))
            cen, R_p, rms = (cc_, cR, cres) if shape == "cylinder" else (sc_, sR, sres)
            if shape == "cylinder":
                A = cA
        elif len(pads) >= 2:
            cs, Rs, es = fit_center(P, N)
            if A is not None:
                cc, Rc, ec = fit_center(P, N, A)
            else:
                cc, Rc, ec = cs, Rs, es
            if shape == "unknown":
                shape = "cylinder" if ec < 0.7 * es else "sphere"
            cen, R_p, rms = (cc, Rc, ec) if shape in ("cylinder", "box") else (cs, Rs, es)
            if shape == "box" and len(pads) >= 2:
                # a flat face on each pad: width = distance between opposite pads along the normal
                cen = P.mean(0)
                R_p = float(np.mean([abs((P[i] - cen) @ N[i]) for i in range(len(pads))]))
        # combine with the gel radius (small objects)
        key = "line" if shape == "cylinder" else "point" if shape == "sphere" else None
        R_g = float(np.median(r_loc[key])) if key and r_loc[key] else None
        # EDGE / CORNER (a pen tip, a box edge) only when the FINGERS say the object is thin too (R_p < 6 mm);
        # without a finger radius the gel radius alone is not enough (4 Dec 03:34: a ball shown as EDGE)
        if shape in ("cylinder", "sphere") and R_g is not None and R_g < 2.5 and R_p is not None and R_p < 6:
            shape = "edge"
        Rs_, ws_ = [], []
        if R_p is not None and R_p < 1.0:                # a degenerate fit (pads at their reach limit, ...)
            R_p = None
        if R_p is not None and R_p > 0:
            Rs_.append(R_p)
            # the real linkage (CAD model) puts the pads within ~1-2 mm; the schematic finger only within ~3 mm
            ws_.append(1.0 / ((1.5 if self.G.model is not None else 3.0) + (rms or 0.0)) ** 2)
        if R_g is not None and shape != "box":
            Rs_.append(R_g)
            # the gel map is blurred: its radius is good for a pen, poor once the contact is a few cells wide
            ws_.append(1.0 / ((0.5 if self.G.model is not None else 0.35) * R_g) ** 2)
        R = float(np.average(Rs_, weights=ws_)) if Rs_ else None
        # OPPOSING PADS (parallel / 2-finger grip, or any two pads facing each other): the object's width /
        # diameter is simply the distance between the two contact surfaces along their normals - measured
        # directly, no circle fit through 2-3 points (4 Dec 04:26: a parallel object read '~109 mm')
        self._width = None
        if len(pads) >= 2:
            best_ = None
            for i_ in range(len(pads)):
                for j_ in range(i_ + 1, len(pads)):
                    c_ = float(N[i_] @ N[j_])
                    if c_ < -0.5 and (best_ is None or c_ < best_[0]):
                        nd_ = N[i_] - N[j_]
                        nd_ = nd_ / max(1e-9, float(np.linalg.norm(nd_)))
                        best_ = (c_, abs(float((P[i_] - P[j_]) @ nd_)), pads[i_]["id"], pads[j_]["id"])
            if best_ is not None and 2.0 < best_[1] < 150.0:
                self._width = best_
                R = 0.5 * best_[1]                           # the measured width is the size
        conf = min(1.0, 0.25 * len(pads) + 0.15 * len(locs) + (0.2 if R_p is not None and R_g is not None
                                                                and abs(R_p - R_g) < 0.4 * max(R_p, R_g) else 0.0))
        if shape == "unknown" or R is None:
            conf *= 0.3
        if pads and not locs:                            # only pad EDGES touch: size ok, shape uncertain
            conf *= 0.5
        # length along the axis (cylinder): the extent of the contacts along it, a lower bound
        length = None
        if shape == "cylinder" and A is not None:
            proj = P @ A
            length = float(proj.max() - proj.min() + max(self.G.pad_h, self.G.pad_w))
        # SHAPE CLASS as a Bayesian posterior over the grasp (no sphere <-> cylinder flicker): every frame adds
        # its evidence (sphere vs cylinder: the log ratio of the two fits' residuals; else a vote for the frame's
        # class), old evidence decays slowly; the shown class changes only when another is >= 80 % likely
        ll = {k: 0.0 for k in self.clp}
        weak = getattr(self, "_weak", False) or q_tot < 0.3
        if self._llr is not None and shape in ("cylinder", "sphere"):
            ll["cylinder"] += 0.5 * self._llr
            ll["sphere"] -= 0.5 * self._llr
        if weak:
            ll["unknown"] += 0.5                         # "can't tell" is the honest answer for this frame
        else:
            ll[shape] += 0.6 * q_tot
        self._llr, self._weak = None, False
        # CONTACT MODEL (contact_model.py): each pad's imprint - principal curvature ratio (dome 1 / ridge 0),
        # outline (spot / strip), plateau -> cylinder / sphere / box log-likelihoods (the main shape evidence)
        # (version of 4 Dec 03:34, restored 03:55 on request: the later weighted-average fusion + 'closed ends'
        # rule made everything a sphere)
        R_cm = R_p if R_p is not None else (self.est or {}).get("r_mm") or 25.0
        cm_txt = []
        cls3 = ("sphere", "cylinder", "box")
        acc, wsum = {c: 0.0 for c in cls3}, 0.0          # (kept only for the touch-memory signature / log)
        pcs = []
        for p in pads:
            g_ = grids.get(p["id"])
            if g_ is None:
                continue
            g_ = np.asarray(g_, np.float32)
            Pc = patch_size(g_, self.G.pad_w / g_.shape[1], self.G.pad_h / g_.shape[0])
            # learned from YOUR taught grasps when available (key l), else the fixed contact model
            lc = self.surf.ll(Pc) if self.surf is not None and Pc is not None else None
            if lc is None:
                lc = moment_ll(Pc, self.G.pad_w, self.G.pad_h)   # contact-pixel inertia ellipse (default)
            if lc is not None and Pc.get("cut"):          # a corner of the imprint: little information
                lc = {k_: 0.35 * v_ for k_, v_ in lc.items()}
            if Pc is not None and S.get("mode") == "HOLD":
                self.surf_vecs.append(surf_vec(Pc))
            if lc is None:
                continue
            m_ = max(lc.values())                        # relative: the best class of this pad = 0
            for k_, v_ in lc.items():
                ll[k_] += 0.3 * max(v_ - m_, -12.0)
            ll["unknown"] += 0.3 * -2.0                  # a clear imprint makes 'can't tell' less likely
            if Pc["wid"] >= 4.0 and Pc["len"] >= 4.0:   # a real 2-D imprint is not an edge / corner line
                ll["edge"] += 0.3 * -4.0
            ex = {c: math.exp(max(lc[c] - m_, -30.0)) for c in cls3}
            z_ = sum(ex.values())
            for c in cls3:
                acc[c] += ex[c] / z_
            wsum += 1.0
            pcs.append(Pc)
            cm_txt.append(f"ID{p['id']} {Pc['len']:.0f}x{Pc['wid']:.0f}mm"
                          + (f" k{Pc['rho']:.2f}" if Pc.get("rho") is not None else "") + f" flat{Pc['flat']:.2f}")
        # grasp cues: their TOTAL log-likelihood is the steady state of the decaying sum (x (1 - 0.93))
        cue_ll, cue_info = self.cues.evidence()
        if cm_txt:
            cue_info = dict(cue_info, patch=" ".join(cm_txt) + " (k: dome 1 / ridge 0)  -> "
                            + " ".join(f"{c} {100 * acc[c] / wsum:.0f}%" for c in cls3))
        for k_, v_ in cue_ll.items():
            ll[k_] += 0.07 * v_
        for k in self.clp:
            self.clp[k] = 0.93 * self.clp[k] + ll[k]
        mx_ = max(self.clp.values())
        pc_ = {k: math.exp(v - mx_) for k, v in self.clp.items()}
        z_ = sum(pc_.values())
        pc_ = {k: v / z_ for k, v in pc_.items()}
        a = min(1.0, 0.05 / self.tau)
        if R is not None:                                # each class keeps its own smoothed size
            self.rcls[shape] = R if shape not in self.rcls else (1 - a) * self.rcls[shape] + a * R
            self.rcls["unknown"] = R if "unknown" not in self.rcls else (1 - a) * self.rcls["unknown"] + a * R
        e = self.est
        best_ = max(pc_, key=pc_.get)
        shown = e["shape"] if e else best_               # (the first frame: the posterior's best, not the frame's)
        # switch when another class is >= 80 % likely, or the shown one has lost its support (< 30 %)
        if best_ != shown and (pc_[best_] >= 0.8 or (pc_.get(shown, 0.0) < 0.3 and pc_[best_] >= 0.45)):
            shown = best_
        if e is None or self.rcls.get(shown) is None:
            self.est = dict(shape=shown, r_mm=self.rcls.get(shown, R), conf=conf, n=1)
        else:
            e["shape"] = shown
            e["r_mm"] = self.rcls[shown]
            e["conf"] = (1 - a) * e["conf"] + a * conf * pc_[shown] * (0.5 if shown == "unknown" else 1.0)
            e["n"] += 1
        self.est["p_class"] = {k: round(v, 2) for k, v in pc_.items() if v >= 0.05}
        # TOUCH SIGNATURE of this grasp (object_library.py): averaged over the HOLD frames
        if S.get("mode") == "HOLD" and pcs and self.est.get("r_mm"):
            ks = [P_["rho"] for P_ in pcs if P_.get("rho") is not None] or [0.5]
            asp = [math.log(max(1.0, P_["aspect"])) for P_ in pcs]
            cl = [float(f.get("closed") or 0.0) for f in fingers if f.get("contact")]
            fs_ = dict(diam=2.0 * self.est["r_mm"], spread=100.0 * (max(cl) - min(cl)) if cl else 0.0,
                       k_mean=float(np.mean(ks)), k_min=float(min(ks)), k_max=float(max(ks)),
                       asp_mean=float(np.mean(asp)), asp_max=float(max(asp)),
                       n_open=float(sum(1 for P_ in pcs if P_.get("crossing") or P_.get("ends_inside", 2) <= 1)),
                       n_closed=float(sum(1 for P_ in pcs if P_.get("ends_inside", 0) >= 2 and not P_.get("cut"))),
                       n_cut=float(sum(1 for P_ in pcs if P_.get("cut"))),
                       area=float(np.mean([P_["area_frac"] for P_ in pcs])),
                       bend=float(np.mean([P_.get("bend") or 0.5 for P_ in pcs])),
                       p_sphere=pc_.get("sphere", 0.0), p_cylinder=pc_.get("cylinder", 0.0), p_box=pc_.get("box", 0.0))
            for k_, v_ in fs_.items():
                self.sig_sum[k_] = self.sig_sum.get(k_, 0.0) + v_
            self.sig_n += 1
            if self.library is not None and self.sig_n >= 5:
                m_ = self.library.match(self.signature())
                self.est["known"] = None if m_ is None else [m_[0], round(m_[1], 2), round(min(m_[2], 99.0), 2)]
        self.est["edges_only"] = bool(pads and not locs)
        self.est["width"] = None if self._width is None else [round(self._width[1], 1), self._width[2], self._width[3]]
        self.est["contact_len"] = round(max(P_["len"] for P_ in pcs), 1) if pcs else None
        self.est["cues"] = cue_info
        # centre + axis smoothed like the radius (a drawn object that does not jump every frame)
        e0 = self.est
        if cen is not None and e0.get("centre") is not None and e0.get("n", 1) > 1:
            cen = (1 - a) * np.array(e0["centre"]) + a * np.asarray(cen)
        if A is not None and e0.get("axis") is not None and e0.get("n", 1) > 1:
            A0 = np.array(e0["axis"])
            A = np.asarray(A) * (1.0 if A0 @ A >= 0 else -1.0)
            A = (1 - a) * A0 + a * A
            A = A / max(1e-9, float(np.linalg.norm(A)))
        self.est.update(centre=None if cen is None else [float(v) for v in cen],
                        axis=None if A is None else [float(v) for v in A], rms=rms, r_prop=R_p, r_gel=R_g,
                        length=length, pads=len(pads), kinds=[L["kind"] for L in locs],
                        cloud=self._cloud_view(), cloud_n=len(self.mem),
                        phis={p["id"]: round(self.G.phi(p["id"], p["servo"]), 1) for p in pads})
        self.last_pads = pads
        self.last_axis = None if A is None else [float(v) for v in A]
        return self.out()

    def _cloud_view(self, n_max=260):
        """the accumulated gel surface points (mm, rounded), at most n_max, for the twin"""
        mp_ = getattr(self, "_mp", None) or self.mem_points()
        if mp_ is None:
            return []
        CP, CN, _, ids = mp_
        k = np.linspace(0, len(CP) - 1, min(n_max, len(CP))).astype(int)
        return [[round(float(p_[0]), 1), round(float(p_[1]), 1), round(float(p_[2]), 1), int(i),
                 round(float(n_[0]), 2), round(float(n_[1]), 2), round(float(n_[2]), 2)]
                for p_, n_, i in zip(CP[k], CN[k], ids[k])]

    def out(self):
        e = self.est
        if not e or e.get("r_mm") is None:
            return dict(valid=False, shape="unknown", text="object  not held" if not e else "object  ?")
        # SIZE only when it is MEASURED: between two facing pads (width), or after a --known-mm calibration.
        # The circle fit through 2-3 pad contacts was not reliable (4 Dec: 45 mm read 32, 109 for a parallel
        # object) -> not shown at all otherwise
        measured = bool(e.get("width")) or bool(getattr(self, "samples", None))
        d = (e["width"][0] if e.get("width") else 2.0 * e["r_mm"])
        sz = (lambda w: f"  {w} {d:.0f} mm") if measured else (lambda w: "")
        txt = {"cylinder": "CYLINDER" + sz("diam"), "sphere": "SPHERE" + sz("diam"),
               "box": "BOX" + sz("width"), "edge": "EDGE / CORNER",
               "unknown": "SHAPE ?" + sz("across")}[e["shape"]]
        if e["shape"] == "unknown":                      # like a closed-eye guess: say the most likely one
            pc_ = {k: v for k, v in (e.get("p_class") or {}).items() if k in ("cylinder", "sphere", "box")}
            if pc_:
                b_ = max(pc_, key=pc_.get)
                txt = f"SHAPE ?  probably {b_.upper()} ({100 * pc_[b_]:.0f} %)" + sz("across")
        if e.get("width"):                               # measured between two facing pads
            txt += f"  (ID{e['width'][1]}-ID{e['width'][2]} facing)"
        if e.get("contact_len"):
            txt += f"  | contact {e['contact_len']:.0f} mm long"
        kn = e.get("known")
        if kn and kn[1] < MATCH:                         # a known object (touch memory)
            txt = f"{kn[0].upper()}  (felt like it, d {kn[1]:.1f})  |  " + txt
        lab = label(e["shape"], d) if measured else ""
        return dict(valid=True, shape=e["shape"], d_mm=round(d, 1), r_mm=round(0.5 * d, 2), measured=measured,
                    conf=round(e["conf"], 2), centre=e.get("centre"), axis=e.get("axis"),
                    length=e.get("length"), r_prop=e.get("r_prop"), r_gel=e.get("r_gel"), pads=e.get("pads"),
                    kinds=e.get("kinds"), phis=e.get("phis"), label=lab, cloud=e.get("cloud") or [],
                    cloud_n=e.get("cloud_n", 0), rms=None if e.get("rms") is None else round(float(e["rms"]), 2),
                    p_class=e.get("p_class"), cues=e.get("cues") or {}, known=e.get("known"), width=e.get("width"),
                    text=txt + (f"  ({lab})" if lab else "") + f"  conf {100 * e['conf']:.0f} %"
                    + ("  [pad edges only]" if e.get("edges_only") else ""),
                    geom=dict(palm_r=self.G.palm_r, finger_l=self.G.finger_l))

    def announce(self, mode):
        """one terminal line when the estimate in HOLD settles / changes"""
        o = self.out()
        if not o["valid"] or mode != "HOLD":
            return None
        key = f"{o['shape']}:{round(o['d_mm'] / 2.0) if o.get('measured') else ''}"
        if key == self.said:
            return None
        self.said = key
        rp, rg = o.get("r_prop"), o.get("r_gel")
        return (f"[OBJECT] {o['text']}  | pads {o['pads']}"
                + "".join(f" | {k_} {v_}" for k_, v_ in (o.get("cues") or {}).items()))


# ---------------------------------------------------------------------------------------------------------
def _synth(G, shape, R, layout=(90, 210, 330), rows=24, cols=24, axis_tilt=0.0):
    """synthetic grasp: fingers close on a centred object -> twin state + depth maps"""
    fingers, grids = [], {}
    for k, th in enumerate(layout):
        fid = k + 1
        G.ref[fid] = (0.0, -60.0)
        best = None
        for sd in np.linspace(0, -80, 1601):                 # flex until the pad is tangent to the object
            c, fa, n, u = G.pad(fid, sd, th, 0.0)
            ctr = c - 0.4 * n + R * n                        # where the object's centre would be (depth 0.4)
            e = math.hypot(ctr[0], ctr[1])
            if best is None or e < best[0]:
                best = (e, sd)
        sd = best[1]
        yy, xx = np.mgrid[0:rows, 0:cols].astype(np.float32)
        X = (xx - (cols - 1) / 2.0) * G.pad_w / cols
        Y = -(yy - (rows - 1) / 2.0) * G.pad_h / rows
        dpk = 0.4
        if shape == "cylinder":
            a_ = math.radians(90.0 + axis_tilt)
            dperp = -X * math.sin(a_) + Y * math.cos(a_)
            g = np.maximum(0.0, dpk - dperp ** 2 / (2 * R))
        else:
            g = np.maximum(0.0, dpk - (X ** 2 + Y ** 2) / (2 * R))
        grids[fid] = g.astype(np.float32)
        fingers.append(dict(id=fid, contact=True, flex_deg=float(sd), open_deg=0.0, closed_deg=-60.0,
                            rot_deg=0.0, cx=0.0, cy=0.0, depth=dpk))
    return dict(fingers=fingers, layout=list(layout)), grids


if __name__ == "__main__":
    G = Geom()
    ok = True
    for shape, R in (("cylinder", 5.0), ("cylinder", 30.0), ("sphere", 20.0), ("sphere", 35.0)):
        S, grids = _synth(G, shape, R)
        os_ = ObjectShape(Geom(), log=lambda *a: None)
        os_.samples = []
        os_.G.dphi, os_.G.scale, os_.G.k_loc = 0.0, 1.0, 1.0
        for t in range(10):
            o = os_.update(t * 0.05, S, grids)
        good = o["valid"] and o["shape"] == shape and abs(o["d_mm"] - 2 * R) < 0.35 * 2 * R + 3
        ok &= good
        print(f"{shape:8s} diam {2 * R:5.1f} -> {o['shape']:8s} diam {o['d_mm']:5.1f}  "
              f"(fingers {2 * (o['r_prop'] or 0):.1f}, gels {2 * (o['r_gel'] or 0):.1f})  {o['label']}  "
              + ("OK" if good else "FAIL"))
    print("self-test", "OK" if ok else "FAILED")
