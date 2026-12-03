"""CONTACT MODEL: cylinder vs sphere vs box from the SHAPE OF THE GEL IMPRINT (differential geometry), per pad.

The gel takes the object's surface shape where it presses. Near the deepest point the imprint is a quadric

    depth(x, y) ~ d0 + g.(x, y) + 1/2 [x y] H [x y]^T          (H = Hessian = the object's curvature)

and the two PRINCIPAL CURVATURES (eigenvalues of H) say what touches:
    sphere    both curved the same          k_small / k_big = rho ~ 1     (a dome)
    cylinder  curved across, straight along rho ~ 0                     (a ridge)
    box face  flat in both                  |H| ~ 0, plateau            (a mesa)

rho is a RATIO: independent of the depth calibration (the density depth is only approximately mm, +-30 %),
of how hard the finger presses and of the object size. The patch outline is a second, independent cue:
    sphere round spot (aspect ~1), cylinder strip (aspect >= ~2.2, or running off the pad), box: a plateau
    (mean / peak depth inside the patch high) covering much of the pad.
The object's SIZE comes from the finger joint encoders + CAD linkage (object_shape), not from here.

Earlier version (4 Dec 03:05) compared the patch with the absolute spot size a sphere makes at the measured
depth (Hertz). Real imprints are much larger than that predicts (soft gel, the depth reads ~0.1 mm): a ball's
round blob was called a box. Only scale-free quantities are used now."""
import math

import numpy as np


def patch_size(g, cell_w, cell_h, rel=0.3, d_min=0.03):
    """depth map (rows x cols, mm) -> patch features or None:
    len / wid (mm), aspect, d (peak), area_frac, flat (mean / peak inside the patch), touches (runs into the pad
    border along its long axis), rho (principal curvature ratio), kbig (larger |curvature|, 1/mm), ok_curv"""
    g = np.asarray(g, np.float32)
    if g.size == 0:
        return None
    peak = float(g.max())
    if peak < 0.04:
        return None
    m = g >= max(rel * peak, d_min)
    if int(m.sum()) < 4:
        return None
    rows, cols = g.shape
    ys, xs = np.nonzero(m)
    w = g[ys, xs].astype(np.float64)
    X = (xs - (cols - 1) / 2.0) * cell_w
    Y = -(ys - (rows - 1) / 2.0) * cell_h
    s = w.sum()
    mx, my = (w * X).sum() / s, (w * Y).sum() / s
    cxx = (w * (X - mx) ** 2).sum() / s + cell_w ** 2 / 12.0
    cyy = (w * (Y - my) ** 2).sum() / s + cell_h ** 2 / 12.0
    cxy = (w * (X - mx) * (Y - my)).sum() / s
    tr, det = cxx + cyy, cxx * cyy - cxy * cxy
    disc = math.sqrt(max(0.0, tr * tr / 4.0 - det))
    l1, l2 = tr / 2.0 + disc, max(1e-9, tr / 2.0 - disc)
    th = 0.5 * math.atan2(2 * cxy, cxx - cyy)
    L, W = 3.6 * math.sqrt(l1), 3.6 * math.sqrt(l2)
    on_border = (m[0].any() or m[-1].any()) if abs(math.sin(th)) > 0.7 else (m[:, 0].any() or m[:, -1].any())
    # the ends of the patch along its long axis: does each reach the pad border? (a line across the pad does)
    bmask = np.zeros_like(m)
    bmask[0], bmask[-1], bmask[:, 0], bmask[:, -1] = True, True, True, True
    proj = (X - mx) * math.cos(th) + (Y - my) * math.sin(th)
    tol = 1.5 * max(cell_w, cell_h)
    bm = bmask[ys, xs]
    end_lo, end_hi = bool(bm[proj <= proj.min() + tol].any()), bool(bm[proj >= proj.max() - tol].any())
    crossing = end_lo and end_hi and L > 0.6 * min(rows * cell_h, cols * cell_w) and L / max(W, 1e-6) > 1.6
    cut = bool(bm.any()) and not crossing
    P = dict(len=L, wid=W, aspect=L / max(W, 1e-6), d=peak, area_frac=float(m.mean()), npx=int(m.sum()),
             flat=float(g[m].mean()) / peak, touches=bool(on_border), theta=math.degrees(th), cx=mx, cy=my,
             crossing=bool(crossing), cut=cut, ends_inside=int(not end_lo) + int(not end_hi),
             rho=None, kbig=None, bend=None, ok_curv=False)
    # PRINCIPAL CURVATURES: weighted least-squares quadric over the patch (cells >= rel x peak)
    # the fit uses the patch AND its falloff (>= 10 % of the peak): a thin strip has only 2-3 cells across
    # above 30 %, too few to see its curvature
    mf = g >= max(0.1 * peak, 0.5 * d_min)
    ys, xs = np.nonzero(mf)
    X = (xs - (cols - 1) / 2.0) * cell_w
    Y = -(ys - (rows - 1) / 2.0) * cell_h
    if len(xs) >= 8:
        x, y = X - mx, Y - my
        A = np.stack([np.ones_like(x), x, y, 0.5 * x * x, x * y, 0.5 * y * y], 1)
        z = g[ys, xs].astype(np.float64)
        wt = np.sqrt(z / peak)
        try:
            c, *_ = np.linalg.lstsq(A * wt[:, None], z * wt, rcond=None)
            H = np.array([[c[3], c[4]], [c[4], c[5]]])
            ev = np.linalg.eigvalsh(H)
            k = np.sort(np.abs(ev))[::-1]                 # |k_big|, |k_small|
            # a valid imprint is a dome / ridge: curvature negative (depth falls away from the peak)
            if ev.min() < 0 and k[0] > 1e-6:
                small = abs(ev.max()) if ev.max() < 0 else 0.0   # a positive 2nd eigenvalue = saddle -> ridge
                # BEND: how far the imprint falls from its peak to the patch edge along its curved direction,
                # relative to its depth (scale free): dome / ridge ~0.5-1, flat plateau ~0
                bend = float(k[0]) * (0.5 * W) ** 2 / (2.0 * peak)
                P.update(rho=float(small / k[0]), kbig=float(k[0]), bend=bend, ok_curv=True)
        except np.linalg.LinAlgError:
            pass
    return P


def moment_ll(P, pad_w=25.0, pad_h=32.0):
    """THE DEFAULT (4 Dec 04:07): the contact pixels' INERTIA ELLIPSE - what you see in the depth panel.
    The live pixels (depth >= 30 % of the peak) give second moments; their eigenvalues l1 >= l2 give the
    ellipse's axes, aspect = sqrt(l1 / l2):
      ball      a round spot:      aspect < ~1.5, closed inside the pad
      cylinder  a line / strip:    aspect > ~2.2, or a line crossing the pad from border to border
      box face  a large plateau:   >= 30 % of the pad, flat (mean / peak > 0.70)
    A patch cut by the pad border (a corner) only says little -> the caller gives it a low weight.
    The curvature ratio k is NOT used here (on the real gel it scattered between ball and cylinder)."""
    if P is None:
        return None
    la = math.log(max(P["aspect"], 1.0))
    l_round, l_line = math.log(1.8), math.log(2.6)          # (04:15: more room for the ball)
    ll = {}
    ll["sphere"] = -0.5 * (max(0.0, la - l_round) / 0.15) ** 2 - (2.0 if P.get("crossing") else 0.0)
    ll["cylinder"] = -0.5 * (max(0.0, l_line - la) / 0.15) ** 2 if not P.get("crossing") else 0.0
    # a plateau is flat in BOTH directions: a line along a ridge is 'flat' too, so only a non-elongated patch
    blob = la < math.log(1.8)
    plateau = blob and P["flat"] > 0.70 and P["area_frac"] > 0.25
    ll["box"] = (0.0 if plateau else -0.5 * (max(0.0, 0.70 - P["flat"]) / 0.04) ** 2
                 - 0.5 * (max(0.0, 0.25 - P["area_frac"]) / 0.08) ** 2 - (0.0 if blob else 3.0))
    if blob and P["flat"] > 0.68:                          # a flat blob is not a dome
        ll["sphere"] -= 0.5 * ((P["flat"] - 0.68) / 0.03) ** 2
    return ll


def patch_ll(P, R=None, pad_w=25.0, pad_h=32.0):
    """one pad's patch features -> {class: log-likelihood}. R (mm, from the fingers) only makes a box face
    (no curvature at all) distinguishable from a very large sphere / cylinder; it is optional."""
    if P is None:
        return None
    ll = {"sphere": 0.0, "cylinder": 0.0, "box": 0.0}
    la = math.log(max(P["aspect"], 1.0))
    # 1 OUTLINE: round spot vs strip (a strip running off the pad is at least as long as seen)
    ll["sphere"] += -0.5 * (la / 0.35) ** 2
    short = max(0.0, math.log(2.2) - la)
    if P["touches"] and la > math.log(1.6):
        short = 0.0
    ll["cylinder"] += -0.5 * (short / 0.35) ** 2
    # 2 CURVATURE RATIO (scale free): dome 1, ridge 0
    if P["ok_curv"]:
        r = P["rho"]
        ll["sphere"] += -0.5 * ((r - 1.0) / 0.3) ** 2
        ll["cylinder"] += -0.5 * (r / 0.3) ** 2
        ll["box"] += -0.5 * (min(r, 1.0 - r) / 0.5) ** 2      # a plateau's fitted ratio is arbitrary: weak
    # 3 PLATEAU: a flat face presses the gel evenly (little bend) over a large part of the pad
    bend = P.get("bend")
    if bend is None:
        bend = 0.0 if P["flat"] > 0.75 else 0.6           # no curvature fit: the mean / peak says it
    ll["box"] += -0.5 * (max(0.0, bend - 0.2) / 0.12) ** 2 - 0.5 * (max(0.0, 0.30 - P["area_frac"]) / 0.1) ** 2
    curved = max(0.0, 0.3 - bend)                         # a dome / ridge bends
    ll["sphere"] += -0.5 * (curved / 0.12) ** 2
    ll["cylinder"] += -0.5 * (curved / 0.12) ** 2
    return ll


# ---------------------------------------------------------------------------------------------------------
# SURFACE CLASSES LEARNED FROM YOUR OWN GRASPS (one-go calibration). The fixed thresholds above were set on
# simulated imprints; on the real gel a ball and a cylinder both sat near them (4 Dec: all sphere / all
# cylinder). Teaching (servo_grasp key l: ball / cylinder / box) stores every pad's imprint features of the
# taught grasps; from then on each pad is classified by a Gaussian naive Bayes on THESE real features.
import json as _json
import os as _os

SURF_FEATS = ("k", "log_aspect", "bend", "area", "flat", "cut")
NAME_CLASS = {"ball": "sphere", "sphere": "sphere", "bola": "sphere", "egg": "sphere", "fruit": "sphere",
              "cylinder": "cylinder", "bottle": "cylinder", "botol": "cylinder", "can": "cylinder",
              "pipe": "cylinder", "pen": "cylinder", "handle": "cylinder", "box": "box", "cube": "box"}


def surf_vec(P):
    return [P["rho"] if P.get("rho") is not None else 0.5, math.log(max(1.0, P["aspect"])),
            P["bend"] if P.get("bend") is not None else 0.5, P["area_frac"], P["flat"],
            1.0 if P.get("touches") else 0.0]


class SurfaceClasses:
    FLOOR = dict(k=0.08, log_aspect=0.1, bend=0.08, area=0.03, flat=0.04, cut=0.25)

    def __init__(self, path, log=print):
        self.path, self.log = path, log
        self.data = {}                                   # class -> [feature vectors (one per pad per frame)]
        try:
            self.data = {k: [list(map(float, v)) for v in vs] for k, vs in _json.load(open(path)).get("data", {}).items()}
        except (OSError, ValueError, TypeError, AttributeError):
            pass
        self._fit()

    def _fit(self):
        self.model = {}
        for c, vs in self.data.items():
            if len(vs) >= 8:
                A = np.array(vs, float)
                sd = np.maximum(A.std(0), [self.FLOOR[f] for f in SURF_FEATS])
                self.model[c] = (A.mean(0), sd)
        if len(self.model) >= 2:
            self.log("[SHAPE] surface classes learned from your grasps: "
                     + "  ".join(f"{c} ({len(self.data[c])} pad imprints, k {self.model[c][0][0]:.2f}, "
                                 f"aspect {math.exp(self.model[c][0][1]):.1f})" for c in sorted(self.model)))

    def ready(self):
        return len(self.model) >= 2

    def add(self, name, vecs):
        c = NAME_CLASS.get(str(name).lower())
        if c is None or not vecs:
            return None
        self.data.setdefault(c, []).extend([list(map(float, v)) for v in vecs][-60:])
        self.data[c] = self.data[c][-600:]
        try:
            _os.makedirs(_os.path.dirname(self.path), exist_ok=True)
            _json.dump(dict(feats=SURF_FEATS, data=self.data), open(self.path, "w"))
        except OSError:
            pass
        self._fit()
        return c

    def ll(self, P):
        """learned per-class log-likelihood of one pad's imprint, or None until >= 2 classes are taught"""
        if not self.ready() or P is None:
            return None
        v = np.array(surf_vec(P), float)
        out = {c: float(-0.5 * (((v - mu) / sd) ** 2).sum() - np.log(sd).sum()) for c, (mu, sd) in self.model.items()}
        for c in ("sphere", "cylinder", "box"):
            out.setdefault(c, min(out.values()) - 6.0)   # an untaught class: unlikely, not impossible
        return out
