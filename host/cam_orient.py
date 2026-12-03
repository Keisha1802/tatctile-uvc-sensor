"""BAYESIAN CAMERA-ON-PAD ORIENTATION: how each tactile camera's image lies on its gel pad, inferred from the
grasps themselves (no manual --twin-pad guessing).

Why: an object direction measured in a gel image (the long axis of the contact patch, the depth gradients) is
only meaningful on the hand after mapping image (x, y) -> pad (across u, along v). A camera mounted turned
90 deg or mirrored gives a wrong 3-D axis for every object. A LINE in the image has no head (theta ~ theta +
180), so per camera there are 4 hypotheses:

    h = (s, o):  theta_pad = s * theta_img + o,   s in {+1, -1} (mirror), o in {0, 90} deg
    as a 2x2 map of image vectors: M_h = R(o) . diag(1, s)

LIKELIHOOD of one frame (3 cameras -> 4^3 = 64 joint hypotheses): for a rigid elongated object the cameras'
evidence must agree on ONE 3-D axis A:
  - patch term: the patch direction d_i (mapped by h_i, then onto the pad's u / v from the CAD linkage) and the
    pad normal n_i span a plane that contains A  ->  A . (d_i x n_i) = 0; a whole line contact also means the
    object lies tangent to the pad -> A . n_i = 0
  - normal term: every gel surface normal (from the depth gradient, mapped by h_i) is perpendicular to the axis
    of a cylinder  ->  A . N = 0
  cost(h) = smallest eigenvalue of  sum_i w_i m_i m_i^T + lam * mean(N N^T)   (the best A for that hypothesis)
  L(h) ~ exp(-cost(h) / sigma^2)

POSTERIOR: log P(h) accumulates over the frames of every grasp with an elongated object (spheres give no
information: all hypotheses cost the same, the posterior does not move), with a prior favouring the default
(s = +1, o = 0) and a slow forgetting. Per-camera marginals give the MAP map once it is >= 0.85 sure; saved in
grasp_logs/cam_orient.json and reused on every start.
"""
import json
import math
import os

import numpy as np

HYP = [(1.0, 0.0), (-1.0, 0.0), (1.0, 90.0), (-1.0, 90.0)]


def M_of(h):
    s, o = h
    c, sn = math.cos(math.radians(o)), math.sin(math.radians(o))
    return np.array([[c, -sn], [sn, c]]) @ np.diag([1.0, s])


def patch_dir(g, rel=0.25):
    """depth grid -> (unit image vector of the patch long axis, elongation) or None (y up)"""
    g = np.asarray(g, np.float32)
    top = float(g.max()) if g.size else 0.0
    if top < 0.06:
        return None
    w = np.where(g >= rel * top, g - rel * top, 0.0)
    if int((w > 0).sum()) < 6:
        return None
    rows, cols = g.shape
    m = w > 0
    ys, xs = np.mgrid[0:rows, 0:cols].astype(np.float32)
    ys = -ys
    s = float(w.sum())
    mx, my = float((w * xs).sum() / s), float((w * ys).sum() / s)
    cxx = float((w * (xs - mx) ** 2).sum() / s)
    cyy = float((w * (ys - my) ** 2).sum() / s)
    cxy = float((w * (xs - mx) * (ys - my)).sum() / s)
    tr, det = cxx + cyy, cxx * cyy - cxy * cxy
    disc = math.sqrt(max(0.0, tr * tr / 4 - det))
    l1, l2 = tr / 2 + disc, max(1e-6, tr / 2 - disc)
    th = 0.5 * math.atan2(2 * cxy, cxx - cyy)
    # borders as a 2-cell band (a line that crosses the pad may fade 1 cell before the edge)
    sides = int(m[:2].any()) + int(m[-2:].any()) + int(m[:, :2].any()) + int(m[:, -2:].any())
    # a sliver lying ALONG a border (its long axis parallel to it) = the pad's edge pressed, not the object
    along = ((max(float(m[0].mean()), float(m[-1].mean())) > 0.35 and abs(math.cos(th)) > 0.8)
             or (max(float(m[:, 0].mean()), float(m[:, -1].mean())) > 0.35 and abs(math.sin(th)) > 0.8))
    short = 4.0 * math.sqrt(l1) < 0.5 * min(rows, cols)  # a crossing line is long; a corner bit is not
    if sides == 1 or (sides >= 2 and (math.sqrt(l1 / l2) < 2.0 or short)) or along:
        return None                                      # cut off by one border (a corner / an end): not the axis
    return np.array([math.cos(th), math.sin(th)]), math.sqrt(l1 / l2)


def to_pad(g, h):
    """an image-frame depth grid -> the same map in the pad frame (columns = across u, row 0 = top / +v)"""
    g = np.asarray(g, np.float32)
    rows, cols = g.shape
    if h == (1.0, 0.0):
        return g
    M = M_of(h)
    Mi = np.linalg.inv(M)
    pr, pc = (cols, rows) if h[1] else (rows, cols)
    out = np.zeros((pr, pc), np.float32)
    yy, xx = np.mgrid[0:pr, 0:pc].astype(np.float64)
    q = np.stack([xx - (pc - 1) / 2.0, (pr - 1) / 2.0 - yy], -1)          # pad vector (x across, y up)
    p = q @ Mi.T                                                         # image vector
    c = np.round(p[..., 0] + (cols - 1) / 2.0).astype(int)
    r = np.round((rows - 1) / 2.0 - p[..., 1]).astype(int)
    ok = (c >= 0) & (c < cols) & (r >= 0) & (r < rows)
    out[ok] = g[r[ok], c[ok]]
    return out


def grad_dirs(g, cell_mm, rel=0.3):
    """image-frame depth gradients (gx, gy up; mm/mm) of the contact cells, weights"""
    g = np.asarray(g, np.float32)
    top = float(g.max()) if g.size else 0.0
    if top < 0.06:
        return None
    gx = np.gradient(g, cell_mm, axis=1)
    gy = -np.gradient(g, cell_mm, axis=0)
    m = g >= rel * top
    if int(m.sum()) < 6:
        return None
    return np.stack([gx[m], gy[m]], 1).astype(np.float64), (g[m] / top).astype(np.float64)


class CamOrientBayes:
    def __init__(self, path, log=print, prior=0.6, forget=0.995, sigma=0.03, lam=1.0, sure=0.85):
        self.path, self.log = path, log
        self.forget, self.sigma, self.lam, self.sure = forget, sigma, lam, sure
        # log-prior per camera: the default mounting is the most likely
        self.lp0 = np.log(np.array([prior] + [(1 - prior) / 3.0] * 3))
        self.lp = {}                                     # finger id -> log posterior (4)
        self.n = 0
        self.said = {}
        try:
            d = json.load(open(path))
            self.lp = {int(k): np.array(v, float) for k, v in d.get("logp", {}).items()}
            self.n = int(d.get("frames", 0))
            m = self.map()
            if m:
                self.log("[ORIENT] camera-on-pad orientation loaded: " + self.describe())
        except (OSError, ValueError, TypeError):
            pass

    def _post(self, fid):
        lp = self.lp.get(fid, self.lp0.copy())
        p = np.exp(lp - lp.max())
        return p / p.sum()

    def map(self):
        """{finger id: (s, o)} for every camera whose 90-deg question is decided (>= sure). The MIRROR is only
        observable with oblique line contacts; until it is decided it stays the default (s = +1)."""
        out = {}
        for fid in self.lp:
            p = self._post(fid)
            p90, pm = p[2] + p[3], p[1] + p[3]
            o = 90.0 if p90 >= self.sure else (0.0 if p90 <= 1.0 - self.sure else None)
            if o is None:
                continue
            out[fid] = (-1.0 if pm >= self.sure else 1.0, o)
        return out

    def describe(self):
        parts = []
        for fid in sorted(self.lp):
            p = self._post(fid)
            i = int(np.argmax(p))
            s, o = HYP[i]
            parts.append(f"ID{fid} {'mirror ' if s < 0 else ''}{'+90' if o else '0'} deg ({100 * p[i]:.0f} %)")
        return "  ".join(parts)

    def update(self, pads):
        """pads: [dict(id, grid (rows x cols mm), cell_mm, n, u, v (3-D unit vectors of the pad in the hand))]
        of the touching pads in this frame. Returns the per-camera posteriors."""
        ev = []
        for p in pads:
            pd = patch_dir(p["grid"])
            gd = grad_dirs(p["grid"], p["cell_mm"])
            if pd is None:
                continue                                 # no clean whole patch (a corner / an edge): no evidence
            ev.append((p, pd, gd))
        if len(ev) < 2 or not any(e[1] is not None and e[1][1] >= 1.6 for e in ev):
            return {}                                    # no elongated object seen by 2 pads: no information
        # per pad and hypothesis: its 3x3 constraint matrix
        mats = []
        for p, pd, gd in ev:
            n, u, v = (np.asarray(p[k], float) for k in ("n", "u", "v"))
            per = []
            for h in HYP:
                M = M_of(h)
                C = np.zeros((3, 3))
                if pd is not None and pd[1] >= 1.6:
                    dp = M @ pd[0]
                    d3 = dp[0] * u + dp[1] * v
                    mm = np.cross(d3, n)
                    C += (min(pd[1], 4.0) - 1.0) * np.outer(mm, mm)
                    # a WHOLE line contact: the object lies tangent to the pad -> its axis is in the pad plane
                    C += (min(pd[1], 4.0) - 1.0) * np.outer(n, n)
                if gd is not None:
                    G2, w = gd
                    Gp = G2 @ M.T                        # gradients in pad (u, v)
                    # object surface normal, outward (towards the pad): -n - gu * u - gv * v (normalised)
                    N3 = -n[None, :] - Gp[:, :1] * u[None, :] - Gp[:, 1:2] * v[None, :]
                    N3 /= np.linalg.norm(N3, axis=1, keepdims=True)
                    C += self.lam * (N3 * w[:, None]).T @ N3 / max(1e-9, float(w.sum()))
                per.append(C)
            mats.append((p["id"], per))
        # joint hypotheses: cost = the best axis's residual
        ids = [m[0] for m in mats]
        k = len(mats)
        costs = np.zeros([4] * k)
        for idx in np.ndindex(*([4] * k)):
            C = sum(mats[j][1][idx[j]] for j in range(k))
            costs[idx] = float(np.linalg.eigvalsh(C)[0])
        ll = -(costs - costs.min()) / (self.sigma ** 2)
        ll = np.maximum(ll, -50.0)
        # marginal evidence per camera (log-sum-exp over the others)
        for j, fid in enumerate(ids):
            other = tuple(a for a in range(k) if a != j)
            lm = np.log(np.exp(ll).sum(axis=other) + 1e-300) if other else ll
            lm = lm - lm.max()
            lp = self.lp.get(fid, self.lp0.copy())
            lp = self.forget * (lp - self.lp0) + self.lp0 + 0.2 * lm   # 0.2: frames are correlated
            self.lp[fid] = lp - lp.max()
        self.n += 1
        if self.n % 40 == 0:
            self.save()
        for fid in ids:
            m = self.map().get(fid)
            if m is not None and self.said.get(fid) != m:
                self.said[fid] = m
                self.log("[ORIENT] camera on pad (Bayesian, from the grasps): " + self.describe())
        return {fid: self._post(fid).round(3).tolist() for fid in ids}

    def save(self):
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            json.dump(dict(logp={str(k): v.tolist() for k, v in self.lp.items()}, frames=self.n,
                           hyp=[list(h) for h in HYP]), open(self.path, "w"), indent=1)
        except OSError:
            pass
