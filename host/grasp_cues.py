"""GRASP CUES: the object's shape guessed from HOW the grasp went, not only from the gel picture.
Like picking up a pen with closed eyes: where each finger stopped, how the contact grew while the PID pressed,
and where on each pad the contact sits while the pads move. Every cue gives a log-likelihood per class
(cylinder / sphere / box); object_shape.ObjectShape adds them to its class posterior.

  A  CONTACT GROWTH (contact mechanics, per finger, while the PID presses deeper):
       log(area) vs log(depth) slope k
         point contact (sphere, Hertz):      a^2 ~ R d          -> area ~ d^1    k ~ 1.0
         line contact (cylinder side):       width ~ sqrt(R d)  -> area ~ d^0.5  k ~ 0.5
         flat face (box):                    the face is in contact at once      k ~ 0.2
  B  CONTACT vs PAD MOTION (the DG6 pad moves up / down on its arc while it closes):
       the contact's height in the hand vs the pad's own height, relative to the other fingers (the object
       follows the fingers' mean): slope b
         line / face (cylinder, box): the contact stays at the same place ON the pad  -> b ~ 1
         point (sphere): the contact stays at the same place ON THE OBJECT           -> b ~ 0
       (|b - 1| is used: an upside-down camera turns the sphere's 0 into 2, the cylinder stays 1)
  C  GRIP TYPE prior: circular -> round objects, parallel / 2-finger / push -> flat faces more likely
  D  CLOSURE SPREAD: fingers all stopped at (nearly) the same closure % -> centred round object; a box held in
       the circular grip stops the fingers unevenly (faces at different distances)

Only fingers on the object with their gel (not off-pad) count. Each cue needs enough range (depth x2, pad
motion >= 1.5 mm, ...) or it stays silent."""
import math

import numpy as np

CLASSES = ("cylinder", "sphere", "box")
GRIP_PRIOR = {                                           # P(class | grip type), mild
    "normal": dict(cylinder=0.4, sphere=0.4, box=0.2),
    "parallel": dict(cylinder=0.35, sphere=0.15, box=0.5),
    "2f_parallel": dict(cylinder=0.35, sphere=0.15, box=0.5),
    "push": dict(cylinder=0.25, sphere=0.25, box=0.5),
}


def _gauss_ll(x, mu, sd):
    return -0.5 * ((x - mu) / sd) ** 2


def _slope_se(x, y):
    """least-squares slope and its standard error"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    xm, ym = x.mean(), y.mean()
    sxx = float(((x - xm) ** 2).sum())
    if sxx < 1e-12 or len(x) < 4:
        return None, 1e9
    b = float(((x - xm) * (y - ym)).sum()) / sxx
    res = y - (ym + b * (x - xm))
    return b, math.sqrt(float((res ** 2).sum()) / (len(x) - 2) / sxx)


def _slope(x, y):
    """least-squares slope, R^2"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    xm, ym = x.mean(), y.mean()
    sxx = float(((x - xm) ** 2).sum())
    if sxx < 1e-12:
        return None, 0.0
    b = float(((x - xm) * (y - ym)).sum()) / sxx
    res = y - (ym + b * (x - xm))
    syy = float(((y - ym) ** 2).sum())
    return b, (1.0 - float((res ** 2).sum()) / syy) if syy > 1e-12 else 0.0


class GraspCues:
    def __init__(self):
        self.reset()

    def reset(self):
        self.S = {}                                      # finger id -> list of samples
        self.grip = "normal"
        self.last = {}

    def add(self, now, pads, G, grip=None):
        """pads: object_shape pads (id, servo, th, rot, cx_mm, cy_mm, depth, area, load)"""
        if grip:
            self.grip = grip
        if not pads:
            return
        rows = []
        for p in pads:
            try:
                c0, fa, n, u = (np.asarray(a, float) for a in G.pad(p["id"], p["servo"], p["th"], p["rot"]))
            except (KeyError, TypeError, ValueError):
                continue
            zc = float((c0 + p["cy_mm"] * fa + p["cx_mm"] * u)[2])
            rows.append((p["id"], float(c0[2]), zc, float(p.get("depth") or 0.0), float(p.get("area") or 0.0),
                         float(p.get("closed") or 0.0)))
        if not rows:
            return
        zm = float(np.mean([r[1] for r in rows]))        # the object follows the fingers' mean height
        for fid, zp, zc, d, ar, fl in rows:
            L = self.S.setdefault(fid, [])
            L.append((now, zp - zm, zc - zm, d, ar, fl))
            if len(L) > 600:
                del L[:100]

    def evidence(self):
        """-> (ll {class: log-likelihood}, info {cue: text})"""
        ll = {c: 0.0 for c in CLASSES}
        info = {}
        # A: contact growth
        ks = []
        for fid, L in self.S.items():
            pts = [(d, a) for _, _, _, d, a, _ in L if d >= 0.05 and a >= 0.002]
            if len(pts) < 8:
                continue
            d_, a_ = np.array(pts).T
            if d_.max() / d_.min() < 2.0:
                continue
            k, r2 = _slope(np.log(d_), np.log(a_))
            if k is None or r2 < 0.3:
                continue
            ks.append(k)
            w = min(1.0, r2)
            ll["sphere"] += w * _gauss_ll(k, 1.0, 0.25)
            ll["cylinder"] += w * _gauss_ll(k, 0.5, 0.25)
            ll["box"] += w * _gauss_ll(k, 0.2, 0.25)
        if ks:
            info["growth"] = "k " + " ".join(f"{k:.2f}" for k in ks) + " (pt 1 / line .5 / face .2)"
        # B: contact vs pad motion
        bs = []
        for fid, L in self.S.items():
            if len(L) < 8:
                continue
            r = np.array([x[1] for x in L])
            q = np.array([x[2] for x in L])
            if r.max() - r.min() < 1.5:
                continue
            b, se = _slope_se(r, q)                      # (a slope of 0 has no R^2: use its standard error)
            if b is None or se > 0.3:
                continue
            dv = abs(b - 1.0)
            bs.append(b)
            w = float(np.clip(1.0 - se / 0.3, 0.2, 1.0))
            ll["sphere"] += w * _gauss_ll(dv, 1.0, 0.3)
            ll["cylinder"] += w * _gauss_ll(dv, 0.0, 0.3)
            ll["box"] += w * _gauss_ll(dv, 0.0, 0.3)
        if bs:
            info["slide"] = "b " + " ".join(f"{b:.2f}" for b in bs) + " (on pad 1 / on object 0)"
        # D: closure spread (circular grip only)
        if self.grip == "normal" and len(self.S) >= 3:
            fl = [100.0 * L[-1][5] for L in self.S.values() if L]       # closure % (open 0 .. closed 100)
            sp = float(np.max(fl) - np.min(fl))
            d_ = 0.5 * (_gauss_ll(sp, 15.0, 8.0) - _gauss_ll(sp, 3.0, 8.0))
            ll["box"] += d_
            info["closure"] = f"spread {sp:.0f} %"
        # C: grip prior
        pr = GRIP_PRIOR.get(self.grip, GRIP_PRIOR["normal"])
        for c in CLASSES:
            ll[c] += 0.5 * math.log(pr[c])
        info["grip"] = self.grip
        m = max(ll.values())
        ll = {c: v - m for c, v in ll.items()}
        self.last = dict(ll=ll, info=info)
        return ll, info
