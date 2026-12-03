"""CONTACT MODEL: cylinder vs sphere vs box from PHYSICAL inputs, per pad:

  R  object radius      from the finger joint encoders + the CAD linkage (where the pads stopped)
  d  indentation (mm)   the gel's peak depth
  patch length / width  the gel contact patch (second moments of the depth map, mm)

A rigid object pressed d into the flat gel makes a contact patch whose WIDTH follows from R and d (contact
mechanics: a sphere makes a disc of radius a ~ sqrt(c R d), a cylinder a strip of half-width b ~ sqrt(c R d),
c ~ 1 (elastic, Hertz; also what the 30 %-of-peak patch outline measures) .. 2 (geometric overlap)). What differs is the LENGTH:
  sphere    length ~ width ~ w(R, d)                         (a round spot)
  cylinder  length = the part of the cylinder on the pad      (a strip, >> w, up to the pad size)
  box face  length AND width >> w                             (the face covers >= ~60 % of the pad)
So the patch is compared with the spot a sphere of the MEASURED radius would make at the MEASURED depth -
not with a fixed elongation threshold. A patch cut by the pad border is a lower bound of its true size
(it can only make it look smaller), it is not thrown away.

Log-likelihoods per class (log-normal errors, sd ~0.35 = +-40 %), summed over the pads; the caller fuses them
over time (Bayes). Returns the features too, for the log."""
import math

import numpy as np

BLUR_MM = 1.5          # the depth map is blurred (Gaussian density + guided filter): a point grows ~this much


def patch_size(g, cell_w, cell_h, rel=0.3, d_min=0.03):
    """depth map (rows x cols, mm) -> dict(len, wid (mm, full extents), d (peak mm), area_mm2, theta,
    touches (pad border touched along the long axis)) or None"""
    g = np.asarray(g, np.float32)
    if g.size == 0:
        return None
    peak = float(g.max())
    if peak < 0.05:
        return None
    m = g >= max(rel * peak, d_min)
    if int(m.sum()) < 3:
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
    # full extent of a uniform strip = sqrt(12) x its std; of a disc 4 x std: use 3.6
    L, W = 3.6 * math.sqrt(l1), 3.6 * math.sqrt(l2)
    # the long axis runs into the pad border? (then L is only a lower bound)
    on_border = (m[0].any() or m[-1].any()) if abs(math.sin(th)) > 0.7 else (m[:, 0].any() or m[:, -1].any())
    return dict(len=L, wid=W, d=peak, area=float(m.sum()) * cell_w * cell_h, theta=math.degrees(th),
                touches=bool(on_border), cx=mx, cy=my)


def spot_width(R, d, c=1.0):
    """diameter of the contact a sphere of radius R makes at indentation d (+ the map's blur)"""
    return 2.0 * math.sqrt(max(1e-6, c * R * d)) + BLUR_MM


def patch_ll(P, R, pad_w, pad_h, sd=0.35):
    """one pad's patch (patch_size) + object radius R (mm) -> {class: log-likelihood}"""
    if P is None or R is None or R <= 1.0:
        return None
    w0 = spot_width(R, P["d"])
    L, W = max(P["len"], 0.5), max(P["wid"], 0.5)
    pad_max = math.hypot(pad_w, pad_h) if P["touches"] else max(pad_w, pad_h)
    rl = math.log(L / w0)                               # how much LONGER than a sphere's spot
    rw = math.log(W / w0)                               # how much WIDER than a sphere's spot
    ll = {}
    # sphere: a round spot of the predicted size
    ll["sphere"] = -0.5 * (rl / sd) ** 2 - 0.5 * (rw / sd) ** 2
    # cylinder: the width of the spot, a length between ~2.5 x the spot and the pad (a cut strip: at least)
    lo = math.log(2.5)
    hi = math.log(max(2.6, pad_max / w0))
    dl = 0.0 if lo <= rl <= hi else (lo - rl if rl < lo else rl - hi)
    if P["touches"] and rl > lo:
        dl = 0.0                                         # running off the pad: longer than seen, fine
    ll["cylinder"] = -0.5 * (dl / sd) ** 2 - 0.5 * (rw / sd) ** 2
    # box face: wide in BOTH directions, in absolute size (>= ~60 % of the pad), whatever R says
    big = max(1.0, 0.6 * min(pad_w, pad_h))
    dw = max(0.0, math.log(big / W))
    dlb = max(0.0, math.log(big / L))
    ll["box"] = -0.5 * (dw / sd) ** 2 - 0.5 * (dlb / sd) ** 2
    return ll
