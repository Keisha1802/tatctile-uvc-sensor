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
    # the two ENDS of the patch along its long axis: does each run into the pad border?
    border = np.zeros_like(m)
    border[0], border[-1], border[:, 0], border[:, -1] = True, True, True, True
    proj = (X - mx) * math.cos(th) + (Y - my) * math.sin(th)
    tol = 1.5 * max(cell_w, cell_h)
    bm = border[ys, xs]
    end_lo = bool(bm[proj <= proj.min() + tol].any())
    end_hi = bool(bm[proj >= proj.max() - tol].any())
    crossing = end_lo and end_hi and L > 0.6 * min(rows * cell_h, cols * cell_w)   # a line across the pad
    # CUT = part of the imprint is beyond the border (a corner / a side), NOT a line that crosses the pad
    cut_any = bool(m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any()) and not crossing
    P = dict(len=L, wid=W, aspect=L / max(W, 1e-6), d=peak, area_frac=float(m.mean()),
             flat=float(g[m].mean()) / peak, touches=bool(on_border), cut=cut_any,
             ends_inside=int(not end_lo) + int(not end_hi), crossing=bool(crossing), theta=math.degrees(th), cx=mx, cy=my,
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


def patch_ll(P, R=None, pad_w=25.0, pad_h=32.0):
    """one pad's patch features -> {class: log-likelihood}.
    The decisive geometric facts, in order:
      ENDS      a cylinder's contact is a line that ends only where the cylinder ends: it runs into the pad
                border (or crosses the pad). A patch CLOSED at both ends inside the pad is curved along its
                length too -> a ball (also when shear / a tilted pad smears it into an oval).
      CURVATURE a straight ridge (k ~ 0) vs a dome (k ~ 1) - a ball's oval has k ~ 0.2-0.5, so k only
                separates a clear dome from a clear ridge; the ENDS decide the rest.
      PLATEAU   a flat face: little bend over a large part of the pad -> box.
    R (mm) is not needed (scale-free)."""
    if P is None:
        return None
    ll = {"sphere": 0.0, "cylinder": 0.0, "box": 0.0}
    la = math.log(max(P["aspect"], 1.0))
    closed = P.get("ends_inside", 0) >= 2 and not P.get("cut")
    open_line = P.get("crossing") or P.get("ends_inside", 2) <= 1
    long_ = P["len"] >= 0.8 * max(pad_w, pad_h)
    r = P["rho"] if P.get("ok_curv") else None
    # 1 ENDS / OUTLINE
    if closed and not long_:
        ll["cylinder"] += -3.0                           # a line cannot stop on both sides inside the pad
    elif open_line and la > math.log(1.8):
        ll["sphere"] += -1.5 * min(1.0, (la - math.log(1.8)) / 0.5)   # an open strip: not a spot
    ll["sphere"] += -0.5 * (max(0.0, la - math.log(1.3)) / 0.6) ** 2   # ovals allowed (shear, tilt)
    ll["cylinder"] += -0.5 * (max(0.0, math.log(2.2) - la) / 0.35) ** 2 if not open_line else 0.0
    # 2 CURVATURE RATIO
    if r is not None:
        ll["sphere"] += -0.5 * (max(0.0, 0.6 - r) / 0.35) ** 2 if closed else -0.5 * ((r - 1.0) / 0.35) ** 2
        ll["cylinder"] += -0.5 * (r / 0.3) ** 2
    # 3 PLATEAU (box face)
    bend = P.get("bend")
    if bend is None:
        bend = 0.0 if P["flat"] > 0.75 else 0.6
    ll["box"] += -0.5 * (max(0.0, bend - 0.2) / 0.12) ** 2 - 0.5 * (max(0.0, 0.30 - P["area_frac"]) / 0.1) ** 2
    curved = max(0.0, 0.3 - bend)
    ll["sphere"] += -0.5 * (curved / 0.12) ** 2
    ll["cylinder"] += -0.5 * (curved / 0.12) ** 2
    return ll
