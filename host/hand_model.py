"""THE REAL HAND (DG6 V6, from the STEP file DG6_V6.step): finger linkage kinematics for the twin and the
object-shape estimate.

Measured from the CAD assembly (finger 1, in its own frame: x across the finger, y radially OUT from the hand
axis, z up, mm; the hand axis is x = y = 0; fingers 2 / 3 are the same finger turned +120 / +240 deg):

  rotation joint (ID4-6): bearing 6705, vertical axis at (x 0, y 35)
  flexion servo ST3025 -> crank S -> C (18.75)   S  = (y 35.00,  z  94.80)   servo shaft (horn)
                                                C  = (y 51.75,  z  86.37)
  driver link          C -> P5 (20.0)           P5 = (y 50.43,  z 106.32)
  rocker               B1 -> P5 (18.0), -> P3   B1 = (y 33.00,  z 110.80)   main base pivot
                       (25.5, same line)        P3 = (y 57.70,  z 104.46)
  adaptive link        P3 -> P1 (43.0)          P1 = (y 91.03,  z 131.63)   on the fingertip
  proximal link        B1 -> D1 (55.0)          D1 = (y 81.96,  z 135.86)   on the fingertip
  anchor (fixed)       B1 -> P4 (18.0)          P4 = (y 49.31,  z 103.19)
  parallel link        P4 -> P2 (55.0)          P2 = (y 98.28,  z 128.25)   on the fingertip
  -> B1 D1 P2 P4 is a PARALLELOGRAM: the fingertip only TRANSLATES (it keeps its orientation, pad vertical,
     facing the hand axis), along a circle of 55 mm around B1. The servo drives the crank; the crank / driver /
     rocker four-bar sets the rocker, the rocker + adaptive link set the proximal angle.
  fingertip: gel pad face at y 71.26 (facing -y = the hand axis), 25 x 32 mm (x +-12.5, z 141.9 .. 173.9),
     camera behind it; fingertip block y 75.3 .. 101.8, z 124.8 .. 173.9

Servo -> crank: crank = crank_CAD + (servo_CAD - servo) (closing = servo angle decreasing). servo_CAD = the
servo reading when the finger stands as in the CAD file (default: the taught OPEN pose of the circular grip;
--cad-servo=ID1,ID2,ID3 to set it). In the CAD pose the pad is 71.3 mm from the hand axis; closing ~50 deg
brings it to the axis.
"""
import math

import numpy as np

S0 = np.array([35.00, 94.80])
C0 = np.array([51.75, 86.37])
P5_0 = np.array([50.43, 106.32])
B1 = np.array([33.00, 110.80])
P3_0 = np.array([57.70, 104.46])
P1_0 = np.array([91.03, 131.63])
D1_0 = np.array([81.96, 135.86])
P4 = np.array([49.31, 103.19])
P2_0 = np.array([98.28, 128.25])
ROT_AXIS_Y = 35.0
PAD_Y, PAD_Z, PAD_W, PAD_H = 71.26, 157.9, 25.0, 32.0
TIP_BOX = (-12.5, 12.5, 75.26, 101.78, 124.75, 173.92)      # fingertip block in the CAD pose
BASE_BOX = (-28.5, 28.5, 6.5, 63.5, 59.3, 116.8)            # finger base (with its flexion servo)
PALM_Z = 59.3                                                # top of the palm = bottom of the finger bases
L_CR = float(np.linalg.norm(C0 - S0))
L_DR = float(np.linalg.norm(P5_0 - C0))
L_R5 = float(np.linalg.norm(P5_0 - B1))
L_R3 = float(np.linalg.norm(P3_0 - B1))
L_PX = float(np.linalg.norm(D1_0 - B1))
L_AD = float(np.linalg.norm(P1_0 - P3_0))
O_P1 = P1_0 - D1_0                                           # fingertip points relative to D1 (pure translation)
O_P2 = P2_0 - D1_0
TH_C0 = math.atan2(C0[1] - S0[1], C0[0] - S0[0])


def _circ(c0, r0, c1, r1, ref):
    """intersection of two circles nearest to ref (2-D), or None"""
    d = float(np.linalg.norm(c1 - c0))
    if d < 1e-9 or d > r0 + r1 or d < abs(r0 - r1):
        return None
    a = (r0 * r0 - r1 * r1 + d * d) / (2 * d)
    h = math.sqrt(max(0.0, r0 * r0 - a * a))
    m = c0 + a * (c1 - c0) / d
    p = np.array([-(c1 - c0)[1], (c1 - c0)[0]]) / d
    q1, q2 = m + h * p, m - h * p
    return q1 if np.linalg.norm(q1 - ref) <= np.linalg.norm(q2 - ref) else q2


def finger2d(dcrank_deg):
    """crank turned dcrank_deg from the CAD pose (+ = closing) -> dict of the 2-D (y, z) joint points, or None
    past the linkage's reach. Solved stepwise from the CAD pose so the branch stays continuous."""
    n = max(1, int(abs(dcrank_deg) / 4.0) + 1)
    p5, d1 = P5_0.copy(), D1_0.copy()
    for i in range(1, n + 1):
        th = TH_C0 + math.radians(dcrank_deg * i / n)
        C = S0 + L_CR * np.array([math.cos(th), math.sin(th)])
        q = _circ(B1, L_R5, C, L_DR, p5)
        if q is None:
            return None
        p5 = q
        ang = math.atan2(p5[1] - B1[1], p5[0] - B1[0])
        p3 = B1 + L_R3 * np.array([math.cos(ang), math.sin(ang)])
        q = _circ(B1, L_PX, p3 - O_P1, L_AD, d1)
        if q is None:
            return None
        d1 = q
    return dict(S=S0, C=C, P5=p5, B1=B1, P3=p3, D1=d1, P1=d1 + O_P1, P2=d1 + O_P2, P4=P4, shift=d1 - D1_0)


class HandModel:
    def __init__(self):
        self.cad_servo = {}                                  # finger id -> servo reading at the CAD pose
        self.cache = {}

    @staticmethod
    def crank_meet(n_fingers=3):
        """crank angle (from the CAD pose) at which n pads, evenly around the axis, touch each other"""
        r_meet = (PAD_W / 2.0) / math.tan(math.pi / n_fingers)
        lo, hi = 0.0, 60.0
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            f = finger2d(mid)
            if f is None or (PAD_Y + f["shift"][0]) < r_meet:
                hi = mid
            else:
                lo = mid
        return lo

    def dcrank(self, fid, servo_deg):
        return float(self.cad_servo.get(fid, 0.0)) - float(servo_deg)

    def finger(self, fid, servo_deg, th_deg, rot_deg=0.0):
        """3-D points of finger fid (hand frame, mm): joints, pad (centre on the gel surface, n = inward normal,
        u = across, v = up along the pad), tip / base boxes as 8 corners. th_deg = its place around the palm
        (90 = finger 1 of the CAD), rot_deg = its rotation joint (+ = counter-clockwise from above)."""
        dc = round(self.dcrank(fid, servo_deg), 1)
        f2 = self.cache.get(dc)
        if f2 is None:
            f2 = finger2d(dc)
            if f2 is None:                                   # past the reach: clamp to the last valid pose
                lo, hi = 0.0, dc
                for _ in range(20):
                    mid = 0.5 * (lo + hi)
                    if finger2d(mid) is None:
                        hi = mid
                    else:
                        lo = mid
                f2 = finger2d(lo)
            if len(self.cache) > 4000:
                self.cache.clear()
            self.cache[dc] = f2
        # finger frame -> hand frame: turn about the rotation axis (0, 35), then place it at th around the palm
        r = math.radians(rot_deg or 0.0)
        a = math.radians(th_deg - 90.0)

        def W(x, y, z):
            px, py = x, y - ROT_AXIS_Y
            px, py = px * math.cos(r) - py * math.sin(r), px * math.sin(r) + py * math.cos(r)
            py += ROT_AXIS_Y
            return np.array([px * math.cos(a) - py * math.sin(a), px * math.sin(a) + py * math.cos(a), z])

        def Wv(x, y, z):
            return W(x, y, z) - W(0.0, 0.0, 0.0)

        pts = {k: W(0.0, v[0], v[1]) for k, v in f2.items() if k != "shift"}
        sh = f2["shift"]
        pad_c = W(0.0, PAD_Y + sh[0], PAD_Z + sh[1])
        n = Wv(0.0, -1.0, 0.0)
        u = Wv(1.0, 0.0, 0.0)
        v = Wv(0.0, 0.0, 1.0)
        x0, x1, y0, y1, z0, z1 = TIP_BOX
        tip = np.array([W(x, y + sh[0], z + sh[1]) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)])
        x0, x1, y0, y1, z0, z1 = BASE_BOX
        base = np.array([W(x, y, z) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)])
        return dict(pts=pts, pad=(pad_c, n, u, v), tip=tip, base=base, dcrank=dc, shift=sh)


if __name__ == "__main__":
    M = HandModel()
    for dc in (-20, 0, 20, 40, 50, 60):
        f = M.finger(1, -dc, 90.0)
        c = f["pad"][0]
        print(f"crank {dc:+4d} deg: pad centre {c.round(1)}  (from the axis {math.hypot(c[0], c[1]):5.1f} mm)")


# ---- the CAD MESH (dg6_mesh.npz, from DG6_V6.step: finger 1 per link + the palm, decimated) ----------------
MESH_FILE = __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "dg6_mesh.npz")
GROUP_COL = dict(palm=(78, 74, 70), base=(96, 92, 88), crank=(150, 150, 150), driver=(170, 170, 170),
                 rocker=(120, 120, 120), adaptive=(130, 130, 130), parallel=(200, 200, 200), proximal=None, tip=None)
_MESH = [None]


def load_mesh():
    """{group: (vertices n x 3 float32 in the finger-1 / hand frame, triangles m x 3)} or {} (no file)"""
    if _MESH[0] is None:
        try:
            z = np.load(MESH_FILE)
            _MESH[0] = {k[:-2]: (z[k], z[k[:-2] + "_t"]) for k in z.files if k.endswith("_v")}
        except (OSError, ValueError):
            _MESH[0] = {}
    return _MESH[0]


def _rig(a0, b0, a, b):
    """2-D rigid map (y, z) taking segment a0-b0 onto a-b: (R 2x2, t) with p' = R p + t"""
    t0 = math.atan2(b0[1] - a0[1], b0[0] - a0[0])
    t1 = math.atan2(b[1] - a[1], b[0] - a[0])
    c, s_ = math.cos(t1 - t0), math.sin(t1 - t0)
    R = np.array([[c, -s_], [s_, c]])
    return R, np.asarray(a, float) - R @ np.asarray(a0, float)


def finger_mesh(dcrank_deg, th_deg, rot_deg=0.0):
    """every link of one finger posed by the linkage: [(group, triangles k x 3 x 3 in the hand frame)]"""
    M = load_mesh()
    f2 = finger2d(dcrank_deg)
    if not M or f2 is None:
        return []
    I = (np.eye(2), np.zeros(2))
    tf = dict(base=I, palm=None,
              crank=_rig(S0, C0, S0, f2["C"]), driver=_rig(C0, P5_0, f2["C"], f2["P5"]),
              rocker=_rig(B1, P5_0, B1, f2["P5"]), adaptive=_rig(P3_0, P1_0, f2["P3"], f2["P1"]),
              proximal=_rig(B1, D1_0, B1, f2["D1"]), parallel=_rig(P4, P2_0, P4, f2["P2"]),
              tip=(np.eye(2), f2["shift"]))
    r = math.radians(rot_deg or 0.0)
    a = math.radians(th_deg - 90.0)
    out = []
    for g, (V, T) in M.items():
        if g == "palm":
            continue
        R2, t2 = tf.get(g, I)
        W = V.astype(np.float64).copy()
        W[:, 1:3] = W[:, 1:3] @ R2.T + t2
        x, y = W[:, 0], W[:, 1] - ROT_AXIS_Y                      # rotation joint about (0, 35)
        x, y = x * math.cos(r) - y * math.sin(r), x * math.sin(r) + y * math.cos(r)
        y = y + ROT_AXIS_Y
        W[:, 0], W[:, 1] = x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a)
        out.append((g, W[T]))
    return out


def palm_mesh():
    M = load_mesh()
    if "palm" not in M:
        return None
    V, T = M["palm"]
    return V.astype(np.float64)[T]
