import pickle, numpy as np, math, sys
sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", "..", "host"))
import hand_model as H
D = pickle.load(open("mesh.pkl", "rb"))
tags = np.load("nodes_tags.npy"); xyz = np.load("nodes_xyz.npy")
idx = {int(t): i for i, t in enumerate(tags)}
J = dict(S=H.S0, C=H.C0, P5=H.P5_0, B1=H.B1, P3=H.P3_0, P1=H.P1_0, D1=H.D1_0, P4=H.P4, P2=H.P2_0)
def near_joint(c):
    best = min(J.items(), key=lambda kv: math.hypot(c[1] - kv[1][0], c[2] - kv[1][1]))
    return best[0] if math.hypot(c[1] - best[1][0], c[2] - best[1][1]) < 4.0 else None
JG = dict(S="crank", C="crank", P5="rocker", P3="rocker", B1="base", D1="proximal", P1="tip", P2="tip", P4="base")
NAMEG = [("LINK_PROXIMAL", "proximal"), ("LINK_ADAPTIVE", "adaptive"), ("LINK_ROCKER", "rocker"), ("LINK_PARALLEL", "parallel"),
         ("LINK_ANCHOR", "base"), ("LINK_DRIVER", "driver"), ("LINK_SERVO", "crank"), ("BASE_FINGER", "base")]
groups = {}
for t, tri in D["tris"].items():
    m = D["meta"][t]; n = m["name"]; bb = m["bb"]
    c = np.array([(bb[0] + bb[3]) / 2, (bb[1] + bb[4]) / 2, (bb[2] + bb[5]) / 2])
    ang = math.degrees(math.atan2(c[1], c[0])); r = math.hypot(c[0], c[1])
    finger = None
    for k, th in ((1, 90), (2, 210), (3, 330)):
        if f"FINGER:{k}/" in n:
            finger = k
    if finger is None and c[2] >= 55 and r > 12:
        finger = min(((1, 90), (2, 210), (3, 330)), key=lambda kt: abs((ang - kt[1] + 180) % 360 - 180))[0]
    if finger is None or c[2] < 55:
        if finger in (2, 3) and c[2] >= 55:
            continue
        # palm part: kept in the hand frame (fingers 2/3 parts below the palm top too)
        g = "palm"
        if math.dist(bb[:3], bb[3:]) < 18.0:
            continue                                   # small palm parts (electronics, screws): not drawn
    else:
        if finger != 1:
            continue                                   # fingers 2 / 3 = copies of finger 1
        g = None
        for key, gg in NAMEG:
            if key in n:
                g = gg
        if g is None:
            j = near_joint(c)
            if j and (bb[3] - bb[0]) > (bb[4] - bb[1]) * 0.8 and max(bb[4]-bb[1], bb[5]-bb[2]) < 16:
                g = JG[j]                               # pins / clips / spacers / bushings: the joint's link
            elif c[2] > 120 and c[1] > 68:
                g = "tip"
            elif math.hypot(c[1] - H.S0[0], c[2] - H.S0[1]) < 10.5 and c[0] > 18:
                g = "crank"                             # servo horn
            else:
                g = "base"
    groups.setdefault(g, []).append(tri)
out = {}
for g, tl in groups.items():
    T = np.vstack(tl)
    P = xyz[np.vectorize(idx.get)(T)]               # (n,3,3)
    out[g] = P
    print(g, len(P))
pickle.dump(out, open("groups.pkl", "wb"))
