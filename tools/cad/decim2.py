import pickle, numpy as np, fast_simplification as FS, os
G = pickle.load(open("groups.pkl", "rb"))
def weld(P, tol=0.05):
    V = P.reshape(-1, 3)
    q = np.round(V / tol).astype(np.int64)
    key, idx, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    T = inv.reshape(-1, 3)
    ok = (T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 0] != T[:, 2])
    return V[idx].astype(np.float32), T[ok].astype(np.int32)
target = dict(palm=1600, base=700, tip=700, crank=260, proximal=420, adaptive=160, rocker=110, parallel=160, driver=110)
out = {}; tot = 0
for g, P in G.items():
    V, T = weld(P)
    red = max(0.0, 1.0 - target[g] / len(T))
    if red > 0:
        V2, T2 = FS.simplify(V, T, target_reduction=red, agg=7)
    else:
        V2, T2 = V, T
    out[g] = (V2.astype(np.float32), T2.astype(np.int32)); tot += len(T2) * (1 if g == "palm" else 3)
    print(g, len(T), "->", len(T2))
print("per frame", tot)
np.savez_compressed(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", "..", "host", "dg6_mesh.npz"), **{f"{g}_v": v for g, (v, t) in out.items()}, **{f"{g}_t": t for g, (v, t) in out.items()})
print(os.path.getsize(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", "..", "host", "dg6_mesh.npz")))
