"""SlipNet (the trained slip classifier: static / incipient / gross) for the ChromaSense sensor program.

Same input as in deltact_fast_v2.py (where it was trained and deployed on the Pi 5 / Hailo-8L):
  DIS flow vs the reference, on the 240 x 320 (W x H) working grid, 8x8-pooled -> 30 x 40 x 2,
  the last T = 8 pooled frames taken at the TRAINING frame rate (25 fps unless slip_classes.json says
  otherwise), concatenated on the channel axis -> 16 x 40 x 30 -> logits (3) -> softmax.
  Class as in deltact: p(any slip) = 1 - p(static) < 0.5 -> static, else the larger of incipient / gross.

The model file is NOT in this repository (it is yours): --slipnet=PATH/slip.onnx.
Runs with onnxruntime if installed, otherwise in NumPy from the ONNX weights (needs the 'onnx' package
once: `python3 slipnet.py convert slip.onnx` writes slip.npz next to it, then neither package is needed).

    python3 slipnet.py check slip.onnx      # NumPy vs onnxruntime on random input + timing
    python3 slipnet.py convert slip.onnx    # -> slip.npz (weights only, for NumPy inference)
"""
import json
import os
import sys
import time

import numpy as np

POOL, WORK_W, WORK_H = 8, 240, 320
CLASSES = ("static", "incipient", "gross")


def pool_flow(flow, k=POOL):
    h, w = flow.shape[:2]
    return flow[:h - h % k, :w - w % k].reshape(h // k, k, w // k, k, 2).mean((1, 3)).astype(np.float32)


def _onnx_weights(path):
    import onnx
    from onnx import numpy_helper
    m = onnx.load(path)
    W = {t.name: numpy_helper.to_array(t).astype(np.float32) for t in m.graph.initializer}
    layers = []
    for n in m.graph.node:
        at = {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}
        if n.op_type == "Conv":
            layers.append(("conv", W[n.input[1]], W[n.input[2]] if len(n.input) > 2 else None,
                           int(at.get("strides", [1, 1])[0]), int(at.get("pads", [0, 0, 0, 0])[0])))
        elif n.op_type == "Relu":
            layers.append(("relu",))
        elif n.op_type == "GlobalAveragePool":
            layers.append(("gap",))
        else:
            raise ValueError(f"SlipNet NumPy: unsupported layer {n.op_type}")
    return layers


def _save_npz(layers, path):
    d, kinds = {}, []
    for i, L in enumerate(layers):
        kinds.append(L[0])
        if L[0] == "conv":
            d[f"w{i}"], d[f"s{i}"], d[f"p{i}"] = L[1], np.array(L[3]), np.array(L[4])
            if L[2] is not None:
                d[f"b{i}"] = L[2]
    d["kinds"] = np.array(kinds)
    np.savez(path, **d)


def _load_npz(path):
    z = np.load(path)
    out = []
    for i, k in enumerate(z["kinds"]):
        k = str(k)
        if k == "conv":
            out.append(("conv", z[f"w{i}"], z[f"b{i}"] if f"b{i}" in z else None, int(z[f"s{i}"]), int(z[f"p{i}"])))
        else:
            out.append((k,))
    return out


def _conv(x, w, b, s, p):
    """x: C x H x W, w: O x C x k x k -> O x H' x W' (im2col + one matmul)"""
    C, H, W_ = x.shape
    O, _, k, _ = w.shape
    if p:
        x = np.pad(x, ((0, 0), (p, p), (p, p)))
    Ho, Wo = (H + 2 * p - k) // s + 1, (W_ + 2 * p - k) // s + 1
    cols = np.empty((C, k, k, Ho, Wo), np.float32)
    for i in range(k):
        for j in range(k):
            cols[:, i, j] = x[:, i:i + s * Ho:s, j:j + s * Wo:s]
    y = w.reshape(O, -1) @ cols.reshape(C * k * k, -1)
    if b is not None:
        y += b[:, None]
    return y.reshape(O, Ho, Wo)


class _NumpyNet:
    def __init__(self, layers):
        self.layers = layers
        c0 = next(L for L in layers if L[0] == "conv")
        self.C = c0[1].shape[1]

    def __call__(self, x):                       # x: C x H x W
        for L in self.layers:
            if L[0] == "conv":
                x = _conv(x, *L[1:])
            elif L[0] == "relu":
                x = np.maximum(x, 0)
            elif L[0] == "gap":
                x = x.mean((1, 2), keepdims=True)
        return x.ravel()


class SlipNet:
    """push(flow, t) every processed frame; returns the class probabilities when a new window was run"""

    def __init__(self, path, fps=None, thr=0.5):
        self.path, self.thr = path, thr
        self.backend, self.run = None, None
        npz = os.path.splitext(path)[0] + ".npz"
        try:
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.intra_op_num_threads, so.inter_op_num_threads = 1, 1      # tiny model: one thread, and NO
            so.add_session_config_entry("session.intra_op.allow_spinning", "0")   # busy-waiting pool
            so.add_session_config_entry("session.inter_op.allow_spinning", "0")   # (it stole CPU)
            sess = ort.InferenceSession(path, sess_options=so, providers=["CPUExecutionProvider"])
            inp = sess.get_inputs()[0]
            self.C, self.H, self.W = int(inp.shape[1]), int(inp.shape[2]), int(inp.shape[3])
            self.run = lambda x: sess.run(None, {inp.name: x[None].astype(np.float32)})[0].ravel()
            self.backend = "onnxruntime"
        except Exception:                                   # noqa: BLE001 - no onnxruntime: NumPy
            if path.endswith(".npz"):
                layers = _load_npz(path)
            elif os.path.exists(npz):
                layers = _load_npz(npz)
            else:
                layers = _onnx_weights(path)                # needs the 'onnx' package
            net = _NumpyNet(layers)
            self.C, self.H, self.W = net.C, WORK_H // POOL, WORK_W // POOL
            self.run = net
            self.backend = "numpy"
        self.T = self.C // 2
        cj = os.path.join(os.path.dirname(os.path.abspath(path)), "slip_classes.json")
        try:
            self.fps = float(fps or json.load(open(cj)).get("fps", 25.0))
        except Exception:                                   # noqa: BLE001
            self.fps = float(fps or 25.0)
        self.hist, self.due, self.t_prev = [], 0.0, -1.0
        self.P, self.cls, self.ms, self.n = None, "static", 0.0, 0
        print(f"[SLIPNET] {os.path.basename(path)} ({self.backend}): input {self.C}x{self.H}x{self.W} "
              f"= {self.T} frames of 8x8-pooled flow at {self.fps:.0f} fps", flush=True)

    def reset(self):
        self.hist, self.due = [], 0.0

    def push(self, flow, t):
        # feed at the TRAINING frame rate (phase accumulator, as deltact): faster cameras would show less
        # motion per frame and the model would under-call slip
        dt = t - self.t_prev if self.t_prev > 0 else 0.0
        self.t_prev = t
        if t < self.due - 0.5 * dt:
            return None
        self.due = max(self.due + 1.0 / self.fps, t + 0.5 / self.fps)
        h, w = flow.shape[:2]
        if (w, h) != (WORK_W, WORK_H):                     # to the training grid (px of a 240-wide grid)
            import cv2
            flow = cv2.resize(flow, (WORK_W, WORK_H), interpolation=cv2.INTER_AREA) * (WORK_W / float(w))
        q = pool_flow(flow)                                 # 40 x 30 x 2
        if q.shape[:2] != (self.H, self.W):
            import cv2
            q = cv2.resize(q, (self.W, self.H), interpolation=cv2.INTER_AREA)
        self.hist.append(q)
        del self.hist[:-self.T]
        if len(self.hist) < self.T:
            return None
        x = np.concatenate(self.hist, -1).transpose(2, 0, 1)          # 16 x 40 x 30
        t0 = time.perf_counter()
        z = np.asarray(self.run(np.ascontiguousarray(x, np.float32)), np.float64)[:3]
        self.ms = 0.8 * self.ms + 0.2 * (time.perf_counter() - t0) * 1000
        e = np.exp(z - z.max())
        P = e / e.sum()
        self.P, self.n = P, self.n + 1
        p_any = 1.0 - P[0]
        self.cls = "static" if p_any < self.thr else ("gross" if P[2] >= P[1] else "incipient")
        return P


def main():
    a = sys.argv[1:]
    if len(a) < 2:
        print(__doc__)
        return
    cmd, path = a[0], a[1]
    if cmd == "convert":
        out = os.path.splitext(path)[0] + ".npz"
        _save_npz(_onnx_weights(path), out)
        print("wrote", out)
    elif cmd == "check":
        rng = np.random.default_rng(0)
        x = rng.normal(0, 1.5, (16, 40, 30)).astype(np.float32)
        net = _NumpyNet(_onnx_weights(path) if path.endswith(".onnx") else _load_npz(path))
        t0 = time.perf_counter()
        for _ in range(20):
            zn = net(x)
        print(f"numpy: {zn}  {(time.perf_counter() - t0) / 20 * 1000:.2f} ms")
        try:
            import onnxruntime as ort
            s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
            zo = s.run(None, {s.get_inputs()[0].name: x[None]})[0].ravel()
            print(f"onnxruntime: {zo}   max diff {np.abs(zn - zo).max():.2e}")
        except Exception as e:                              # noqa: BLE001
            print("onnxruntime not available:", e)


if __name__ == "__main__":
    main()
