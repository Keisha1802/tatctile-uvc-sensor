"""depth_deconv.py - sharper surface contour: Richardson-Lucy deconvolution of the depth map.
The pattern lies ~1 mm under the contact surface (TiO2 + graphite layers), so the elastic layer blurs a
dent before the camera sees it (and the density Gaussian blurs it again). This undoes that blur with a
Gaussian PSF (sigma_mm, default 0.7 mm). Display / shape only; the controller keeps the raw depth."""
import numpy as np, cv2

def deconv_depth(d, sigma_mm=0.7, iters=12, gel_w_mm=18.0, floor=1e-3):
    """Richardson-Lucy deconvolution of the depth map: undoes the elastic blur between the contact
    surface and the pattern ~1 mm below it (Gaussian PSF, sigma ~ sigma_mm). Only on the contact
    bounding box; the volume (sum) is kept, edges and peaks get sharper."""
    if d is None or float(d.max()) <= floor:
        return d
    d = d.astype(np.float32)
    s = sigma_mm * d.shape[1] / gel_w_mm                         # PSF sigma in grid pixels
    ys, xs = np.nonzero(d > floor)
    m = int(3 * s) + 2
    y0, y1 = max(0, ys.min() - m), min(d.shape[0], ys.max() + m + 1)
    x0, x1 = max(0, xs.min() - m), min(d.shape[1], xs.max() + m + 1)
    obs = cv2.GaussianBlur(d[y0:y1, x0:x1], (0, 0), 1.0) + 1e-6   # a little pre-smoothing: noise not amplified
    est = obs.copy()
    for _ in range(iters):
        conv = cv2.GaussianBlur(est, (0, 0), s) + 1e-6
        est *= cv2.GaussianBlur(obs / conv, (0, 0), s)
    out = np.zeros_like(d)
    out[y0:y1, x0:x1] = est
    out[d <= floor] = 0
    return out


def flow_height(flow, smooth=1.5):
    """surface height from the FLOW field (GelSight-style integration): a press pushes the pattern DOWN the
    slope of the dent, u ~ -grad(h) -> laplacian(h) = -div(u), solved with Neumann borders (mirror FFT).
    A uniform shift (shear) has no divergence and a twist has none either -> both drop out."""
    u = cv2.GaussianBlur(flow[..., 0].astype(np.float32), (0, 0), smooth)
    v = cv2.GaussianBlur(flow[..., 1].astype(np.float32), (0, 0), smooth)
    div = np.gradient(u, axis=1) + np.gradient(v, axis=0)
    H, W = div.shape
    D = np.block([[div, div[:, ::-1]], [div[::-1, :], div[::-1, ::-1]]])      # even mirror = Neumann
    ky = 2 * np.sin(np.pi * np.fft.fftfreq(2 * H))[:, None]
    kx = 2 * np.sin(np.pi * np.fft.fftfreq(2 * W))[None, :]
    den = -(kx ** 2 + ky ** 2)
    den[0, 0] = 1.0
    Hf = np.fft.fft2(-D) / den
    Hf[0, 0] = 0
    h = np.real(np.fft.ifft2(Hf))[:H, :W]
    rim = np.concatenate([h[0], h[-1], h[:, 0], h[:, -1]])
    return np.clip(h - np.median(rim), 0, None).astype(np.float32)


def steepen(h, k=7.0, c=0.3):
    """EDGE SHARPENING without ringing: a sigmoid on the normalised height makes the rim of a contact steep
    and its top flat (what an imprint of a hard object looks like); k = strength, 0 = off"""
    hm = float(h.max())
    if k <= 0 or hm <= 1e-6:
        return h
    f = lambda x: 1.0 / (1.0 + np.exp(-k * (x - c)))
    t = (f(h / hm) - f(0.0)) / (f(1.0) - f(0.0))
    t[h <= 0] = 0
    return (t * hm).astype(np.float32)


def relief(h, light=(-0.6, -0.65, 0.42), relief_gain=None, color=True, edge=7.0):
    """the surface as a LIT RELIEF (soft grey gel, light from the top left), like a GelSight height render:
    shape from shading, not from colour bands. The deepest part gets a faint warm tint."""
    h = h.astype(np.float32)
    hm = float(h.max())
    if hm <= 1e-6:
        return np.full(h.shape + (3,), 118, np.uint8)
    g = relief_gain or (h.shape[1] / 18.0 / hm * 1.1)          # exaggeration: the dent always reads clearly
    hs = cv2.GaussianBlur(steepen(h, edge), (0, 0), 0.8) * g   # the light sees the sharpened edges
    gy, gx = np.gradient(hs)
    n = np.dstack([gx, gy, np.ones_like(hs)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    L = np.array(light, np.float32)
    L /= np.linalg.norm(L)
    sh = np.clip(n @ L, 0, 1)
    base = 0.22 + 0.95 * sh                                   # ambient + diffuse (strong shading)
    t = np.clip(h / hm, 0, 1)                                  # colour = the true depth
    grey = np.dstack([base * 150, base * 152, base * 156])    # untouched gel: neutral grey relief (BGR)
    if not color:
        img = grey * (1 - 0.25 * t[..., None]) + np.array([90, 150, 235], np.float32) * base[..., None] * 0.25 * t[..., None]
        return np.clip(img, 0, 255).astype(np.uint8)
    # COLOURED RELIEF: the depth colour (shallow blue -> green -> yellow -> red deep) lit by the same light,
    # only where the gel is pressed; the rest stays grey -> the contact and its shape stand out
    cm = cv2.applyColorMap((t * 255).astype(np.uint8), cv2.COLORMAP_TURBO).astype(np.float32)
    lit = cm * (0.2 + 1.0 * sh)[..., None]
    a = np.clip((t - 0.02) * 25.0, 0, 1)[..., None]           # crisp step from grey into colour at the rim
    img = grey * (1 - a) + lit * a
    if edge > 0:                                              # final crispness: unsharp mask of the picture
        img = img + 0.04 * edge * (img - cv2.GaussianBlur(img, (0, 0), 2.0))
    return np.clip(img, 0, 255).astype(np.uint8)


def flat_color(h):
    """the plain depth map (no lighting, no sharpening) in the same colour scheme as relief():
    TURBO by depth inside the contact, neutral grey gel outside, crisp rim"""
    h = h.astype(np.float32)
    hm = float(h.max())
    grey = np.full(h.shape + (3,), (115, 117, 120), np.float32)
    if hm <= 1e-6:
        return grey.astype(np.uint8)
    t = np.clip(h / hm, 0, 1)
    cm = cv2.applyColorMap((t * 255).astype(np.uint8), cv2.COLORMAP_TURBO).astype(np.float32)
    a = np.clip((t - 0.02) * 25.0, 0, 1)[..., None]
    return np.clip(grey * (1 - a) + cm * a, 0, 255).astype(np.uint8)
