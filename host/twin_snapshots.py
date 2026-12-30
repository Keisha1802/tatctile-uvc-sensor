"""Run the reverse gel twin on saved twin_gui snapshots: twin_*_flow.npz (raw dot flow, default twin) or
twin_*_depth_mm.npy (depth twin).

    python3 twin_snapshots.py "grasp_logs/twin_*_flow.npz" [--gel=18x24] [--gain=1.28] [--weights=20,50,100,...]

Prints Fz (N), contact area and centre per snapshot. With --weights (grams, same order as the files)
it also prints the true force (g x 9.81 mN) and the error, and the depth gain that would make the twin
match the weights on average (re-run with --gain=<that> to check)."""
import sys, glob, os
import numpy as np
import reverse_twin as RT
import flow_twin as FT

args = [a for a in sys.argv[1:] if not a.startswith("--")]
opts = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--") and "=" in a)
files = sorted(f for a in args for f in glob.glob(a))
if not files:
    sys.exit(__doc__)
gain = float(opts.get("gain", RT.DEPTH_GAIN))
wts = [float(v) for v in opts["weights"].split(",")] if "weights" in opts else None
flowmode = all(f.endswith(".npz") for f in files)        # twin_*_flow.npz -> twin from the raw dot flow
# the picture shows the 18 x 24 mm pattern area (flow twin); the depth twin keeps its 25 x 32 mm calibration
gw, gh = (float(v) for v in opts.get("gel", "18x24" if flowmode else "25x32").lower().split("x"))
T = FT.FlowTwin(gw, gh, dx=float(opts.get("dx", 0.6))) if flowmode else RT.ReverseTwin(gw, gh, dx=float(opts.get("dx", 0.25)))
if flowmode and "gain" not in opts:
    gain = 1.0
rows = []
print(f"{'file':40s} {'peak mm':>8s} {'Fz N':>7s} {'area mm2':>9s} {('Fx, Fy N' if flowmode else 'centre mm'):>14s}" + ("   true N   err %" if wts else ""))
for i, f in enumerate(files):
    if flowmode:
        z = np.load(f); mm = gw / float(z["w"]) * gain
        fx, fy = (v * mm for v in FT.no_drift(z["fx"], z["fy"]))   # the same steps as the live twin
        g = np.hypot(fx, fy)                                  # "peak" column = max dot displacement (mm)
        r = T.solve(fx, fy, outer=2, iters=25, smooth=300.) if g.max() > 0.005 else dict(Fz=0.0, p=None)
        p = r.get("p")
        r["area_mm2"] = FT.contact_area(p, T.dx) if p is not None else 0.0
        r["centre"] = (r.get("Fx", 0.0), r.get("Fy", 0.0))   # (shown as Fx, Fy for the flow twin)
    else:
        g = np.load(f).astype(float)
        r = T.solve(g * gain) if g.max() * gain > 0.02 else dict(Fz=0.0, area_mm2=0.0, centre=(0.0, 0.0))
    line = f"{os.path.basename(f)[:40]:40s} {g.max():8.3f} {r['Fz']:7.2f} {r['area_mm2']:9.1f} {r['centre'][0]:+6.1f},{r['centre'][1]:+6.1f}"
    if wts and i < len(wts):
        Ft = wts[i] * 9.81e-3; rows.append((Ft, r["Fz"]))
        line += f"   {Ft:6.2f}  {100 * (r['Fz'] - Ft) / max(Ft, 1e-9):+6.0f}"
    print(line)
if rows and flowmode:                                    # flow twin: power-law calibration F = a * Fz^b
    Ft, Fm = np.array(rows).T; ok = Fm > 0
    if ok.sum() >= 2:
        b, la = np.polyfit(np.log(Fm[ok]), np.log(Ft[ok]), 1); a = float(np.exp(la))
        pred = a * Fm[ok] ** b
        print(f"\nraw twin mean |error| {np.mean(np.abs(Fm[ok] - Ft[ok]) / Ft[ok]) * 100:.0f} %   ->  calibrated "
              f"F = {a:.3f} * Fz^{b:.3f}: errors " + " ".join(f"{100 * (q - t) / t:+.0f}%" for q, t in zip(pred, Ft[ok]))
              + f"\n   use it in the GUI: --cal={a:.3f},{b:.3f}")
    rows = []
if rows:
    Ft, Fm = np.array(rows).T; ok = Fm > 0
    # force is ~linear in depth for this model -> gain that fits the weights (least squares through 0)
    k = float((Ft[ok] @ Fm[ok]) / (Fm[ok] @ Fm[ok])) if ok.any() else float("nan")
    print(f"\nmean |error| {np.mean(np.abs(Fm - Ft) / np.maximum(Ft, 1e-9)) * 100:.0f} %   ->  suggested --gain={gain * k:.3f}"
          f"  (also use --twin-gain={gain * k:.3f} in the GUI)")
