"""Run the reverse gel twin on saved GUI snapshots (grasp_logs/snapshot_*_depth_mm.npy).

    python3 twin_snapshots.py grasp_logs/snapshot_*_depth_mm.npy [--gel=25x32] [--gain=1.28] [--weights=20,50,100,...]

Prints Fz (N), contact area and centre per snapshot. With --weights (grams, same order as the files)
it also prints the true force (g x 9.81 mN) and the error, and the depth gain that would make the twin
match the weights on average (re-run with --gain=<that> to check)."""
import sys, glob, os
import numpy as np
import reverse_twin as RT

args = [a for a in sys.argv[1:] if not a.startswith("--")]
opts = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--") and "=" in a)
files = sorted(f for a in args for f in glob.glob(a))
if not files:
    sys.exit(__doc__)
gw, gh = (float(v) for v in opts.get("gel", "25x32").lower().split("x"))
gain = float(opts.get("gain", RT.DEPTH_GAIN))
wts = [float(v) for v in opts["weights"].split(",")] if "weights" in opts else None
T = RT.ReverseTwin(gw, gh, dx=float(opts.get("dx", 0.25)))
rows = []
print(f"{'file':40s} {'peak mm':>8s} {'Fz N':>7s} {'area mm2':>9s} {'centre mm':>14s}" + ("   true N   err %" if wts else ""))
for i, f in enumerate(files):
    g = np.load(f).astype(float)
    r = T.solve(g * gain) if g.max() * gain > 0.02 else dict(Fz=0.0, area_mm2=0.0, centre=(0.0, 0.0))
    line = f"{os.path.basename(f)[:40]:40s} {g.max():8.3f} {r['Fz']:7.2f} {r['area_mm2']:9.1f} {r['centre'][0]:+6.1f},{r['centre'][1]:+6.1f}"
    if wts and i < len(wts):
        Ft = wts[i] * 9.81e-3; rows.append((Ft, r["Fz"]))
        line += f"   {Ft:6.2f}  {100 * (r['Fz'] - Ft) / max(Ft, 1e-9):+6.0f}"
    print(line)
if rows:
    Ft, Fm = np.array(rows).T; ok = Fm > 0
    # force is ~linear in depth for this model -> gain that fits the weights (least squares through 0)
    k = float((Ft[ok] @ Fm[ok]) / (Fm[ok] @ Fm[ok])) if ok.any() else float("nan")
    print(f"\nmean |error| {np.mean(np.abs(Fm - Ft) / np.maximum(Ft, 1e-9)) * 100:.0f} %   ->  suggested --gain={gain * k:.3f}"
          f"  (also use --twin-gain={gain * k:.3f} in the GUI)")
