"""Fit the sensor's normal force from an MTS step test (stepwise compression).

    python3 force_calib_fit.py MTS_export.txt sensor_continuous.csv [plot.png]

MTS file : the MTS 'Simplified' export ("Load (N)","Time (s)","Crosshead (mm)"), one row per step.
sensor   : the continuous depth log (epoch, ..., depth_max, depth_sum, contact_px, contact_area_mm2).
The two clocks are aligned on the STEP EDGES (the sensor's indented volume jumps at every crosshead step),
not on wall time. Fits up to the load peak (after it the sample / indenter gives way):
  linear  F = k V      -> --force-gain=k
  power   F = a V^b    -> --force-power=a,b   (better: the gel stiffens as it is squeezed)
and prints a rough shear constant k_s = (F/A)/(3 d) (thin layer, G = E/3) for --shear-k."""
import csv
import sys

import numpy as np
import pandas as pd


def load_mts(path):
    raw = open(path, encoding="utf-8", errors="ignore").read().splitlines()
    rows = []
    for r in csv.reader(raw):
        try:
            rows.append([float(r[0]), float(r[1]), float(r[2])])
        except (ValueError, IndexError):
            pass
    m = pd.DataFrame(rows, columns=["F", "t", "x"]).drop_duplicates("x", keep="last").reset_index(drop=True)
    return m[~(m.x.shift(-1) - m.x < 0.03)].reset_index(drop=True)        # one step logged twice


def step_edges(d, period):
    v = d.V.rolling(5, center=True).median()
    dv = v.diff(8)
    thr = max(0.3, 0.015 * float(v.max()))
    e = []
    for i in range(8, len(d) - 8):
        if dv.iloc[i] > thr and dv.iloc[i] == dv.iloc[i - 6:i + 7].max():
            if not e or d.t.iloc[i] - e[-1] > 0.5 * period:
                e.append(float(d.t.iloc[i]))
    return e


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    m = load_mts(sys.argv[1])
    d = pd.read_csv(sys.argv[2])
    d["t"] = d.epoch - d.epoch.iloc[0]
    d["V"] = np.where(d.contact_px > 0, d.depth_sum * d.contact_area_mm2 / d.contact_px.clip(lower=1), 0.0)
    period = float(np.median(np.diff(m.t)))
    e = step_edges(d, period)
    print(f"MTS: {len(m)} positions, step every {period:.2f} s;  sensor: {len(e)} step edges")
    # the LAST sensor edge = the LAST crosshead move; count back from there
    n = min(len(e), len(m) - 1)
    first = len(m) - n
    vals = [(0.0, 0.0, 0.0)] * first
    for j in range(first, len(m)):
        t0 = e[j - first]
        w = d[(d.t > t0 + 0.3 * period) & (d.t < t0 + 0.9 * period)]
        vals.append(tuple(w[["V", "depth_max", "contact_area_mm2"]].median()))
    m[["V", "dmax", "A"]] = np.array(vals)
    print(m.round(3).to_string())
    pk = int(m.F.idxmax())
    pre = m.iloc[:pk + 1]
    pre = pre[pre.V > 0]
    k = float((pre.F * pre.V).sum() / (pre.V ** 2).sum())
    q = pre[pre.F > 0.9]
    b, la = np.polyfit(np.log(q.V), np.log(q.F), 1)
    a = float(np.exp(la))
    rl = pre.F - k * pre.V
    rp = q.F - a * q.V ** b
    print(f"\nfit up to the load peak ({m.x[pk]:.2f} mm, {m.F[pk]:.1f} N):")
    print(f"  linear : --force-gain={k:.4f}          RMSE {np.sqrt((rl ** 2).mean()):.2f} N")
    print(f"  power  : --force-power={a:.4g},{b:.3f}   RMSE {np.sqrt((rp ** 2).mean()):.2f} N   <- use this")
    lo = pre[(pre.F > 0.9) & (pre.F < 20)]
    ks = (lo.F / lo.A / (3 * lo.dmax)).median() if len(lo) else float("nan")
    print(f"  shear (rough, from normal data, F < 20 N): --shear-k={ks:.3f}")
    if len(sys.argv) > 3:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), dpi=130)
        ax[0].plot(m.x, m.F, "o-", label="MTS load (N)")
        a2 = ax[0].twinx()
        a2.plot(m.x, m.V, "s-", color="C1")
        ax[0].set_xlabel("MTS crosshead (mm)"); ax[0].set_ylabel("load (N)"); a2.set_ylabel("sensor volume (mm³)")
        vv = np.linspace(0, m.V.max() * 1.05, 100)
        ax[1].plot(pre.V, pre.F, "o", label="data (to the peak)")
        ax[1].plot(vv, k * vv, "-", label=f"linear {k:.3f}·V")
        ax[1].plot(vv, a * vv ** b, "--", label=f"power {a:.3g}·V^{b:.2f}")
        ax[1].set_xlabel("sensor volume V (mm³)"); ax[1].set_ylabel("MTS load F (N)"); ax[1].legend()
        plt.tight_layout(); plt.savefig(sys.argv[3]); print("plot:", sys.argv[3])


if __name__ == "__main__":
    main()
