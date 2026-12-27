"""Why tau 1 mm from the fault is noisy at high normal stress: damping and mesh. Usage: gauge_jitter.py EXTRACT_DIR
EXTRACT_DIR from ../secondary_weakening/extract.py. Writes gauge_jitter.csv and the figure gauge_jitter.
Part of tau above 100 kHz, % of sigma_n, gauges between y = 170 and 330 mm: kink = peak within -5 to 15 us of the front,
jitter = rms 15 to 120 us after it, on_fault = the same rms on the fault; slip_rate = peak at the gauge (m/s).
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np, pandas as pd
from scipy.signal import butter, sosfiltfilt
from runs import RUN_LIST
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent))
from figstyle import RAMP, INK, panels, key, letters, save  # noqa: E402
SRC = Path(sys.argv[1]); G = RAMP["sim", "full"]; DASH = (0, (3.5, 1.3)); SIG = "Normal stress (MPa)"; load = lambda r: np.load(SRC / f"{r}.npz")
hp = lambda x: sosfiltfilt(butter(4, 100e3, "high", fs=1e6, output="sos"), x)


def measure(r):
    z = load(r["run"]); rows = []
    for n in sorted({int(k[2:k.index("__")]) for k in z.files}):
        g = lambda k: z[f"ev{n}__{k}"]; t, y, arr, v = g("t") * 1e3, g("y"), g("arr") * 1e3, np.abs(g("v")); fin = np.isfinite(arr)
        for i, yg in enumerate(g("yg")):
            if not 170 < yg < 330: continue
            a = np.interp(yg, y[fin], arr[fin]); j = np.abs(y - yg).argmin(); h, f = hp(g("tau")[i]), hp(g("strength")[:, j].astype(float)); w, w0 = (t > a + 15) & (t < a + 120), (t > a - 5) & (t < a + 15)
            rows.append(dict(r, event=n, y=yg, kink=100 * np.abs(h[w0]).max(), jitter=100 * h[w].std(), on_fault=100 * f[w].std(), slip_rate=v[:, j].max() / 1e3))
    return rows


def figure():
    J = pd.read_csv(HERE / "gauge_jitter.csv"); fig, ax = panels(1); a = ax[0, 0]
    for r, c, lw in (("TS0439", G[3], 0.6), ("TS0465", G[2], 1.0), ("fault", INK, 0.9)):
        z = load("TS0439" if r == "fault" else r); y, sl, arr, t, tau, st = (z[f"ev8__{k}"] for k in ("y", "slip", "arr", "t", "tau", "strength")); j = np.abs(y - 250).argmin(); k = np.searchsorted(t, arr[j] - .03); k0 = np.searchsorted(t, arr[j]) - 6 if r == "fault" else k; k1 = np.searchsorted(t, arr[j] + .12); x = st[:, j] if r == "fault" else tau[2] * np.sign(tau[2][250]); a.plot((sl[:, j] - sl[k, j])[k0:k1], x[k0:k1], color=c, lw=lw, ls=DASH if r == "fault" else "-")
    key(a, [("1 mm from the fault, no damping", G[3], "-", None, 0), ("1 mm from the fault, solid damping", G[2], "-", None, 0), ("on the fault, no damping", INK, DASH, None, 0)], loc="upper right"); a.set(xlim=(-2, 100), ylim=(0.18, 0.5), xlabel="Slip on the fault (µm)", ylabel="τ / σ$_n$", title="Full fault, 250 mm, 8 MPa"); a = ax[0, 1]; K = (("none", 1.0, G[3], "o", "no damping, 1 mm mesh"), ("none", 0.5, G[0], "v", "no damping, 0.5 mm mesh"), ("solid", 1.0, G[2], "D", "solid damping, 1 mm mesh"))
    for d, h, c, m, _ in K: s = J[(J.fault == "long") & (J.damping == d) & (J.mesh_mm == h)].groupby("sigma_n").jitter.median(); a.plot(s.index, s, marker=m, ms=3.5, mfc="white", mec=c, color=c, lw=0.8)
    key(a, [(n, c, "-", m, 0) for _, _, c, m, n in K], loc="upper left"); a.set(xlim=(1.5, 8.5), ylim=(-0.01, 0.42), xticks=(2, 4, 6, 8), xlabel=SIG, ylabel="Jitter of τ above 100 kHz (% of σ$_n$)", title="Full fault, 1 mm from the fault"); return fig, ax


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as ex: pd.DataFrame([a for rows in ex.map(measure, RUN_LIST) for a in rows]).round(4).to_csv(HERE / "gauge_jitter.csv", index=False)
    fig, ax = figure(); letters(ax.flat, dx=-0.12); save(fig, HERE / "gauge_jitter")
