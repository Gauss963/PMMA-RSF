"""What makes tau fall: the S wave behind the first dip (about 200 us) and the swing of the whole block (about 800 us).

Usage: wave_and_swing.py      reads the whole-block snapshots (every 100 us) of TS0475-TS0477 and TS0481-TS0483, events 3 to 8, from
runs/TSxxxx/evN/data/simulation.h5; writes wave_and_swing.npz. The events repeat but the snapshots fall at other times after the
nucleation, so together they sample every few us. Stresses and velocities are over sigma_n (6, 7, 8 MPa).
section_*   change of sigma_xx (compression negative: positive = less normal stress) against time and distance from the fault, at one y
block_*     time, mean fault-parallel velocity of the moving block, and of its nodes within 0.6 mm of the fault (mm/s/MPa)
curl_*      rotation rate of the velocity field (S waves) of one snapshot, 2 mm grid
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import h5py, numpy as np
from scipy.interpolate import griddata
HERE = Path(__file__).resolve().parent; RUNS = HERE.parents[1] / "runs"; sys.path.insert(0, str(RUNS / "analysis-scripts"))
from ts_run import early_patch  # noqa: E402
SETS = {"full": {"TS0475": 6, "TS0476": 7, "TS0477": 8}, "short": {"TS0481": 6, "TS0482": 7, "TS0483": 8}}; Y = {"full": 200, "short": 250}; XB = np.arange(0, 346, 3.0); GX, GY = np.arange(1, 345, 2.0), np.arange(1, 550, 2.0)


def snapshots(kind):
    out = []
    for r in SETS[kind]:
        for n in range(3, 9):
            d = RUNS / r / f"ev{n}/data"; z = np.load(d / "arrivals.npz"); t0 = np.nanmin(np.where(early_patch(z["y"], z["arr"]), np.nan, z["arr"]))
            with h5py.File(d / "simulation.h5") as h: t = 1e3 * (h["step_id"][:] * h.attrs["dt"] * 1e3 - t0); ph = h["phase_id"][:]
            k0 = np.flatnonzero((ph == 2) & (t < -150))[-1]; out += [(t[k], str(d / "simulation.h5"), k, k0, SETS[kind][r], Y[kind]) for k in np.flatnonzero(ph == 2) if -60 < t[k] < 1100]
    return sorted(out)


def one(a):
    t, f, k, k0, sn, y = a; row = np.full(len(XB) - 1, np.nan)
    with h5py.File(f) as h:
        x = h["moving/coords"][:, 0]; v = h["moving/velocity"][k][:, 1] / sn; vel = (v.mean(), v[x > 199.4].mean())
        if 60 < t < 340:
            X, S = [], []
            for b in ("moving", "stationary"):
                m = h[b + "/coords"][:][h[b + "/elements"][:]].mean(1); i = np.flatnonzero(np.abs(m[:, 1] - y) < 4); lo, hi = i.min(), i.max() + 1; s = (h[b + "/stress"][k, lo:hi, 0, 0] - h[b + "/stress"][k0, lo:hi, 0, 0]) / sn; X.append(m[i, 0]); S.append(s[i - lo])
            d = np.digitize(np.concatenate(X), XB) - 1; S = np.concatenate(S); row = np.array([S[d == i].mean() if (d == i).any() else np.nan for i in range(len(XB) - 1)])
    return t, vel, row


def curl(a):
    out = np.full((len(GY), len(GX)), np.nan); XX, YY = np.meshgrid(GX, GY)
    with h5py.File(a[1]) as h:
        for b, lo, hi in (("moving", 0, 200), ("stationary", 200, 345)):
            w = (GX > lo) & (GX < hi); c, v = h[b + "/coords"][:], h[b + "/velocity"][a[2]] / a[4]; V = [griddata(c, v[:, i], (XX[:, w], YY[:, w])) for i in (0, 1)]; out[:, w] = np.gradient(V[1], 2.0, axis=1) - np.gradient(V[0], 2.0, axis=0)
    return a[0], out


if __name__ == "__main__":
    out = dict(x=0.5 * (XB[1:] + XB[:-1]), gx=GX, gy=GY)
    with ProcessPoolExecutor(6) as ex:
        for kind in SETS:
            F = snapshots(kind); res = list(ex.map(one, F)); t = np.array([r[0] for r in res]); s = np.array([r[2] for r in res]); k = np.isfinite(s).any(1); out |= {f"block_{kind}": np.array([(r[0], *r[1]) for r in res]), f"section_t_{kind}": t[k], f"section_{kind}": s[k]}
            if kind == "full":
                for name, w in (("a", 106), ("b", 198)): out[f"curl_t_{name}"], out[f"curl_{name}"] = curl(min(F, key=lambda f: abs(f[0] - w)))
    np.savez_compressed(HERE / "wave_and_swing.npz", **{k: np.asarray(v, "f4") for k, v in out.items()})
    for kind in SETS:
        b = out[f"block_{kind}"]; c = np.arange(-50, 1100, 25.0); m = np.array([b[(b[:, 0] >= q - 25) & (b[:, 0] < q + 25), 1].mean() for q in c]); i = np.flatnonzero((m[:-1] > 0) & (m[1:] <= 0) & (c[:-1] > 500))[0]; print(kind, "snapshots", len(b), "block stops at", round(c[i] + 25 * m[i] / (m[i] - m[i + 1])), "us")
