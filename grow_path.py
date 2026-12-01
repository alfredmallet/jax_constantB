"""Growth paths of the same seed with step weights s = 0, 1, 2 (paper 1, Sec. 6).

(a) fluctuation amplitude A = dB_rms/|Bbar| = sqrt(1 - |Bbar|^2)/|Bbar| against the path label eps,
(b) max|grad B| on the growth grid against that amplitude.
Reads the growth tables written by grow.py (one row per accepted step), all on a fixed 64^3 grid.  s = 0, 1, 2 are
grown to eps = 13.01; s = 2 is continued to eps = 125.57.  Filled markers: the four states polished to high resolution.

With --cold, the cold-start states of Sec. 5 are marked in (b) at their N = 64 values (open: max|grad B| settles by the
top rung of the ladder; filled: its slope over the last two rungs is above 0.5).

    python grow_path.py --kout ../kernel_outputs --cold ../data/coldstart_delta --out ../figures/paper1
"""
import argparse, csv, glob, json, os
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.ticker

p = argparse.ArgumentParser(); p.add_argument("--kout", default="../kernel_outputs"); p.add_argument("--out", default=".")
p.add_argument("--cold", default=None, help="folder of cold_*_ladder.json: mark the cold-start states in (b), at their N = 64 values")
a = p.parse_args()
ink, ink2, grid_c = "#0b0b0b", "#52514e", "#e6e5e1"; col = {0: "#e34948", 1: "#2a78d6", 2: "#3f8f5f"}
plt.rcParams.update({"font.size": 9, "mathtext.fontset": "cm", "axes.labelcolor": ink, "xtick.color": ink2, "ytick.color": ink2,
                     "axes.edgecolor": ink2, "axes.linewidth": 0.6})


def table(f, lo=0.0, hi=np.inf):
    rows = list(csv.DictReader(open(os.path.join(a.kout, f))))          # the grid column is a quoted tuple, so no plain split
    e, g, bb = (np.array([float(r[k]) for r in rows]) for k in ("eps", "maxgrad", "Bbar"))
    m = (e > lo) & (e <= hi); return e[m], np.sqrt(1 - bb[m]**2)/bb[m], g[m]


# s -> list of (table, eps range, line style); the first entry of each is the common 64^3 run
paths = {0: [("iso64-out/isoS0.csv", 0, 13.02, "-")],
         1: [("iso64-out/isoS1.csv", 0, 13.02, "-")],
         2: [("iso64-out/isoS2.csv", 0, 13.02, "-"), ("walls2l4-out/isoS2.csv", 13.02, 125.6, "-")]}
polished = {0: [13.01], 1: [13.01], 2: [13.01, 125.57]}

fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 3.0), constrained_layout=True)
for s, segs in paths.items():
    E, A, G = [], [], []
    for n_, (f, lo, hi, ls) in enumerate(segs):
        e, amp, g = table(f, lo, hi); E.append(e); A.append(amp); G.append(g)
        ax.loglog(e, amp, ls, color=col[s], lw=1.6, label=f"$s={s}$" if n_ == 0 else None); bx.loglog(amp, g, ls, color=col[s], lw=1.6)
    E, A, G = map(np.concatenate, (E, A, G))
    for ep in polished[s]:
        i = np.argmin(np.abs(E - ep)); assert abs(E[i] - ep) < 0.05, (s, ep, E[i])
        ax.plot(E[i], A[i], "o", color=col[s], ms=5, mec="white", mew=0.8, zorder=4); bx.plot(A[i], G[i], "o", color=col[s], ms=5, mec="white", mew=0.8, zorder=4)
        print(f"s={s} eps={E[i]:.2f}: dB/B = {A[i]:.3f}, |Bbar| = {1/np.sqrt(1 + A[i]**2):.3f}, maxgrad (growth grid) = {G[i]:.2f}")
if a.cold:                                                           # cold starts (Sec. 5): open = max|grad B| settles by the top rung, filled = still growing
    for f in sorted(glob.glob(os.path.join(a.cold, "cold_*_ladder.json"))):
        r = json.load(open(f))["rows"]; b = r[0]["Bbar"]; steep = np.log(r[-1]["maxgrad"]/r[-2]["maxgrad"])/np.log(r[-1]["N"]/r[-2]["N"]) > 0.5
        bx.plot(np.sqrt(1 - b*b)/b, r[0]["maxgrad"], "s", ms=3.6, mec=ink2, mew=0.7, mfc=ink2 if steep else "white", zorder=3)
    for filled, lab in ((False, "cold start, smooth"), (True, "cold start, quasi-discontinuous")):
        bx.plot([], [], "s", ms=3.6, mec=ink2, mew=0.7, mfc=ink2 if filled else "white", label=lab)
    bx.legend(frameon=False, fontsize=7.5, loc="lower right", handletextpad=0.3)
ax.set_xlabel(r"$\epsilon$"); ax.set_ylabel("$A$"); ax.set_xlim(0.3, 200); ax.set_ylim(0.08, 8)
bx.set_xlabel("$A$"); bx.set_ylabel(r"$\max|\nabla\mathbf{B}|$"); bx.set_xlim(0.08, 8); bx.set_ylim(0.6, 50)
for x, let in ((ax, "(a)"), (bx, "(b)")):
    x.set_title(let, loc="left", color=ink, fontsize=9.5); x.grid(True, color=grid_c, lw=0.6)
    for axis in (x.xaxis, x.yaxis): axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
ax.legend(frameon=False, fontsize=8, loc="upper left", handlelength=1.6)
os.makedirs(a.out, exist_ok=True)
fig.savefig(os.path.join(a.out, "grow_path.pdf")); fig.savefig(os.path.join(a.out, "grow_path.png"), dpi=170); print("saved grow_path in", a.out)
