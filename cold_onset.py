"""Onset figure for the cold-start ladders of `cold_ladder.py` (paper 1, Sec. 5).

(a) slope d ln max|grad B| / d ln N between rungs --base and --top, (b) max|q - Tq| on rung --top, both against the rms
amplitude of the initial fluctuation; one marker per seed, line = median over seeds.
(c) with --ladder: max|grad B| against N for chosen cases, e.g. `--ladder 0.15 0.4:11 0.7` (rms, or rms:seed; without a
seed all seeds are drawn); same seed markers, one colour per amplitude.

Reads both output formats of cold_ladder.py (`scan_*.json` and `cold_*_ladder.json`) from every --dir; if a case appears
more than once, the longest ladder is used.

    python cold_onset.py --dir ../data/coldstart_delta --ladder 0.15 0.4:11 0.7 --out ../figures/paper1
"""
import argparse, glob, json, os
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.ticker

p = argparse.ArgumentParser(); p.add_argument("--dir", required=True, nargs="+"); p.add_argument("--out", default=".")
p.add_argument("--top", type=int, default=None, help="rung for (a), (b); default: the largest N every case has")
p.add_argument("--base", type=int, default=None, help="lower rung of the slope in (a); default top/2")
p.add_argument("--rms-max", type=float, default=None, help="leave larger amplitudes out of (a), (b)")
p.add_argument("--ladder", nargs="+", default=None); a = p.parse_args()
ink, ink2, grid_c = "#0b0b0b", "#52514e", "#e6e5e1"; blue, green, red = "#2a78d6", "#3f8f5f", "#e34948"
plt.rcParams.update({"font.size": 9, "mathtext.fontset": "cm", "axes.labelcolor": ink, "xtick.color": ink2, "ytick.color": ink2,
                     "axes.edgecolor": ink2, "axes.linewidth": 0.6})

cases = {}                                              # (rms, key) -> {N: row}
for d in a.dir:
    lad = [json.load(open(f))["rows"] for f in sorted(glob.glob(os.path.join(d, "cold_*_ladder.json")))]
    for rows in lad + sum([json.load(open(f))["cases"] for f in sorted(glob.glob(os.path.join(d, "scan_*_key*.json")))], []):
        c = (round(rows[0]["rms"], 4), rows[0]["key"])
        if len(rows) > len(cases.get(c, {})): cases[c] = {r["N"]: r for r in rows}
sel = {c: v for c, v in cases.items() if a.rms_max is None or c[0] <= a.rms_max}
top = a.top or max(set.intersection(*[set(v) for v in sel.values()])); base = a.base or top//2
sel = {c: v for c, v in sel.items() if top in v and base in v}
rms = np.array(sorted({c[0] for c in sel})); keys = sorted({c[1] for c in sel}); mark = dict(zip(keys, "os^Dvp*"))
get = lambda f: np.array([[f(sel[(r, k)]) if (r, k) in sel else np.nan for r in rms] for k in keys])
slope = get(lambda v: np.log(v[top]["maxgrad"]/v[base]["maxgrad"])/np.log(top/base)); tail = get(lambda v: v[top]["tail_max"])
print(f"{len(sel)} cases, slope {base}->{top}, tail at {top}; seeds {keys}")
print("rms      :", rms); print("slope    :\n", np.round(slope, 2)); print("tail max :\n", np.array2string(tail, precision=1, floatmode="maxprec"))

fig, axs = plt.subplots(1, 3 if a.ladder else 2, figsize=(10.8 if a.ladder else 7.2, 3.0), constrained_layout=True)
for ax, F, lab, let in [(axs[0], slope, rf"$d\ln\,\max|\nabla\mathbf{{B}}|\,/\,d\ln N$  (${base}\to{top}$)", "(a)"), (axs[1], tail, rf"$\max|q-\mathsf{{T}}q|$  ($N={top}$)", "(b)")]:
    ax.plot(rms, np.nanmedian(F, axis=0), color=blue, lw=1.6, zorder=2)
    for i, k in enumerate(keys): ax.plot(rms, F[i], mark[k], color=blue, mfc="white", mew=1.1, ms=5, zorder=3)
    ax.set_xlabel(r"$\delta B_{\mathrm{rms}}$"); ax.set_ylabel(lab); ax.set_title(let, loc="left", color=ink, fontsize=9.5)
    ax.grid(True, color=grid_c, lw=0.6)
axs[0].axhline(1, color=ink2, lw=0.8, ls="--"); axs[0].set_ylim(min(0, np.nanmin(slope) - 0.03), max(1.08, np.nanmax(slope) + 0.05)); axs[1].set_yscale("log")
if a.ladder:
    ax = axs[2]; want = [(float(s.split(":")[0]), int(s.split(":")[1]) if ":" in s else None) for s in a.ladder]
    amps = sorted({w[0] for w in want}); cols = dict(zip(amps, [blue, red] if len(amps) == 2 else [blue, green, red, ink]))
    allN = set(); gmin, gmax = np.inf, 0
    for r, k in want:
        for n_, kk in enumerate([k] if k is not None else keys):
            v = cases[(round(r, 4), kk)]; Ns = np.array(sorted(v)); g = np.array([v[N]["maxgrad"] for N in Ns]); allN |= set(Ns); gmin, gmax = min(gmin, g.min()), max(gmax, g.max())
            ax.loglog(Ns, g, "-" + mark[kk], color=cols[r], mfc="white", mew=1.1, ms=5, lw=1.3, label=rf"$\delta B_{{\mathrm{{rms}}}}={r:.2f}$" if n_ == 0 else None)
            print(f"(c) rms {r:.2f} key {kk}: " + " ".join(f"{x:.1f}" for x in g))
    Ns = np.array(sorted(allN)); ax.loglog(Ns, gmax*Ns/Ns[-1], color=ink2, lw=0.8, ls="--")
    ax.annotate(r"$\propto N$", (Ns[2], gmax*Ns[2]/Ns[-1]), textcoords="offset points", xytext=(-4, 8), ha="right", color=ink2)
    tk = [t for t in (1, 2, 5, 10, 20, 50, 100, 200, 500) if gmin*0.8 <= t <= gmax*1.2]
    ax.set_xticks(Ns); ax.set_xticklabels([str(n) for n in Ns]); ax.set_yticks(tk); ax.set_yticklabels([str(t) for t in tk])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator()); ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel("$N$"); ax.set_ylabel(r"$\max|\nabla\mathbf{B}|$"); ax.set_title("(c)", loc="left", color=ink, fontsize=9.5)
    ax.grid(True, color=grid_c, lw=0.6); ax.legend(frameon=False, fontsize=8, loc="center right", bbox_to_anchor=(0.99, 0.30), handlelength=1.6)
os.makedirs(a.out, exist_ok=True)
fig.savefig(os.path.join(a.out, "cold_onset.pdf")); fig.savefig(os.path.join(a.out, "cold_onset.png"), dpi=170); print("saved cold_onset in", a.out)
