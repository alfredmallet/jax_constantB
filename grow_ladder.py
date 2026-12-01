"""Resolution ladders of the grown states polished by polish_ladder.py (paper 1, Sec. 6).

(a) max|grad B| and (b) max|q - Tq| against N, one curve per state: colour = step weight s, filled markers and solid
lines for the first state of each s (smallest eps), open markers and dashed lines for a deeper state on the same path.

    python grow_ladder.py --dir ../data/grown_delta --skip 1:48.05 --out ../figures/paper1
"""
import argparse, glob, json, os
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.ticker

p = argparse.ArgumentParser(); p.add_argument("--dir", required=True, nargs="+"); p.add_argument("--out", default=".")
p.add_argument("--skip", nargs="*", default=[], help="states to leave out, as s:eps (e.g. 1:48.05)"); a = p.parse_args()
ink, ink2, grid_c = "#0b0b0b", "#52514e", "#e6e5e1"; col = {0: "#e34948", 1: "#2a78d6", 2: "#3f8f5f"}
plt.rcParams.update({"font.size": 9, "mathtext.fontset": "cm", "axes.labelcolor": ink, "xtick.color": ink2, "ytick.color": ink2,
                     "axes.edgecolor": ink2, "axes.linewidth": 0.6})
runs = {}                                                            # (s, eps) -> rows; the longest ladder wins
for f in sorted(sum([glob.glob(os.path.join(d, "polish_*_ladder.json")) for d in a.dir], [])):
    j = json.load(open(f)); c = (int(j["smooth"]), round(j["eps"], 2))
    if f"{c[0]}:{c[1]:.2f}" in a.skip: continue
    if len(j["rows"]) > len(runs.get(c, [])): runs[c] = j["rows"]
fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 3.0), constrained_layout=True); allN = set()
for (s, eps), rows in sorted(runs.items()):
    deep = eps > min(e for (s_, e) in runs if s_ == s); Ns = np.array([r["N"] for r in rows]); allN |= set(Ns)
    kw = dict(color=col[s], lw=1.4, ms=5, mew=1.1, ls="--" if deep else "-", marker="o", mfc="white" if deep else col[s], label=rf"$s={s}$, $\epsilon={eps:.2f}$")
    g = np.array([r["maxgrad"] for r in rows]); t = np.array([r["tail_max"] for r in rows]); ax.loglog(Ns, g, **kw); bx.loglog(Ns, t, **kw)
    sl = np.log(g[1:]/g[:-1])/np.log(Ns[1:]/Ns[:-1])
    print(f"s={s} eps={eps:6.2f}: N {list(Ns)}\n   maxgrad " + " ".join(f"{x:.2f}" for x in g) + "\n   slopes  " + " ".join(f"{x:.3f}" for x in sl)
          + "\n   tail max " + " ".join(f"{x:.1e}" for x in t) + "\n   max||B|-1| " + " ".join(f"{r['max_dev']:.1e}" for r in rows)
          + f"\n   |Bbar| {rows[-1]['Bbar']:.4f}  theta_max {rows[-1]['theta_max']:.2f}  f_rev {rows[-1]['f_rev']:.3f}")
Ns = np.array(sorted(allN)); g0 = max(r[0]["maxgrad"] for r in runs.values())
ax.loglog(Ns, g0*Ns/Ns[0], color=ink2, lw=0.8, ls=":"); ax.annotate(r"$\propto N$", (Ns[1], g0*Ns[1]/Ns[0]), textcoords="offset points", xytext=(-3, 5), ha="right", color=ink2)
ax.set_ylabel(r"$\max|\nabla\mathbf{B}|$"); bx.set_ylabel(r"$\max|q-\mathsf{T}q|$")
lo, hi = ax.get_ylim(); tk = [t for t in (1, 2, 5, 7, 10, 15, 20, 30, 50, 70, 100, 150, 200, 300, 500) if lo <= t <= hi]
ax.set_yticks(tk); ax.set_yticklabels([str(t) for t in tk]); ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
for x, let in ((ax, "(a)"), (bx, "(b)")):
    x.set_xlabel("$N$"); x.set_xticks(Ns); x.set_xticklabels([str(n) for n in Ns]); x.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    x.set_title(let, loc="left", color=ink, fontsize=9.5); x.grid(True, color=grid_c, lw=0.6)
bx.legend(frameon=False, fontsize=7.5, loc="lower left", handlelength=2.4)
os.makedirs(a.out, exist_ok=True)
fig.savefig(os.path.join(a.out, "grow_ladder.pdf")); fig.savefig(os.path.join(a.out, "grow_ladder.png"), dpi=170); print("saved grow_ladder in", a.out)
