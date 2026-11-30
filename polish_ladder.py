"""Polish a grown state up an ascending resolution ladder at fixed state (paper 1, Sec. 6).

Takes a state file written by grow.py (field `B` on N^3, with its step-norm exponent `smooth` and label `eps`),
re-converges it on its own grid, then zero-pads to each finer rung and re-converges with the same exponent.
Every rung is saved with the same diagnostics as cold_ladder.py; a rerun resumes from the rungs on disk.

    python polish_ladder.py --state ../s1_package/isoS1_p96.npz --out ../data/grown_polish --rungs 128 192 256 384 512
"""
import argparse, json, os
import numpy as np
from cold_ladder import ladder

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--state", required=True); p.add_argument("--out", required=True)
    p.add_argument("--rungs", type=int, nargs="+", default=[96, 128, 192, 256, 384, 512], help="rungs above the state's own grid")
    p.add_argument("--sweeps", type=int, default=12)
    a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
    d = np.load(a.state, allow_pickle=True); B = np.asarray(d["B"], dtype=np.float64); N0 = B.shape[1]; s = float(d["smooth"]); eps = float(d["eps"])
    assert B.shape == (3, N0, N0, N0) and not bool(d["fix_mean"]) and d["pins"].size == 0 and d["freeze"].size == 0, "expects an isotropic state grown with no pins"
    tag = os.path.splitext(os.path.basename(a.state))[0]; rungs = [N0] + [N for N in a.rungs if N > N0]
    print(f"{tag}: s = {s:g}, eps = {eps:.3f}, seed key {int(d['seed_key'])} kmax {int(d['seed_kmax'])}, rungs {rungs}", flush=True)
    dump = lambda rows: json.dump(dict(args=vars(a), state=tag, smooth=s, eps=eps, rows=rows), open(os.path.join(a.out, f"polish_{tag}_ladder.json"), "w"), indent=1)
    rows = ladder(rungs, rms=None, key=int(d["seed_key"]), smooth=s, sweeps=a.sweeps, save=os.path.join(a.out, f"polish_{tag}_N%d.npz"), on_rung=dump, init=B); dump(rows)
    for r0, r1 in zip(rows, rows[1:]):
        print("slope %d->%d: %.3f" % (r0["N"], r1["N"], np.log(r1["maxgrad"]/r0["maxgrad"])/np.log(r1["N"]/r0["N"])))
    print("theta_max", ["%.2f" % r["theta_max"] for r in rows], " f_rev", ["%.3f" % r["f_rev"] for r in rows])
