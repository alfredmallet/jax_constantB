"""Four views of one grown state (paper 1, Sec. 6).

(a) PDF over the volume of the polar angle theta between B and the mean field Bbar (per degree),
(b) PDFs of the increments B_i(x + l e_j) - B_i(x) at three separations l (all i, j together), each divided by its rms,
(c) the surfaces B . Bbar = 0 (deflection of 90 degrees) in the periodic box,
(d) the direction of B on the unit sphere along the x-line through the point of largest deflection; the mean field
    points to the top.  The line is evaluated from the Fourier series (no grid interpolation).

    python grow_state.py --state ../data/grown_local/polish_isoS1_deep_N192.npz --out ../figures/paper1
"""
import argparse, os
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage import measure

p = argparse.ArgumentParser(); p.add_argument("--state", required=True); p.add_argument("--out", default=".")
p.add_argument("--name", default="grow_state"); p.add_argument("--M", type=int, default=4096, help="points on the line in (d)"); a = p.parse_args()
ink, ink2, grid_c, blue, red = "#0b0b0b", "#52514e", "#e6e5e1", "#2a78d6", "#e34948"
plt.rcParams.update({"font.size": 9, "mathtext.fontset": "cm", "axes.labelcolor": ink, "xtick.color": ink2, "ytick.color": ink2,
                     "axes.edgecolor": ink2, "axes.linewidth": 0.6})
def letter(ax, s): ax.set_title(s, loc="left", color=ink, fontsize=9.5)

B = np.load(a.state)["B"]; N = B.shape[1]; L = 2*np.pi; h = L/N
Bbar = B.mean(axis=(1, 2, 3)); nb = np.linalg.norm(Bbar); bh = Bbar/nb; mB = np.sqrt((B**2).sum(0))
Bpar = np.tensordot(bh, B, 1); theta = np.degrees(np.arccos(np.clip(Bpar/mB, -1, 1)))
amp = np.sqrt(((B - Bbar[:, None, None, None])**2).sum(0))/nb
print(f"N = {N}: |Bbar| = {nb:.4f}, dB_rms/|Bbar| = {np.sqrt((amp**2).mean()):.3f}, max theta = {theta.max():.2f} deg, "
      f"reversed volume = {100*(Bpar < 0).mean():.1f}%, max||B|-1| = {np.abs(mB - 1).max():.1e}, amp range {amp.min():.2f}-{amp.max():.2f}")

fig = plt.figure(figsize=(7.2, 6.6), constrained_layout=True); gs = fig.add_gridspec(2, 2, height_ratios=[0.72, 1])
ax = fig.add_subplot(gs[0, 0]); th = np.linspace(0, 180, 91); pdf, _ = np.histogram(theta.ravel(), bins=th, density=True); tc = 0.5*(th[1:] + th[:-1])
ax.semilogy(tc, pdf, color=blue, lw=1.6, label="state"); ax.semilogy(tc, np.sin(np.radians(tc))*np.pi/360, color=ink2, lw=0.8, ls="--", label="uniform on the sphere")
ax.set_xlabel(r"$\theta$ (deg)"); ax.set_ylabel("PDF (per degree)"); ax.set_xlim(0, 180); ax.set_xticks([0, 45, 90, 135, 180]); ax.set_ylim(pdf[pdf > 0].min()*0.5, pdf.max()*2)
ax.legend(frameon=False, fontsize=8, loc="lower center"); ax.grid(True, color=grid_c, lw=0.6); letter(ax, "(a)")

ax = fig.add_subplot(gs[0, 1]); xb = np.linspace(-8, 8, 81); xc = 0.5*(xb[1:] + xb[:-1])       # increments of the components of B, all components and directions together
for r, c_ in zip((N//64, N//16, N//4), ("#9ec1ee", blue, "#0d366b")):
    d = np.concatenate([(np.roll(B, -r, axis=ax_) - B).ravel() for ax_ in (1, 2, 3)]); sig = d.std(); pdf, _ = np.histogram(d/sig, bins=xb, density=True)
    ax.semilogy(xc[pdf > 0], pdf[pdf > 0], color=c_, lw=1.5, label=rf"$\ell={r*h:.2f}$"); print(f"(b) lag {r} points = {r*h:.3f}: rms increment {sig:.3f}, flatness {np.mean(d**4)/sig**4:.2f}")
ax.semilogy(xc, np.exp(-xc**2/2)/np.sqrt(2*np.pi), color=ink2, lw=0.8, ls="--", label="Gaussian")
ax.set_xlabel(r"$\delta_\ell B_i/\sigma_\ell$"); ax.set_ylabel("PDF"); ax.set_xlim(-8, 8); ax.set_ylim(1e-6, 2); ax.legend(frameon=False, fontsize=8, loc="upper right"); ax.grid(True, color=grid_c, lw=0.6); letter(ax, "(b)")

ax = fig.add_subplot(gs[1, 0], projection="3d")
verts, faces, _, _ = measure.marching_cubes(np.pad(Bpar, ((0, 1),)*3, mode="wrap"), level=0.0, spacing=(h,)*3)
surf = ax.plot_trisurf(verts[:, 0], verts[:, 1], faces, verts[:, 2], color=blue, lw=0, antialiased=False, shade=True); surf.set_rasterized(True)
c = [0, L]
for i in range(3):                                                    # box edges
    for u in c:
        for v in c:
            q = [[u, u], [v, v]]; q.insert(i, c); ax.plot(*q, color=ink2, lw=0.6)
ax.set_xlim(0, L); ax.set_ylim(0, L); ax.set_zlim(0, L); ax.set_box_aspect((1, 1, 1)); ax.view_init(elev=24, azim=40); ax.set_axis_off()
letter(ax, "(c)"); print(f"(c) {len(faces)} triangles")

i0 = np.unravel_index(theta.argmax(), theta.shape); y0, z0 = i0[1]*h, i0[2]*h; k = np.fft.fftfreq(N)*N; M = a.M     # x-line through the largest deflection
cut = np.empty((3, M))
for i in range(3):
    g = (np.fft.fftn(B[i])*np.exp(1j*k*y0)[None, :, None]*np.exp(1j*k*z0)[None, None, :]).sum((1, 2))/N**2
    gM = np.zeros(M, complex); gM[:N//2] = g[:N//2]; gM[M - N//2:] = g[N//2:]; cut[i] = np.fft.ifft(gM).real*(M/N)
cut /= np.sqrt((cut**2).sum(0))
e1 = np.cross(bh, [1.0, 0, 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(bh, e1); R = np.stack([e1, e2, bh]); P = R@cut   # mean field -> +z
tcut = np.degrees(np.arccos(np.clip(P[2], -1, 1))); az = np.degrees(np.arctan2(P[1], P[0])[tcut.argmax()])        # face the deepest point of the line
print(f"(d) x-line through y = {y0:.3f}, z = {z0:.3f}: theta from {tcut.min():.1f} to {tcut.max():.1f} deg")
ax = fig.add_subplot(gs[1, 1], projection="3d", proj_type="ortho"); view = np.array([np.cos(np.radians(10))*np.cos(np.radians(az + 35)), np.cos(np.radians(10))*np.sin(np.radians(az + 35)), np.sin(np.radians(10))])
u = np.linspace(0, 2*np.pi, 181)
for lat in np.radians([-60, -30, 0, 30, 60]): ax.plot(np.cos(lat)*np.cos(u), np.cos(lat)*np.sin(u), np.sin(lat) + 0*u, color=grid_c, lw=0.6)
for lon in np.radians(np.arange(0, 180, 30)): ax.plot(np.cos(lon)*np.sin(u), np.sin(lon)*np.sin(u), np.cos(u), color=grid_c, lw=0.6)
w1 = np.cross(view, [0, 0, 1.0]); w1 /= np.linalg.norm(w1); w2 = np.cross(view, w1); ax.plot(*(np.outer(w1, np.cos(u)) + np.outer(w2, np.sin(u))), color=ink2, lw=0.6)   # outline
front = (view@P) > 0; Pc = np.concatenate([P, P[:, :1]], 1); fc = np.concatenate([front, front[:1]])
for sel, kw in ((~fc, dict(color=blue, lw=0.8, alpha=0.3)), (fc, dict(color=blue, lw=1.3))):                 # far side faint
    Q = np.where(sel[None, :], Pc, np.nan); ax.plot(Q[0], Q[1], Q[2], **kw)
ax.plot([0], [0], [1], "o", color=ink, ms=4); ax.text(0, 0, 1.13, r"$\overline{\mathbf{B}}$", color=ink, ha="center", va="bottom")
ax.plot([0], [0], [-1], "o", color=red, ms=4, alpha=1.0 if view[2] < 0 else 0.35); ax.text(0, 0, -1.13, r"$-\overline{\mathbf{B}}$", color=red, ha="center", va="top")
ax.set_xlim(-0.72, 0.72); ax.set_ylim(-0.72, 0.72); ax.set_zlim(-0.72, 0.72); ax.set_box_aspect((1, 1, 1)); ax.view_init(elev=10, azim=az + 35); ax.set_axis_off(); letter(ax, "(d)")
os.makedirs(a.out, exist_ok=True)
fig.savefig(os.path.join(a.out, a.name + ".pdf"), dpi=300); fig.savefig(os.path.join(a.out, a.name + ".png"), dpi=170); print("saved", a.name, "in", a.out)
