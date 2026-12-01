"""Closed-form helix family (paper 1, Sec. 3): the tube reversal with the elliptic seed
C = a sqrt(1 + x^2 + y^2/2) - c0 (a=1.5, k=4, c0=4).
(a) B_z and B_perp in an x-y plane; (b) B_z and (B_x,B_z) on y=0; (c) profiles along x and y;
(d) field lines with the B_z = 0 surface (exactly the cylinder C(x,y) = 0, independent of z).
Also prints checks of the field on a sample of points: the smoothness bound, max||B|-1|, and div B two ways
(from the exact gradients, and by centred differences of the field itself).

    python helix_figure.py --out ../figures/paper1
"""
import argparse, os
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.integrate import solve_ivp
from matplotlib.patches import FancyArrowPatch
from mpl_toolkits.mplot3d import proj3d
from helix_solver import field, grad_field

p = argparse.ArgumentParser(); p.add_argument("--out", default="."); out = p.parse_args().out
a, k, c0, q, L = 1.5, 4.0, 4.0, 2.0, 6.0
C = lambda x, y: a*np.sqrt(1 + x*x + y*y/q) - c0
zper = 2*np.pi/k; nper = 2
Rx = np.sqrt((c0/a)**2 - 1); Ry = np.sqrt(q)*Rx          # semi-axes of the B_z = 0 ellipse
z_xy = zper/8                                             # the x-y plane shown (kz = pi/4)

# smoothness bound: sup(C_y + |grad C|) is approached as r -> infinity
t = np.linspace(0, 2*np.pi, 200001); D = np.cos(t)**2 + np.sin(t)**2/q
sup = a*((np.sin(t)/q + np.sqrt(np.cos(t)**2 + np.sin(t)**2/q**2))/np.sqrt(D)).max()
print(f"sup(C_y+|grad C|) = {sup:.4f} (= {sup/a:.4f} a), k = {k:g}, delta = {1-sup/k:.3f}")
print(f"B_z = 0 ellipse semi-axes: {Rx:.3f} (x), {Ry:.3f} (y); B_z(axis) = {(a-c0)/np.sqrt(1+(a-c0)**2):.3f}")
g = np.linspace(-L, L, 121); zz = np.arange(32)*zper/32; Xg, Yg, Zg = np.meshgrid(g, g, zz, indexing="ij")
Bg, _, _, gradB, dive, Jg = grad_field(C, k, Xg, Yg, Zg)
print(f"sampled: J_min = {Jg.min():.3f}, max|grad B| = {gradB.max():.3f}, max|V.grad theta| = {np.abs(dive).max():.1e}")
h = 1e-4; P = [Xg, Yg, Zg]; fd = 0.0                      # independent check: centred differences of B itself
for i in range(3):
    Pp = [v + h*(j == i) for j, v in enumerate(P)]; Pm = [v - h*(j == i) for j, v in enumerate(P)]
    fd = fd + (field(C, k, *Pp)[0][i] - field(C, k, *Pm)[0][i])/(2*h)
print(f"checks on {Xg.size} points: max||B|-1| = {np.abs(np.sqrt((Bg**2).sum(0)) - 1).max():.1e}, "
      f"max|div B| = {np.abs(dive).max():.1e} (exact gradients), {np.abs(fd).max():.1e} (centred differences, h = {h:g})")

ink, ink2, grid_c = "#0b0b0b", "#52514e", "#e6e5e1"
div_cmap = LinearSegmentedColormap.from_list("bwr_brand", ["#0d366b", "#2a78d6", "#f0efec", "#e34948", "#7a1f1f"])
plt.rcParams.update({"font.size": 9, "mathtext.fontset": "cm", "axes.labelcolor": ink, "xtick.color": ink2,
                     "ytick.color": ink2, "axes.edgecolor": ink2, "axes.linewidth": 0.6})
fig = plt.figure(figsize=(11, 6.8)); gs = fig.add_gridspec(2, 3, width_ratios=[1, 1.12, 1.55], hspace=0.42, wspace=0.38)
def title(ax, s): ax.set_title(s, loc="left", color=ink, fontsize=9.5)

n = 400; xs = np.linspace(-L, L, n); zs = np.linspace(0, nper*zper, n)
# (a) B_z in the x-y plane, arrows = B_perp
Xp, Yp = np.meshgrid(xs, xs, indexing="ij"); Bxy, _ = field(C, k, Xp, Yp, np.full_like(Xp, z_xy))
ax = fig.add_subplot(gs[0, 0])
im = ax.imshow(Bxy[2].T, origin="lower", extent=[-L, L, -L, L], cmap=div_cmap, vmin=-1, vmax=1)
qq = np.linspace(-L*0.92, L*0.92, 15); Xq, Yq = np.meshgrid(qq, qq, indexing="ij"); Bq, _ = field(C, k, Xq, Yq, np.full_like(Xq, z_xy))
ax.quiver(Xq, Yq, Bq[0], Bq[1], color=ink, scale=16, width=0.005, pivot="mid")
ax.plot(Rx*np.cos(t[::200]), Ry*np.sin(t[::200]), color=ink, lw=0.7, ls=":")
ax.set_xlabel("$x$"); ax.set_ylabel("$y$"); title(ax, "(a)")
# (b) B_z in the x-z plane, arrows = (B_x, B_z)
Xz, Zz = np.meshgrid(xs, zs, indexing="ij"); Bxz, _ = field(C, k, Xz, np.zeros_like(Xz), Zz)
ax = fig.add_subplot(gs[0, 1])
ax.imshow(Bxz[2].T, origin="lower", extent=[-L, L, 0, nper*zper], cmap=div_cmap, vmin=-1, vmax=1, aspect="auto"); ax.set_box_aspect(1)
qz = (np.arange(8) + 0.5)*nper*zper/8; Xq, Zq = np.meshgrid(qq, qz, indexing="ij"); Bq, _ = field(C, k, Xq, np.zeros_like(Xq), Zq)
ax.quiver(Xq, Zq, Bq[0], Bq[2], color=ink, scale=22, width=0.005, pivot="mid")
ax.set_xlabel("$x$"); ax.set_ylabel("$z$"); ax.set_yticks(np.arange(5)*zper/2)
ax.set_yticklabels(["0", r"$\pi/k$", r"$2\pi/k$", r"$3\pi/k$", r"$4\pi/k$"]); title(ax, "(b)")
cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03); cb.set_label(r"$B_z=\cos\theta$"); cb.outline.set_visible(False)
# (c) profiles along x and along y at kz = 0
ax = fig.add_subplot(gs[1, :2]); sl = np.linspace(-L, L, 600); o = np.zeros_like(sl)
for (xx, yy), ls, lab in [((sl, o), "-", "x"), ((o, sl), "--", "y")]:
    Bl, thl = field(C, k, xx, yy, o)
    ax.plot(sl, Bl[2], color="#0d366b", ls=ls, lw=1.6, label=rf"$B_z$ along ${lab}$")
    ax.plot(sl, np.sin(thl), color="#e34948", ls=ls, lw=1.6, label=rf"$|\mathbf{{B}}_\perp|$ along ${lab}$")
ax.set_ylim(-1.02, 1.02); ax.set_xlim(-L, L); ax.set_xlabel(r"distance from the axis along $x$ or $y$  ($kz=0$)")
ax.legend(fontsize=7.5, frameon=False, loc="center", bbox_to_anchor=(0.5, 0.42)); ax.grid(True, color=grid_c, lw=0.6); title(ax, "(c)")

# (d) field lines and the B_z = 0 surface
class Head3D(FancyArrowPatch):
    """Small filled arrowhead drawn in screen space, along the projected local tangent of a 3D line."""
    def __init__(self, p0, p1, color):
        super().__init__((0, 0), (0, 0), arrowstyle="-|>", mutation_scale=12, color=color, lw=0, shrinkA=0, shrinkB=0, zorder=10)
        self._p = np.array([p0, p1]).T
    def do_3d_projection(self, renderer=None):
        xs, ys, zs = proj3d.proj_transform(*self._p, self.axes.M)
        self.set_positions((xs[0], ys[0]), (xs[1], ys[1])); return zs.min()
ax3 = fig.add_subplot(gs[:, 2], projection="3d"); zl = 5.0
tt, zc = np.meshgrid(np.linspace(0, 2*np.pi, 80), np.linspace(-zl, zl, 2))
ax3.plot_surface(Rx*np.cos(tt), Ry*np.sin(tt), zc, color="#7d7c78", alpha=0.16, linewidth=0, shade=False)
for zc1 in (-zl, zl): ax3.plot(Rx*np.cos(t[::400]), Ry*np.sin(t[::400]), zc1, color=ink2, lw=0.6)
rhs = lambda s, p: field(C, k, *[np.array([v]) for v in p])[0][:, 0]
hit = lambda s, p: zl - abs(p[2]); hit.terminal = True
azim = -38; hx, hy = -np.sin(np.radians(azim)), np.cos(np.radians(azim))   # horizontal direction on the page
starts = [(0.0, 0.0), (1.2, 0.0), (0.0, 2.2), (-1.0, -1.5), (3.6, 0.0), (0.0, 4.6), (-3.2, -3.2), (-4.5, 1.5)]
for (x0, y0) in starts:
    col = "#e34948" if C(x0, y0) < 0 else "#2a78d6"
    for sgn in (1, -1):
        sol = solve_ivp(lambda s, p: sgn*rhs(s, p), [0, 40], [x0, y0, 0.0], max_step=0.02, rtol=1e-8, events=hit)
        P = sol.y
        if sgn == 1:   # end the line where its tangent is closest to vertical as seen on the page (within the last carrier period), then add an arrowhead
            tan = np.gradient(P, axis=1); tan /= np.linalg.norm(tan, axis=0)
            last = np.where(np.abs(P[2]) > zl - zper)[0]; j = last[np.argmin(np.abs(tan[0, last]*hx + tan[1, last]*hy))]
            P = P[:, :j+1]; e, tv = P[:, -1], tan[:, j]
            ax3.add_artist(Head3D(e - 0.15*tv, e + 0.35*tv, color=col))   # tip beyond the line end, so the line stops inside the head
        ax3.plot(*P, color=col, lw=1.2)
    ax3.scatter([x0], [y0], [0], color=col, s=10)
ax3.set_xlim(-L, L); ax3.set_ylim(-L, L); ax3.set_zlim(-zl, zl); ax3.set_box_aspect((1, 1, 1.15)); ax3.view_init(elev=24, azim=azim)
for axis in (ax3.xaxis, ax3.yaxis, ax3.zaxis): axis.pane.fill = False
ax3.tick_params(labelsize=7, pad=-2); ax3.set_xlabel("$x$", labelpad=-6); ax3.set_ylabel("$y$", labelpad=-6); ax3.set_zlabel("$z$", labelpad=-8)
ax3.set_title("(d)", loc="left", color=ink, fontsize=9.5)

os.makedirs(out, exist_ok=True)
fig.savefig(os.path.join(out, "tube_phi.png"), dpi=170, bbox_inches="tight"); fig.savefig(os.path.join(out, "tube_phi.pdf"), bbox_inches="tight"); print("saved tube_phi in", out)
