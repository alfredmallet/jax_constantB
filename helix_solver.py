"""Robust solver for the cot-parametrised helix chart c = C(x + (c/k) sin kz, y + (c/k)(1-cos kz)).
F(c) = c - C(foot(c)) is strictly increasing (F' = J > 0), so bracket + bisection, then Newton polish.
Plain fixed-point iteration is a contraction only for Lip(C) < k/2 and fails between k/2 and the sharp bound."""
import numpy as np
def solve_c(C, X, Y, Z, k, Cmax=None, nbis=60, nnewt=4):
    s, u = np.sin(k*Z)/k, (1-np.cos(k*Z))/k
    F = lambda c: c - C(X + c*s, Y + c*u)
    if Cmax is None:  # |c| <= max|C| on the relevant region; take a generous bracket from the seed values
        Cmax = 1.5*np.abs(C(X, Y)).max() + 2*np.abs(C(X, Y)).max()/k*(1+2*max(abs(s).max(), abs(u).max())*k) + 1.0
    lo, hi = np.full(X.shape, -Cmax), np.full(X.shape, Cmax)
    for _ in range(nbis):
        mid = 0.5*(lo+hi); pos = F(mid) > 0
        hi = np.where(pos, mid, hi); lo = np.where(pos, lo, mid)
    c = 0.5*(lo+hi); h = 1e-6
    for _ in range(nnewt):
        Fc = F(c); dF = (F(c+h)-F(c-h))/(2*h)
        c = c - Fc/dF
    return c
def field(C, k, X, Y, Z, **kw):
    th = np.arctan2(1.0, solve_c(C, X, Y, Z, k, **kw))
    return np.array([np.sin(th)*np.cos(k*Z), np.sin(th)*np.sin(k*Z), np.cos(th)]), th

def grad_field(C, k, X, Y, Z, h=1e-6, **kw):
    """Exact (implicit-differentiation) gradients: c_x = C_x/J, c_y = C_y/J, c_z = c (C_x cos kz + C_y sin kz)/J,
    all seed derivatives at the foot. Returns B, theta, grad(theta) (3,...), |grad B| and the residual V.grad(theta) = div B."""
    c = solve_c(C, X, Y, Z, k, **kw)
    s, u = np.sin(k*Z), 1-np.cos(k*Z); X0, Y0 = X + c*s/k, Y + c*u/k
    Cx = (C(X0+h, Y0)-C(X0-h, Y0))/(2*h); Cy = (C(X0, Y0+h)-C(X0, Y0-h))/(2*h)
    J = 1 - (Cx*s + Cy*u)/k
    gc = np.array([Cx/J, Cy/J, c*(Cx*np.cos(k*Z) + Cy*np.sin(k*Z))/J])
    th = np.arctan2(1.0, c); gth = -gc/(1+c*c)
    B = np.array([np.sin(th)*np.cos(k*Z), np.sin(th)*np.sin(k*Z), np.cos(th)])
    V = np.array([np.cos(th)*np.cos(k*Z), np.cos(th)*np.sin(k*Z), -np.sin(th)])
    div = np.sum(V*gth, 0)
    gradB = np.sqrt(np.sum(gth*gth, 0) + k*k*np.sin(th)**2)
    return B, th, gth, gradB, div, J
