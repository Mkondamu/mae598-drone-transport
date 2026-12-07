import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)

def laplacian(A):
    return np.diag(A.sum(1)) - A

def ring(n):
    A = np.zeros((n, n))
    for i in range(n):
        A[i, (i + 1) % n] = A[(i + 1) % n, i] = 1
    return A

def line(n):
    A = np.zeros((n, n))
    for i in range(n - 1):
        A[i, i + 1] = A[i + 1, i] = 1
    return A

def complete(n):
    return np.ones((n, n)) - np.eye(n)

def offsets(n, r=1.0):
    ang = 2 * np.pi * np.arange(n) / n
    return r * np.c_[np.cos(ang), np.sin(ang)]   # sums to zero -> payload at the center

# ---------- M1: pinning consensus ----------
def sim_m1(A, informed, xg, x0, delta, dt=0.01, T=20.0, drop=None, umax=None):
    """Euler integration. drop=(k, t_drop) removes drone k at t_drop (its edges vanish)."""
    n = len(A)
    x = x0.copy()
    alive = np.ones(n, bool)
    B = np.zeros(n); B[informed] = 1.0
    steps = int(T / dt)
    err = np.zeros(steps); t = np.arange(steps) * dt
    znorm = np.zeros(steps)
    for s in range(steps):
        if drop is not None and t[s] >= drop[1] and alive[drop[0]]:
            alive[drop[0]] = False
        Aa = A * np.outer(alive, alive)
        y = x - delta
        znorm[s] = np.linalg.norm((y - xg)[alive])
        u = np.zeros_like(x)
        for i in range(n):
            if not alive[i]:
                continue
            u[i] = -sum(Aa[i, j] * (y[i] - y[j]) for j in range(n)) - B[i] * (y[i] - xg)
            if umax is not None:
                nu = np.linalg.norm(u[i])
                if nu > umax:
                    u[i] *= umax / nu
        x = x + dt * u
        err[s] = np.max(np.linalg.norm((x - delta - xg)[alive], axis=1))
    return t, err, znorm

def lam_min(A, informed):
    B = np.zeros(len(A)); B[informed] = 1.0
    return np.linalg.eigvalsh(laplacian(A) + np.diag(B)).min()

# ---------- M2: common-reference formation ----------
def sim_m2(n, k, delta, x0, c0, cdot, wind=0.0, dt=0.01, T=10.0):
    x = x0.copy(); c = c0.copy()
    steps = int(T / dt); t = np.arange(steps) * dt
    emax = np.zeros(steps); dmin = np.zeros(steps)
    for s in range(steps):
        e = x - c - delta
        w = wind * np.array([np.cos(3 * t[s]), np.sin(3 * t[s])])  # |w| = wind exactly
        u = cdot - k * e
        x = x + dt * (u + w); c = c + dt * cdot
        emax[s] = np.max(np.linalg.norm(x - c - delta, axis=1))
        dd = [np.linalg.norm(x[i] - x[j]) for i in range(n) for j in range(i + 1, n)]
        dmin[s] = min(dd)
    return t, emax, dmin

if __name__ == "__main__":
    n = 6
    delta = offsets(n)
    xg = np.array([5.0, 3.0])
    x0 = rng.normal(0, 1.5, (n, 2))

    # M1 plot 1: error vs theory, three topologies
    plt.figure()
    for name, A in [("line", line(n)), ("ring", ring(n)), ("complete", complete(n))]:
        t, err, zn = sim_m1(A, [0], xg, x0, delta)
        lm = lam_min(A, [0])
        plt.semilogy(t, zn, label=f"{name} (lam_min={lm:.3f})")
        plt.semilogy(t, zn[0] * np.exp(-lm * t), "--", color="gray", lw=0.7)
        print(name, "max of ||z|| / bound =", round(np.max(zn / (zn[0] * np.exp(-lm * t))), 4))
    plt.xlabel("t"); plt.ylabel("team error ||z(t)||"); plt.title("M1: ||z(t)|| vs bound ||z(0)|| e^{-lam_min t} (dashed)")
    plt.legend(); plt.savefig("m1_topologies.png", dpi=150)

    # M1 plot 2: dropout, connected survivors (ring minus one) vs disconnected (line, drop a middle node, leader at an end)
    plt.figure()
    t, e1, _ = sim_m1(ring(n), [0], xg, x0, delta, drop=(3, 8.0))
    t, e2, _ = sim_m1(line(n), [0], xg, x0, delta, drop=(3, 8.0))
    plt.semilogy(t, e1, label="ring, drone 3 lost at t=8 (still connected)")
    plt.semilogy(t, e2, label="line, drone 3 lost at t=8 (disconnected)")
    plt.xlabel("t"); plt.ylabel("max error of surviving drones"); plt.legend(); plt.savefig("m1_dropout.png", dpi=150)

    # M2 plot: error and min spacing, with and without wind
    plt.figure(figsize=(9, 3.5))
    cdot = np.array([0.5, 0.2]); c0 = np.zeros(2)
    x0b = c0 + delta + rng.normal(0, 0.15, (n, 2))   # small initial errors: safe condition holds
    for wind in (0.0, 0.3):
        t, emax, dmin = sim_m2(n, 2.0, delta, x0b, c0, cdot, wind=wind)
        print(f"M2 wind={wind}: E0 = {emax[0]:.3f}, max |e| after t=2 s = {emax[t > 2].max():.3f}, "
              f"min distance = {dmin.min():.3f}")
        plt.subplot(1, 2, 1); plt.semilogy(t, emax, label=f"wind={wind}")
        plt.subplot(1, 2, 2); plt.plot(t, dmin, label=f"wind={wind}")
    plt.subplot(1, 2, 1); plt.xlabel("t"); plt.ylabel("max |e_i|"); plt.legend()
    plt.subplot(1, 2, 2); plt.xlabel("t"); plt.ylabel("min pairwise distance"); plt.legend()
    plt.tight_layout(); plt.savefig("m2_formation.png", dpi=150)

    for name, A in [("line", line(n)), ("ring", ring(n)), ("complete", complete(n))]:
        print(name, "lam_min(L+B) =", round(lam_min(A, [0]), 4))
    print("done: m1_topologies.png m1_dropout.png m2_formation.png")
