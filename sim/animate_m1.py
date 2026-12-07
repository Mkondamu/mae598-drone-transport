import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sims import ring, line, complete, offsets  # noqa: E402  (same graph helpers as the plots)


def run(A, informed, xg, x0, delta, dt=0.01, T=20.0, drop=None):
    """Same law as sim_m1 in sims.py, vectorised, but it keeps every position for the video.
    u_i = -sum_j a_ij (y_i - y_j) - b_i (y_i - x_g),  y_i = x_i - delta_i."""
    n = len(A)
    x = x0.copy()
    alive = np.ones(n, bool)
    B = np.zeros(n)
    B[informed] = 1.0
    steps = int(T / dt)
    X = np.zeros((steps, n, 2))
    ALIVE = np.zeros((steps, n), bool)
    for s in range(steps):
        if drop is not None and s * dt >= drop[1]:
            alive[drop[0]] = False
        X[s] = x
        ALIVE[s] = alive
        Aa = A * np.outer(alive, alive)          # a failed drone loses all its links
        y = x - delta
        u = -(Aa.sum(1)[:, None] * y - Aa @ y) - B[:, None] * (y - xg)   # sum_j a_ij (y_i - y_j) = d_i y_i - (A y)_i
        u[~alive] = 0.0                          # a failed drone stops moving
        x = x + dt * u                           # forward Euler step of x' = u
    return X, ALIVE


def main():
    graph = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "ring"
    drop = (3, 8.0) if "--drop" in sys.argv else None
    T = float(sys.argv[sys.argv.index("--T") + 1]) if "--T" in sys.argv else 60.0   # long enough to settle
    builders = {"ring": ring, "line": line, "complete": complete}
    if graph not in builders:
        sys.exit(f"unknown graph '{graph}', use one of: {', '.join(builders)}")

    n, dt = 6, 0.01
    A = builders[graph](n)
    delta = offsets(n)
    xg = np.array([5.0, 3.0])
    x0 = np.random.default_rng(0).normal(0, 1.5, (n, 2))   # same first draw as sims.py
    X, ALIVE = run(A, [0], xg, x0, delta, dt=dt, T=T, drop=drop)

    stride = max(1, len(X) // 300)               # about 300 frames -> a 15 s video at 20 fps
    frames = list(range(0, len(X), stride))

    fig, ax = plt.subplots(figsize=(6, 6))
    lo = X.reshape(-1, 2).min(0) - 1.0
    hi = X.reshape(-1, 2).max(0) + 1.0
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    title = f"M1 pinning consensus, {graph} graph"
    if drop is not None:
        title += f", drone {drop[0] + 1} fails at t = {drop[1]:.0f} s"
    ax.set_title(title)

    targets = xg + delta
    ax.plot(targets[:, 0], targets[:, 1], "x", color="gray", label="target spots $x_g+\\delta_i$")
    ax.plot(*xg, "*", color="green", markersize=14, label="goal $x_g$ (payload centre)")

    edges = [(i, j) for i in range(n) for j in range(i + 1, n) if A[i, j] > 0]
    edge_lines = [ax.plot([], [], "-", color="lightsteelblue", lw=1)[0] for _ in edges]
    payload = plt.Polygon(np.zeros((3, 2)), closed=True, alpha=0.25, color="orange", label="payload")
    ax.add_patch(payload)
    drones = ax.scatter(X[0, :, 0], X[0, :, 1], s=60, zorder=3)
    labels = [ax.text(0, 0, str(i + 1), fontsize=8, zorder=4) for i in range(n)]
    clock = ax.text(0.02, 0.96, "", transform=ax.transAxes)
    ax.plot([], [], "o", color="red", label="informed drone (knows $x_g$)")
    ax.plot([], [], "o", color="tab:blue", label="other drones")
    if drop is not None:
        ax.plot([], [], "o", color="gray", label="failed drone")
    ax.legend(loc="lower right", fontsize=7)

    def update(k):
        s = frames[k]
        P, al = X[s], ALIVE[s]
        for (i, j), ln in zip(edges, edge_lines):
            visible = bool(al[i] and al[j])
            ln.set_visible(visible)
            if visible:
                ln.set_data([P[i, 0], P[j, 0]], [P[i, 1], P[j, 1]])
        payload.set_xy(P[al])                    # payload drawn between the drones that still hold it
        colors = ["gray" if not al[i] else ("red" if i == 0 else "tab:blue") for i in range(n)]
        drones.set_offsets(P)
        drones.set_facecolors(colors)
        for i, lab in enumerate(labels):
            lab.set_position((P[i, 0] + 0.08, P[i, 1] + 0.08))
        clock.set_text(f"t = {s * dt:.1f} s")
        return edge_lines + [payload, drones, clock] + labels

    anim = FuncAnimation(fig, update, frames=len(frames), interval=50)

    outdir = os.path.join(HERE, "..", "videos")
    os.makedirs(outdir, exist_ok=True)
    name = f"m1_{graph}" + ("_drop" if drop is not None else "")
    if FFMpegWriter.isAvailable():
        path = os.path.join(outdir, name + ".mp4")
        anim.save(path, writer=FFMpegWriter(fps=20))
    else:
        path = os.path.join(outdir, name + ".gif")
        anim.save(path, writer=PillowWriter(fps=20))
    print("saved", os.path.normpath(path))


if __name__ == "__main__":
    main()
