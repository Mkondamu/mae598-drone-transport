"""Plot the six-drone Gazebo M2 runs: paths, max error vs bound, min spacing."""
import sys

import matplotlib.pyplot as plt
import numpy as np

N, GOAL, R_FORM = 6, np.array([4.0, 2.0]), 1.5
ang = 2 * np.pi * np.arange(N) / N
TGT = GOAL + R_FORM * np.c_[np.cos(ang), np.sin(ang)]

logs = sys.argv[1:] or ["gazebo/m2_gazebo6_W0.csv", "gazebo/m2_gazebo6_W0.3.csv"]
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
for f, ls in zip(logs, ["-", "--", ":"]):
    with open(f) as fh:
        meta = dict(kv.split("=") for kv in fh.readline().lstrip("# ").split())
    k, W, dnom = float(meta["k"]), float(meta["W"]), float(meta["dnom"])
    R = np.loadtxt(f, delimiter=",", comments="#")
    t, e, d = R[:, 0], R[:, 15], R[:, 16]
    lab = f"W={W:g}"
    if f == logs[-1]:                                   # paths of the last run only
        for i in range(N):
            x, y = R[:, 1 + 2 * i], R[:, 2 + 2 * i]
            ax[0].plot(x, y, color=f"C{i}", lw=1, label=f"uav{i + 1}")
            ax[0].plot(x[0], y[0], "o", color=f"C{i}", ms=4)
            ax[0].plot(*TGT[i], "x", color=f"C{i}", ms=8)
        ax[0].plot(R[:, 13], R[:, 14], "k:", label="reference c(t)")
        ax[0].plot(*GOAL, "k*", ms=12)
        ax[0].set_title(f"(a) paths, {lab}")
    l, = ax[1].plot(t, e, ls, label=f"Gazebo max $\\|e_i\\|$, {lab}")
    bound = np.exp(-k * t) * e[0] + (W / k) * (1 - np.exp(-k * t))
    ax[1].plot(t, bound, ":", color=l.get_color(), lw=2, label=f"bound, {lab}")
    l, = ax[2].plot(t, d, ls, label=f"min distance, {lab}")
    ax[2].axhline(dnom - 2 * max(e[0], W / k), ls=":", lw=2, color=l.get_color(),
                  label=f"$d_0-2\\max(E_0,W/k)$, {lab}")
    late = t > 5
    print(f"{f}: E0 = {e[0]:.3f}, max e after 5 s = {e[late].max():.3f} (W/k={W / k:.3f}), "
          f"min dist = {d.min():.3f} (guarantee {dnom - 2 * max(e[0], W / k):.3f})")
ax[0].set(xlabel="x [m]", ylabel="y [m]")
ax[0].axis("equal")
ax[0].legend(fontsize=7)
ax[1].set(xlabel="t [s]", ylabel="error [m]", title="(b) formation error vs bound")
ax[1].legend(fontsize=7)
ax[2].set(xlabel="t [s]", ylabel="distance [m]", title="(c) smallest inter-drone distance")
ax[2].legend(fontsize=7)
fig.tight_layout()
fig.savefig("figures/m2_gazebo6.png", dpi=200)
print("saved figures/m2_gazebo6.png")
