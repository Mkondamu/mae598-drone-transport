"""Plot Gazebo M2 runs (no wind and wind): paths, max error vs bound, spacing."""
import sys

import matplotlib.pyplot as plt
import numpy as np

logs = sys.argv[1:] or ["gazebo/m2_gazebo_W0.csv", "gazebo/m2_gazebo_W0.3.csv"]
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
for f in logs:
    with open(f) as fh:
        meta = dict(kv.split("=") for kv in fh.readline().lstrip("# ").split())
    k, W, dnom = float(meta["k"]), float(meta["W"]), float(meta["dnom"])
    R = np.loadtxt(f, delimiter=",", comments="#")
    t, e, d = R[:, 0], R[:, 9], R[:, 10]
    lab = f"W={W:g}"
    ax[0].plot(R[:, 1], R[:, 2], label=f"x3, {lab}")
    ax[0].plot(R[:, 4], R[:, 5], label=f"X4, {lab}")
    l, = ax[1].plot(t, e, label=f"Gazebo max $\\|e_i\\|$, {lab}")
    bound = np.exp(-k * t) * e[0] + (W / k) * (1 - np.exp(-k * t))
    ax[1].plot(t, bound, "--", color=l.get_color(), label=f"bound, {lab}")
    l, = ax[2].plot(t, d, label=f"distance, {lab}")
    ax[2].axhline(dnom - 2 * W / k, ls="--", color=l.get_color(), label=f"$d_0-2W/k$, {lab}")
    late = t > 5
    print(f"{f}: max e after 5 s = {e[late].max():.3f} (W/k={W / k:.3f}), min dist = {d.min():.3f}")
ax[0].plot(R[:, 7], R[:, 8], "k:", label="reference c(t)")
ax[0].set(xlabel="x [m]", ylabel="y [m]", title="(a) paths")
ax[0].legend(fontsize=7)
ax[1].set(xlabel="t [s]", ylabel="error [m]", title="(b) formation error vs bound")
ax[1].legend(fontsize=7)
ax[2].set(xlabel="t [s]", ylabel="distance [m]", title="(c) inter-drone distance")
ax[2].legend(fontsize=7)
fig.tight_layout()
fig.savefig("figures/m2_gazebo.png", dpi=200)
print("saved figures/m2_gazebo.png")
