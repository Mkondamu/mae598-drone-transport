"""Plot the six-drone Gazebo runs (ring and line, drone 4 fails)."""
import matplotlib.pyplot as plt
import numpy as np

N, GOAL, R_FORM = 6, np.array([4.0, 2.0]), 1.5
ang = 2 * np.pi * np.arange(N) / N
TGT = GOAL + R_FORM * np.c_[np.cos(ang), np.sin(ang)]

fig, ax = plt.subplots(1, 3, figsize=(14, 4))
for col, topo in enumerate(["ring", "line"]):
    f = f"gazebo/m1_gazebo6_{topo}.csv"
    with open(f) as fh:
        meta = dict(kv.split("=") for kv in fh.readline().lstrip("# ").split())
    R = np.loadtxt(f, delimiter=",", comments="#")
    drop, tdrop = int(meta["drop"]), float(meta["tdrop"])
    for i in range(N):
        x, y = R[:, 1 + 2 * i], R[:, 2 + 2 * i]
        c = "gray" if i == drop else f"C{i}"
        ax[col].plot(x, y, color=c, lw=1)
        ax[col].plot(x[0], y[0], "o", color=c, ms=4)
        ax[col].plot(*TGT[i], "x", color=c, ms=8)
    ax[col].plot(*GOAL, "k*", ms=12)
    ax[col].set(title=f"({'ab'[col]}) {topo}: drone {drop + 1} fails at t={tdrop:g}s",
                xlabel="x [m]", ylabel="y [m]")
    ax[col].axis("equal")
    ax[2].semilogy(R[:, 0], R[:, 13], label=f"{topo}")
    print(f"{topo}: final max error of survivors {R[-1, 13]:.3f} m, "
          f"min live distance {R[:, 15].min():.2f} m")
ax[2].axvline(tdrop, color="k", ls=":", lw=1, label="failure")
ax[2].set(xlabel="t [s]", ylabel="max error of surviving drones [m]", title="(c) error of survivors")
ax[2].legend()
fig.tight_layout()
fig.savefig("figures/m1_gazebo6.png", dpi=200)
print("saved figures/m1_gazebo6.png")
