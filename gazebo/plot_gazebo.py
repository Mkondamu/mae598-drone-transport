"""Plot the Gazebo M1 run: (a) top-view paths, (b) ||z(t)|| vs Theorem 1 bound."""
import sys

import matplotlib.pyplot as plt
import numpy as np

log = sys.argv[1] if len(sys.argv) > 1 else "gazebo/m1_gazebo_log.csv"
with open(log) as f:
    meta = dict(kv.split("=") for kv in f.readline().lstrip("# ").split())
R = np.loadtxt(log, delimiter=",", comments="#")
g, lmin, z0 = float(meta["gamma"]), float(meta["lmin"]), float(meta["z0"])
xg = np.array([float(v) for v in meta["goal"].split(",")])
t, zn = R[:, 0], R[:, 7]
k = t > 5                                   # skip the first 5 s (drones accelerating)
fit = -np.polyfit(t[k], np.log(zn[k]), 1)[0]
print(f"predicted rate gamma*lmin = {g * lmin:.4f} 1/s, fitted Gazebo rate = {fit:.4f} 1/s "
      f"({100 * fit / (g * lmin):.0f}% of predicted)")
print(f"||z|| at t=0,10,20,40,end: " + ", ".join(
    f"{np.interp(s, t, zn):.3f}" for s in [0, 10, 20, 40, t[-1]]))

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for k, (name, c, d) in enumerate([("x3 (informed)", "C0", -1), ("X4", "C1", 1)]):
    x, y = R[:, 1 + 3 * k], R[:, 2 + 3 * k]
    ax[0].plot(x, y, c, label=name)
    ax[0].plot(x[0], y[0], "o", color=c)
    ax[0].plot(xg[0] + d, xg[1], "x", color=c, ms=10)
ax[0].plot(*xg, "k*", ms=12, label="goal")
ax[0].set(xlabel="x [m]", ylabel="y [m]", title="(a) Gazebo paths (o start, x target)")
ax[0].axis("equal")
ax[0].legend()
ax[1].semilogy(t, zn, label=r"Gazebo $\|z(t)\|$")
ax[1].semilogy(t, z0 * np.exp(-g * lmin * t), "k--",
               label=r"Thm 1: $\|z(0)\|e^{-\gamma\lambda_{min}t}$")
ax[1].set(xlabel="t [s]", ylabel="error [m]", title="(b) error vs bound")
ax[1].legend()
fig.tight_layout()
fig.savefig("figures/m1_gazebo.png", dpi=200)
print("saved figures/m1_gazebo.png")
