"""M2 common-reference formation with bounded wind on SIX Gazebo quadrotors.

Start Gazebo with gazebo/world_6.sdf (Manju's world: uav1..uav6 on a hexagon of
radius 3 m around (0, 0), payload box and pads at the goal (4, 2)), then
  python3 gazebo/m2_gazebo6.py --W 0
  python3 gazebo/m2_gazebo6.py --W 0.3
Use system python3 (conda OFF). Restart Gazebo between runs.

Every drone knows the moving reference c(t) = c0 + cdot*t and applies
  u_i = cdot - k (x_i - c - delta_i),
with the offsets delta_i on a hexagon of radius 1.5 m (so d0 = 1.5 m).
Phase 1 (forming, not logged): c = c0 is held still and there is no wind, so the
drones fly from the start hexagon (radius 3 m) to their formation slots.
Phase 2 (transport, logged, t = 0 here): c moves from c0 = (0, 0) to the goal
(4, 2) in T seconds and the bounded wind ||w_i|| <= W is added to every command.
Wind "pairs" (default): drones 1-2, 3-4, 5-6 are pushed straight toward each
other, the worst case of Theorem 4 for those pairs (bound d0 - 2W/k is tight).
Wind "inward": every drone is pushed toward the payload centre.
"""
import argparse
import math
import threading
import time

import numpy as np
from gz.msgs10.boolean_pb2 import Boolean
from gz.msgs10.odometry_pb2 import Odometry
from gz.msgs10.twist_pb2 import Twist
from gz.transport13 import Node

N = 6
GOAL = np.array([4.0, 2.0])     # must match make_world6.py
C0 = np.array([0.0, 0.0])       # drones start around (0, 0)
R_FORM = 1.5                    # must match make_world6.py
ALT = 2.0
ang = 2 * np.pi * np.arange(N) / N
DELTA = R_FORM * np.c_[np.cos(ang), np.sin(ang)]
D0 = min(np.linalg.norm(DELTA[i] - DELTA[j]) for i in range(N) for j in range(i + 1, N))

p = argparse.ArgumentParser()
p.add_argument("--k", type=float, default=1.0, help="formation gain")
p.add_argument("--W", type=float, default=0.3, help="wind magnitude [m/s], 0 = no wind")
p.add_argument("--wind", choices=["pairs", "inward"], default="pairs")
p.add_argument("--T", type=float, default=20.0, help="transport phase [s]")
p.add_argument("--form", type=float, default=25.0, help="max forming time [s]")
p.add_argument("--log", default=None)
args = p.parse_args()
cdot = (GOAL - C0) / args.T
log = args.log or f"gazebo/m2_gazebo6_W{args.W:g}.csv"

if args.wind == "pairs":
    WIND = np.zeros((N, 2))
    for a, b in [(0, 1), (2, 3), (4, 5)]:
        u = (DELTA[b] - DELTA[a]) / np.linalg.norm(DELTA[b] - DELTA[a])
        WIND[a], WIND[b] = args.W * u, -args.W * u
else:
    WIND = -args.W * DELTA / R_FORM

names = [f"uav{k + 1}" for k in range(N)]
state, lock = {}, threading.Lock()


def make_cb(name):
    def cb(msg):
        q = msg.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2))
        t = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nsec
        pos = msg.pose.position
        with lock:
            state[name] = (t, pos.x, pos.y, pos.z, yaw)
    return cb


node = Node()
pubs, enables = [], []
for nm in names:
    node.subscribe(Odometry, f"/model/{nm}/odometry", make_cb(nm))
    pubs.append(node.advertise(f"/{nm}/gazebo/command/twist", Twist))
    enables.append(node.advertise(f"/{nm}/enable", Boolean))


def read():
    with lock:
        s = [state[n] for n in names]
    return s[0][0], np.array([[r[1], r[2], r[3]] for r in s]), np.array([r[4] for r in s])


def send(i, vx, vy, vz, yaw):
    m = Twist()          # body-frame command: rotate world velocity by -yaw
    m.linear.x = math.cos(yaw) * vx + math.sin(yaw) * vy
    m.linear.y = -math.sin(yaw) * vx + math.cos(yaw) * vy
    m.linear.z = vz
    pubs[i].publish(m)


def hover_all():
    _, P, yaw = read()
    for i in range(N):
        send(i, 0.0, 0.0, 0.0, yaw[i])


def dmin_of(P):
    return min(np.linalg.norm(P[i, :2] - P[j, :2]) for i in range(N) for j in range(i + 1, N))


t0 = time.time()
while len(state) < N:
    if time.time() - t0 > 10:
        raise SystemExit(f"Odometry only from {sorted(state)} after 10 s. Is world_6.sdf playing?")
    time.sleep(0.1)
_, P, _ = read()
for nm, r in zip(names, P):
    print(f"start {nm}: x={r[0]:.2f} y={r[1]:.2f} z={r[2]:.2f}")

for _ in range(10):
    for e in enables:
        b = Boolean()
        b.data = True
        e.publish(b)
    time.sleep(0.1)

try:
    print(f"taking off to {ALT} m ...")
    t0 = time.time()
    while time.time() - t0 < 20:
        _, P, yaw = read()
        for i in range(N):
            send(i, 0.0, 0.0, float(np.clip(ALT - P[i, 2], -1, 1)), yaw[i])
        if np.all(np.abs(P[:, 2] - ALT) < 0.1):
            break
        time.sleep(0.05)
    hover_all()
    time.sleep(1.0)

    print("forming: c held at c0, no wind ...")
    t0, form_dmin = time.time(), np.inf
    while time.time() - t0 < args.form:
        _, P, yaw = read()
        E = P[:, :2] - C0 - DELTA
        form_dmin = min(form_dmin, dmin_of(P))
        for i in range(N):
            u = -args.k * E[i]
            sp = np.linalg.norm(u)
            if sp > 1.0:                               # gentle while forming
                u /= sp
            send(i, u[0], u[1], float(np.clip(ALT - P[i, 2], -1, 1)), yaw[i])
        if np.linalg.norm(E, axis=1).max() < 0.05:
            break
        time.sleep(0.05)
    print(f"formed in {time.time() - t0:.1f} s, max error {np.linalg.norm(E, axis=1).max():.3f} m, "
          f"min distance while forming {form_dmin:.2f} m")

    print(f"k={args.k} W={args.W} wind={args.wind} cdot=({cdot[0]:.3f},{cdot[1]:.3f})  "
          f"predicted ultimate bound W/k={args.W / args.k:.3f} m")
    print(f"d0={D0:.2f} m, spacing guarantee d0-2W/k = {D0 - 2 * args.W / args.k:.2f} m (after transient)")
    rows, ts0 = [], None
    while True:
        ts, P, yaw = read()
        ts0 = ts if ts0 is None else ts0
        t = ts - ts0
        if t > args.T:
            break
        c = C0 + cdot * t
        E = P[:, :2] - c - DELTA                       # e_i = x_i - c - delta_i
        for i in range(N):
            u = cdot - args.k * E[i]                   # M2 controller
            cmd = u + WIND[i]                          # drone receives u_i + w_i
            send(i, cmd[0], cmd[1], float(np.clip(ALT - P[i, 2], -1, 1)), yaw[i])
        rows.append([t, *P[:, :2].ravel(), c[0], c[1],
                     np.linalg.norm(E, axis=1).max(), dmin_of(P), P[:, 2].min()])
        time.sleep(0.05)
    # hold the final formation for a moment so the end state is visible
    t1 = time.time()
    while time.time() - t1 < 3:
        _, P, yaw = read()
        E = P[:, :2] - GOAL - DELTA
        for i in range(N):
            u = -args.k * E[i]
            send(i, u[0], u[1], float(np.clip(ALT - P[i, 2], -1, 1)), yaw[i])
        time.sleep(0.05)
finally:
    hover_all()

R = np.array(rows)
hdr = (f"k={args.k} W={args.W} wind={args.wind} cdot={cdot[0]:.5f},{cdot[1]:.5f} dnom={D0:.4f}\n"
       "t," + ",".join(f"x{k + 1},y{k + 1}" for k in range(N)) + ",cx,cy,emax,dmin,zmin")
np.savetxt(log, R, delimiter=",", header=hdr, fmt="%.5f")
late = R[:, 0] > 5
print(f"E0 = {R[0, 15]:.3f} m")
print(f"max ||e_i|| after t=5 s = {R[late, 15].max():.3f} m (W/k = {args.W / args.k:.3f})")
print(f"min distance = {R[:, 16].min():.3f} m (guarantee d0-2max(E0,W/k) = "
      f"{D0 - 2 * max(R[0, 15], args.W / args.k):.3f})")
print(f"lowest drone altitude = {R[:, 17].min():.2f} m")
print(f"saved {log}")
