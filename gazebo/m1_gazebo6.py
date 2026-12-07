"""M1 pinning consensus on six Gazebo quadrotors, with one drone failing.

Start Gazebo with gazebo/world_6.sdf (made by make_world6.py), then e.g.
  python3 gazebo/m1_gazebo6.py --topo ring
  python3 gazebo/m1_gazebo6.py --topo line
Use system python3 (conda OFF). Restart Gazebo between runs.

Same setup as the Python simulation: N = 6, offsets on a hexagon, only drone 1
informed, drone 4 (index 3) fails at t_drop: it stops talking to its neighbours
and lands. Ring: survivors stay connected -> keep converging (Theorem 2).
Line: drones 5 and 6 lose every path to drone 1 -> they stall.

Gain: the guaranteed speed-limit gain of Theorem 3 is very small for six drones
(time constant of minutes), so here gamma is fixed and each command is clipped
to u_max. The run reports how long the clipping was active.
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
R_FORM = 1.5
ALT = 2.0
ang = 2 * np.pi * np.arange(N) / N
DELTA = R_FORM * np.c_[np.cos(ang), np.sin(ang)]
B = np.zeros(N)
B[0] = 1.0                      # only drone 1 knows the goal

p = argparse.ArgumentParser()
p.add_argument("--topo", choices=["ring", "line"], default="ring")
p.add_argument("--gamma", type=float, default=1.0)
p.add_argument("--umax", type=float, default=1.5)
p.add_argument("--drop", type=int, default=3, help="index of failing drone, -1 = none")
p.add_argument("--tdrop", type=float, default=15.0)
p.add_argument("--T", type=float, default=60.0)
p.add_argument("--log", default=None)
args = p.parse_args()
log = args.log or f"gazebo/m1_gazebo6_{args.topo}.csv"

A = np.zeros((N, N))
for i in range(N - 1):
    A[i, i + 1] = A[i + 1, i] = 1
if args.topo == "ring":
    A[0, N - 1] = A[N - 1, 0] = 1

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

M = np.diag(A.sum(1)) - A + np.diag(B)
lam = np.linalg.eigvalsh(M)
print(f"{args.topo}: lambda_min={lam[0]:.4f} lambda_max={lam[-1]:.4f}  gamma={args.gamma}  "
      f"umax={args.umax}  drop drone {args.drop + 1} at t={args.tdrop}s")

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

    rows, ts0, clipped, steps = [], None, 0, 0
    alive = np.ones(N, bool)
    while True:
        ts, P, yaw = read()
        ts0 = ts if ts0 is None else ts0
        t = ts - ts0
        if t > args.T:
            break
        if args.drop >= 0 and t >= args.tdrop and alive[args.drop]:
            alive[args.drop] = False
            print(f"t={t:.1f}s: drone {args.drop + 1} failed (stops talking, lands)")
        Y = P[:, :2] - DELTA
        for i in range(N):
            if not alive[i]:
                send(i, 0.0, 0.0, -0.5, yaw[i])          # failed drone lands
                continue
            u = -B[i] * (Y[i] - GOAL)
            for j in range(N):
                if alive[j]:
                    u -= A[i, j] * (Y[i] - Y[j])
            u = args.gamma * u
            sp = np.linalg.norm(u)
            if sp > args.umax:
                u *= args.umax / sp
                clipped += 1
            steps += 1
            send(i, u[0], u[1], float(np.clip(ALT - P[i, 2], -1, 1)), yaw[i])
        err = np.linalg.norm(Y - GOAL, axis=1)
        live = np.where(alive)[0]
        dmin = min(np.linalg.norm(P[i, :2] - P[j, :2]) for i in live for j in live if i < j)
        rows.append([t, *P[:, :2].ravel(), err[alive].max(), np.linalg.norm(err[alive]), dmin])
        time.sleep(0.05)
finally:
    hover_all()

R = np.array(rows)
hdr = (f"topo={args.topo} gamma={args.gamma} umax={args.umax} drop={args.drop} tdrop={args.tdrop} "
       f"lmin={lam[0]:.6f}\n"
       "t," + ",".join(f"x{k + 1},y{k + 1}" for k in range(N)) + ",maxerr_alive,znorm_alive,dmin_alive")
np.savetxt(log, R, delimiter=",", header=hdr, fmt="%.5f")
k = R[:, 0] < args.tdrop
print(f"before failure: max error {R[0, 13]:.2f} -> {R[k, 13][-1]:.2f} m")
print(f"end (t={R[-1, 0]:.0f}s): max error of survivors = {R[-1, 13]:.3f} m")
for i in range(N):
    if i != args.drop:
        print(f"  drone {i + 1} final error = "
              f"{np.linalg.norm(np.array([R[-1, 1 + 2 * i], R[-1, 2 + 2 * i]]) - DELTA[i] - GOAL):.3f} m")
print(f"speed clipping active in {100 * clipped / max(steps, 1):.0f}% of commands; "
      f"min distance between live drones = {R[:, 15].min():.2f} m")
print(f"saved {log}")
