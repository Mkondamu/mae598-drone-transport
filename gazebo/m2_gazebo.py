"""M2 common-reference formation with bounded wind on two Gazebo quadrotors (x3, X4).

Run with Gazebo already playing multicopter_velocity_control.sdf.
Use system python3 with Gazebo's python bindings (conda/venv OFF).

Every drone knows the moving reference c(t) = c0 + cdot*t and applies
  u_i = cdot - k (x_i - c - delta_i)
A bounded "wind" w_i (||w_i|| <= W) is added to the command we send, so the
drone actually gets u_i + w_i, as in model M2. The wind pushes the drones
TOWARD each other (worst case for collisions).
Theory (single integrator): ||e_i(t)|| <= e^{-kt}||e_i(0)|| + (W/k)(1 - e^{-kt}),
and ||x_i - x_j|| >= ||delta_i - delta_j|| - ||e_i|| - ||e_j||.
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

DRONES = [("x3", "X3"), ("X4", "X4")]
DELTA = np.array([[0.0, -1.5], [0.0, 1.5]])   # offsets: 3 m apart along y
C0 = np.array([0.0, 1.5])                     # reference start = midpoint of the two drones
ALT = 2.0

p = argparse.ArgumentParser()
p.add_argument("--k", type=float, default=1.0, help="formation gain")
p.add_argument("--W", type=float, default=0.3, help="wind magnitude [m/s], 0 = no wind")
p.add_argument("--cdot", type=float, nargs=2, default=[0.3, 0.0], help="reference velocity")
p.add_argument("--T", type=float, default=30.0, help="transport phase [s]")
p.add_argument("--log", default=None)
args = p.parse_args()
cdot = np.array(args.cdot)
# wind toward each other: drone 1 pushed +y, drone 2 pushed -y
WIND = args.W * np.array([[0.0, 1.0], [0.0, -1.0]])
log = args.log or f"gazebo/m2_gazebo_W{args.W:g}.csv"

state = {}
lock = threading.Lock()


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
for name, ns in DRONES:
    node.subscribe(Odometry, f"/model/{name}/odometry", make_cb(name))
    pubs.append(node.advertise(f"/{ns}/gazebo/command/twist", Twist))
    enables.append(node.advertise(f"/{ns}/enable", Boolean))


def read():
    with lock:
        s = [state[n] for n, _ in DRONES]
    return s[0][0], np.array([[r[1], r[2], r[3]] for r in s]), np.array([r[4] for r in s])


def send(i, vx, vy, vz, yaw):
    # MulticopterVelocityControl takes body-frame commands: rotate by -yaw
    m = Twist()
    m.linear.x = math.cos(yaw) * vx + math.sin(yaw) * vy
    m.linear.y = -math.sin(yaw) * vx + math.cos(yaw) * vy
    m.linear.z = vz
    pubs[i].publish(m)


def hover_all():
    _, P, yaw = read()
    for i in range(len(DRONES)):
        send(i, 0.0, 0.0, 0.0, yaw[i])


t0 = time.time()
while len(state) < len(DRONES):
    if time.time() - t0 > 10:
        raise SystemExit(f"No odometry after 10 s, got {list(state)}. Is Gazebo playing?")
    time.sleep(0.1)
_, P, _ = read()
for (name, _), r in zip(DRONES, P):
    print(f"start {name}: x={r[0]:.2f} y={r[1]:.2f} z={r[2]:.2f}")

for _ in range(10):
    for e in enables:
        b = Boolean()
        b.data = True
        e.publish(b)
    time.sleep(0.1)

try:
    print(f"taking off to {ALT} m ...")
    t0 = time.time()
    while time.time() - t0 < 15:
        _, P, yaw = read()
        for i in range(len(DRONES)):
            send(i, 0.0, 0.0, float(np.clip(ALT - P[i, 2], -1, 1)), yaw[i])
        if np.all(np.abs(P[:, 2] - ALT) < 0.1):
            break
        time.sleep(0.05)
    hover_all()
    time.sleep(1.0)

    print(f"k={args.k} W={args.W} cdot={cdot.tolist()}  predicted ultimate bound W/k={args.W / args.k:.3f} m")
    print(f"spacing guarantee >= {np.linalg.norm(DELTA[0] - DELTA[1]):.2f} - 2*W/k = "
          f"{np.linalg.norm(DELTA[0] - DELTA[1]) - 2 * args.W / args.k:.2f} m (after transient)")
    rows, ts0 = [], None
    while True:
        ts, P, yaw = read()
        ts0 = ts if ts0 is None else ts0
        t = ts - ts0
        if t > args.T:
            break
        c = C0 + cdot * t
        E = P[:, :2] - c - DELTA                       # e_i = x_i - c - delta_i
        for i in range(len(DRONES)):
            u = cdot - args.k * E[i]                   # M2 controller
            cmd = u + WIND[i]                          # drone receives u_i + w_i
            send(i, cmd[0], cmd[1], float(np.clip(ALT - P[i, 2], -1, 1)), yaw[i])
        d = np.linalg.norm(P[0, :2] - P[1, :2])
        rows.append([t, *P.ravel(), c[0], c[1],
                     np.linalg.norm(E, axis=1).max(), d])
        time.sleep(0.05)
finally:
    hover_all()

R = np.array(rows)
hdr = (f"k={args.k} W={args.W} cdot={cdot[0]},{cdot[1]} dnom={np.linalg.norm(DELTA[0] - DELTA[1]):.4f}\n"
       "t,x3x,x3y,x3z,x4x,x4y,x4z,cx,cy,emax,dist")
np.savetxt(log, R, delimiter=",", header=hdr, fmt="%.5f")
late = R[:, 0] > 5
print(f"max ||e_i|| after t=5 s = {R[late, 9].max():.3f} m (W/k = {args.W / args.k:.3f})")
print(f"min distance = {R[:, 10].min():.3f} m")
print(f"saved {log}")
