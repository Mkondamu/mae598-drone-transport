import argparse
import math
import threading
import time

import numpy as np
from gz.msgs10.boolean_pb2 import Boolean
from gz.msgs10.odometry_pb2 import Odometry
from gz.msgs10.twist_pb2 import Twist
from gz.transport13 import Node

# drone name in odometry topic, namespace in command topic
DRONES = [("x3", "X3"), ("X4", "X4")]
A = np.array([[0.0, 1.0], [1.0, 0.0]])      # adjacency: x3 <-> X4
B = np.array([1.0, 0.0])                     # pinning: only x3 informed
DELTA = np.array([[-1.0, 0.0], [1.0, 0.0]])  # formation offsets (2 m apart)
ALT = 2.0                                    # flight altitude [m]

p = argparse.ArgumentParser()
p.add_argument("--goal", type=float, nargs=2, default=[3.0, 2.0])
p.add_argument("--umax", type=float, default=2.0, help="speed limit [m/s]")
p.add_argument("--T", type=float, default=60.0, help="consensus phase [s]")
p.add_argument("--log", default="gazebo/m1_gazebo_log.csv")
args = p.parse_args()
xg = np.array(args.goal)

state = {}          # name -> (sim_time, x, y, z, yaw)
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
    t = s[0][0]
    P = np.array([[r[1], r[2], r[3]] for r in s])
    yaw = np.array([r[4] for r in s])
    return t, P, yaw


def send(i, vx, vy, vz, yaw):
    # MulticopterVelocityControl takes the command in the body frame,
    # so rotate the world-frame velocity by -yaw.
    m = Twist()
    m.linear.x = math.cos(yaw) * vx + math.sin(yaw) * vy
    m.linear.y = -math.sin(yaw) * vx + math.cos(yaw) * vy
    m.linear.z = vz
    pubs[i].publish(m)


def hover_all():
    _, P, yaw = read()
    for i in range(len(DRONES)):
        send(i, 0.0, 0.0, 0.0, yaw[i])


# 1. wait for odometry from both drones
t0 = time.time()
while len(state) < len(DRONES):
    if time.time() - t0 > 10:
        raise SystemExit(f"No odometry after 10 s, got {list(state)}. Is Gazebo playing?")
    time.sleep(0.1)
_, P, _ = read()
for (name, _), r in zip(DRONES, P):
    print(f"start {name}: x={r[0]:.2f} y={r[1]:.2f} z={r[2]:.2f}")

# 2. enable controllers (repeat: first messages can be lost before discovery)
for _ in range(10):
    for e in enables:
        b = Boolean()
        b.data = True
        e.publish(b)
    time.sleep(0.1)

try:
    # 3. take off to ALT, no xy motion
    print(f"taking off to {ALT} m ...")
    t0 = time.time()
    while time.time() - t0 < 15:
        _, P, yaw = read()
        for i in range(len(DRONES)):
            send(i, 0.0, 0.0, float(np.clip(1.0 * (ALT - P[i, 2]), -1, 1)), yaw[i])
        if np.all(np.abs(P[:, 2] - ALT) < 0.1):
            break
        time.sleep(0.05)
    hover_all()
    time.sleep(1.0)

    # 4. gain from the speed-limit controller
    M = np.diag(A.sum(1)) - A + np.diag(B)     # L + B
    lam = np.linalg.eigvalsh(M)
    lmin, lmax = lam[0], lam[-1]
    _, P, _ = read()
    z0 = np.linalg.norm(P[:, :2] - DELTA - xg)
    gamma = args.umax / (lmax * z0)
    print(f"lambda_min={lmin:.4f} lambda_max={lmax:.4f} ||z(0)||={z0:.3f} m")
    print(f"gamma={gamma:.4f}  predicted rate={gamma * lmin:.4f} 1/s  "
          f"time constant={1 / (gamma * lmin):.1f} s")

    # 5. consensus phase
    rows = []
    ts0 = None
    while True:
        ts, P, yaw = read()
        ts0 = ts if ts0 is None else ts0
        t = ts - ts0
        if t > args.T:
            break
        Y = P[:, :2] - DELTA                    # y_i = x_i - delta_i
        U = np.zeros_like(Y)
        for i in range(len(DRONES)):            # distributed law, per drone
            u = -B[i] * (Y[i] - xg)
            for j in range(len(DRONES)):
                u -= A[i, j] * (Y[i] - Y[j])
            U[i] = gamma * u
            vz = float(np.clip(1.0 * (ALT - P[i, 2]), -1, 1))
            send(i, U[i, 0], U[i, 1], vz, yaw[i])
        zn = np.linalg.norm(Y - xg)
        rows.append([t, *P.ravel(), zn, np.linalg.norm(U, axis=1).max()])
        time.sleep(0.05)
finally:
    hover_all()

R = np.array(rows)
hdr = (f"gamma={gamma:.6f} lmin={lmin:.6f} lmax={lmax:.6f} z0={z0:.6f} "
       f"goal={xg[0]},{xg[1]} umax={args.umax}\n"
       "t,x3x,x3y,x3z,x4x,x4y,x4z,znorm,umax_used")
np.savetxt(args.log, R, delimiter=",", header=hdr, fmt="%.5f")
bound = z0 * np.exp(-gamma * lmin * R[:, 0])
print(f"final ||z|| = {R[-1, 7]:.3f} m after {R[-1, 0]:.1f} s (bound {bound[-1]:.3f})")
print(f"max measured/bound = {np.max(R[:, 7] / bound):.3f}   "
      f"max speed used = {R[:, 8].max():.2f} m/s (limit {args.umax})")
print(f"saved {args.log}")
