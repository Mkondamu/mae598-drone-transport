"""Make gazebo/world_6.sdf: six X3 quadrotors + visual payload box and target pads.

Reads gazebo/world_base.sdf (copy of gz-sim8 multicopter_velocity_control.sdf),
copies its X3 <include> block six times with new names (uav1..uav6), new topic
namespaces and new start poses, and drops the X4 hexacopter so all six drones
are identical. Run from the repo root:  python3 gazebo/make_world6.py
"""
import math

N = 6
R_START = 3.0            # drones start on a hexagon of radius 3 m around (0, 0)
GOAL = (4.0, 2.0)        # payload goal (must match m1_gazebo6.py)
R_FORM = 1.5             # formation hexagon radius (must match m1_gazebo6.py)

src = open("gazebo/world_base.sdf").read()
a = src.index("<include>")                       # first include = X3
b = src.index("</include>", a) + len("</include>")
x3 = src[a:b]
c = src.index("<include>", b)                    # second include = X4 (removed)
d = src.index("</include>", c) + len("</include>")
assert "X4" in src[c:d] and "X3" in x3

drones = []
for k in range(N):
    ang = 2 * math.pi * k / N
    x, y = R_START * math.cos(ang), R_START * math.sin(ang)
    blk = x3.replace("<robotNamespace>X3</robotNamespace>",
                     f"<robotNamespace>uav{k + 1}</robotNamespace>")
    blk = blk.replace("<include>",
                      f"<include>\n      <name>uav{k + 1}</name>\n"
                      f"      <pose>{x:.3f} {y:.3f} 0.05 0 0 0</pose>", 1)
    drones.append(blk)

pads = []
for k in range(N):
    ang = 2 * math.pi * k / N
    x = GOAL[0] + R_FORM * math.cos(ang)
    y = GOAL[1] + R_FORM * math.sin(ang)
    pads.append(f"""        <visual name="pad{k + 1}">
          <pose>{x:.3f} {y:.3f} 0.01 0 0 0</pose>
          <geometry><box><size>0.4 0.4 0.02</size></box></geometry>
          <material><ambient>0.1 0.3 0.9 1</ambient><diffuse>0.1 0.3 0.9 1</diffuse></material>
        </visual>""")
markers = f"""
    <model name="markers">
      <static>true</static>
      <link name="vis">
        <visual name="payload_box">
          <pose>{GOAL[0]} {GOAL[1]} 0.3 0 0 0</pose>
          <geometry><box><size>0.6 0.6 0.6</size></box></geometry>
          <material><ambient>0.55 0.35 0.15 1</ambient><diffuse>0.55 0.35 0.15 1</diffuse></material>
        </visual>
{chr(10).join(pads)}
      </link>
    </model>
"""

out = src[:a] + "\n    ".join(drones) + markers + src[d:]   # X4 block (c..d) is left out
open("gazebo/world_6.sdf", "w").write(out)
print(f"wrote gazebo/world_6.sdf with {N} drones (uav1..uav{N}), goal {GOAL}")
