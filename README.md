# MAE 598 Final Project: Cooperative Payload Transport by Quadrotor Teams

Team: Manjunath Kondamu; Dhansukh Jaladi (ASU MAE 598 Multi-Robot Systems, Fall 2026)

- **M1 (Manjunath):** distributed pinning-consensus transport (only some drones know the goal)
- **M2 (Dhansukh):** common-reference formation transport under bounded wind

The report PDF is in `report/`.

## Folders

| Folder | What is in it |
|---|---|
| `sim/` | Python simulations of M1 and M2 (`sims.py`) and the M1 animations (`animate_m1.py`) |
| `gazebo/` | Gazebo Sim 8 worlds, controller scripts, logged runs (`*.csv`) and plot scripts |
| `figures/` | Every figure used in the report |

## Python simulations

```bash
pip install -r requirements.txt
python3 sim/sims.py
python3 sim/animate_m1.py
```

## Gazebo runs (Gazebo Sim 8 / Harmonic, Ubuntu 24.04 + ROS 2 Jazzy)

The scripts use the Gazebo Python bindings (`gz.transport13`, `gz.msgs10`). Use the system
`python3` (conda deactivated) and source ROS first so Python can find them:

```bash
source /opt/ros/jazzy/setup.bash
```

Start the world with `-r`, or the simulation starts paused.

| Run | World | Controller | Plot |
|---|---|---|---|
| M1, 2 drones | `gz sim -r gazebo/world_base.sdf` | `gazebo/m1_gazebo.py` | `gazebo/plot_gazebo.py` |
| M1, 6 drones, drone 4 fails | `gz sim -r gazebo/world_6.sdf` (made by `make_world6.py`) | `gazebo/m1_gazebo6.py --topo ring` or `--topo line` | `gazebo/plot_gazebo6.py` |
| M2, 2 drones | `gz sim -r gazebo/world_base.sdf` | `gazebo/m2_gazebo.py` | `gazebo/plot_m2_gazebo.py` |
| M2, 6 drones | `gz sim -r gazebo/world_6.sdf` | `gazebo/m2_gazebo6.py --W 0` and `--W 0.3` | `gazebo/plot_m2_gazebo6.py` |

Restart Gazebo between runs. Plot scripts run in any Python with numpy and matplotlib.

## Videos

- M1 Python animations: ring, line with drone failure (links in the report)
- M1 Gazebo: 2 drones; 6 drones ring and line (links in the report)
- M2 Gazebo: 2 drones without and with wind; 6 drones (links in the report)

## Credits

`gazebo/world_base.sdf` is a copy of the `multicopter_velocity_control.sdf` example that ships with
Gazebo Sim 8 (Apache 2.0 license). The X3/X4 drone models come from Gazebo Fuel (OpenRobotics).
Use of generative AI is described in the report.
