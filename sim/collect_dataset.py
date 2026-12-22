"""Collect a sim depth dataset with NO driving: teleport the TB4 to random poses and save
one RGB + GT depth + K frame at each (same .npz format as capture_frame.py).

    source /opt/ros/jazzy/setup.bash
    python3 sim/collect_dataset.py --world depot --n 1500 --out data/sim/depot          # train world
    python3 sim/collect_dataset.py --world warehouse --n 200 --out data/sim/warehouse \
        --xlim -10 10 --ylim -24 4                                                         # held-out world

How: `gz service /world/<world>/set_pose` moves the robot model (level, random yaw), we wait
for the camera to show the new view, then keep the first RGB + depth pair whose stamps match.
A frame is REJECTED when the camera is obviously inside / against geometry:
  < 30% finite depth, or > 20% of pixels at the 0.3 m near-clip, or median depth < 0.5 m.
Default bounds are the depot building (map 30 x 15 m centred on the world origin; the
robot spawns at (-8, 0)). Some poses land inside shelves: the checks drop most of those.
Runs unattended: ~1 s per frame.
"""
import argparse
import math
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image

NS = "/rgbd_camera"


def to_numpy(msg: Image) -> np.ndarray:
    if msg.encoding in ("rgb8", "bgr8"):
        a = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, 3)
        return a[..., ::-1].copy() if msg.encoding == "bgr8" else a.copy()
    if msg.encoding == "32FC1":
        return np.frombuffer(msg.data, np.float32).reshape(msg.height, msg.width).copy()
    raise ValueError(f"unexpected encoding {msg.encoding}")


def stamp(msg) -> float:
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


class Grabber(Node):
    def __init__(self):
        super().__init__("mp1_collect")
        self.rgb = self.depth = self.K = None
        self.create_subscription(Image, f"{NS}/image", lambda m: setattr(self, "rgb", m), 2)
        self.create_subscription(Image, f"{NS}/depth_image", lambda m: setattr(self, "depth", m), 2)
        self.create_subscription(CameraInfo, f"{NS}/camera_info",
                                 lambda m: setattr(self, "K", np.array(m.k).reshape(3, 3)), 1)

    def fresh_pair(self, after_wall: float, timeout: float = 3.0):
        """First RGB + depth pair received after `after_wall` with matching stamps."""
        self.rgb = self.depth = None
        t0 = time.time()
        while time.time() - t0 < timeout:
            rclpy.spin_once(self, timeout_sec=0.05)
            if time.time() < after_wall or self.rgb is None or self.depth is None:
                continue
            if abs(stamp(self.rgb) - stamp(self.depth)) < 0.05:
                return to_numpy(self.rgb), to_numpy(self.depth)
            self.rgb = self.depth = None
        return None


def set_pose(world: str, robot: str, x: float, y: float, yaw: float) -> bool:
    req = (f'name: "{robot}", position: {{x: {x:.3f}, y: {y:.3f}, z: 0.0}}, '
           f'orientation: {{x: 0, y: 0, z: {math.sin(yaw / 2):.5f}, w: {math.cos(yaw / 2):.5f}}}')
    r = subprocess.run(["gz", "service", "-s", f"/world/{world}/set_pose", "--reqtype", "gz.msgs.Pose",
                        "--reptype", "gz.msgs.Boolean", "--timeout", "2000", "--req", req],
                       capture_output=True, text=True)
    return "data: true" in r.stdout


def usable(depth: np.ndarray) -> tuple[bool, str]:
    fin = np.isfinite(depth)
    if fin.mean() < 0.3:
        return False, "mostly empty"
    if (depth[fin] < 0.35).mean() > 0.2:
        return False, "against geometry"
    if np.median(depth[fin]) < 0.5:
        return False, "too close"
    return True, ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", default="depot")
    ap.add_argument("--robot", default="turtlebot4")
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--out", required=True)
    ap.add_argument("--xlim", nargs=2, type=float, default=[-14.0, 14.0])
    ap.add_argument("--ylim", nargs=2, type=float, default=[-6.5, 6.5])
    ap.add_argument("--settle", type=float, default=0.6, help="s to wait after teleport")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)
    rclpy.init()
    g = Grabber()
    while g.K is None:
        rclpy.spin_once(g, timeout_sec=0.1)
    saved, tries, t_start = len(list(out.glob("*.npz"))), 0, time.time()
    print(f"K fx={g.K[0, 0]:.1f}; resuming at {saved} frames" if saved else f"K fx={g.K[0, 0]:.1f}")
    while saved < a.n:
        tries += 1
        x, y, yaw = rng.uniform(*a.xlim), rng.uniform(*a.ylim), rng.uniform(-math.pi, math.pi)
        if not set_pose(a.world, a.robot, x, y, yaw):
            print(f"set_pose failed (world '{a.world}', robot '{a.robot}' right?)")
            time.sleep(1.0)
            continue
        pair = g.fresh_pair(time.time() + a.settle)
        if pair is None:
            continue
        rgb, depth = pair
        ok, why = usable(depth)
        if not ok:
            continue
        np.savez_compressed(out / f"{a.world}_{saved:05d}.npz", rgb=rgb, depth=depth, K=g.K,
                            pose=np.array([x, y, yaw]))
        saved += 1
        if saved % 50 == 0:
            el = time.time() - t_start
            print(f"{saved}/{a.n} saved ({tries} poses tried, {el / 60:.1f} min)")
    print(f"done: {saved} frames in {out}")
    g.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
