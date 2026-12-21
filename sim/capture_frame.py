"""Grab ONE RGB + ground-truth depth + intrinsics frame from the Gazebo TB4 camera
and save it as .npz, for running the depth network offline on sim images.

Run with the SYSTEM python after sourcing ROS (not uv):
    source /opt/ros/jazzy/setup.bash
    python3 sim/capture_frame.py outputs/sim_frames/pole_1m.npz

Saves: rgb (H,W,3) uint8, depth (H,W) float32 metres (inf = nothing hit),
       K (3,3) float64, stamp_rgb / stamp_depth (s) to check they're close.
"""
import sys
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
    if msg.encoding == "16UC1":
        return np.frombuffer(msg.data, np.uint16).reshape(msg.height, msg.width) / 1000.0
    raise ValueError(f"unexpected encoding {msg.encoding}")


class Capture(Node):
    def __init__(self, out: Path):
        super().__init__("capture_frame")
        self.out, self.got = out, {}
        self.create_subscription(Image, f"{NS}/image", lambda m: self.keep("rgb", m), 1)
        self.create_subscription(Image, f"{NS}/depth_image", lambda m: self.keep("depth", m), 1)
        self.create_subscription(CameraInfo, f"{NS}/camera_info", lambda m: self.keep("info", m), 1)

    def keep(self, key, msg):
        self.got[key] = msg
        if len(self.got) == 3:
            rgb, depth, info = self.got["rgb"], self.got["depth"], self.got["info"]
            t = lambda m: m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            self.out.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(self.out, rgb=to_numpy(rgb), depth=to_numpy(depth),
                                K=np.array(info.k, dtype=np.float64).reshape(3, 3),
                                stamp_rgb=t(rgb), stamp_depth=t(depth))
            d = to_numpy(depth)
            print(f"saved {self.out}: rgb {rgb.width}x{rgb.height} {rgb.encoding}, "
                  f"depth finite {np.isfinite(d).mean():.2f}, "
                  f"dt {abs(t(rgb) - t(depth)) * 1000:.0f} ms, fx {info.k[0]:.1f}")
            raise SystemExit


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs/sim_frames/frame.npz")
    rclpy.init()
    try:
        rclpy.spin(Capture(out))
    except SystemExit:
        pass
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
