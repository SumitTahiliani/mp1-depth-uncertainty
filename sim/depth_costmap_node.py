"""ROS 2 node: Gazebo RGB -> 3-seed ensemble depth + sigma -> point clouds for Nav2.

Run with the uv venv's python AFTER sourcing ROS (rclpy comes from /opt/ros, torch from .venv):
    source /opt/ros/jazzy/setup.bash
    cd ~/lerobot_workspace/mp1-depth-uncertainty
    .venv/bin/python sim/depth_costmap_node.py --mode rule      # or --mode plain

Per frame (camera 10 Hz; frames that arrive while busy are dropped, queue depth 1):
  1. predict (focal x0.855, bf16), sigma = T * sqrt(var_ale + var_epi)
  2. z_near = floor_scale  (1 dial)   z_far = floor_fit (2 dials)      [DECISIONS #16]
  3. rule:  mp1.costmap_rule.split_clouds -> /mp1/points_mark + /mp1/points_clear
     plain: mp1.costmap_rule.plain_cloud  -> /mp1/points_plain
Points are in the camera optical frame (header frame_id from the image); Nav2 transforms them
with TF. Nav2 must be launched with sim/params/nav2_mp1_<mode>.yaml so it listens to them.
READ CAREFULLY: the cloud packing in to_cloud() (PointCloud2 is just raw float32 bytes + a
field description).
"""

import argparse
import time

import numpy as np
import rclpy
import torch
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField

from mp1.costmap_rule import RuleConfig, plain_cloud, split_clouds
from mp1.ensemble import EnsembleModel
from mp1.scale_recovery import floor_fit, floor_scale
from mp1.sim_infer import predict

CKPTS = ["checkpoints/bnll_s0.ckpt", "checkpoints/bnll_s1.ckpt", "checkpoints/bnll_s2.ckpt"]
FIELDS = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
          for i, n in enumerate("xyz")]


def to_cloud(pts: np.ndarray, header) -> PointCloud2:
    msg = PointCloud2()
    msg.header = header
    msg.height, msg.width = 1, len(pts)
    msg.fields = FIELDS
    msg.is_bigendian = False
    msg.point_step, msg.row_step = 12, 12 * len(pts)
    msg.is_dense = True
    msg.data = np.ascontiguousarray(pts, dtype=np.float32).tobytes()
    return msg


class DepthCostmap(Node):
    def __init__(self, args):
        super().__init__("mp1_depth_costmap")
        self.args, self.K = args, None
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = EnsembleModel(args.ckpts).to(self.dev).eval()
        self.cfg = RuleConfig(cap=args.cap, stride=args.stride)
        names = ["points_mark", "points_clear"] if args.mode == "rule" else ["points_plain"]
        self.pubs = {n: self.create_publisher(PointCloud2, f"/mp1/{n}", 1) for n in names}
        self.create_subscription(CameraInfo, "/rgbd_camera/camera_info", self.on_info, 1)
        self.create_subscription(Image, "/rgbd_camera/image", self.on_image, qos_profile_sensor_data)
        self.last_log = 0.0
        self.get_logger().info(f"mode={args.mode} device={self.dev} T={args.temperature} "
                               f"cam_h={args.cam_height} cfg={self.cfg}")

    def on_info(self, msg: CameraInfo):
        self.K = np.array(msg.k, dtype=np.float64).reshape(3, 3)

    def on_image(self, msg: Image):
        if self.K is None:
            return
        t0 = time.perf_counter()
        rgb = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, 3)
        if msg.encoding == "bgr8":
            rgb = rgb[..., ::-1]
        raw = self.args.depth_mode == "raw"                     # sim-fine-tuned heads: no fixes
        mu, va, ve, _, _ = predict(self.model, np.ascontiguousarray(rgb), self.K[0, 0],
                                   "none" if raw else "scale", self.dev)
        sigma = self.args.temperature * np.sqrt(va + ve)
        pred = np.exp(mu)
        s, _ = floor_scale(pred, self.K, self.args.cam_height)   # raw: logged only (sanity ~1)
        z_near = pred if raw else s * pred
        header = msg.header
        if not header.frame_id:
            header.frame_id = self.args.frame
        if self.args.mode == "rule":
            if raw:
                z_far, b = z_near, 1.0                          # no compression left to veto
            else:
                a, b, _ = floor_fit(pred, self.K, self.args.cam_height)
                z_far = np.exp(a + b * mu)
            mark, clear = split_clouds(z_near, z_far, sigma, self.K, self.args.cam_height, self.cfg)
            self.pubs["points_mark"].publish(to_cloud(mark, header))
            self.pubs["points_clear"].publish(to_cloud(clear, header))
            info = f"s={s:.3f} b={b:.2f} mark={len(mark)} clear={len(clear)}"
        else:
            pts = plain_cloud(z_near, self.K, self.args.cap, self.args.stride)
            self.pubs["points_plain"].publish(to_cloud(pts, header))
            info = f"s={s:.3f} plain={len(pts)}"
        now = time.time()
        if now - self.last_log > 2.0:                  # log every 2 s, not every frame
            self.last_log = now
            self.get_logger().info(f"{info} | {1000 * (time.perf_counter() - t0):.0f} ms/frame "
                                   f"(frame {msg.header.frame_id})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["rule", "plain"], default="rule")
    ap.add_argument("--ckpts", nargs="+", default=CKPTS)
    ap.add_argument("--depth-mode", choices=["floor", "raw"], default="floor",
                    help="floor: NYU heads + x0.855 + floor scale/fit; raw: sim-fine-tuned heads")
    ap.add_argument("--temperature", type=float, default=2.04)
    ap.add_argument("--cam-height", type=float, default=0.24)
    ap.add_argument("--cap", type=float, default=1.5)
    ap.add_argument("--stride", type=int, default=4,
                    help="publish every n-th pixel per axis: 16x fewer points, keeps Nav2's "
                         "controller at its 20 Hz (it fell to 6.5 Hz with full clouds)")
    ap.add_argument("--frame", default="oakd_rgb_camera_optical_frame",
                    help="used only if the image header has no frame_id")
    args = ap.parse_args()
    rclpy.init()
    node = DepthCostmap(args)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
