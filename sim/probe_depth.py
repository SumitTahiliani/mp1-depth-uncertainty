"""Print what the sim depth camera reports in a small patch at the image centre.

Run with the SYSTEM python after sourcing ROS (not uv):
    source /opt/ros/jazzy/setup.bash
    python3 sim/probe_depth.py            # Ctrl-C to stop

Glass test: before spawning the pane you see the wall/floor behind; after, if the
depth camera models glass as solid, the centre depth drops to the pane's distance.
"""
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image

TOPIC = "/rgbd_camera/depth_image"
HALF = 5            # 11x11 patch around the centre


class Probe(Node):
    def __init__(self):
        super().__init__("probe_depth")
        self.create_subscription(Image, TOPIC, self.cb, 1)
        self.n = 0

    def cb(self, msg: Image):
        self.n += 1
        if self.n % 10:                      # ~1 line per second at 10 Hz
            return
        if msg.encoding == "32FC1":
            d = np.frombuffer(msg.data, dtype=np.float32).reshape(msg.height, msg.width)
        elif msg.encoding == "16UC1":        # millimetres
            d = np.frombuffer(msg.data, dtype=np.uint16).reshape(msg.height, msg.width) / 1000.0
        else:
            self.get_logger().warn(f"unexpected encoding {msg.encoding}")
            return
        cy, cx = msg.height // 2, msg.width // 2
        patch = d[cy - HALF:cy + HALF + 1, cx - HALF:cx + HALF + 1]
        finite = patch[np.isfinite(patch)]
        med = float(np.median(finite)) if finite.size else float("nan")
        print(f"centre depth median {med:.3f} m | min {np.nanmin(patch):.3f} | "
              f"non-finite {patch.size - finite.size}/{patch.size} | enc {msg.encoding}")


def main():
    rclpy.init()
    rclpy.spin(Probe())


if __name__ == "__main__":
    main()
