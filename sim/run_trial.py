"""One navigation trial: send a goal, watch the robot, report success / time / clearance.

    source /opt/ros/jazzy/setup.bash
    python3 sim/run_trial.py --ahead 4 --pole-ahead 2 --label rule      # system python

Everything is in the ODOM frame: odometry starts at the spawn pose (world (-8, 0), facing +x),
so "ahead" = odom +x no matter how the 2D Pose Estimate was clicked (a wrong click once put the
goal and the assumed pole 168 deg off). Run it on a FRESH launch (robot still at spawn).
Spawn the pole 2 m ahead in Gazebo: world (-6, 0) = odom (2, 0).

Clearance = min distance from base_link (map frame, via TF/AMCL) to the pole centre, minus the
TB4 radius (0.17 m) and the pole radius (0.02 m). <= 0 means contact (a collision).
Prints one line to paste into DECISIONS #18.
"""
import argparse
import math
import time

import rclpy
from action_msgs.msg import GoalStatus
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.time import Time
from tf2_ros import Buffer, TransformListener

ROBOT_R, POLE_R = 0.17, 0.02


class Trial(Node):
    def __init__(self):
        super().__init__("mp1_trial")
        self.tf = Buffer()
        TransformListener(self.tf, self)
        self.client = ActionClient(self, NavigateToPose, "navigate_to_pose")

    def pose(self):
        """(x, y, yaw) of base_link in odom, or None if TF isn't ready."""
        try:
            tr = self.tf.lookup_transform("odom", "base_link", Time()).transform
        except Exception:
            return None
        q = tr.rotation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2))
        return tr.translation.x, tr.translation.y, yaw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ahead", type=float, default=4.0, help="goal distance straight ahead (m)")
    ap.add_argument("--pole-ahead", type=float, default=2.0, help="pole distance straight ahead (m)")
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--label", default="")
    a = ap.parse_args()

    rclpy.init()
    n = Trial()
    n.client.wait_for_server()
    start = None
    while start is None:                                   # wait for odom->base_link
        rclpy.spin_once(n, timeout_sec=0.1)
        start = n.pose()
    x0, y0, yaw0 = start
    if math.hypot(x0, y0) > 0.3 or abs(yaw0) > 0.2:
        print(f"WARNING: robot not at spawn (odom {x0:.2f}, {y0:.2f}, yaw {math.degrees(yaw0):.0f} deg): relaunch")
    gx, gy, pole = a.ahead, 0.0, (a.pole_ahead, 0.0)       # odom frame = world shifted to spawn
    print(f"start odom ({x0:.2f}, {y0:.2f}, yaw {math.degrees(yaw0):.0f} deg) -> goal ({gx:.2f}, 0), "
          f"pole at ({pole[0]:.2f}, 0)")
    goal = NavigateToPose.Goal()
    goal.pose.header.frame_id = "odom"                     # Nav2 transforms it to map itself
    goal.pose.pose.position.x, goal.pose.pose.position.y = gx, gy
    goal.pose.pose.orientation.w = 1.0
    fut = n.client.send_goal_async(goal)
    rclpy.spin_until_future_complete(n, fut)
    handle = fut.result()
    if not handle.accepted:
        print("goal rejected")
        return
    res_fut = handle.get_result_async()

    t0, min_clear, path, last = time.time(), math.inf, 0.0, None
    while not res_fut.done() and time.time() - t0 < a.timeout:
        rclpy.spin_once(n, timeout_sec=0.1)
        p = n.pose()
        if p:
            p = p[:2]
            d = math.dist(p, pole) - ROBOT_R - POLE_R
            min_clear = min(min_clear, d)
            if last:
                path += math.dist(p, last)
            last = p
    dt = time.time() - t0
    if res_fut.done():
        status = {GoalStatus.STATUS_SUCCEEDED: "SUCCEEDED", GoalStatus.STATUS_ABORTED: "ABORTED",
                  GoalStatus.STATUS_CANCELED: "CANCELED"}.get(res_fut.result().status, "OTHER")
    else:
        status = "TIMEOUT (stuck?)"
        handle.cancel_goal_async()
    print(f"TRIAL {a.label}: {status} | time {dt:.1f} s | path {path:.2f} m | "
          f"min clearance to pole {min_clear:+.2f} m ({'COLLISION' if min_clear <= 0 else 'no contact'})")
    n.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
