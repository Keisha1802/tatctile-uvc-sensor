"""ROS 2 topics of the whole hand (servo_grasp.py --ros). Publishes, at --ros-hz (default 20):

  /dg6/joint_states            sensor_msgs/JointState   id1..id6: position (rad), effort (servo load, Nm)
  /dg6/state                   std_msgs/String          JSON: mode, message, depth-ref, every finger (contact,
                                                        depth, load, contact centre, shear, twist, slip, state)
  /dg6/object                  std_msgs/String          JSON: shape, class probabilities, measured width /
                                                        diameter (only when measured), contact length, known name
  /dg6/finger<N>/contact       std_msgs/Bool
  /dg6/finger<N>/depth_mm      std_msgs/Float32
  /dg6/finger<N>/load_nm       std_msgs/Float32
  /dg6/finger<N>/depth_grid    std_msgs/Float32MultiArray (rows x cols gel depth map, mm, row-major)

Namespace: --ros-ns=/dg6. Needs a sourced ROS 2 (rclpy); without it the hand runs and says so once.
The tactile sensor program can publish its own per-camera topics too ('ros' after the '--')."""
import json
import math

import numpy as np


class HandROS:
    def __init__(self, ns="/dg6", log=print):
        self.ok = False
        self.log = log
        self.ns = "/" + ns.strip("/")
        try:
            import rclpy
            from sensor_msgs.msg import JointState
            from std_msgs.msg import Bool, Float32, Float32MultiArray, MultiArrayDimension, String
        except ImportError as e:
            log(f"[ROS] rclpy not found ({e}) - source ROS 2 first (e.g. source /opt/ros/humble/setup.bash); "
                "running without ROS topics")
            return
        self.M = dict(JointState=JointState, Bool=Bool, Float32=Float32, Float32MultiArray=Float32MultiArray,
                      MultiArrayDimension=MultiArrayDimension, String=String)
        if not rclpy.ok():
            rclpy.init()
        self.rclpy = rclpy
        self.node = rclpy.create_node("dg6_hand")
        P = self.node.create_publisher
        self.p_js = P(JointState, f"{self.ns}/joint_states", 10)
        self.p_state = P(String, f"{self.ns}/state", 10)
        self.p_obj = P(String, f"{self.ns}/object", 10)
        self.p_f = {}
        self.ok = True
        log(f"[ROS] publishing {self.ns}/joint_states, {self.ns}/state, {self.ns}/object, "
            f"{self.ns}/finger<N>/(contact|depth_mm|load_nm|depth_grid)")

    def _finger_pubs(self, fid):
        if fid not in self.p_f:
            P, M, b = self.node.create_publisher, self.M, f"{self.ns}/finger{fid}"
            self.p_f[fid] = dict(contact=P(M["Bool"], f"{b}/contact", 10), depth=P(M["Float32"], f"{b}/depth_mm", 10),
                                 load=P(M["Float32"], f"{b}/load_nm", 10),
                                 grid=P(M["Float32MultiArray"], f"{b}/depth_grid", 10))
        return self.p_f[fid]

    def publish(self, TS, decode_grid=None):
        """TS = the twin state of servo_grasp (twin_state() + shape)"""
        if not self.ok:
            return
        M = self.M
        try:
            js = M["JointState"]()
            js.header.stamp = self.node.get_clock().now().to_msg()
            J = TS.get("joints") or []
            js.name = [f"id{j['id']}" for j in J]
            js.position = [math.radians(float(j["deg"])) if j.get("deg") is not None else float("nan") for j in J]
            js.effort = [float(j["load"]) if j.get("load") is not None else float("nan") for j in J]
            self.p_js.publish(js)
            fingers = []
            for f in TS.get("fingers") or []:
                fingers.append({k: f.get(k) for k in ("id", "cam", "phase", "contact", "depth", "load", "cx", "cy",
                                                      "area", "force", "shear_x", "shear_y", "twist", "slip",
                                                      "flex_deg", "rot_deg", "closed", "state")})
                pf = self._finger_pubs(f["id"])
                pf["contact"].publish(M["Bool"](data=bool(f.get("contact"))))
                pf["depth"].publish(M["Float32"](data=float(f.get("depth") or 0.0)))
                pf["load"].publish(M["Float32"](data=float(f.get("load") or 0.0)))
                g = decode_grid(f.get("grid")) if (decode_grid and f.get("grid")) else None
                if g is not None:
                    g = np.asarray(g, np.float32)
                    a = M["Float32MultiArray"]()
                    d0, d1 = M["MultiArrayDimension"](), M["MultiArrayDimension"]()
                    d0.label, d0.size, d0.stride = "rows", int(g.shape[0]), int(g.size)
                    d1.label, d1.size, d1.stride = "cols", int(g.shape[1]), int(g.shape[1])
                    a.layout.dim = [d0, d1]
                    a.data = g.ravel().tolist()
                    pf["grid"].publish(a)
            self.p_state.publish(M["String"](data=json.dumps(dict(
                t=TS.get("t"), mode=TS.get("mode"), msg=TS.get("msg"), depth_ref=TS.get("depth_ref"),
                grip=TS.get("grip"), fingers=fingers), default=float)))
            SH = TS.get("shape") or {}
            self.p_obj.publish(M["String"](data=json.dumps(dict(
                valid=bool(SH.get("valid")), shape=SH.get("shape"), text=SH.get("text"),
                p_class=SH.get("p_class"), measured=bool(SH.get("measured")),
                size_mm=SH.get("d_mm") if SH.get("measured") else None, width=SH.get("width"),
                conf=SH.get("conf"), known=SH.get("known"), pads=SH.get("pads")), default=float)))
            self.rclpy.spin_once(self.node, timeout_sec=0.0)
        except Exception as e:                           # noqa: BLE001 - ROS must never stop the hand
            if not getattr(self, "_err", False):
                self._err = True
                self.log(f"[ROS] publish error (once): {e}")

    def close(self):
        if self.ok:
            try:
                self.node.destroy_node()
                self.rclpy.shutdown()
            except Exception:                            # noqa: BLE001
                pass
