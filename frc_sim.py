"""
High-Fidelity Pure-NumPy FRC Swerve Drive Gymnasium Environment.

Features:
- Exact Blue-Alliance WPILib field coordinate system (16.54 m x 8.21 m)
- Oriented Bounding Box (OBB) collision physics for rectangular robot
  (24.55 in width along Y x 18.55 in length along X, front +X intake, rear -X shooter)
- Traction-circle acceleration limits, battery voltage sag, high-G lateral slip,
  and FIFO command latency buffers (20-60 ms)
- Realistic dual-Limelight (front +X / rear -X) MegaTag2 AprilTag visibility,
  FOV, obstacle occlusion, spin-rate rejection, latency, and wheel-odometry drift
- Active moving defense robots (0, 1, or 2 per episode) that intercept robot path
- Goal-conditioned 22-float normalized observation vector & 5D continuous action space
  supporting DriveToPose (0), IntakePiece (1), ScorePiece (2), and PassPiece (3)
  plus explicit Open Intake / Close Intake / Shoot / Pass mechanism commands.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
import yaml
from gymnasium import spaces

# Task Mode Constants
MODE_DRIVE_TO_POSE = 0
MODE_INTAKE_PIECE = 1
MODE_SCORE_PIECE = 2
MODE_PASS_PIECE = 3

TASK_MODE_NAMES = {
    MODE_DRIVE_TO_POSE: "DriveToPose",
    MODE_INTAKE_PIECE: "IntakePiece",
    MODE_SCORE_PIECE: "ScorePiece",
    MODE_PASS_PIECE: "PassPiece",
}

# Mechanism Action Constants
MECH_IDLE = 0
MECH_OPEN_INTAKE = 1
MECH_CLOSE_INTAKE = 2
MECH_SHOOT = 3
MECH_PASS = 4

MECH_ACTION_NAMES = {
    MECH_IDLE: "IDLE",
    MECH_OPEN_INTAKE: "OPEN_INTAKE",
    MECH_CLOSE_INTAKE: "CLOSE_INTAKE",
    MECH_SHOOT: "SHOOT",
    MECH_PASS: "PASS",
}

OBS_DIM = 22
ACTION_DIM = 5


def wrap_angle(angle_rad: float) -> float:
    """Wrap angle to [-pi, pi]."""
    return (angle_rad + math.pi) % (2.0 * math.pi) - math.pi


# Swerve Motor Presets (12V manufacturer specs: free_rpm, stall_torque_nm, stall_current_a, free_current_a)
MOTOR_SPECS: Dict[str, Tuple[float, float, float, float]] = {
    "kraken_x60_foc": (5800.0, 9.37, 483.0, 2.0),
    "kraken_x60": (6000.0, 7.09, 366.0, 2.0),
    "falcon_500": (6380.0, 4.69, 257.0, 1.5),
    "neo_vortex": (6784.0, 3.60, 211.0, 3.6),
    "neo": (5676.0, 2.60, 105.0, 1.8),
}

# Swerve Module Gear Ratio Presets: (drive_gear_ratio, steer_gear_ratio)
MODULE_RATIOS: Dict[str, Tuple[float, float]] = {
    "mk4i_l1": (8.14, 21.428),
    "mk4i_l2": (6.75, 21.428),
    "mk4i_l3": (6.12, 21.428),
    "mk4n_l2": (5.90, 18.75),
    "mk4n_l3": (5.36, 18.75),
}


def load_robot_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """Load robot_config.yaml from given path or module directory."""
    if config_path is None:
        config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "robot_config.yaml")
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@dataclass
class StaticObstacle:
    """Pre-parsed static field obstacle for fast collision & sensor queries."""
    name: str
    is_circle: bool
    x: float
    y: float
    radius: float = 0.0
    half_x: float = 0.0
    half_y: float = 0.0

    @property
    def bounding_radius(self) -> float:
        return self.radius if self.is_circle else math.hypot(self.half_x, self.half_y)


@dataclass
class AprilTagAnchor:
    """Field AprilTag position and outward normal yaw."""
    tag_id: int
    x: float
    y: float
    yaw_rad: float


def parse_static_obstacles(cfg: Dict[str, Any]) -> List[StaticObstacle]:
    """Parse static obstacles from YAML dictionary into flat dataclasses."""
    obstacles: List[StaticObstacle] = []
    for item in cfg.get("field", {}).get("static_obstacles", []):
        shape = str(item.get("shape", "circle")).lower()
        if shape == "circle":
            obstacles.append(
                StaticObstacle(
                    name=str(item.get("name", "circle_obs")),
                    is_circle=True,
                    x=float(item["x"]),
                    y=float(item["y"]),
                    radius=float(item["radius"]),
                )
            )
        else:
            obstacles.append(
                StaticObstacle(
                    name=str(item.get("name", "box_obs")),
                    is_circle=False,
                    x=float(item["x"]),
                    y=float(item["y"]),
                    half_x=float(item["half_x"]),
                    half_y=float(item["half_y"]),
                )
            )
    return obstacles


def parse_apriltags(cfg: Dict[str, Any], base_dir: Optional[str] = None) -> List[AprilTagAnchor]:
    """
    Parse AprilTag landmarks. If `field.apriltag_layout_file` exists locally
    (e.g., WPILib's official 2026-rebuilt-welded.json), load all 32 official tags
    and field dimensions from it; otherwise use `field.apriltags` from YAML.
    """
    field_cfg = cfg.get("field", {})
    layout_file = field_cfg.get("apriltag_layout_file")
    if layout_file:
        candidates = [str(layout_file)]
        if base_dir:
            candidates.append(os.path.join(base_dir, str(layout_file)))
        candidates.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), str(layout_file)))
        for path in candidates:
            if os.path.exists(path):
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if "field" in data:
                    field_cfg["length_m"] = float(data["field"].get("length", field_cfg["length_m"]))
                    field_cfg["width_m"] = float(data["field"].get("width", field_cfg["width_m"]))
                tags: List[AprilTagAnchor] = []
                for t in data.get("tags", []):
                    p = t["pose"]["translation"]
                    q = t["pose"]["rotation"]["quaternion"]
                    qw, qx, qy, qz = float(q["W"]), float(q["X"]), float(q["Y"]), float(q["Z"])
                    yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
                    tags.append(AprilTagAnchor(tag_id=int(t["ID"]), x=float(p["x"]), y=float(p["y"]), yaw_rad=yaw))
                if tags:
                    return tags

    tags = []
    for item in field_cfg.get("apriltags", []):
        tags.append(
            AprilTagAnchor(
                tag_id=int(item["id"]),
                x=float(item["x"]),
                y=float(item["y"]),
                yaw_rad=float(item["yaw_rad"]),
            )
        )
    return tags


def decode_policy_action(
    action: np.ndarray,
    task_mode: int,
    has_piece: bool,
    max_vel: float,
    max_omega: float,
    action_threshold: float = 0.25,
    require_has_piece_for_shoot_pass: bool = True,
) -> Dict[str, Any]:
    """
    Decode normalized 5D policy action [-1, 1]^5 into physical drive velocities
    and explicit mechanism commands (Open Intake, Close Intake, Shoot, Pass).
    """
    vx = float(np.clip(action[0], -1.0, 1.0)) * max_vel
    vy = float(np.clip(action[1], -1.0, 1.0)) * max_vel
    omega = float(np.clip(action[2], -1.0, 1.0)) * max_omega
    intake_sig = float(action[3])
    shoot_sig = float(action[4])

    open_intake = False
    close_intake = False
    shoot = False
    pass_piece = False
    mech_action = MECH_IDLE

    # Shoot/Pass take priority in Score/Pass modes when commanded and piece is held
    can_fire = (not require_has_piece_for_shoot_pass) or has_piece
    if shoot_sig > action_threshold and can_fire:
        if task_mode == MODE_SCORE_PIECE:
            shoot = True
            mech_action = MECH_SHOOT
        elif task_mode == MODE_PASS_PIECE:
            pass_piece = True
            mech_action = MECH_PASS

    if mech_action == MECH_IDLE:
        if intake_sig > action_threshold:
            open_intake = True
            mech_action = MECH_OPEN_INTAKE
        elif intake_sig < -action_threshold:
            close_intake = True
            mech_action = MECH_CLOSE_INTAKE

    trigger_mechanism = bool(open_intake or shoot or pass_piece)
    return {
        "vx": vx,
        "vy": vy,
        "omega": omega,
        "mechanism_action": mech_action,
        "open_intake": open_intake,
        "close_intake": close_intake,
        "shoot": shoot,
        "pass_piece": pass_piece,
        "trigger_mechanism": trigger_mechanism,
    }


def _compute_obstacle_threats(
    rx: float,
    ry: float,
    cos_th: float,
    sin_th: float,
    rvx_field: float,
    rvy_field: float,
    robot_radius_approx: float,
    static_obstacles: List[StaticObstacle],
    dynamic_obstacles: List[Tuple[float, float, float, float, float]],
    sensor_range: float,
    max_vel: float,
) -> Tuple[float, float, float, float, float, float]:
    """
    Compute the 2 closest obstacle threats (from static field obstacles + active
    dynamic opponents) in robot frame:
        (obs1_px, obs1_py, obs1_closing, obs2_px, obs2_py, obs2_closing)
    where closeness = max(0, 1 - surface_dist / sensor_range).
    If no obstacles are within sensor_range, all 6 floats are 0.0.
    """
    best1_dist = sensor_range
    best1_vals = (0.0, 0.0, 0.0)
    best2_dist = sensor_range
    best2_vals = (0.0, 0.0, 0.0)

    # Check static obstacles
    for obs in static_obstacles:
        dx = obs.x - rx
        dy = obs.y - ry
        if obs.is_circle:
            center_dist = math.hypot(dx, dy)
            surf_dist = max(0.0, center_dist - obs.radius - robot_radius_approx)
            ux, uy = (dx / center_dist, dy / center_dist) if center_dist > 1e-6 else (1.0, 0.0)
        else:
            # Closest point on box in world frame
            cx = min(max(rx, obs.x - obs.half_x), obs.x + obs.half_x)
            cy = min(max(ry, obs.y - obs.half_y), obs.y + obs.half_y)
            bdx = cx - rx
            bdy = cy - ry
            bdist = math.hypot(bdx, bdy)
            if bdist > 1e-6:
                surf_dist = max(0.0, bdist - robot_radius_approx)
                ux, uy = bdx / bdist, bdy / bdist
            else:
                surf_dist = 0.0
                cdx, cdy = obs.x - rx, obs.y - ry
                cdist = math.hypot(cdx, cdy)
                ux, uy = (cdx / cdist, cdy / cdist) if cdist > 1e-6 else (1.0, 0.0)

        if surf_dist < best2_dist:
            closeness = 1.0 - surf_dist / sensor_range
            # Rotate unit direction into robot frame
            ux_r = cos_th * ux + sin_th * uy
            uy_r = -sin_th * ux + cos_th * uy
            # Closing speed = dot(robot_vel - obs_vel, dir_to_obs)
            closing = (rvx_field * ux + rvy_field * uy) / max_vel
            closing = max(-1.5, min(1.5, closing))
            vals = (closeness * ux_r, closeness * uy_r, closing)
            if surf_dist < best1_dist:
                best2_dist = best1_dist
                best2_vals = best1_vals
                best1_dist = surf_dist
                best1_vals = vals
            else:
                best2_dist = surf_dist
                best2_vals = vals

    # Check dynamic opponent obstacles: (ox, oy, ovx, ovy, radius)
    for ox, oy, ovx, ovy, orad in dynamic_obstacles:
        dx = ox - rx
        dy = oy - ry
        center_dist = math.hypot(dx, dy)
        surf_dist = max(0.0, center_dist - orad - robot_radius_approx)
        if surf_dist < best2_dist:
            ux, uy = (dx / center_dist, dy / center_dist) if center_dist > 1e-6 else (1.0, 0.0)
            closeness = 1.0 - surf_dist / sensor_range
            ux_r = cos_th * ux + sin_th * uy
            uy_r = -sin_th * ux + cos_th * uy
            rel_vx = rvx_field - ovx
            rel_vy = rvy_field - ovy
            closing = max(-1.5, min(1.5, (rel_vx * ux + rel_vy * uy) / max_vel))
            vals = (closeness * ux_r, closeness * uy_r, closing)
            if surf_dist < best1_dist:
                best2_dist = best1_dist
                best2_vals = best1_vals
                best1_dist = surf_dist
                best1_vals = vals
            else:
                best2_dist = surf_dist
                best2_vals = vals

    return (*best1_vals, *best2_vals)


def build_observation(
    rx: float,
    ry: float,
    rtheta: float,
    rvx_field: float,
    rvy_field: float,
    romega: float,
    goal_x: float,
    goal_y: float,
    goal_heading: float,
    task_mode: int,
    has_piece: bool,
    intake_open: bool,
    field_length: float,
    field_width: float,
    max_vel: float,
    max_omega: float,
    robot_radius_approx: float,
    static_obstacles: List[StaticObstacle],
    dynamic_obstacles: List[Tuple[float, float, float, float, float]],
    sensor_range: float,
    out: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Build the exact 22-float normalized observation vector shared across
    simulation training, visualization, and real-robot NT4 deployment.

    Indices:
      [0]  goal_dx_robot / 8.0      (clipped [-1.5, 1.5])
      [1]  goal_dy_robot / 8.0      (clipped [-1.5, 1.5])
      [2]  min(goal_dist / 1.5, 1.0) fine proximity signal
      [3]  cos(goal_heading - rtheta)
      [4]  sin(goal_heading - rtheta)
      [5]  vx_robot / max_vel
      [6]  vy_robot / max_vel
      [7]  omega / max_omega
      [8]  2 * rx / field_length - 1
      [9]  2 * ry / field_width - 1
      [10] cos(rtheta)
      [11] sin(rtheta)
      [12] has_piece (0.0 or 1.0)
      [13] intake_open (0.0 or 1.0)
      [14] task_mode_bit0
      [15] task_mode_bit1
      [16] obs1_prox_x_robot
      [17] obs1_prox_y_robot
      [18] obs1_closing_vel_norm
      [19] obs2_prox_x_robot
      [20] obs2_prox_y_robot
      [21] obs2_closing_vel_norm
    """
    if out is None:
        out = np.empty(OBS_DIM, dtype=np.float32)

    cos_th = math.cos(rtheta)
    sin_th = math.sin(rtheta)

    gdx_f = goal_x - rx
    gdy_f = goal_y - ry
    gdist = math.hypot(gdx_f, gdy_f)

    gdx_r = cos_th * gdx_f + sin_th * gdy_f
    gdy_r = -sin_th * gdx_f + cos_th * gdy_f
    herr = wrap_angle(goal_heading - rtheta)

    vx_r = cos_th * rvx_field + sin_th * rvy_field
    vy_r = -sin_th * rvx_field + cos_th * rvy_field

    o1x, o1y, o1c, o2x, o2y, o2c = _compute_obstacle_threats(
        rx,
        ry,
        cos_th,
        sin_th,
        rvx_field,
        rvy_field,
        robot_radius_approx,
        static_obstacles,
        dynamic_obstacles,
        sensor_range,
        max_vel,
    )

    inv_8 = 0.125
    out[0] = max(-1.5, min(1.5, gdx_r * inv_8))
    out[1] = max(-1.5, min(1.5, gdy_r * inv_8))
    out[2] = min(1.0, gdist / 1.5)
    out[3] = math.cos(herr)
    out[4] = math.sin(herr)
    out[5] = max(-1.2, min(1.2, vx_r / max_vel))
    out[6] = max(-1.2, min(1.2, vy_r / max_vel))
    out[7] = max(-1.2, min(1.2, romega / max_omega))
    out[8] = max(-1.0, min(1.0, (2.0 * rx / field_length) - 1.0))
    out[9] = max(-1.0, min(1.0, (2.0 * ry / field_width) - 1.0))
    out[10] = cos_th
    out[11] = sin_th
    out[12] = 1.0 if has_piece else 0.0
    out[13] = 1.0 if intake_open else 0.0
    out[14] = float(task_mode & 1)
    out[15] = float((task_mode >> 1) & 1)
    out[16] = o1x
    out[17] = o1y
    out[18] = o1c
    out[19] = o2x
    out[20] = o2y
    out[21] = o2c
    return out


class FRCSwerveSimEnv(gym.Env):
    """
    Fast pure-NumPy Gymnasium environment for an FRC rectangular Swerve Drive robot.
    Supports Domain Randomization, Limelight MegaTag2 latency/FOV/noise modeling,
    active moving defense robots, static field obstacles, and 4 goal-conditioned
    task modes (DriveToPose, IntakePiece, ScorePiece, PassPiece).
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        config_path: Optional[str] = None,
        fixed_task_mode: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.cfg = config if config is not None else load_robot_config(config_path)
        self.fixed_task_mode = fixed_task_mode

        # Field geometry (parse_apriltags may update field length/width if official JSON exists)
        field_cfg = self.cfg["field"]
        base_dir = os.path.dirname(os.path.abspath(config_path)) if config_path else None
        self.apriltags = parse_apriltags(self.cfg, base_dir=base_dir)
        self.field_length = float(field_cfg["length_m"])
        self.field_width = float(field_cfg["width_m"])
        self.static_obstacles = parse_static_obstacles(self.cfg)

        # Robot geometry (24.55" W x 18.55" L -> front/back wide edges, +X front intake, -X rear shooter)
        robot_cfg = self.cfg["robot"]
        frame_lx = float(robot_cfg["length_x_m"])
        frame_wy = float(robot_cfg["width_y_m"])
        bumper = float(robot_cfg.get("bumper_thickness_m", 0.0))
        self.length_x = frame_lx + 2.0 * bumper
        self.width_y = frame_wy + 2.0 * bumper
        self.hx = 0.5 * self.length_x
        self.hy = 0.5 * self.width_y
        self.robot_radius_approx = math.hypot(self.hx, self.hy)

        # Mass, MOI, & 4-Module Swerve Hardware Physics
        self.mass_kg = float(robot_cfg.get("mass_kg", 56.7))
        cfg_moi = float(robot_cfg.get("moi_kg_m2", 0.0))
        self.moi_kg_m2 = cfg_moi if cfg_moi > 0.0 else (self.mass_kg / 12.0) * (self.length_x ** 2 + self.width_y ** 2)
        self.normal_load_per_wheel = (self.mass_kg * 9.81) * 0.25

        sw_cfg = robot_cfg.get("swerve", {})
        motor_name = str(sw_cfg.get("drive_motor", "kraken_x60_foc")).lower()
        free_rpm, stall_torque, stall_curr, free_curr = MOTOR_SPECS.get(motor_name, MOTOR_SPECS["kraken_x60_foc"])
        mod_name = str(sw_cfg.get("module_type", "mk4i_l3")).lower()
        preset_drive_gr, preset_steer_gr = MODULE_RATIOS.get(mod_name, MODULE_RATIOS["mk4i_l3"])

        cfg_dgr = float(sw_cfg.get("drive_gear_ratio", 0.0))
        self.drive_gear_ratio = cfg_dgr if cfg_dgr > 0.0 else preset_drive_gr
        self.wheel_radius = float(sw_cfg.get("wheel_radius_m", 0.0508))
        self.stator_current_limit = float(sw_cfg.get("drive_stator_current_limit_a", 80.0))
        self.drivetrain_eff = float(sw_cfg.get("drivetrain_efficiency", 0.90))
        self.steer_max_vel = float(sw_cfg.get("steer_max_vel_radps", 38.0))
        self.tire_static_cof = float(sw_cfg.get("tire_static_cof", 1.15))
        self.wheel_kp = float(sw_cfg.get("wheel_kp_volts_per_mps", 3.8))

        omega_free = free_rpm * (2.0 * math.pi / 60.0)
        self.motor_r_ohm = 12.0 / stall_curr
        self.motor_kt = stall_torque / stall_curr
        self.motor_kv = omega_free / (12.0 - free_curr * self.motor_r_ohm)
        self.max_wheel_free_speed = (omega_free / self.drive_gear_ratio) * self.wheel_radius

        inset = float(sw_cfg.get("module_inset_m", 0.0667))
        mx = max(0.10, 0.5 * frame_lx - inset)
        my = max(0.10, 0.5 * frame_wy - inset)
        self.mod_positions = ((mx, my), (mx, -my), (-mx, my), (-mx, -my))
        self.mod_angles = [0.0, 0.0, 0.0, 0.0]
        self.mod_speeds = [0.0, 0.0, 0.0, 0.0]

        # Dynamics & command normalization ceilings
        self.max_vel = float(robot_cfg["max_linear_vel_mps"])
        self.max_accel = float(robot_cfg["max_linear_accel_mps2"])
        self.max_omega = float(robot_cfg["max_angular_vel_radps"])
        self.max_alpha = float(robot_cfg["max_angular_accel_radps2"])
        self.dt = float(robot_cfg["dt"])
        self.physics_substeps = max(1, int(robot_cfg.get("physics_substeps", 2)))

        # Dual Limelight settings
        ll_cfg = robot_cfg.get("limelights", {})
        front_ll = ll_cfg.get("front", {})
        rear_ll = ll_cfg.get("rear", {})
        self.front_ll_half_fov = math.radians(float(front_ll.get("fov_deg", 62.5)) * 0.5)
        self.front_ll_range = float(front_ll.get("max_tag_range_m", 7.5))
        self.rear_ll_half_fov = math.radians(float(rear_ll.get("fov_deg", 62.5)) * 0.5)
        self.rear_ll_range = float(rear_ll.get("max_tag_range_m", 7.5))
        self.ll_max_omega = float(ll_cfg.get("max_angular_vel_for_megatag2_radps", 12.566))

        # Domain randomization parameters
        dr_cfg = self.cfg["domain_randomization"]
        self.friction_range = (float(dr_cfg["carpet_friction_min"]), float(dr_cfg["carpet_friction_max"]))
        self.voltage_range = (float(dr_cfg["battery_voltage_min"]), float(dr_cfg["battery_voltage_max"]))
        self.nominal_voltage = float(dr_cfg.get("nominal_voltage", 12.0))
        self.vision_noise_std = float(dr_cfg["vision_pose_noise_std_m"])
        self.gyro_noise_std = float(dr_cfg["gyro_heading_noise_std_rad"])
        self.odom_vel_noise_std = float(dr_cfg.get("odom_vel_noise_std_mps", 0.04))
        self.odom_slip_drift = float(dr_cfg.get("odom_slip_drift", 0.015))
        self.ctrl_delay_range = (int(dr_cfg["control_latency_steps_min"]), int(dr_cfg["control_latency_steps_max"]))
        self.vision_delay_range = (int(dr_cfg["vision_latency_steps_min"]), int(dr_cfg["vision_latency_steps_max"]))
        self.vision_dropout_prob = float(dr_cfg.get("vision_dropout_prob", 0.08))

        # Defense robot settings
        def_cfg = self.cfg["defense_robots"]
        self.def_probs = (
            float(def_cfg.get("prob_zero_bots", 0.25)),
            float(def_cfg.get("prob_one_bot", 0.35)),
            float(def_cfg.get("prob_two_bots", 0.40)),
        )
        self.def_radius = float(def_cfg["radius_m"])
        self.def_max_vel = float(def_cfg["max_vel_mps"])
        self.def_max_accel = float(def_cfg["max_accel_mps2"])
        self.def_lookahead = float(def_cfg.get("intercept_lookahead_s", 0.55))
        self.sensor_range = float(def_cfg.get("sensor_range_m", 4.5))

        # Safety / Action settings
        safety_cfg = self.cfg.get("safety", {})
        self.action_threshold = float(safety_cfg.get("action_threshold", 0.25))

        # Episode horizon
        self.max_steps = int(self.cfg.get("training", {}).get("max_episode_steps", 400))

        # Gymnasium Spaces
        self.observation_space = spaces.Box(
            low=-2.0,
            high=2.0,
            shape=(OBS_DIM,),
            dtype=np.float32,
        )
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(ACTION_DIM,),
            dtype=np.float32,
        )

        # Runtime state variables (initialized in reset)
        self.true_x = 2.0
        self.true_y = 4.1
        self.true_theta = 0.0
        self.true_vx = 0.0
        self.true_vy = 0.0
        self.true_omega = 0.0
        self.mod_angles = [0.0, 0.0, 0.0, 0.0]
        self.mod_speeds = [0.0, 0.0, 0.0, 0.0]

        self.est_x = 2.0
        self.est_y = 4.1
        self.est_theta = 0.0
        self.est_vx = 0.0
        self.est_vy = 0.0
        self.est_omega = 0.0

        self.goal_x = 5.0
        self.goal_y = 4.1
        self.goal_heading = 0.0
        self.task_mode = MODE_DRIVE_TO_POSE
        self.has_piece = False
        self.intake_open = False

        self.carpet_friction = 1.0
        self.battery_voltage = 12.0
        self.voltage_scale = 1.0
        self.ctrl_delay_steps = 1
        self.vision_delay_steps = 1

        self._cmd_queue: deque = deque()
        self._pose_history: deque = deque()
        self._defense_bots: List[List[float]] = []  # [x, y, vx, vy]
        self._step_count = 0
        self._settled_steps = 0
        self._prev_dist = 0.0
        self._prev_action = np.zeros(ACTION_DIM, dtype=np.float32)
        self._last_vision_seen = False
        self._last_mech_action = MECH_IDLE
        self._last_collision = False
        self._piece_collected_this_ep = False

    def _is_point_free(self, px: float, py: float, clearance: float) -> bool:
        """Check that (px, py) is inside walls and clear of all static obstacles."""
        if px < clearance or px > self.field_length - clearance:
            return False
        if py < clearance or py > self.field_width - clearance:
            return False
        for obs in self.static_obstacles:
            if obs.is_circle:
                if math.hypot(px - obs.x, py - obs.y) < obs.radius + clearance:
                    return False
            else:
                cx = min(max(px, obs.x - obs.half_x), obs.x + obs.half_x)
                cy = min(max(py, obs.y - obs.half_y), obs.y + obs.half_y)
                if math.hypot(px - cx, py - cy) < clearance:
                    return False
        return True

    def _sample_free_pose(self, margin: float = 0.55) -> Tuple[float, float, float]:
        """Sample a collision-free (x, y, theta) on the FRC field."""
        for _ in range(100):
            px = float(self._rng.uniform(margin, self.field_length - margin))
            py = float(self._rng.uniform(margin, self.field_width - margin))
            if self._is_point_free(px, py, margin):
                return px, py, float(self._rng.uniform(-math.pi, math.pi))
        return 2.0, 4.105, 0.0

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        self._rng = self.np_random

        # Sample Domain Randomization parameters
        self.carpet_friction = float(self._rng.uniform(*self.friction_range))
        self.battery_voltage = float(self._rng.uniform(*self.voltage_range))
        self.voltage_scale = self.battery_voltage / self.nominal_voltage
        self.ctrl_delay_steps = int(self._rng.integers(self.ctrl_delay_range[0], self.ctrl_delay_range[1] + 1))
        self.vision_delay_steps = int(self._rng.integers(self.vision_delay_range[0], self.vision_delay_range[1] + 1))

        # Task mode selection
        if options and "task_mode" in options:
            self.task_mode = int(options["task_mode"])
        elif self.fixed_task_mode is not None:
            self.task_mode = int(self.fixed_task_mode)
        else:
            self.task_mode = int(self._rng.integers(0, 4))

        # Robot start pose
        if options and "start_pose" in options:
            sx, sy, sth = options["start_pose"]
        else:
            sx, sy, sth = self._sample_free_pose(margin=0.60)

        self.true_x = float(sx)
        self.true_y = float(sy)
        self.true_theta = wrap_angle(float(sth))
        self.true_vx = 0.0
        self.true_vy = 0.0
        self.true_omega = 0.0
        self.mod_angles = [0.0, 0.0, 0.0, 0.0]
        self.mod_speeds = [0.0, 0.0, 0.0, 0.0]

        # Initial estimated state matches start with small vision noise
        self.est_x = self.true_x + float(self._rng.normal(0.0, self.vision_noise_std * 0.5))
        self.est_y = self.true_y + float(self._rng.normal(0.0, self.vision_noise_std * 0.5))
        self.est_theta = wrap_angle(self.true_theta + float(self._rng.normal(0.0, self.gyro_noise_std * 0.5)))
        self.est_vx = 0.0
        self.est_vy = 0.0
        self.est_omega = 0.0

        # Goal sampling
        if options and "goal" in options:
            gx, gy, gh = options["goal"]
        else:
            # Sample realistic goal between 1.0 m and 9.0 m away when possible
            gx, gy, gh = self._sample_free_pose(margin=0.60)
            for _ in range(40):
                cand_x, cand_y, cand_h = self._sample_free_pose(margin=0.60)
                dist = math.hypot(cand_x - self.true_x, cand_y - self.true_y)
                if 1.0 <= dist <= 9.0:
                    gx, gy, gh = cand_x, cand_y, cand_h
                    break
            # In IntakePiece, orient goal_heading pointing toward the piece from start
            if self.task_mode == MODE_INTAKE_PIECE:
                gh = math.atan2(gy - self.true_y, gx - self.true_x)

        self.goal_x = float(gx)
        self.goal_y = float(gy)
        self.goal_heading = wrap_angle(float(gh))

        # Initial game piece & intake state per mode
        if self.task_mode == MODE_INTAKE_PIECE:
            self.has_piece = False
            self.intake_open = False
        elif self.task_mode in (MODE_SCORE_PIECE, MODE_PASS_PIECE):
            self.has_piece = True
            self.intake_open = False
        else:
            self.has_piece = bool(self._rng.integers(0, 2))
            self.intake_open = bool(self._rng.random() < 0.25)

        if options and "has_piece" in options:
            self.has_piece = bool(options["has_piece"])

        # Delay buffers
        self._cmd_queue = deque(
            [np.zeros(ACTION_DIM, dtype=np.float32) for _ in range(self.ctrl_delay_steps)],
            maxlen=self.ctrl_delay_steps,
        )
        self._pose_history = deque(
            [(self.true_x, self.true_y, self.true_theta) for _ in range(self.vision_delay_steps + 1)],
            maxlen=self.vision_delay_steps + 1,
        )

        # Spawn active defense bots
        self._defense_bots = []
        if options and "num_defense_bots" in options:
            n_def = int(options["num_defense_bots"])
        else:
            n_def = int(self._rng.choice([0, 1, 2], p=self.def_probs))

        for _ in range(n_def):
            for _try in range(40):
                dx, dy, _ = self._sample_free_pose(margin=0.70)
                if (
                    math.hypot(dx - self.true_x, dy - self.true_y) > 1.8
                    and math.hypot(dx - self.goal_x, dy - self.goal_y) > 1.2
                ):
                    self._defense_bots.append([dx, dy, 0.0, 0.0])
                    break

        self._step_count = 0
        self._settled_steps = 0
        self._prev_dist = math.hypot(self.goal_x - self.true_x, self.goal_y - self.true_y)
        self._prev_action.fill(0.0)
        self._last_vision_seen = True
        self._last_mech_action = MECH_IDLE
        self._last_collision = False
        self._piece_collected_this_ep = False

        obs = self._get_obs()
        info = self._build_info()
        return obs, info

    def _resolve_collisions(self) -> bool:
        """
        Resolve exact OBB collisions with field walls, static field obstacles,
        and moving defense robots. Returns True if any collision occurred.
        """
        collided = False
        cos_th = math.cos(self.true_theta)
        sin_th = math.sin(self.true_theta)

        # 1. Exact OBB extents against field perimeter walls
        x_extent = abs(cos_th) * self.hx + abs(sin_th) * self.hy
        y_extent = abs(sin_th) * self.hx + abs(cos_th) * self.hy

        if self.true_x < x_extent:
            self.true_x = x_extent
            if self.true_vx < 0.0:
                self.true_vx *= -0.15
            collided = True
        elif self.true_x > self.field_length - x_extent:
            self.true_x = self.field_length - x_extent
            if self.true_vx > 0.0:
                self.true_vx *= -0.15
            collided = True

        if self.true_y < y_extent:
            self.true_y = y_extent
            if self.true_vy < 0.0:
                self.true_vy *= -0.15
            collided = True
        elif self.true_y > self.field_width - y_extent:
            self.true_y = self.field_width - y_extent
            if self.true_vy > 0.0:
                self.true_vy *= -0.15
            collided = True

        # 2. Static field obstacles (exact OBB-circle and OBB-AABB SAT)
        for obs in self.static_obstacles:
            if obs.is_circle:
                c = self._resolve_obb_vs_circle(obs.x, obs.y, obs.radius, cos_th, sin_th, 0.0, 0.0)
                if c:
                    collided = True
            else:
                c = self._resolve_obb_vs_aabb(obs.x, obs.y, obs.half_x, obs.half_y, cos_th, sin_th)
                if c:
                    collided = True

        # 3. Moving defense robots (circles)
        for bot in self._defense_bots:
            c = self._resolve_obb_vs_circle(bot[0], bot[1], self.def_radius, cos_th, sin_th, bot[2], bot[3])
            if c:
                # Push defense bot slightly back as well (momentum sharing)
                dx = bot[0] - self.true_x
                dy = bot[1] - self.true_y
                d = math.hypot(dx, dy)
                if d > 1e-6:
                    bot[0] += (dx / d) * 0.03
                    bot[1] += (dy / d) * 0.03
                    bot[2] *= 0.3
                    bot[3] *= 0.3
                collided = True

        return collided

    def _resolve_obb_vs_circle(
        self,
        cx: float,
        cy: float,
        radius: float,
        cos_th: float,
        sin_th: float,
        obs_vx: float,
        obs_vy: float,
    ) -> bool:
        """Resolve exact Oriented Bounding Box vs Circle collision."""
        dx = cx - self.true_x
        dy = cy - self.true_y
        # Quick broadphase reject
        if dx * dx + dy * dy > (self.robot_radius_approx + radius + 0.05) ** 2:
            return False

        # Circle center in robot local frame
        lx = cos_th * dx + sin_th * dy
        ly = -sin_th * dx + cos_th * dy

        # Closest point on robot OBB in local frame
        qx = min(max(lx, -self.hx), self.hx)
        qy = min(max(ly, -self.hy), self.hy)

        dlx = lx - qx
        dly = ly - qy
        dist_sq = dlx * dlx + dly * dly

        if dist_sq >= radius * radius:
            return False

        if dist_sq > 1e-10:
            dist = math.sqrt(dist_sq)
            nlx = dlx / dist
            nly = dly / dist
            pen = radius - dist
        else:
            # Circle center inside OBB: push out along shallowest edge
            px = self.hx - abs(lx)
            py = self.hy - abs(ly)
            if px < py:
                nlx = 1.0 if lx >= 0.0 else -1.0
                nly = 0.0
                pen = px + radius
            else:
                nlx = 0.0
                nly = 1.0 if ly >= 0.0 else -1.0
                pen = py + radius

        # Transform outward normal (from robot to obstacle) back to field frame
        nx = cos_th * nlx - sin_th * nly
        ny = sin_th * nlx + cos_th * nly

        self.true_x -= nx * pen
        self.true_y -= ny * pen

        rel_vn = (self.true_vx - obs_vx) * nx + (self.true_vy - obs_vy) * ny
        if rel_vn > 0.0:
            self.true_vx -= 1.15 * rel_vn * nx
            self.true_vy -= 1.15 * rel_vn * ny
            self.true_omega *= 0.80
        return True

    def _resolve_obb_vs_aabb(
        self,
        bx: float,
        by: float,
        bhx: float,
        bhy: float,
        cos_th: float,
        sin_th: float,
    ) -> bool:
        """Exact 2D Separating Axis Theorem (SAT) for robot OBB vs field AABB."""
        dx = bx - self.true_x
        dy = by - self.true_y
        if dx * dx + dy * dy > (self.robot_radius_approx + math.hypot(bhx, bhy) + 0.05) ** 2:
            return False

        abs_c = abs(cos_th)
        abs_s = abs(sin_th)

        # 4 candidate separating axes: World X, World Y, Robot X, Robot Y
        axes = (
            (1.0, 0.0, self.hx * abs_c + self.hy * abs_s, bhx),
            (0.0, 1.0, self.hx * abs_s + self.hy * abs_c, bhy),
            (cos_th, sin_th, self.hx, bhx * abs_c + bhy * abs_s),
            (-sin_th, cos_th, self.hy, bhx * abs_s + bhy * abs_c),
        )

        min_pen = 1e9
        best_nx = 1.0
        best_ny = 0.0

        for ax, ay, r_proj, b_proj in axes:
            proj_dist = dx * ax + dy * ay
            overlap = (r_proj + b_proj) - abs(proj_dist)
            if overlap <= 0.0:
                return False
            if overlap < min_pen:
                min_pen = overlap
                sign = 1.0 if proj_dist >= 0.0 else -1.0
                best_nx = ax * sign
                best_ny = ay * sign

        self.true_x -= best_nx * min_pen
        self.true_y -= best_ny * min_pen
        vn = self.true_vx * best_nx + self.true_vy * best_ny
        if vn > 0.0:
            self.true_vx -= 1.15 * vn * best_nx
            self.true_vy -= 1.15 * vn * best_ny
        return True

    def _step_defense_bots(self) -> None:
        """Update active moving defense robots steering toward intercept path."""
        if not self._defense_bots:
            return

        target_x = self.true_x + self.true_vx * self.def_lookahead
        target_y = self.true_y + self.true_vy * self.def_lookahead
        max_dv = self.def_max_accel * self.dt
        pad = self.def_radius + 0.15

        for idx, bot in enumerate(self._defense_bots):
            bx, by, bvx, bvy = bot
            # Offset second defender slightly so two defenders flank instead of stacking
            flank_sign = 1.0 if idx % 2 == 0 else -1.0
            tx = target_x + 0.35 * flank_sign * (-math.sin(self.true_theta))
            ty = target_y + 0.35 * flank_sign * math.cos(self.true_theta)

            # Avoid camping directly on top of the goal target
            gdx = tx - self.goal_x
            gdy = ty - self.goal_y
            gdist = math.hypot(gdx, gdy)
            if gdist < 0.85 and gdist > 1e-4:
                tx = self.goal_x + (gdx / gdist) * 0.85
                ty = self.goal_y + (gdy / gdist) * 0.85

            dx = tx - bx
            dy = ty - by
            dist = math.hypot(dx, dy)
            if dist > 0.15:
                des_vx = (dx / dist) * self.def_max_vel
                des_vy = (dy / dist) * self.def_max_vel
            else:
                des_vx = 0.0
                des_vy = 0.0

            dvx = des_vx - bvx
            dvy = des_vy - bvy
            dv = math.hypot(dvx, dvy)
            if dv > max_dv:
                scale = max_dv / dv
                dvx *= scale
                dvy *= scale

            bvx += dvx
            bvy += dvy
            bx += bvx * self.dt
            by += bvy * self.dt

            # Keep inside field walls
            if bx < pad:
                bx, bvx = pad, 0.0
            elif bx > self.field_length - pad:
                bx, bvx = self.field_length - pad, 0.0
            if by < pad:
                by, bvy = pad, 0.0
            elif by > self.field_width - pad:
                by, bvy = self.field_width - pad, 0.0

            # Push out of static obstacles
            for obs in self.static_obstacles:
                if obs.is_circle:
                    odx = bx - obs.x
                    ody = by - obs.y
                    od = math.hypot(odx, ody)
                    min_d = obs.radius + self.def_radius + 0.05
                    if od < min_d and od > 1e-6:
                        bx = obs.x + (odx / od) * min_d
                        by = obs.y + (ody / od) * min_d
                else:
                    cx = min(max(bx, obs.x - obs.half_x), obs.x + obs.half_x)
                    cy = min(max(by, obs.y - obs.half_y), obs.y + obs.half_y)
                    odx = bx - cx
                    ody = by - cy
                    od = math.hypot(odx, ody)
                    min_d = self.def_radius + 0.05
                    if od < min_d and od > 1e-6:
                        bx = cx + (odx / od) * min_d
                        by = cy + (ody / od) * min_d

            bot[0], bot[1], bot[2], bot[3] = bx, by, bvx, bvy

    def _check_limelight_tag_visibility(self) -> bool:
        """
        Check whether Front (+X) or Rear (-X) Limelight has an unoccluded line of sight
        to at least one field AprilTag within range and FOV.
        """
        if abs(self.true_omega) > self.ll_max_omega:
            return False
        if self._rng.random() < self.vision_dropout_prob:
            return False

        front_yaw = self.true_theta
        rear_yaw = wrap_angle(self.true_theta + math.pi)

        for tag in self.apriltags:
            dx = tag.x - self.true_x
            dy = tag.y - self.true_y
            dist = math.hypot(dx, dy)
            if dist < 0.25 or dist > max(self.front_ll_range, self.rear_ll_range):
                continue

            bearing = math.atan2(dy, dx)
            # Tag must face toward the robot within ~82 deg
            if abs(wrap_angle(bearing + math.pi - tag.yaw_rad)) > 1.43:
                continue

            in_front = dist <= self.front_ll_range and abs(wrap_angle(bearing - front_yaw)) <= self.front_ll_half_fov
            in_rear = dist <= self.rear_ll_range and abs(wrap_angle(bearing - rear_yaw)) <= self.rear_ll_half_fov
            if not (in_front or in_rear):
                continue

            # Check ray occlusion against static obstacles
            occluded = False
            inv_d = 1.0 / dist
            ux = dx * inv_d
            uy = dy * inv_d
            for obs in self.static_obstacles:
                odx = obs.x - self.true_x
                ody = obs.y - self.true_y
                proj = odx * ux + ody * uy
                if 0.0 < proj < dist:
                    perp_sq = (odx * odx + ody * ody) - proj * proj
                    rad = obs.bounding_radius
                    if perp_sq < rad * rad:
                        occluded = True
                        break
            if not occluded:
                return True

        return False

    def _update_pose_estimator(self, dv_mag: float) -> None:
        """Update simulated CTRE SwerveDrivePoseEstimator + Limelight MegaTag2."""
        # Wheel odometry integration + slip drift + gyro heading noise
        slip_std = self.odom_slip_drift * (0.1 + dv_mag)
        self.est_x += self.true_vx * self.dt + float(self._rng.normal(0.0, slip_std))
        self.est_y += self.true_vy * self.dt + float(self._rng.normal(0.0, slip_std))
        self.est_theta = wrap_angle(
            self.est_theta + self.true_omega * self.dt + float(self._rng.normal(0.0, self.gyro_noise_std * 0.12))
        )

        # Delayed ground-truth pose buffer
        self._pose_history.append((self.true_x, self.true_y, self.true_theta))

        # Limelight MegaTag2 periodic fusion
        seen = self._check_limelight_tag_visibility()
        self._last_vision_seen = seen
        if seen:
            dx_del, dy_del, dth_del = self._pose_history[0]
            # Compensate pipeline latency using odometry velocity
            lag_s = self.vision_delay_steps * self.dt
            meas_x = dx_del + self.true_vx * lag_s + float(self._rng.normal(0.0, self.vision_noise_std))
            meas_y = dy_del + self.true_vy * lag_s + float(self._rng.normal(0.0, self.vision_noise_std))
            meas_th = wrap_angle(
                dth_del + self.true_omega * lag_s + float(self._rng.normal(0.0, self.gyro_noise_std * 0.6))
            )
            self.est_x += 0.35 * (meas_x - self.est_x)
            self.est_y += 0.35 * (meas_y - self.est_y)
            self.est_theta = wrap_angle(self.est_theta + 0.25 * wrap_angle(meas_th - self.est_theta))

        # Noisy chassis velocity sensors
        self.est_vx = self.true_vx + float(self._rng.normal(0.0, self.odom_vel_noise_std))
        self.est_vy = self.true_vy + float(self._rng.normal(0.0, self.odom_vel_noise_std))
        self.est_omega = self.true_omega + float(self._rng.normal(0.0, self.gyro_noise_std))

    def _get_obs(self) -> np.ndarray:
        dyn = [(b[0], b[1], b[2], b[3], self.def_radius) for b in self._defense_bots]
        return build_observation(
            self.est_x,
            self.est_y,
            self.est_theta,
            self.est_vx,
            self.est_vy,
            self.est_omega,
            self.goal_x,
            self.goal_y,
            self.goal_heading,
            self.task_mode,
            self.has_piece,
            self.intake_open,
            self.field_length,
            self.field_width,
            self.max_vel,
            self.max_omega,
            self.robot_radius_approx,
            self.static_obstacles,
            dyn,
            self.sensor_range,
            out=None,
        )

    def _build_info(self) -> Dict[str, Any]:
        return {
            "true_pose": (self.true_x, self.true_y, self.true_theta),
            "est_pose": (self.est_x, self.est_y, self.est_theta),
            "true_vel": (self.true_vx, self.true_vy, self.true_omega),
            "goal_pose": (self.goal_x, self.goal_y, self.goal_heading),
            "task_mode": self.task_mode,
            "has_piece": self.has_piece,
            "intake_open": self.intake_open,
            "mech_action": self._last_mech_action,
            "vision_seen": self._last_vision_seen,
            "collision": self._last_collision,
            "defense_bots": [tuple(b) for b in self._defense_bots],
            "module_states": list(zip(self.mod_angles, self.mod_speeds)),
        }

    def _step_swerve_physics(self, cmd_vx_field: float, cmd_vy_field: float, cmd_omega: float) -> float:
        """
        Simulate 4-module swerve drive physics with inverse kinematics, wheel speed
        desaturation, cosine optimization, azimuth slew rate, motor torque-speed curve
        with stator current limits, and carpet traction circle + lateral tire scrub.
        Returns delta-v magnitude for odometry slip modeling.
        """
        prev_vx = self.true_vx
        prev_vy = self.true_vy
        sub_dt = self.dt / self.physics_substeps
        max_tire_force = self.normal_load_per_wheel * self.tire_static_cof * self.carpet_friction
        max_steer_step = self.steer_max_vel * sub_dt
        max_wheel_spd = self.max_wheel_free_speed * self.voltage_scale
        lat_stiffness = max_tire_force / 0.12

        for _ in range(self.physics_substeps):
            cos_th = math.cos(self.true_theta)
            sin_th = math.sin(self.true_theta)

            # Target chassis velocity in robot frame
            cmd_vx_r = cos_th * cmd_vx_field + sin_th * cmd_vy_field
            cmd_vy_r = -sin_th * cmd_vx_field + cos_th * cmd_vy_field

            # Current chassis velocity in robot frame
            vx_r = cos_th * self.true_vx + sin_th * self.true_vy
            vy_r = -sin_th * self.true_vx + cos_th * self.true_vy

            # 1. Inverse Kinematics + Desaturation
            t_speeds = [0.0, 0.0, 0.0, 0.0]
            t_angles = [0.0, 0.0, 0.0, 0.0]
            peak_spd = 0.0
            for i in range(4):
                rx, ry = self.mod_positions[i]
                mvx = cmd_vx_r - cmd_omega * ry
                mvy = cmd_vy_r + cmd_omega * rx
                spd = math.hypot(mvx, mvy)
                t_speeds[i] = spd
                t_angles[i] = math.atan2(mvy, mvx) if spd > 0.03 else self.mod_angles[i]
                if spd > peak_spd:
                    peak_spd = spd

            if peak_spd > max_wheel_spd and peak_spd > 1e-6:
                desat = max_wheel_spd / peak_spd
                for i in range(4):
                    t_speeds[i] *= desat

            # 2. Per-Module Steer Optimization, Motor Torque Curve, & Tire Traction Circle
            total_fx_r = 0.0
            total_fy_r = 0.0
            total_tau = 0.0

            for i in range(4):
                rx, ry = self.mod_positions[i]
                t_ang = t_angles[i]
                t_spd = t_speeds[i]

                err = wrap_angle(t_ang - self.mod_angles[i])
                if abs(err) > 1.57079632679:
                    t_ang = wrap_angle(t_ang + math.pi)
                    t_spd = -t_spd
                    err = wrap_angle(t_ang - self.mod_angles[i])

                # Slew module azimuth angle
                if abs(err) <= max_steer_step:
                    self.mod_angles[i] = t_ang
                    err_after = 0.0
                else:
                    self.mod_angles[i] = wrap_angle(self.mod_angles[i] + math.copysign(max_steer_step, err))
                    err_after = wrap_angle(t_ang - self.mod_angles[i])

                eff_t_spd = t_spd * max(0.0, math.cos(err_after))

                # Actual ground velocity at module corner in robot frame
                gvx = vx_r - self.true_omega * ry
                gvy = vy_r + self.true_omega * rx
                cw = math.cos(self.mod_angles[i])
                sw = math.sin(self.mod_angles[i])
                v_roll = gvx * cw + gvy * sw
                v_lat = -gvx * sw + gvy * cw
                self.mod_speeds[i] = v_roll

                # DC Motor back-EMF + stator current limit -> drive force
                omega_m = (v_roll / self.wheel_radius) * self.drive_gear_ratio
                v_bemf = omega_m / self.motor_kv
                v_ff = ((eff_t_spd / self.wheel_radius) * self.drive_gear_ratio) / self.motor_kv
                v_cmd = v_ff + self.wheel_kp * (eff_t_spd - v_roll)
                v_cmd = max(-self.battery_voltage, min(self.battery_voltage, v_cmd))

                i_motor = (v_cmd - v_bemf) / self.motor_r_ohm
                i_motor = max(-self.stator_current_limit, min(self.stator_current_limit, i_motor))
                f_drive = (i_motor * self.motor_kt * self.drive_gear_ratio * self.drivetrain_eff) / self.wheel_radius

                # Lateral tire scrub force (resists sliding perpendicular to wheel)
                f_lat = -v_lat * lat_stiffness

                # Tire traction circle limit
                f_mag = math.hypot(f_drive, f_lat)
                if f_mag > max_tire_force and f_mag > 1e-6:
                    scale = max_tire_force / f_mag
                    f_drive *= scale
                    f_lat *= scale

                # Transform module forces back to robot frame
                fx_i = f_drive * cw - f_lat * sw
                fy_i = f_drive * sw + f_lat * cw
                total_fx_r += fx_i
                total_fy_r += fy_i
                total_tau += rx * fy_i - ry * fx_i

            # 3. Integrate rigid-body chassis velocities & pose
            vx_r = (vx_r + (total_fx_r / self.mass_kg) * sub_dt) * 0.998
            vy_r = (vy_r + (total_fy_r / self.mass_kg) * sub_dt) * 0.998
            self.true_omega = (self.true_omega + (total_tau / self.moi_kg_m2) * sub_dt) * 0.996

            self.true_vx = cos_th * vx_r - sin_th * vy_r
            self.true_vy = sin_th * vx_r + cos_th * vy_r
            self.true_x += self.true_vx * sub_dt
            self.true_y += self.true_vy * sub_dt
            self.true_theta = wrap_angle(self.true_theta + self.true_omega * sub_dt)

        return math.hypot(self.true_vx - prev_vx, self.true_vy - prev_vy)

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        self._step_count += 1
        act = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)

        # Control latency FIFO queue
        delayed_act = self._cmd_queue[0]
        self._cmd_queue.append(act.copy())

        decoded = decode_policy_action(
            delayed_act,
            self.task_mode,
            self.has_piece,
            self.max_vel * self.voltage_scale,
            self.max_omega * self.voltage_scale,
            action_threshold=self.action_threshold,
            require_has_piece_for_shoot_pass=False,
        )

        # Clamp combined commanded translational velocity to software ceiling
        cmd_vx = decoded["vx"]
        cmd_vy = decoded["vy"]
        cmd_spd = math.hypot(cmd_vx, cmd_vy)
        max_spd_eff = self.max_vel * self.voltage_scale
        if cmd_spd > max_spd_eff:
            scale = max_spd_eff / cmd_spd
            cmd_vx *= scale
            cmd_vy *= scale
        cmd_omega = decoded["omega"]

        # Step 4-module swerve motor & tire traction physics
        dv_mag = self._step_swerve_physics(cmd_vx, cmd_vy, cmd_omega)

        # Update moving defense robots and resolve collisions
        self._step_defense_bots()
        collided = self._resolve_collisions()
        self._last_collision = collided

        # Update Limelight + odometry state estimator
        self._update_pose_estimator(dv_mag)

        # Update mechanism state from decoded actions
        mech_action = decoded["mechanism_action"]
        self._last_mech_action = mech_action
        prev_intake_open = self.intake_open
        if decoded["open_intake"]:
            self.intake_open = True
        elif decoded["close_intake"]:
            self.intake_open = False

        # Compute goal metrics & reward shaping
        dist = math.hypot(self.goal_x - self.true_x, self.goal_y - self.true_y)
        herr = abs(wrap_angle(self.goal_heading - self.true_theta))
        speed = math.hypot(self.true_vx, self.true_vy)
        omega_abs = abs(self.true_omega)

        # 1. Dense distance progress + near-goal proximity shaping
        reward = 3.5 * (self._prev_dist - dist)
        self._prev_dist = dist
        reward += 0.04 * math.exp(-dist * 1.2)

        # 2. Gated heading alignment reward (stronger as robot gets within 2 m of goal)
        heading_gate = math.exp(-dist * 0.7)
        reward += 0.06 * heading_gate * math.cos(herr)

        # 3. Smooth control / jerk penalty
        da = act - self._prev_action
        jerk_sq = float(da[0] * da[0] + da[1] * da[1] + 0.5 * da[2] * da[2])
        reward -= 0.025 * jerk_sq
        self._prev_action[:] = act

        # 4. Time pressure & collision penalty
        reward -= 0.015
        if collided:
            reward -= 1.25

        terminated = False
        truncated = False
        success = False

        # 5. Task-mode-specific logic & terminal rewards
        if self.task_mode == MODE_DRIVE_TO_POSE:
            # Penalize firing shooter or keeping intake open needlessly
            if delayed_act[4] > self.action_threshold:
                reward -= 0.25
            if self.intake_open:
                reward -= 0.04
            elif prev_intake_open and not self.intake_open:
                reward += 0.25

            if dist < 0.12 and herr < 0.08 and speed < 0.20 and omega_abs < 0.25 and not self.intake_open:
                self._settled_steps += 1
                reward += 0.40
                if self._settled_steps >= 4:
                    reward += 18.0
                    terminated = True
                    success = True
            else:
                self._settled_steps = 0

        elif self.task_mode == MODE_INTAKE_PIECE:
            if delayed_act[4] > self.action_threshold:
                reward -= 0.25

            if not self.has_piece:
                # Front intake edge (+hx) position in field coordinates
                cos_th = math.cos(self.true_theta)
                sin_th = math.sin(self.true_theta)
                intake_x = self.true_x + cos_th * self.hx
                intake_y = self.true_y + sin_th * self.hx
                intake_dist = math.hypot(self.goal_x - intake_x, self.goal_y - intake_y)

                # Approach orientation: front (+X) facing the game piece
                bearing_to_piece = math.atan2(self.goal_y - self.true_y, self.goal_x - self.true_x)
                front_err = abs(wrap_angle(bearing_to_piece - self.true_theta))
                reward += 0.05 * math.cos(front_err)

                # Teach opening intake near piece (not across the whole field)
                if intake_dist < 1.35:
                    if self.intake_open:
                        reward += 0.06
                    else:
                        reward -= 0.03
                elif self.intake_open:
                    reward -= 0.03

                # Check piece collection by front intake
                if self.intake_open and intake_dist < 0.36 and front_err < 0.60 and speed < 3.0:
                    self.has_piece = True
                    self._piece_collected_this_ep = True
                    reward += 10.0
            else:
                # Piece collected: reward closing intake and braking smoothly
                if self.intake_open:
                    reward -= 0.10
                else:
                    if prev_intake_open:
                        reward += 2.0
                    if speed < 0.45 and omega_abs < 0.50:
                        reward += 12.0
                        terminated = True
                        success = True

        elif self.task_mode == MODE_SCORE_PIECE:
            if self.intake_open:
                reward -= 0.05

            in_zone = dist < 0.18 and herr < 0.08 and speed < 0.22 and omega_abs < 0.30
            if in_zone:
                reward += 0.35

            if decoded["shoot"] or delayed_act[4] > self.action_threshold:
                if self.has_piece and in_zone:
                    self.has_piece = False
                    reward += 22.0
                    terminated = True
                    success = True
                else:
                    # Penalize premature/unaligned shooting attempt
                    reward -= 0.80

        elif self.task_mode == MODE_PASS_PIECE:
            if self.intake_open:
                reward -= 0.05

            in_zone = dist < 0.34 and herr < 0.14 and speed < 0.85 and omega_abs < 0.55
            if in_zone:
                reward += 0.30

            if decoded["pass_piece"] or delayed_act[4] > self.action_threshold:
                if self.has_piece and in_zone:
                    self.has_piece = False
                    reward += 20.0
                    terminated = True
                    success = True
                else:
                    reward -= 0.60

        if self._step_count >= self.max_steps and not terminated:
            truncated = True

        obs = self._get_obs()
        info = self._build_info()
        info["is_success"] = success
        return obs, float(reward), terminated, truncated, info


def run_benchmark(num_steps: int = 10_000) -> float:
    """Run a pure simulation benchmark for `num_steps` steps and return steps/sec."""
    env = FRCSwerveSimEnv()
    env.reset(seed=42)
    rng = np.random.default_rng(123)
    actions = rng.uniform(-1.0, 1.0, size=(num_steps, ACTION_DIM)).astype(np.float32)

    t0 = time.perf_counter()
    episodes = 0
    for i in range(num_steps):
        _, _, terminated, truncated, _ = env.step(actions[i])
        if terminated or truncated:
            env.reset()
            episodes += 1
    elapsed = time.perf_counter() - t0
    sps = num_steps / elapsed
    print(f"FRCSwerveSimEnv Benchmark: {num_steps:,} steps in {elapsed:.4f}s -> {sps:,.1f} steps/sec ({episodes} episodes)")
    return sps


if __name__ == "__main__":
    run_benchmark(10_000)
