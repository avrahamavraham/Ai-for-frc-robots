"""
Lightweight Zero-PyTorch NetworkTables 4 Real-Robot Inference Bridge.

Runs at a strict 50 Hz (20 ms) loop on either a Driver Station laptop or an
onboard Linux coprocessor, using only onnxruntime, pyntcore (ntcore), numpy, and pyyaml.

NetworkTables 4 Topics:
  Subscribed (/SmartDashboard/AI/Telemetry/):
    - robot_x, robot_y, robot_heading_rad (Blue-Alliance origin, meters & radians)
    - vx, vy, omega                       (Field-relative m/s, rad/s)
    - has_piece, intake_open              (booleans)
    - obs1_x, obs1_y, obs1_vx, obs1_vy    (optional opponent 1; -999 or 0s if untracked)
    - obs2_x, obs2_y, obs2_vx, obs2_vy    (optional opponent 2; -999 or 0s if untracked)
    - telemetry_heartbeat                 (optional incrementing roboRIO int counter)

  Subscribed (/SmartDashboard/AI/Command/):
    - enabled                             (boolean)
    - goal_x, goal_y, goal_heading_rad    (Blue-Alliance target pose)
    - task_mode                           (0=DriveToPose, 1=IntakePiece, 2=ScorePiece, 3=PassPiece)

  Published (/SmartDashboard/AI/Output/):
    - target_vx, target_vy, target_omega  (Field-relative XMetersPerSec, YMetersPerSec, OmegaRadiansPerSec)
    - trigger_mechanism                   (boolean: true when Open Intake / Shoot / Pass fires)
    - mechanism_action                    (int: 0=IDLE, 1=OPEN_INTAKE, 2=CLOSE_INTAKE, 3=SHOOT, 4=PASS)
    - open_intake, close_intake, shoot, pass_piece (booleans)
    - heartbeat                           (incrementing int every 20 ms)
    - inference_ms                        (ONNX Runtime inference latency in ms)

Safety Failsafes:
  If NT4 disconnects, `enabled` is false, or telemetry is stale (>100 ms),
  immediately publishes zero velocities (0, 0, 0) and trigger_mechanism = false.
"""

from __future__ import annotations

import argparse
import math
import os
import signal
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import ntcore
import numpy as np
import onnxruntime as ort
import yaml

OBS_DIM = 22
MODE_DRIVE_TO_POSE = 0
MODE_INTAKE_PIECE = 1
MODE_SCORE_PIECE = 2
MODE_PASS_PIECE = 3

MECH_IDLE = 0
MECH_OPEN_INTAKE = 1
MECH_CLOSE_INTAKE = 2
MECH_SHOOT = 3
MECH_PASS = 4


def wrap_angle(angle_rad: float) -> float:
    """Wrap angle to [-pi, pi]."""
    return (angle_rad + math.pi) % (2.0 * math.pi) - math.pi


def load_config(config_path: Optional[str]) -> Dict[str, Any]:
    if config_path is None:
        config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "robot_config.yaml")
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@dataclass
class StaticObstacle:
    is_circle: bool
    x: float
    y: float
    radius: float = 0.0
    half_x: float = 0.0
    half_y: float = 0.0


def parse_static_obstacles(cfg: Dict[str, Any]) -> List[StaticObstacle]:
    obs_list: List[StaticObstacle] = []
    for item in cfg.get("field", {}).get("static_obstacles", []):
        shape = str(item.get("shape", "circle")).lower()
        if shape == "circle":
            obs_list.append(
                StaticObstacle(
                    is_circle=True,
                    x=float(item["x"]),
                    y=float(item["y"]),
                    radius=float(item["radius"]),
                )
            )
        else:
            obs_list.append(
                StaticObstacle(
                    is_circle=False,
                    x=float(item["x"]),
                    y=float(item["y"]),
                    half_x=float(item["half_x"]),
                    half_y=float(item["half_y"]),
                )
            )
    return obs_list


def _is_valid_opponent(ox: float, oy: float, ovx: float, ovy: float, field_l: float, field_w: float) -> bool:
    """
    Ignore untracked / placeholder opponent slots:
    - Sentinel values (< -50 or outside generous field margin)
    - Uninitialized all-zero tuples (0.0, 0.0, 0.0, 0.0)
    """
    if ox < -0.5 or oy < -0.5 or ox > field_l + 0.5 or oy > field_w + 0.5:
        return False
    if abs(ox) < 1e-4 and abs(oy) < 1e-4 and abs(ovx) < 1e-4 and abs(ovy) < 1e-4:
        return False
    return True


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
    out: np.ndarray,
) -> np.ndarray:
    """Identical 22-float observation construction matching frc_sim.py."""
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

    best1_dist = sensor_range
    best1_vals = (0.0, 0.0, 0.0)
    best2_dist = sensor_range
    best2_vals = (0.0, 0.0, 0.0)

    for obs in static_obstacles:
        dx = obs.x - rx
        dy = obs.y - ry
        if obs.is_circle:
            cd = math.hypot(dx, dy)
            surf_dist = max(0.0, cd - obs.radius - robot_radius_approx)
            ux, uy = (dx / cd, dy / cd) if cd > 1e-6 else (1.0, 0.0)
        else:
            cx = min(max(rx, obs.x - obs.half_x), obs.x + obs.half_x)
            cy = min(max(ry, obs.y - obs.half_y), obs.y + obs.half_y)
            bdx = cx - rx
            bdy = cy - ry
            bd = math.hypot(bdx, bdy)
            if bd > 1e-6:
                surf_dist = max(0.0, bd - robot_radius_approx)
                ux, uy = bdx / bd, bdy / bd
            else:
                surf_dist = 0.0
                cd = math.hypot(dx, dy)
                ux, uy = (dx / cd, dy / cd) if cd > 1e-6 else (1.0, 0.0)

        if surf_dist < best2_dist:
            closeness = 1.0 - surf_dist / sensor_range
            ux_r = cos_th * ux + sin_th * uy
            uy_r = -sin_th * ux + cos_th * uy
            closing = max(-1.5, min(1.5, (rvx_field * ux + rvy_field * uy) / max_vel))
            vals = (closeness * ux_r, closeness * uy_r, closing)
            if surf_dist < best1_dist:
                best2_dist = best1_dist
                best2_vals = best1_vals
                best1_dist = surf_dist
                best1_vals = vals
            else:
                best2_dist = surf_dist
                best2_vals = vals

    for ox, oy, ovx, ovy, orad in dynamic_obstacles:
        dx = ox - rx
        dy = oy - ry
        cd = math.hypot(dx, dy)
        surf_dist = max(0.0, cd - orad - robot_radius_approx)
        if surf_dist < best2_dist:
            ux, uy = (dx / cd, dy / cd) if cd > 1e-6 else (1.0, 0.0)
            closeness = 1.0 - surf_dist / sensor_range
            ux_r = cos_th * ux + sin_th * uy
            uy_r = -sin_th * ux + cos_th * uy
            closing = max(-1.5, min(1.5, ((rvx_field - ovx) * ux + (rvy_field - ovy) * uy) / max_vel))
            vals = (closeness * ux_r, closeness * uy_r, closing)
            if surf_dist < best1_dist:
                best2_dist = best1_dist
                best2_vals = best1_vals
                best1_dist = surf_dist
                best1_vals = vals
            else:
                best2_dist = surf_dist
                best2_vals = vals

    out[0] = max(-1.5, min(1.5, gdx_r * 0.125))
    out[1] = max(-1.5, min(1.5, gdy_r * 0.125))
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
    out[16], out[17], out[18] = best1_vals
    out[19], out[20], out[21] = best2_vals
    return out


def team_to_roborio_ip(team_number: int) -> str:
    """Convert FRC team number to standard 10.TE.AM.2 IP."""
    return f"10.{team_number // 100}.{team_number % 100}.2"


def main() -> None:
    parser = argparse.ArgumentParser(description="50Hz NT4 ONNX Inference Bridge for FRC Swerve")
    parser.add_argument("--config", type=str, default=None, help="Path to robot_config.yaml")
    parser.add_argument("--model", type=str, default=None, help="Path to frc_policy.onnx")
    parser.add_argument("--ip", type=str, default=None, help="Explicit roboRIO/Server IP (e.g., 127.0.0.1)")
    parser.add_argument("--team", type=int, default=None, help="Override FRC team number")
    parser.add_argument("--sim", action="store_true", help="Connect to WPILib Desktop Simulator (127.0.0.1)")
    parser.add_argument("--speed-scale", type=float, default=None, help="Override safety speed multiplier (0..1]")
    args = parser.parse_args()

    cfg = load_config(args.config)
    team_cfg = cfg["team"]
    field_cfg = cfg["field"]
    robot_cfg = cfg["robot"]
    def_cfg = cfg["defense_robots"]
    safety_cfg = cfg["safety"]

    model_path = args.model or cfg["training"].get("onnx_export_path", "frc_policy.onnx")
    if not os.path.exists(model_path):
        print(f"[ERROR] ONNX policy file not found: {model_path}", file=sys.stderr)
        sys.exit(1)

    # Load ONNX Runtime CPU session
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess_opts.inter_op_num_threads = 1
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(model_path, sess_options=sess_opts, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    print(f"[NT4-Bridge] Loaded ONNX policy: {model_path}")

    # Physical & Safety parameters
    field_length = float(field_cfg["length_m"])
    field_width = float(field_cfg["width_m"])
    static_obstacles = parse_static_obstacles(cfg)

    bumper = float(robot_cfg.get("bumper_thickness_m", 0.0))
    hx = 0.5 * (float(robot_cfg["length_x_m"]) + 2.0 * bumper)
    hy = 0.5 * (float(robot_cfg["width_y_m"]) + 2.0 * bumper)
    robot_radius_approx = math.hypot(hx, hy)

    max_vel = float(robot_cfg["max_linear_vel_mps"])
    max_omega = float(robot_cfg["max_angular_vel_radps"])
    def_radius = float(def_cfg["radius_m"])
    sensor_range = float(def_cfg.get("sensor_range_m", 4.5))

    speed_scale = float(args.speed_scale if args.speed_scale is not None else safety_cfg.get("practice_speed_scale", 1.0))
    speed_scale = max(0.05, min(1.0, speed_scale))
    clamp_vx = float(safety_cfg.get("max_output_vx_mps", max_vel)) * speed_scale
    clamp_vy = float(safety_cfg.get("max_output_vy_mps", max_vel)) * speed_scale
    clamp_omega = float(safety_cfg.get("max_output_omega_radps", max_omega)) * speed_scale
    action_threshold = float(safety_cfg.get("action_threshold", 0.25))
    require_piece_shoot = bool(safety_cfg.get("require_has_piece_for_shoot_pass", True))

    control_hz = float(team_cfg.get("control_hz", 50))
    dt = 1.0 / control_hz
    watchdog_timeout_s = float(team_cfg.get("watchdog_timeout_ms", 100)) / 1000.0

    # Configure NetworkTables 4 Client
    inst = ntcore.NetworkTableInstance.getDefault()
    client_name = str(team_cfg.get("nt_client_name", "FRC-AI-Bridge"))
    inst.startClient4(client_name)

    team_num = int(args.team if args.team is not None else team_cfg.get("team_number", 0))
    cfg_server_ip = str(team_cfg.get("server_ip", "")).strip()

    if args.sim:
        target_ip = str(team_cfg.get("sim_ip", "127.0.0.1"))
        inst.setServer(target_ip)
        print(f"[NT4-Bridge] Connecting to WPILib Simulator at {target_ip} ...")
    elif args.ip:
        inst.setServer(args.ip)
        print(f"[NT4-Bridge] Connecting to explicit IP {args.ip} ...")
    elif cfg_server_ip:
        inst.setServer(cfg_server_ip)
        print(f"[NT4-Bridge] Connecting to configured server IP {cfg_server_ip} ...")
    elif team_num > 0:
        inst.setServerTeam(team_num)
        inst.startDSClient()
        print(f"[NT4-Bridge] Connecting to Team {team_num} ({team_to_roborio_ip(team_num)}) + DS Client...")
    else:
        default_ip = team_to_roborio_ip(0)
        inst.setServer(default_ip)
        inst.startDSClient()
        print(f"[NT4-Bridge] Team placeholder 0000 -> connecting to {default_ip} (use --sim for localhost).")

    root = str(team_cfg.get("table_root", "/SmartDashboard/AI")).rstrip("/")
    telem_tbl = inst.getTable(f"{root}/Telemetry")
    cmd_tbl = inst.getTable(f"{root}/Command")
    out_tbl = inst.getTable(f"{root}/Output")

    # Telemetry Subscribers
    rx_sub = telem_tbl.getDoubleTopic("robot_x").subscribe(0.0)
    ry_sub = telem_tbl.getDoubleTopic("robot_y").subscribe(0.0)
    rth_sub = telem_tbl.getDoubleTopic("robot_heading_rad").subscribe(0.0)
    vx_sub = telem_tbl.getDoubleTopic("vx").subscribe(0.0)
    vy_sub = telem_tbl.getDoubleTopic("vy").subscribe(0.0)
    w_sub = telem_tbl.getDoubleTopic("omega").subscribe(0.0)
    piece_sub = telem_tbl.getBooleanTopic("has_piece").subscribe(False)
    intake_sub = telem_tbl.getBooleanTopic("intake_open").subscribe(False)
    telem_hb_sub = telem_tbl.getIntegerTopic("telemetry_heartbeat").subscribe(-1)

    obs1_x_sub = telem_tbl.getDoubleTopic("obs1_x").subscribe(-999.0)
    obs1_y_sub = telem_tbl.getDoubleTopic("obs1_y").subscribe(-999.0)
    obs1_vx_sub = telem_tbl.getDoubleTopic("obs1_vx").subscribe(0.0)
    obs1_vy_sub = telem_tbl.getDoubleTopic("obs1_vy").subscribe(0.0)
    obs2_x_sub = telem_tbl.getDoubleTopic("obs2_x").subscribe(-999.0)
    obs2_y_sub = telem_tbl.getDoubleTopic("obs2_y").subscribe(-999.0)
    obs2_vx_sub = telem_tbl.getDoubleTopic("obs2_vx").subscribe(0.0)
    obs2_vy_sub = telem_tbl.getDoubleTopic("obs2_vy").subscribe(0.0)

    # Command Subscribers
    enabled_sub = cmd_tbl.getBooleanTopic("enabled").subscribe(False)
    gx_sub = cmd_tbl.getDoubleTopic("goal_x").subscribe(2.0)
    gy_sub = cmd_tbl.getDoubleTopic("goal_y").subscribe(4.105)
    gh_sub = cmd_tbl.getDoubleTopic("goal_heading_rad").subscribe(0.0)
    mode_sub = cmd_tbl.getIntegerTopic("task_mode").subscribe(0)

    # Output Publishers
    pub_vx = out_tbl.getDoubleTopic("target_vx").publish()
    pub_vy = out_tbl.getDoubleTopic("target_vy").publish()
    pub_omega = out_tbl.getDoubleTopic("target_omega").publish()
    pub_trigger = out_tbl.getBooleanTopic("trigger_mechanism").publish()
    pub_mech_act = out_tbl.getIntegerTopic("mechanism_action").publish()
    pub_open_intake = out_tbl.getBooleanTopic("open_intake").publish()
    pub_close_intake = out_tbl.getBooleanTopic("close_intake").publish()
    pub_shoot = out_tbl.getBooleanTopic("shoot").publish()
    pub_pass = out_tbl.getBooleanTopic("pass_piece").publish()
    pub_hb = out_tbl.getIntegerTopic("heartbeat").publish()
    pub_inf_ms = out_tbl.getDoubleTopic("inference_ms").publish()

    running = True

    def _handle_sig(_sig: int, _frame: Any) -> None:
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    obs_buf = np.zeros((1, OBS_DIM), dtype=np.float32)
    heartbeat = 0
    prev_hb_val = -1
    prev_rx_nt_time = 0
    last_telem_rx_mono = 0.0
    last_status_print = 0.0

    def publish_safe_zero(inf_ms: float = 0.0) -> None:
        pub_vx.set(0.0)
        pub_vy.set(0.0)
        pub_omega.set(0.0)
        pub_trigger.set(False)
        pub_mech_act.set(MECH_IDLE)
        pub_open_intake.set(False)
        pub_close_intake.set(False)
        pub_shoot.set(False)
        pub_pass.set(False)
        pub_hb.set(heartbeat)
        pub_inf_ms.set(inf_ms)
        inst.flush()

    print(f"[NT4-Bridge] Running 50 Hz inference loop (watchdog={watchdog_timeout_s*1000:.0f} ms, scale={speed_scale:.2f}x)")
    next_tick = time.monotonic()

    try:
        while running:
            now = time.monotonic()
            heartbeat += 1

            connected = inst.isConnected()
            if not connected:
                publish_safe_zero(0.0)
                if now - last_status_print > 2.0:
                    print("[NT4-Bridge] Waiting for NetworkTables 4 connection...")
                    last_status_print = now
            else:
                # Check telemetry freshness via telemetry_heartbeat or core pose atomic timestamp
                hb_atomic = telem_hb_sub.getAtomic()
                rx_atomic = rx_sub.getAtomic()

                if hb_atomic.time > 0 and hb_atomic.value != prev_hb_val:
                    prev_hb_val = hb_atomic.value
                    last_telem_rx_mono = now
                elif rx_atomic.time > 0 and rx_atomic.time != prev_rx_nt_time:
                    prev_rx_nt_time = rx_atomic.time
                    last_telem_rx_mono = now

                telem_fresh = (last_telem_rx_mono > 0.0) and ((now - last_telem_rx_mono) <= watchdog_timeout_s)
                ai_enabled = bool(enabled_sub.get())

                if (not ai_enabled) or (not telem_fresh):
                    publish_safe_zero(0.0)
                    if now - last_status_print > 2.5:
                        reason = "disabled" if not ai_enabled else "stale/missing telemetry (>100ms)"
                        print(f"[NT4-Bridge] Connected | Failsafe active ({reason})")
                        last_status_print = now
                else:
                    rx = float(rx_atomic.value)
                    ry = float(ry_sub.get())
                    rth = float(rth_sub.get())
                    rvx = float(vx_sub.get())
                    rvy = float(vy_sub.get())
                    romega = float(w_sub.get())
                    has_piece = bool(piece_sub.get())
                    intake_open = bool(intake_sub.get())

                    gx = float(gx_sub.get())
                    gy = float(gy_sub.get())
                    gh = float(gh_sub.get())
                    task_mode = int(max(0, min(3, mode_sub.get())))

                    dyn_obs: List[Tuple[float, float, float, float, float]] = []
                    o1x, o1y, o1vx, o1vy = float(obs1_x_sub.get()), float(obs1_y_sub.get()), float(obs1_vx_sub.get()), float(obs1_vy_sub.get())
                    if _is_valid_opponent(o1x, o1y, o1vx, o1vy, field_length, field_width):
                        dyn_obs.append((o1x, o1y, o1vx, o1vy, def_radius))

                    o2x, o2y, o2vx, o2vy = float(obs2_x_sub.get()), float(obs2_y_sub.get()), float(obs2_vx_sub.get()), float(obs2_vy_sub.get())
                    if _is_valid_opponent(o2x, o2y, o2vx, o2vy, field_length, field_width):
                        dyn_obs.append((o2x, o2y, o2vx, o2vy, def_radius))

                    build_observation(
                        rx,
                        ry,
                        rth,
                        rvx,
                        rvy,
                        romega,
                        gx,
                        gy,
                        gh,
                        task_mode,
                        has_piece,
                        intake_open,
                        field_length,
                        field_width,
                        max_vel,
                        max_omega,
                        robot_radius_approx,
                        static_obstacles,
                        dyn_obs,
                        sensor_range,
                        out=obs_buf[0],
                    )

                    t_inf0 = time.perf_counter()
                    action = session.run(None, {input_name: obs_buf})[0][0]
                    inf_ms = (time.perf_counter() - t_inf0) * 1000.0

                    target_vx = max(-clamp_vx, min(clamp_vx, float(np.clip(action[0], -1.0, 1.0)) * max_vel * speed_scale))
                    target_vy = max(-clamp_vy, min(clamp_vy, float(np.clip(action[1], -1.0, 1.0)) * max_vel * speed_scale))
                    target_omega = max(-clamp_omega, min(clamp_omega, float(np.clip(action[2], -1.0, 1.0)) * max_omega * speed_scale))

                    intake_sig = float(action[3])
                    shoot_sig = float(action[4])

                    open_intake = False
                    close_intake = False
                    shoot = False
                    pass_piece = False
                    mech_action = MECH_IDLE

                    can_fire = (not require_piece_shoot) or has_piece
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

                    trigger_mech = bool(open_intake or shoot or pass_piece)

                    pub_vx.set(target_vx)
                    pub_vy.set(target_vy)
                    pub_omega.set(target_omega)
                    pub_trigger.set(trigger_mech)
                    pub_mech_act.set(mech_action)
                    pub_open_intake.set(open_intake)
                    pub_close_intake.set(close_intake)
                    pub_shoot.set(shoot)
                    pub_pass.set(pass_piece)
                    pub_hb.set(heartbeat)
                    pub_inf_ms.set(inf_ms)
                    inst.flush()

            # Strict 50 Hz timing sleep
            next_tick += dt
            sleep_s = next_tick - time.monotonic()
            if sleep_s > 0.0:
                time.sleep(sleep_s)
            else:
                # Re-sync deadline if overrun occurs
                next_tick = time.monotonic()
    finally:
        publish_safe_zero(0.0)
        print("\n[NT4-Bridge] Shutdown cleanly (published zero velocities & disabled triggers).")


if __name__ == "__main__":
    main()
