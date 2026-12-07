"""
Standalone Real-Time 2D FRC Swerve Field Visualizer.

Loads a trained `.onnx` (onnxruntime) or `.zip` (Stable-Baselines3 PPO) policy,
or runs in `--demo` heuristic mode, rendering:
- Exact 16.54 m x 8.21 m FRC field with Blue-Alliance origin, static obstacles,
  and perimeter AprilTags
- Exact rectangular 24.55" x 18.55" robot chassis with 4 live swerve module vectors,
  Front (+X) deployable Intake rollers, Rear (-X) Shooter flywheels,
  and Front/Rear Limelight FOV vision cones
- True pose vs Limelight-fused estimated pose ghost
- Active moving defense robots steering toward the robot's path
- Interactive controls in Pygame: click field to move goal, switch task modes (0-3),
  toggle defense robots, or reset episode live.
"""

from __future__ import annotations

import argparse
import math
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from frc_sim import (
    ACTION_DIM,
    FRCSwerveSimEnv,
    MECH_ACTION_NAMES,
    MECH_CLOSE_INTAKE,
    MECH_IDLE,
    MECH_OPEN_INTAKE,
    MECH_PASS,
    MECH_SHOOT,
    MODE_DRIVE_TO_POSE,
    MODE_INTAKE_PIECE,
    MODE_PASS_PIECE,
    MODE_SCORE_PIECE,
    TASK_MODE_NAMES,
    decode_policy_action,
    wrap_angle,
)


class PolicyRunner:
    """Unified inference wrapper supporting ONNX, SB3 .zip (+VecNormalize), and Demo fallback."""

    def __init__(self, model_path: Optional[str], env: FRCSwerveSimEnv, demo: bool = False) -> None:
        self.mode = "demo"
        self.env = env
        self.ort_session = None
        self.ort_input_name = ""
        self.sb3_model = None
        self.obs_mean: Optional[np.ndarray] = None
        self.obs_var: Optional[np.ndarray] = None
        self.clip_obs = 10.0

        if demo or model_path is None:
            self.mode = "demo"
            return

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Policy file not found: {model_path}")

        ext = os.path.splitext(model_path)[1].lower()
        if ext == ".onnx":
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            self.ort_session = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])
            self.ort_input_name = self.ort_session.get_inputs()[0].name
            self.mode = "onnx"
            print(f"[Visualizer] Loaded ONNX policy: {model_path}")
        elif ext == ".zip":
            import pickle
            from stable_baselines3 import PPO

            self.sb3_model = PPO.load(model_path, device="cpu")
            # Try loading sibling vecnormalize.pkl automatically
            parent_dir = os.path.dirname(os.path.abspath(model_path))
            for cand in [
                os.path.join(parent_dir, "vecnormalize.pkl"),
                model_path.replace(".zip", "_vecnormalize.pkl"),
            ]:
                if os.path.exists(cand):
                    with open(cand, "rb") as f:
                        vn = pickle.load(f)
                    self.obs_mean = np.asarray(vn.obs_rms.mean, dtype=np.float32)
                    self.obs_var = np.asarray(vn.obs_rms.var, dtype=np.float32)
                    self.clip_obs = float(vn.clip_obs)
                    print(f"[Visualizer] Loaded VecNormalize stats: {cand}")
                    break
            self.mode = "sb3"
            print(f"[Visualizer] Loaded SB3 PPO policy: {model_path}")
        else:
            raise ValueError(f"Unsupported model format '{ext}'. Use .onnx, .zip, or --demo.")

    def predict(self, obs: np.ndarray) -> Tuple[np.ndarray, float]:
        """Return (action[5], inference_ms)."""
        t0 = time.perf_counter()
        if self.mode == "onnx":
            inp = obs.astype(np.float32, copy=False)[None, :]
            out = self.ort_session.run(None, {self.ort_input_name: inp})[0][0]
            action = np.clip(out, -1.0, 1.0).astype(np.float32)
        elif self.mode == "sb3":
            x = obs.astype(np.float32, copy=False)
            if self.obs_mean is not None and self.obs_var is not None:
                x = np.clip((x - self.obs_mean) / np.sqrt(self.obs_var + 1e-8), -self.clip_obs, self.clip_obs)
            action, _ = self.sb3_model.predict(x, deterministic=True)
            action = np.clip(action, -1.0, 1.0).astype(np.float32)
        else:
            action = self._demo_heuristic_action()
        ms = (time.perf_counter() - t0) * 1000.0
        return action, ms

    def _demo_heuristic_action(self) -> np.ndarray:
        """Simple proportional baseline so the visualizer works before training."""
        e = self.env
        dx = e.goal_x - e.est_x
        dy = e.goal_y - e.est_y
        dist = math.hypot(dx, dy)
        herr = wrap_angle(e.goal_heading - e.est_theta)

        vx_cmd = max(-1.0, min(1.0, dx * 0.65))
        vy_cmd = max(-1.0, min(1.0, dy * 0.65))
        w_cmd = max(-1.0, min(1.0, herr * 0.75))

        intake_cmd = -0.8
        shoot_cmd = -0.8

        if e.task_mode == MODE_INTAKE_PIECE:
            if not e.has_piece and dist < 1.2:
                intake_cmd = 0.9
            elif e.has_piece:
                intake_cmd = -0.9
                vx_cmd *= 0.2
                vy_cmd *= 0.2
        elif e.task_mode == MODE_SCORE_PIECE:
            if e.has_piece and dist < 0.16 and abs(herr) < 0.08 and math.hypot(e.est_vx, e.est_vy) < 0.20:
                shoot_cmd = 0.95
        elif e.task_mode == MODE_PASS_PIECE:
            if e.has_piece and dist < 0.30 and abs(herr) < 0.12 and math.hypot(e.est_vx, e.est_vy) < 0.75:
                shoot_cmd = 0.95

        return np.array([vx_cmd, vy_cmd, w_cmd, intake_cmd, shoot_cmd], dtype=np.float32)


def _swerve_module_states(
    vx_field: float,
    vy_field: float,
    omega: float,
    theta: float,
    hx: float,
    hy: float,
) -> List[Tuple[float, float, float, float]]:
    """Compute world-space (x, y, speed, angle) for 4 corner swerve modules."""
    cos_th = math.cos(theta)
    sin_th = math.sin(theta)
    vx_r = cos_th * vx_field + sin_th * vy_field
    vy_r = -sin_th * vx_field + cos_th * vy_field

    corners = [
        (hx * 0.78, hy * 0.78),
        (hx * 0.78, -hy * 0.78),
        (-hx * 0.78, hy * 0.78),
        (-hx * 0.78, -hy * 0.78),
    ]
    modules: List[Tuple[float, float, float, float]] = []
    for mx_r, my_r in corners:
        mvx_r = vx_r - omega * my_r
        mvy_r = vy_r + omega * mx_r
        spd = math.hypot(mvx_r, mvy_r)
        ang_r = math.atan2(mvy_r, mvx_r) if spd > 0.05 else 0.0
        # World position of wheel
        wx = cos_th * mx_r - sin_th * my_r
        wy = sin_th * mx_r + cos_th * my_r
        modules.append((wx, wy, spd, theta + ang_r))
    return modules


def run_pygame_visualizer(env: FRCSwerveSimEnv, runner: PolicyRunner, fixed_mode: Optional[int]) -> None:
    """Interactive 50Hz real-time Pygame renderer."""
    import pygame

    pygame.init()
    win_w, win_h = 1320, 720
    margin_left = 40
    margin_top = 40
    hud_width = 330
    avail_w = win_w - margin_left - hud_width - 30
    avail_h = win_h - margin_top - 50

    scale = min(avail_w / env.field_length, avail_h / env.field_width)
    field_px_w = int(env.field_length * scale)
    field_px_h = int(env.field_width * scale)
    origin_x = margin_left
    origin_y = margin_top + field_px_h  # Bottom-left (0,0) Blue-Alliance origin

    def w2p(wx: float, wy: float) -> Tuple[int, int]:
        return int(origin_x + wx * scale), int(origin_y - wy * scale)

    def p2w(px: int, py: int) -> Tuple[float, float]:
        wx = (px - origin_x) / scale
        wy = (origin_y - py) / scale
        return (
            max(0.4, min(env.field_length - 0.4, wx)),
            max(0.4, min(env.field_width - 0.4, wy)),
        )

    screen = pygame.display.set_mode((win_w, win_h))
    pygame.display.set_caption("FRC Swerve RL Simulator (Blue-Alliance Origin | 24.55\" x 18.55\")")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas", 15)
    font_lg = pygame.font.SysFont("consolas", 18, bold=True)

    obs, info = env.reset(options={"task_mode": fixed_mode} if fixed_mode is not None else None)
    paused = False
    manual_goal_override = False
    forced_def_count: Optional[int] = None
    last_inf_ms = 0.0
    last_decoded: Dict[str, Any] = {
        "vx": 0.0,
        "vy": 0.0,
        "omega": 0.0,
        "mechanism_action": MECH_IDLE,
        "trigger_mechanism": False,
    }
    shot_visual_timer = 0
    shot_start = (0.0, 0.0)
    shot_end = (0.0, 0.0)
    trail: List[Tuple[float, float]] = []

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_r:
                    opts: Dict[str, Any] = {}
                    if fixed_mode is not None:
                        opts["task_mode"] = fixed_mode
                    if forced_def_count is not None:
                        opts["num_defense_bots"] = forced_def_count
                    obs, info = env.reset(options=opts if opts else None)
                    trail.clear()
                    manual_goal_override = False
                elif event.key in (pygame.K_0, pygame.K_1, pygame.K_2, pygame.K_3):
                    new_mode = int(event.key - pygame.K_0)
                    fixed_mode = new_mode
                    env.task_mode = new_mode
                    if new_mode == MODE_INTAKE_PIECE:
                        env.has_piece = False
                    elif new_mode in (MODE_SCORE_PIECE, MODE_PASS_PIECE):
                        env.has_piece = True
                elif event.key == pygame.K_q:
                    env.goal_heading = wrap_angle(env.goal_heading + 0.25)
                elif event.key == pygame.K_e:
                    env.goal_heading = wrap_angle(env.goal_heading - 0.25)
                elif event.key == pygame.K_d:
                    forced_def_count = ((0 if forced_def_count is None else forced_def_count) + 1) % 3
                    opts = {"num_defense_bots": forced_def_count}
                    if fixed_mode is not None:
                        opts["task_mode"] = fixed_mode
                    obs, info = env.reset(options=opts)
                    trail.clear()
            elif event.type == pygame.MOUSEBUTTONDOWN:
                mx, my = pygame.mouse.get_pos()
                if origin_x <= mx <= origin_x + field_px_w and margin_top <= my <= origin_y:
                    wx, wy = p2w(mx, my)
                    if event.button == 1:
                        env.goal_x, env.goal_y = wx, wy
                        manual_goal_override = True
                    elif event.button == 3:
                        env.goal_heading = math.atan2(wy - env.goal_y, wx - env.goal_x)
            elif event.type == pygame.MOUSEWHEEL:
                env.goal_heading = wrap_angle(env.goal_heading + event.y * 0.15)

        if not paused:
            obs = env._get_obs()
            action, last_inf_ms = runner.predict(obs)
            last_decoded = decode_policy_action(
                action,
                env.task_mode,
                env.has_piece,
                env.max_vel,
                env.max_omega,
                action_threshold=env.action_threshold,
            )
            prev_has = env.has_piece
            obs, _, terminated, truncated, info = env.step(action)
            trail.append((env.true_x, env.true_y))
            if len(trail) > 150:
                trail.pop(0)

            if prev_has and not env.has_piece and last_decoded["mechanism_action"] in (MECH_SHOOT, MECH_PASS):
                shot_visual_timer = 25
                rear_ang = wrap_angle(env.true_theta + math.pi)
                shot_start = (env.true_x - math.cos(env.true_theta) * env.hx, env.true_y - math.sin(env.true_theta) * env.hx)
                shot_end = (shot_start[0] + math.cos(rear_ang) * 2.8, shot_start[1] + math.sin(rear_ang) * 2.8)

            if (terminated or truncated) and not manual_goal_override:
                opts = {}
                if fixed_mode is not None:
                    opts["task_mode"] = fixed_mode
                if forced_def_count is not None:
                    opts["num_defense_bots"] = forced_def_count
                obs, info = env.reset(options=opts if opts else None)
                trail.clear()

        if shot_visual_timer > 0:
            shot_visual_timer -= 1

        # ---------------------- RENDER ----------------------
        screen.fill((20, 24, 32))

        # Field carpet
        field_rect = pygame.Rect(origin_x, margin_top, field_px_w, field_px_h)
        pygame.draw.rect(screen, (38, 43, 52), field_rect)
        pygame.draw.rect(screen, (200, 205, 215), field_rect, 2)

        # Alliance wall strips & center line
        pygame.draw.line(screen, (40, 120, 255), (origin_x, margin_top), (origin_x, origin_y), 5)
        pygame.draw.line(screen, (240, 70, 70), (origin_x + field_px_w, margin_top), (origin_x + field_px_w, origin_y), 5)
        cx_px, _ = w2p(env.field_length * 0.5, 0.0)
        pygame.draw.line(screen, (90, 95, 110), (cx_px, margin_top), (cx_px, origin_y), 2)

        # 1m grid lines
        for gx in range(1, int(env.field_length)):
            px_g, _ = w2p(float(gx), 0.0)
            pygame.draw.line(screen, (48, 54, 65), (px_g, margin_top), (px_g, origin_y), 1)
        for gy in range(1, int(env.field_width)):
            _, py_g = w2p(0.0, float(gy))
            pygame.draw.line(screen, (48, 54, 65), (origin_x, py_g), (origin_x + field_px_w, py_g), 1)

        # AprilTags
        tag_color = (60, 235, 130) if env._last_vision_seen else (180, 160, 60)
        for tag in env.apriltags:
            tx, ty = w2p(tag.x, tag.y)
            pygame.draw.circle(screen, tag_color, (tx, ty), 4)

        # Static Obstacles
        for sobs in env.static_obstacles:
            if sobs.is_circle:
                ox, oy = w2p(sobs.x, sobs.y)
                pygame.draw.circle(screen, (115, 125, 145), (ox, oy), max(3, int(sobs.radius * scale)))
                pygame.draw.circle(screen, (175, 185, 200), (ox, oy), max(3, int(sobs.radius * scale)), 2)
            else:
                x0, y0 = w2p(sobs.x - sobs.half_x, sobs.y + sobs.half_y)
                bw = int(2.0 * sobs.half_x * scale)
                bh = int(2.0 * sobs.half_y * scale)
                rect = pygame.Rect(x0, y0, bw, bh)
                pygame.draw.rect(screen, (115, 125, 145), rect)
                pygame.draw.rect(screen, (175, 185, 200), rect, 2)

        # Robot trajectory trail
        if len(trail) > 1:
            pts = [w2p(px, py) for px, py in trail]
            pygame.draw.lines(screen, (75, 155, 235), False, pts, 2)

        # Goal Pose / Game Piece
        gx_px, gy_px = w2p(env.goal_x, env.goal_y)
        goal_color = (0, 230, 140) if env.task_mode != MODE_INTAKE_PIECE else (255, 155, 30)
        pygame.draw.circle(screen, goal_color, (gx_px, gy_px), 10, 2)
        if env.task_mode == MODE_INTAKE_PIECE and not env.has_piece:
            pygame.draw.circle(screen, (255, 145, 20), (gx_px, gy_px), max(5, int(0.15 * scale)))
        # Goal heading arrow (+X front) and rear shooter aim indicator (-X for score/pass)
        gh_end = w2p(env.goal_x + 0.55 * math.cos(env.goal_heading), env.goal_y + 0.55 * math.sin(env.goal_heading))
        pygame.draw.line(screen, goal_color, (gx_px, gy_px), gh_end, 3)
        if env.task_mode in (MODE_SCORE_PIECE, MODE_PASS_PIECE):
            rear_ang = env.goal_heading + math.pi
            sh_end = w2p(env.goal_x + 0.90 * math.cos(rear_ang), env.goal_y + 0.90 * math.sin(rear_ang))
            pygame.draw.line(screen, (255, 95, 95), (gx_px, gy_px), sh_end, 2)

        # Dual Limelight FOV Cones
        cone_surf = pygame.Surface((win_w, win_h), pygame.SRCALPHA)
        cone_color = (50, 240, 140, 35) if env._last_vision_seen else (240, 175, 45, 28)
        for cam_ang, half_fov, rng_m in [
            (env.true_theta, env.front_ll_half_fov, min(3.5, env.front_ll_range)),
            (wrap_angle(env.true_theta + math.pi), env.rear_ll_half_fov, min(3.5, env.rear_ll_range)),
        ]:
            p0 = w2p(env.true_x, env.true_y)
            p1 = w2p(env.true_x + rng_m * math.cos(cam_ang - half_fov), env.true_y + rng_m * math.sin(cam_ang - half_fov))
            p2 = w2p(env.true_x + rng_m * math.cos(cam_ang + half_fov), env.true_y + rng_m * math.sin(cam_ang + half_fov))
            pygame.draw.polygon(cone_surf, cone_color, [p0, p1, p2])
        screen.blit(cone_surf, (0, 0))

        # Estimated Pose Ghost (Limelight + Odom)
        def draw_robot_poly(rx: float, ry: float, rth: float, fill_col, border_col, border_w: int = 2) -> None:
            c, s = math.cos(rth), math.sin(rth)
            corners_local = [(env.hx, env.hy), (env.hx, -env.hy), (-env.hx, -env.hy), (-env.hx, env.hy)]
            pts = [w2p(rx + c * lx - s * ly, ry + s * lx + c * ly) for lx, ly in corners_local]
            if fill_col is not None:
                pygame.draw.polygon(screen, fill_col, pts)
            pygame.draw.polygon(screen, border_col, pts, border_w)

        draw_robot_poly(env.est_x, env.est_y, env.est_theta, None, (120, 220, 255), 1)
        draw_robot_poly(env.true_x, env.true_y, env.true_theta, (35, 95, 200), (95, 175, 255), 3)

        # Front (+X) Intake indicator & Rear (-X) Shooter indicator
        c, s = math.cos(env.true_theta), math.sin(env.true_theta)
        intake_ext = env.hx + (0.14 if env.intake_open else 0.03)
        int_p1 = w2p(env.true_x + c * intake_ext - s * (env.hy * 0.85), env.true_y + s * intake_ext + c * (env.hy * 0.85))
        int_p2 = w2p(env.true_x + c * intake_ext + s * (env.hy * 0.85), env.true_y + s * intake_ext - c * (env.hy * 0.85))
        intake_col = (40, 250, 140) if env.intake_open else (140, 170, 210)
        pygame.draw.line(screen, intake_col, int_p1, int_p2, 5 if env.intake_open else 3)

        # Rear (-X) Shooter indicator
        sh_p1 = w2p(env.true_x - c * env.hx - s * (env.hy * 0.55), env.true_y - s * env.hx + c * (env.hy * 0.55))
        sh_p2 = w2p(env.true_x - c * env.hx + s * (env.hy * 0.55), env.true_y - s * env.hx - c * (env.hy * 0.55))
        sh_col = (255, 110, 50) if shot_visual_timer > 0 else (225, 170, 70)
        pygame.draw.line(screen, sh_col, sh_p1, sh_p2, 4)

        # Piece held inside robot
        if env.has_piece:
            rc_px = w2p(env.true_x, env.true_y)
            pygame.draw.circle(screen, (255, 145, 20), rc_px, max(4, int(0.11 * scale)))

        # 4 Swerve Module vectors (using actual simulated module azimuth & wheel speeds)
        c, s = math.cos(env.true_theta), math.sin(env.true_theta)
        for idx, (mx_r, my_r) in enumerate(env.mod_positions):
            wx_off = c * mx_r - s * my_r
            wy_off = s * mx_r + c * my_r
            mx_px, my_px = w2p(env.true_x + wx_off, env.true_y + wy_off)
            pygame.draw.circle(screen, (220, 230, 245), (mx_px, my_px), 3)
            m_ang_world = env.true_theta + env.mod_angles[idx]
            m_spd = env.mod_speeds[idx]
            if abs(m_spd) > 0.10:
                vec_len = max(-0.45, min(0.45, m_spd * 0.12))
                vx_px, vy_px = w2p(
                    env.true_x + wx_off + vec_len * math.cos(m_ang_world),
                    env.true_y + wy_off + vec_len * math.sin(m_ang_world),
                )
                pygame.draw.line(screen, (255, 230, 70), (mx_px, my_px), (vx_px, vy_px), 2)

        # Active Shoot/Pass trajectory flash
        if shot_visual_timer > 0:
            p_start = w2p(*shot_start)
            p_end = w2p(*shot_end)
            pygame.draw.line(screen, (255, 165, 40), p_start, p_end, 3)

        # Moving Defense Robots
        for bx, by, bvx, bvy in env._defense_bots:
            b_px = w2p(bx, by)
            r_px = max(5, int(env.def_radius * scale))
            pygame.draw.circle(screen, (195, 45, 55), b_px, r_px)
            pygame.draw.circle(screen, (255, 120, 125), b_px, r_px, 2)
            v_end = w2p(bx + bvx * 0.25, by + bvy * 0.25)
            pygame.draw.line(screen, (255, 190, 190), b_px, v_end, 2)

        # ---------------------- HUD PANEL ----------------------
        hud_x = origin_x + field_px_w + 20
        dist_err = math.hypot(env.goal_x - env.true_x, env.goal_y - env.true_y)
        ang_err_deg = math.degrees(abs(wrap_angle(env.goal_heading - env.true_theta)))
        mech_name = MECH_ACTION_NAMES.get(last_decoded["mechanism_action"], "IDLE")

        lines = [
            ("FRC SWERVE AI SIM", (120, 200, 255), True),
            (f"Policy   : {runner.mode.upper()}", (220, 225, 235), False),
            (f"Mode [{env.task_mode}] : {TASK_MODE_NAMES[env.task_mode]}", (80, 240, 160), False),
            (f"Mech Cmd : {mech_name}", (255, 205, 85), False),
            (f"HasPiece : {env.has_piece} | Intake: {'OPEN' if env.intake_open else 'CLOSED'}", (220, 225, 235), False),
            ("", (220, 225, 235), False),
            ("POSE & VELOCITY", (120, 200, 255), True),
            (f"Pose     : ({env.true_x:5.2f}, {env.true_y:5.2f}) m", (220, 225, 235), False),
            (f"Heading  : {math.degrees(env.true_theta):+6.1f} deg", (220, 225, 235), False),
            (f"Goal Err : {dist_err:4.2f} m | {ang_err_deg:5.1f} deg", (220, 225, 235), False),
            (f"Cmd Vx   : {last_decoded['vx']:+5.2f} m/s", (220, 225, 235), False),
            (f"Cmd Vy   : {last_decoded['vy']:+5.2f} m/s", (220, 225, 235), False),
            (f"Cmd W    : {last_decoded['omega']:+5.2f} rad/s", (220, 225, 235), False),
            ("", (220, 225, 235), False),
            ("REAL-LIFE SENSORS & DR", (120, 200, 255), True),
            (f"Limelight: {'TAG LOCK' if env._last_vision_seen else 'ODOM ONLY'}", (90, 240, 140) if env._last_vision_seen else (255, 185, 65), False),
            (f"Friction : {env.carpet_friction:.2f}x", (220, 225, 235), False),
            (f"Battery  : {env.battery_voltage:.2f} V", (220, 225, 235), False),
            (f"Ctrl Lag : {env.ctrl_delay_steps * 20} ms", (220, 225, 235), False),
            (f"Defense  : {len(env._defense_bots)} bots", (220, 225, 235), False),
            (f"Inference: {last_inf_ms:.2f} ms", (220, 225, 235), False),
            ("", (220, 225, 235), False),
            ("CONTROLS", (120, 200, 255), True),
            ("L-Click  : Move Goal Pose", (180, 190, 205), False),
            ("R-Click  : Aim Goal Heading", (180, 190, 205), False),
            ("Q / E    : Rotate Goal Heading", (180, 190, 205), False),
            ("0 / 1/2/3: Switch Task Mode", (180, 190, 205), False),
            ("D        : Cycle Defense Bots", (180, 190, 205), False),
            ("R / Space: Reset / Pause", (180, 190, 205), False),
        ]

        yy = margin_top
        for text, col, is_hdr in lines:
            if text:
                surf = (font_lg if is_hdr else font).render(text, True, col)
                screen.blit(surf, (hud_x, yy))
            yy += 22 if is_hdr else 20

        pygame.display.flip()
        clock.tick(50)

    pygame.quit()


def run_matplotlib_visualizer(env: FRCSwerveSimEnv, runner: PolicyRunner, fixed_mode: Optional[int]) -> None:
    """Fallback Matplotlib 2D live field visualizer when Pygame is not available."""
    import matplotlib.pyplot as plt
    from matplotlib import patches
    from matplotlib.animation import FuncAnimation

    fig, ax = plt.subplots(figsize=(12, 6.2))
    fig.patch.set_facecolor("#141820")
    ax.set_facecolor("#262b34")
    ax.set_xlim(0.0, env.field_length)
    ax.set_ylim(0.0, env.field_width)
    ax.set_aspect("equal")
    ax.set_title("FRC Swerve AI Field Simulator (Matplotlib Fallback)", color="white")
    ax.tick_params(colors="lightgray")

    # Static obstacles
    for sobs in env.static_obstacles:
        if sobs.is_circle:
            ax.add_patch(patches.Circle((sobs.x, sobs.y), sobs.radius, fc="#737d91", ec="#afb9c8", lw=1.5))
        else:
            ax.add_patch(
                patches.Rectangle(
                    (sobs.x - sobs.half_x, sobs.y - sobs.half_y),
                    2.0 * sobs.half_x,
                    2.0 * sobs.half_y,
                    fc="#737d91",
                    ec="#afb9c8",
                    lw=1.5,
                )
            )

    obs, _ = env.reset(options={"task_mode": fixed_mode} if fixed_mode is not None else None)
    state_holder = {"obs": obs}

    robot_poly = patches.Polygon([[0, 0]] * 4, closed=True, fc="#235fc8", ec="#5fafff", lw=2)
    ax.add_patch(robot_poly)
    goal_dot, = ax.plot([], [], "o", color="#00e68c", ms=9)
    heading_line, = ax.plot([], [], color="#40fa8c", lw=2.5)
    def_plots = [ax.add_patch(patches.Circle((-10, -10), env.def_radius, fc="#c32d37", ec="#ff787d", lw=1.5)) for _ in range(2)]
    status_txt = ax.text(0.3, env.field_width - 0.55, "", color="white", fontsize=9, family="monospace")

    def update(_frame: int):
        action, _ = runner.predict(state_holder["obs"])
        next_obs, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            next_obs, _ = env.reset(options={"task_mode": fixed_mode} if fixed_mode is not None else None)
        state_holder["obs"] = next_obs

        c, s = math.cos(env.true_theta), math.sin(env.true_theta)
        corners = [(env.hx, env.hy), (env.hx, -env.hy), (-env.hx, -env.hy), (-env.hx, env.hy)]
        robot_poly.set_xy([(env.true_x + c * lx - s * ly, env.true_y + s * lx + c * ly) for lx, ly in corners])
        goal_dot.set_data([env.goal_x], [env.goal_y])
        heading_line.set_data(
            [env.true_x, env.true_x + (env.hx + 0.3) * c],
            [env.true_y, env.true_y + (env.hx + 0.3) * s],
        )
        for idx, patch in enumerate(def_plots):
            if idx < len(env._defense_bots):
                patch.center = (env._defense_bots[idx][0], env._defense_bots[idx][1])
            else:
                patch.center = (-10.0, -10.0)
        status_txt.set_text(
            f"Mode: {TASK_MODE_NAMES[env.task_mode]} | HasPiece: {env.has_piece} | Intake: {env.intake_open}"
        )
        return robot_poly, goal_dot, heading_line, status_txt, *def_plots

    _anim = FuncAnimation(fig, update, interval=20, blit=False, cache_frame_data=False)
    plt.tight_layout()
    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-time FRC Swerve RL Field Visualizer")
    parser.add_argument("--model", type=str, default=None, help="Path to trained .onnx or .zip policy")
    parser.add_argument("--config", type=str, default=None, help="Path to robot_config.yaml")
    parser.add_argument("--mode", type=int, choices=[0, 1, 2, 3], default=None, help="Lock task mode (0..3)")
    parser.add_argument("--demo", action="store_true", help="Run baseline demo controller without a trained model")
    parser.add_argument("--backend", choices=["auto", "pygame", "matplotlib"], default="auto")
    args = parser.parse_args()

    model_path = args.model
    if model_path is None and not args.demo and os.path.exists("frc_policy.onnx"):
        model_path = "frc_policy.onnx"

    env = FRCSwerveSimEnv(config_path=args.config, fixed_task_mode=args.mode)
    runner = PolicyRunner(model_path, env, demo=(args.demo or model_path is None))

    use_pygame = args.backend == "pygame"
    if args.backend == "auto":
        try:
            import pygame  # noqa: F401
            use_pygame = True
        except ImportError:
            use_pygame = False

    if use_pygame:
        run_pygame_visualizer(env, runner, args.mode)
    else:
        run_matplotlib_visualizer(env, runner, args.mode)


if __name__ == "__main__":
    main()
