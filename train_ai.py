"""
Multi-Core PPO Training & Verified ONNX Export for FRC Swerve RL.

Optimized for Oracle Cloud Always Free VM.Standard.A1.Flex (ARM64, 4 OCPU, 24 GB RAM):
- Pins per-worker BLAS/PyTorch threads to 1 so SubprocVecEnv scales cleanly across cores
- Uses VecNormalize for observation & reward normalization and automatically saves
  matching vecnormalize.pkl alongside checkpoints and best_model.zip
- Supports CLI flags: --timesteps, --n-envs, --resume, --export-only, --output
- Bakes VecNormalize (obs_mean, obs_var, clip_obs) directly inside frc_policy.onnx
  plus exports frc_policy_meta.json and verifies numerical parity via onnxruntime.
"""

from __future__ import annotations

import os

# Prevent OpenMP/BLAS thread oversubscription across SubprocVecEnv workers
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import inspect
import json
import pickle
from typing import Any, Callable, Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback, EvalCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor, VecNormalize

from frc_sim import (
    ACTION_DIM,
    FRCSwerveSimEnv,
    MECH_ACTION_NAMES,
    OBS_DIM,
    TASK_MODE_NAMES,
    load_robot_config,
)


def make_env(config: Dict[str, Any], rank: int, seed: int) -> Callable[[], FRCSwerveSimEnv]:
    """Factory for SubprocVecEnv worker environments."""
    def _init() -> FRCSwerveSimEnv:
        torch.set_num_threads(1)
        env = FRCSwerveSimEnv(config=config)
        env.reset(seed=seed + rank)
        return env

    return _init


class SaveVecNormalizeCallback(BaseCallback):
    """Saves VecNormalize statistics whenever triggered (e.g., on new best eval model)."""

    def __init__(self, save_path: str, train_env: VecNormalize, verbose: int = 0) -> None:
        super().__init__(verbose)
        self.save_path = save_path
        self.train_env = train_env

    def _on_step(self) -> bool:
        os.makedirs(os.path.dirname(os.path.abspath(self.save_path)), exist_ok=True)
        self.train_env.save(self.save_path)
        if self.verbose > 0:
            print(f"[Train] Saved VecNormalize stats -> {self.save_path}")
        return True


class PeriodicVecNormCheckpointCallback(BaseCallback):
    """Saves VecNormalize stats periodically matching CheckpointCallback cadence."""

    def __init__(self, save_freq: int, save_dir: str, train_env: VecNormalize) -> None:
        super().__init__(0)
        self.save_freq = save_freq
        self.save_dir = save_dir
        self.train_env = train_env

    def _on_step(self) -> bool:
        if self.n_calls % self.save_freq == 0:
            os.makedirs(self.save_dir, exist_ok=True)
            step_path = os.path.join(self.save_dir, f"frc_ppo_{self.num_timesteps}_steps_vecnormalize.pkl")
            latest_path = os.path.join(self.save_dir, "vecnormalize_latest.pkl")
            self.train_env.save(step_path)
            self.train_env.save(latest_path)
        return True


class OnnxPolicyWrapper(nn.Module):
    """
    Wraps SB3 PPO deterministic actor with baked-in VecNormalize observation scaling
    so deployment needs zero external normalization code.
    """

    def __init__(
        self,
        policy: Any,
        obs_mean: np.ndarray,
        obs_var: np.ndarray,
        clip_obs: float = 10.0,
        epsilon: float = 1e-8,
    ) -> None:
        super().__init__()
        self.register_buffer("obs_mean", torch.tensor(obs_mean, dtype=torch.float32))
        self.register_buffer("obs_std", torch.tensor(np.sqrt(obs_var + epsilon), dtype=torch.float32))
        self.clip_obs = float(clip_obs)
        self.pi_features_extractor = policy.pi_features_extractor
        self.mlp_extractor = policy.mlp_extractor
        self.action_net = policy.action_net

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        norm_obs = torch.clamp((obs - self.obs_mean) / self.obs_std, -self.clip_obs, self.clip_obs)
        features = self.pi_features_extractor(norm_obs)
        latent_pi = self.mlp_extractor.forward_actor(features)
        raw_actions = self.action_net(latent_pi)
        return torch.clamp(raw_actions, -1.0, 1.0)


def find_matching_vecnorm(model_path: str) -> Optional[str]:
    """Locate a matching vecnormalize.pkl next to a checkpoint or best_model."""
    model_abs = os.path.abspath(model_path)
    parent = os.path.dirname(model_abs)
    stem = os.path.splitext(model_abs)[0]

    candidates = [
        f"{stem}_vecnormalize.pkl",
        os.path.join(parent, "vecnormalize.pkl"),
        os.path.join(parent, "vecnormalize_latest.pkl"),
        os.path.join("checkpoints", "best_model", "vecnormalize.pkl"),
        os.path.join("checkpoints", "vecnormalize_latest.pkl"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return None


def export_policy_to_onnx(
    model: PPO,
    obs_mean: np.ndarray,
    obs_var: np.ndarray,
    clip_obs: float,
    epsilon: float,
    output_path: str,
    cfg: Dict[str, Any],
) -> None:
    """Export deterministic PPO policy + baked-in normalization to ONNX and verify via onnxruntime."""
    model.policy.eval()
    wrapper = OnnxPolicyWrapper(
        model.policy,
        obs_mean=obs_mean,
        obs_var=obs_var,
        clip_obs=clip_obs,
        epsilon=epsilon,
    ).cpu()
    wrapper.eval()

    dummy_obs = torch.zeros((1, OBS_DIM), dtype=torch.float32)
    export_kwargs: Dict[str, Any] = {
        "input_names": ["obs"],
        "output_names": ["action"],
        "opset_version": 17,
        "do_constant_folding": True,
        "dynamic_axes": {"obs": {0: "batch"}, "action": {0: "batch"}},
    }
    sig_params = inspect.signature(torch.onnx.export).parameters
    if "dynamo" in sig_params:
        export_kwargs["dynamo"] = False
    if "external_data" in sig_params:
        export_kwargs["external_data"] = False

    out_dir = os.path.dirname(os.path.abspath(output_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    try:
        torch.onnx.export(wrapper, (dummy_obs,), output_path, **export_kwargs)
        print(f"[Export] Saved ONNX policy -> {output_path}")
    except ImportError as exc:
        print(f"[WARN] Could not export ONNX model (missing package: {exc}). Install 'onnx onnxscript' to export.")
        return

    # Save metadata JSON sidecar
    meta_path = os.path.splitext(output_path)[0] + "_meta.json"
    meta = {
        "obs_dim": OBS_DIM,
        "action_dim": ACTION_DIM,
        "obs_mean": [float(v) for v in obs_mean],
        "obs_var": [float(v) for v in obs_var],
        "clip_obs": float(clip_obs),
        "epsilon": float(epsilon),
        "task_modes": TASK_MODE_NAMES,
        "mechanism_actions": MECH_ACTION_NAMES,
        "robot_limits": {
            "max_linear_vel_mps": float(cfg["robot"]["max_linear_vel_mps"]),
            "max_angular_vel_radps": float(cfg["robot"]["max_angular_vel_radps"]),
            "dt": float(cfg["robot"]["dt"]),
        },
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[Export] Saved metadata sidecar -> {meta_path}")

    # Verify with onnxruntime
    try:
        import onnx
        import onnxruntime as ort

        onnx_model = onnx.load(output_path)
        onnx.checker.check_model(onnx_model)

        sess = ort.InferenceSession(output_path, providers=["CPUExecutionProvider"])
        inp_name = sess.get_inputs()[0].name

        rng = np.random.default_rng(0)
        test_obs = rng.uniform(-1.2, 1.2, size=(8, OBS_DIM)).astype(np.float32)

        with torch.no_grad():
            pt_out = wrapper(torch.from_numpy(test_obs)).numpy()
        ort_out = sess.run(None, {inp_name: test_obs})[0]

        max_diff = float(np.max(np.abs(pt_out - ort_out)))
        if not np.allclose(pt_out, ort_out, atol=1e-5):
            raise RuntimeError(f"ONNX verification mismatch! max_diff={max_diff:.6e}")
        print(f"[Verify] onnxruntime check PASSED (max numerical diff = {max_diff:.2e})")
    except ImportError as exc:
        print(f"[WARN] Skipping onnxruntime verification (missing package: {exc}).")


def build_vec_env(cfg: Dict[str, Any], n_envs: int, seed: int, norm_path: Optional[str] = None) -> VecNormalize:
    """Create SubprocVecEnv + VecMonitor + VecNormalize."""
    env_fns = [make_env(cfg, rank=i, seed=seed) for i in range(n_envs)]
    if n_envs > 1:
        vec_env = SubprocVecEnv(env_fns, start_method="spawn")
    else:
        vec_env = DummyVecEnv(env_fns)
    vec_env = VecMonitor(vec_env)

    if norm_path is not None and os.path.exists(norm_path):
        print(f"[Train] Loading VecNormalize stats from {norm_path}")
        vec_norm = VecNormalize.load(norm_path, vec_env)
        vec_norm.training = True
        vec_norm.norm_reward = True
        return vec_norm

    return VecNormalize(vec_env, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=float(cfg["training"]["gamma"]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-Core PPO Training & ONNX Export for FRC Swerve RL")
    parser.add_argument("--config", type=str, default=None, help="Path to robot_config.yaml")
    parser.add_argument("--timesteps", type=int, default=None, help="Total training timesteps")
    parser.add_argument("--n-envs", type=int, default=None, help="Number of parallel SubprocVecEnv workers")
    parser.add_argument("--resume", type=str, default=None, help="Resume training from checkpoint .zip")
    parser.add_argument("--export-only", type=str, default=None, help="Skip training and export existing .zip to ONNX")
    parser.add_argument("--output", type=str, default=None, help="Output ONNX path (default from robot_config.yaml)")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    args = parser.parse_args()

    torch.set_num_threads(1)
    cfg = load_robot_config(args.config)
    train_cfg = cfg["training"]

    seed = int(args.seed if args.seed is not None else train_cfg.get("seed", 42))
    n_envs = int(args.n_envs if args.n_envs is not None else train_cfg.get("n_envs", 4))
    total_timesteps = int(args.timesteps if args.timesteps is not None else train_cfg.get("total_timesteps", 2_000_000))
    onnx_output = args.output or str(train_cfg.get("onnx_export_path", "frc_policy.onnx"))

    # -------------------- EXPORT-ONLY MODE --------------------
    if args.export_only:
        zip_path = args.export_only
        if not os.path.exists(zip_path):
            raise FileNotFoundError(f"Model checkpoint not found: {zip_path}")
        print(f"[Export-Only] Loading PPO model from {zip_path}")
        model = PPO.load(zip_path, device="cpu")
        norm_path = find_matching_vecnorm(zip_path)
        if norm_path:
            print(f"[Export-Only] Using VecNormalize stats from {norm_path}")
            with open(norm_path, "rb") as f:
                vn = pickle.load(f)
            obs_mean = np.asarray(vn.obs_rms.mean, dtype=np.float32)
            obs_var = np.asarray(vn.obs_rms.var, dtype=np.float32)
            clip_obs = float(vn.clip_obs)
            eps = float(vn.epsilon)
        else:
            print("[WARN] No vecnormalize.pkl found; exporting with identity normalization (mean=0, var=1).")
            obs_mean = np.zeros(OBS_DIM, dtype=np.float32)
            obs_var = np.ones(OBS_DIM, dtype=np.float32)
            clip_obs = 10.0
            eps = 1e-8

        export_policy_to_onnx(model, obs_mean, obs_var, clip_obs, eps, onnx_output, cfg)
        return

    # -------------------- TRAINING MODE --------------------
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("checkpoints/best_model", exist_ok=True)
    os.makedirs("logs", exist_ok=True)

    resume_norm = find_matching_vecnorm(args.resume) if args.resume else None
    train_env = build_vec_env(cfg, n_envs=n_envs, seed=seed, norm_path=resume_norm)

    # Evaluation environment (single-process, stats synced automatically by EvalCallback)
    eval_base = VecMonitor(DummyVecEnv([make_env(cfg, rank=999, seed=seed + 1000)]))
    eval_env = VecNormalize(
        eval_base,
        norm_obs=True,
        norm_reward=False,
        clip_obs=10.0,
        training=False,
    )

    if args.resume:
        print(f"[Train] Resuming PPO training from {args.resume}")
        model = PPO.load(args.resume, env=train_env, device="cpu", tensorboard_log="./logs/")
        reset_timesteps = False
    else:
        hidden_sizes = [int(h) for h in train_cfg.get("policy_hidden_sizes", [256, 256])]
        policy_kwargs = dict(
            activation_fn=nn.Tanh,
            net_arch=dict(pi=hidden_sizes, vf=hidden_sizes),
        )
        model = PPO(
            policy="MlpPolicy",
            env=train_env,
            learning_rate=float(train_cfg.get("learning_rate", 3e-4)),
            n_steps=int(train_cfg.get("n_steps", 2048)),
            batch_size=int(train_cfg.get("batch_size", 256)),
            n_epochs=int(train_cfg.get("n_epochs", 10)),
            gamma=float(train_cfg.get("gamma", 0.99)),
            gae_lambda=float(train_cfg.get("gae_lambda", 0.95)),
            clip_range=float(train_cfg.get("clip_range", 0.2)),
            ent_coef=float(train_cfg.get("ent_coef", 0.005)),
            policy_kwargs=policy_kwargs,
            tensorboard_log="./logs/",
            seed=seed,
            device="cpu",
            verbose=1,
        )
        reset_timesteps = True

    ckpt_freq = max(1, int(train_cfg.get("checkpoint_freq", 50_000)) // max(1, n_envs))
    eval_freq = max(1, int(train_cfg.get("eval_freq", 25_000)) // max(1, n_envs))
    eval_episodes = int(train_cfg.get("eval_episodes", 20))

    ckpt_cb = CheckpointCallback(
        save_freq=ckpt_freq,
        save_path="./checkpoints/",
        name_prefix="frc_ppo",
        verbose=1,
    )
    vec_ckpt_cb = PeriodicVecNormCheckpointCallback(
        save_freq=ckpt_freq,
        save_dir="./checkpoints/",
        train_env=train_env,
    )
    best_vec_cb = SaveVecNormalizeCallback(
        save_path="./checkpoints/best_model/vecnormalize.pkl",
        train_env=train_env,
        verbose=1,
    )
    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path="./checkpoints/best_model/",
        log_path="./logs/",
        eval_freq=eval_freq,
        n_eval_episodes=eval_episodes,
        deterministic=True,
        callback_on_new_best=best_vec_cb,
        verbose=1,
    )
    callbacks = CallbackList([ckpt_cb, vec_ckpt_cb, eval_cb])

    print(f"[Train] Starting PPO: timesteps={total_timesteps:,}, n_envs={n_envs}, seed={seed}")
    try:
        model.learn(
            total_timesteps=total_timesteps,
            callback=callbacks,
            reset_num_timesteps=reset_timesteps,
            progress_bar=False,
        )
    except KeyboardInterrupt:
        print("\n[Train] Interrupted by user! Saving current weights before exit...")
    finally:
        final_zip = os.path.join("checkpoints", "frc_ppo_final.zip")
        final_vec = os.path.join("checkpoints", "vecnormalize_final.pkl")
        model.save(final_zip)
        train_env.save(final_vec)
        print(f"[Train] Saved final checkpoint -> {final_zip}")
        print(f"[Train] Saved final VecNormalize -> {final_vec}")

        # Export best model if available, otherwise export final model
        best_zip = os.path.join("checkpoints", "best_model", "best_model.zip")
        best_vec = os.path.join("checkpoints", "best_model", "vecnormalize.pkl")
        if os.path.exists(best_zip) and os.path.exists(best_vec):
            print("[Export] Exporting best evaluation model to ONNX...")
            export_model = PPO.load(best_zip, device="cpu")
            with open(best_vec, "rb") as f:
                vn = pickle.load(f)
        else:
            print("[Export] Exporting final trained model to ONNX...")
            export_model = model
            vn = train_env

        export_policy_to_onnx(
            export_model,
            obs_mean=np.asarray(vn.obs_rms.mean, dtype=np.float32),
            obs_var=np.asarray(vn.obs_rms.var, dtype=np.float32),
            clip_obs=float(vn.clip_obs),
            epsilon=float(vn.epsilon),
            output_path=onnx_output,
            cfg=cfg,
        )

        train_env.close()
        eval_env.close()


if __name__ == "__main__":
    main()
