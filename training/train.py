"""
train.py
========
Training pipeline for SmartSnow RL agents.

Supports:
    - DQN  (stable-baselines3)
    - PPO  (stable-baselines3)
    - A2C  (stable-baselines3)
    - MaskablePPO (sb3-contrib, optional)

All agents are trained under identical environment settings for fair comparison.
Hyperparameters are loaded from configs/*.yaml.
"""

import os
import sys
import time
import json
import yaml
import argparse
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from env.buffalo_snow_env import BuffaloSnowEnv
from eval.protocol import save_env_config

# ── Stable-Baselines3 imports (graceful fallback) ─────────────────────
SB3_AVAILABLE = False
try:
    from stable_baselines3 import DQN, PPO, A2C
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
    from stable_baselines3.common.monitor import Monitor
    SB3_AVAILABLE = True
except ImportError:
    print("[train] stable-baselines3 not found. Run: pip install stable-baselines3")

MASKABLE_AVAILABLE = False
try:
    from sb3_contrib import MaskablePPO
    MASKABLE_AVAILABLE = True
except ImportError:
    pass


# ── Default hyperparameters ───────────────────────────────────────────
DEFAULT_CONFIGS = {
    "dqn": {
        "learning_rate":     1e-4,
        "buffer_size":       50_000,
        "learning_starts":   1_000,
        "batch_size":        64,
        "gamma":             0.99,
        "exploration_fraction": 0.25,
        "exploration_final_eps": 0.05,
        "train_freq":        4,
        "target_update_interval": 500,
        "policy":            "MlpPolicy",
    },
    "ppo": {
        "learning_rate":     3e-4,
        "n_steps":           1024,
        "batch_size":        64,
        "n_epochs":          10,
        "gamma":             0.99,
        "gae_lambda":        0.95,
        "clip_range":        0.2,
        "ent_coef":          0.01,
        "policy":            "MlpPolicy",
    },
    "a2c": {
        "learning_rate":     7e-4,
        "n_steps":           5,
        "gamma":             0.99,
        "gae_lambda":        1.0,
        "ent_coef":          0.0,
        "vf_coef":           0.5,
        "max_grad_norm":     0.5,
        "policy":            "MlpPolicy",
    },
}

AGENT_CLASSES = {
    "dqn": "DQN",
    "ppo": "PPO",
    "a2c": "A2C",
    "maskableppo": "MaskablePPO",
}


def load_config(agent_name: str, config_dir: str = None) -> dict:
    """Load hyperparameters from YAML or use defaults."""
    agent_lower = agent_name.lower().replace("-", "")
    cfg = DEFAULT_CONFIGS.get(agent_lower, DEFAULT_CONFIGS["ppo"]).copy()

    if config_dir:
        path = os.path.join(config_dir, f"{agent_lower}.yaml")
        if os.path.exists(path):
            with open(path) as f:
                override = yaml.safe_load(f) or {}
            cfg.update(override)
            print(f"[train] Loaded config from {path}")

    return cfg


def build_env_config(intensity="medium", n_trucks=3, max_steps=200, **env_kwargs):
    """The single env config used for training, the eval callback and the
    .env.json sidecar that eval/evaluate_seeds.py reads back."""
    cfg = {
        "n_trucks": n_trucks,
        "n_zones": 10,
        "max_steps": max_steps,
        "snowfall_intensity": intensity,
    }
    cfg.update({k: v for k, v in env_kwargs.items() if v is not None})
    return cfg


def make_env(intensity="medium", n_trucks=3, max_steps=200, seed=0, env_config=None):
    """Factory function for creating a monitored environment."""
    cfg = env_config or build_env_config(intensity, n_trucks, max_steps)

    def _init():
        return Monitor(BuffaloSnowEnv(seed=seed, **cfg))
    return _init


def train_agent(
    agent_name: str,
    total_timesteps: int = 50_000,
    n_trucks: int = 3,
    snowfall_intensity: str = "medium",
    max_steps: int = 200,
    log_dir: str = "logs",
    model_dir: str = "models",
    config_dir: str = None,
    seed: int = 42,
    eval_freq: int = 5_000,
    env_kwargs: dict = None,
    n_envs: int = 1,
    init_policy: str = None,
    run_name: str = None,
    hparams: dict = None,
):
    """
    Train a single RL agent and save the model + logs.

    Returns
    -------
    model : trained SB3 model
    metrics : dict with training summary
    """
    if not SB3_AVAILABLE:
        raise RuntimeError("stable-baselines3 is required. pip install stable-baselines3")

    agent_key = agent_name.lower().replace("-", "")
    cfg = load_config(agent_key, config_dir)
    if hparams:
        cfg.update(hparams)
    policy = cfg.pop("policy", "MlpPolicy")
    env_config = build_env_config(snowfall_intensity, n_trucks, max_steps,
                                  **(env_kwargs or {}))
    run_name = run_name or f"{agent_key}_seed{seed}"

    # ── Create environments (train and eval share one config) ─────
    train_env = make_vec_env(
        make_env(seed=seed, env_config=env_config),
        n_envs=n_envs,
        seed=seed,
    )
    eval_env = make_env(seed=seed + 100, env_config=env_config)()

    # ── Log dirs ──────────────────────────────────────────────────
    tb_log   = os.path.join(log_dir, agent_key)
    try:
        import torch.utils.tensorboard  # noqa: F401
    except ImportError:
        tb_log = None   # SB3 refuses tensorboard_log without tensorboard installed
    save_dir = os.path.join(model_dir)
    if tb_log:
        os.makedirs(tb_log, exist_ok=True)
    os.makedirs(save_dir, exist_ok=True)

    # ── Callbacks ─────────────────────────────────────────────────
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=os.path.join(save_dir, f"best_{run_name}"),
        log_path=os.path.join(log_dir, f"eval_{run_name}"),
        eval_freq=eval_freq,
        n_eval_episodes=5,
        deterministic=True,
        render=False,
    )

    # ── Build model ───────────────────────────────────────────────
    model_cls_map = {
        "dqn": DQN, "ppo": PPO, "a2c": A2C,
    }

    if agent_key == "maskableppo" and MASKABLE_AVAILABLE:
        model = MaskablePPO(policy, train_env, verbose=0,
                            tensorboard_log=tb_log, seed=seed, **cfg)
    elif agent_key in model_cls_map:
        model = model_cls_map[agent_key](
            policy, train_env, verbose=0,
            tensorboard_log=tb_log, seed=seed, **cfg
        )
    else:
        raise ValueError(f"Unknown agent: {agent_name}. Choose from {list(AGENT_CLASSES.keys())}")

    if init_policy:
        # Warm start from a behaviour-cloned policy (training/bc_warmstart.py).
        from training.bc_warmstart import load_policy_weights
        load_policy_weights(model.policy, init_policy)
        print(f"[train] Initialised policy weights from {init_policy}")

    # ── Train ─────────────────────────────────────────────────────
    start = time.time()
    print(f"[train] Training {agent_name.upper()} for {total_timesteps:,} timesteps …")
    model.learn(
        total_timesteps=total_timesteps,
        callback=eval_callback,
        progress_bar=False,
    )
    elapsed = time.time() - start

    # ── Save ──────────────────────────────────────────────────────
    save_path = os.path.join(save_dir, f"{run_name}_final")
    model.save(save_path)
    save_env_config(save_path, env_config, {
        "agent": agent_key, "seed": seed, "total_timesteps": total_timesteps,
        "init_policy": init_policy,
    })
    print(f"[train] Model saved to {save_path}.zip  ({elapsed:.0f}s)")

    metrics = {
        "agent":         agent_name,
        "total_timesteps": total_timesteps,
        "train_time_s":  elapsed,
        "intensity":     snowfall_intensity,
        "n_trucks":      n_trucks,
        "seed":          seed,
        "env_config":    env_config,
        "save_path":     save_path + ".zip",
    }

    return model, metrics


def train_all(
    agents=("dqn", "ppo", "a2c"),
    total_timesteps=50_000,
    **kwargs,
):
    """Train all specified agents and return results dict."""
    if not SB3_AVAILABLE:
        print("[train] stable-baselines3 not available. Skipping training.")
        return {}

    results = {}
    for agent in agents:
        try:
            model, metrics = train_agent(agent, total_timesteps=total_timesteps, **kwargs)
            results[agent] = {"model": model, "metrics": metrics}
        except Exception as e:
            print(f"[train] ERROR training {agent}: {e}")
            results[agent] = {"error": str(e)}
    return results


# ── CLI ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SmartSnow agent trainer")
    parser.add_argument("--agent",      default="ppo",     help="Agent: dqn|ppo|a2c")
    parser.add_argument("--timesteps",  type=int, default=50_000)
    parser.add_argument("--intensity",  default="medium")
    parser.add_argument("--n_trucks",   type=int, default=3)
    parser.add_argument("--seed",       type=int, default=42)
    parser.add_argument("--seeds",      type=int, nargs="*", default=None,
                        help="train one model per seed, e.g. --seeds 42 43 44")
    parser.add_argument("--max_steps",  type=int, default=200)
    parser.add_argument("--n_envs",     type=int, default=1)
    parser.add_argument("--eval_freq",  type=int, default=5_000)
    parser.add_argument("--log_dir",    default="logs")
    parser.add_argument("--model_dir",  default="models")
    parser.add_argument("--clearance_mode", action="store_true",
                        help="static snow, urgency_coef 0.0005, clearance weight 5.0")
    parser.add_argument("--static_snow", action="store_true")
    parser.add_argument("--urgency_coef", type=float, default=None)
    parser.add_argument("--clearance_reward_weight", type=float, default=None)
    parser.add_argument("--extended_obs", action="store_true",
                        help="add truck zones + high-pri fraction to the observation")
    parser.add_argument("--action_mode", choices=["segment", "zone"], default=None,
                        help="zone: each truck picks a zone, env picks the segment")
    parser.add_argument("--ent_coef", type=float, default=None)
    parser.add_argument("--init_policy", default=None,
                        help="policy weights from training/bc_warmstart.py")
    args = parser.parse_args()

    env_kwargs = {
        "static_snow": True if (args.static_snow or args.clearance_mode) else None,
        "urgency_coef": args.urgency_coef if args.urgency_coef is not None
                        else (0.0005 if args.clearance_mode else None),
        "clearance_reward_weight": args.clearance_reward_weight
                        if args.clearance_reward_weight is not None
                        else (5.0 if args.clearance_mode else None),
        "extended_obs": True if args.extended_obs else None,
        "action_mode": args.action_mode,
    }
    hparams = {"ent_coef": args.ent_coef} if args.ent_coef is not None else None

    for seed in (args.seeds or [args.seed]):
        model, metrics = train_agent(
            agent_name=args.agent,
            total_timesteps=args.timesteps,
            snowfall_intensity=args.intensity,
            n_trucks=args.n_trucks,
            max_steps=args.max_steps,
            seed=seed,
            log_dir=args.log_dir,
            model_dir=args.model_dir,
            eval_freq=args.eval_freq,
            env_kwargs=env_kwargs,
            n_envs=args.n_envs,
            init_policy=args.init_policy,
            hparams=hparams,
        )
        print(json.dumps({k: v for k, v in metrics.items() if k != "model"}, indent=2))
