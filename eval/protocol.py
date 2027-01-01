"""
protocol.py
===========
One evaluation protocol shared by every agent, so RL and the heuristic are
scored the same way and in the same environment mode they were trained in.

Why this exists
---------------
* Train/eval mismatch: models used to be scored in whatever environment the
  evaluation script built, not the one they were trained in. ``train.py`` now
  writes an ``<model>.env.json`` sidecar with the exact env config, and
  ``load_env_config`` reads it back, so "train mode" evaluation is the default.
* Metrics: ``clearance_pct`` counts only segments at exactly 0 inches. New snow
  is added to every segment after plowing, so after any snowy step it reads ~0
  no matter how well the agent plowed. We report threshold-based
  ``passable_pct`` metrics, their episode-average, and a per-component reward
  breakdown alongside the legacy numbers.
* Seeds: results are mean ± std over episodes and, when several models (one per
  training seed) are given, mean ± std across those models.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from env.buffalo_snow_env import BuffaloSnowEnv  # noqa: E402

PolicyFn = Callable[[BuffaloSnowEnv, np.ndarray], np.ndarray]

# Metrics read from the final step's info dict.
FINAL_KEYS = (
    "clearance_pct",
    "passable_pct",
    "high_pri_cleared_pct",
    "high_pri_passable_pct",
    "priority_weighted_passable_pct",
)
# Metrics averaged over every step of the episode (less noisy than final-step).
AVG_KEYS = ("passable_pct", "high_pri_passable_pct", "priority_weighted_passable_pct")
COMPONENTS = ("clearance", "revisit", "urgency", "fuel", "high_pri_bonus")

DEFAULT_ENV_CONFIG = {
    "n_trucks": 3,
    "n_zones": 10,
    "max_steps": 200,
    "snowfall_intensity": "medium",
    "use_real_graph": False,
    "n_nodes": 100,
}


# ── Env config round trip ─────────────────────────────────────────────

def sidecar_path(model_path: str) -> str:
    base = model_path[:-4] if model_path.endswith(".zip") else model_path
    return base + ".env.json"


def save_env_config(model_path: str, env_config: Dict, extra: Optional[Dict] = None) -> str:
    path = sidecar_path(model_path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    payload = {"env_config": dict(env_config)}
    if extra:
        payload.update(extra)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    return path


def load_env_config(model_path: str) -> Optional[Dict]:
    path = sidecar_path(model_path)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)["env_config"]


def resolve_mode(train_cfg: Dict, mode: str, intensity: Optional[str] = None) -> Dict:
    """
    mode="train"   : exactly the training config (the fair comparison)
    mode="dynamic" : training config but with live snowfall (static_snow off)
                     and, if given, a different intensity — the old eval setup
    """
    cfg = dict(train_cfg)
    if mode == "dynamic":
        cfg["static_snow"] = False
    elif mode != "train":
        raise ValueError(f"mode must be 'train' or 'dynamic', got {mode!r}")
    if intensity:
        cfg["snowfall_intensity"] = intensity
    return cfg


def make_env(cfg: Dict, seed: int = 0) -> BuffaloSnowEnv:
    return BuffaloSnowEnv(seed=seed, **cfg)


# ── Policies ──────────────────────────────────────────────────────────

def heuristic_policy(lookahead: int = 8, score: str = "default") -> Callable[[BuffaloSnowEnv], PolicyFn]:
    """Factory: returns a function that binds a heuristic to an env."""
    from agents.heuristic import GreedyHeuristicAgent

    def bind(env: BuffaloSnowEnv) -> PolicyFn:
        agent = GreedyHeuristicAgent(env, lookahead=lookahead, score=score)
        return lambda _env, _obs: agent.select_action()

    bind.native_segments = True   # heuristic always picks segments directly
    return bind


def sb3_policy(model, deterministic: bool = True) -> Callable[[BuffaloSnowEnv], PolicyFn]:
    """Wrap a Stable-Baselines3 model; passes action masks to MaskablePPO."""
    use_masks = type(model).__name__ == "MaskablePPO"

    def bind(env: BuffaloSnowEnv) -> PolicyFn:
        def act(e, obs):
            if use_masks:
                a, _ = model.predict(obs, deterministic=deterministic,
                                     action_masks=e.action_masks())
            else:
                a, _ = model.predict(obs, deterministic=deterministic)
            return np.asarray(a)
        return act

    return bind


def random_policy() -> Callable[[BuffaloSnowEnv], PolicyFn]:
    def bind(env: BuffaloSnowEnv) -> PolicyFn:
        return lambda e, _obs: e.action_space.sample()
    return bind


# ── Episode runner ────────────────────────────────────────────────────

def run_episode(env: BuffaloSnowEnv, policy: PolicyFn, seed: int) -> Dict[str, float]:
    obs, info = env.reset(seed=seed)
    env.action_space.seed(seed)
    total = 0.0
    comp = {k: 0.0 for k in COMPONENTS}
    avg = {k: 0.0 for k in AVG_KEYS}
    distance = 0.0
    steps = 0
    high_pri_step = None

    native = getattr(policy, "native_segments", False)
    while True:
        action = policy(env, obs)
        step = env.step_segments if native else env.step
        obs, reward, terminated, truncated, info = step(action)
        total += reward
        steps += 1
        distance += info.get("distance", 0.0)
        for k, v in info.get("reward_components", {}).items():
            comp[k] = comp.get(k, 0.0) + v
        for k in AVG_KEYS:
            avg[k] += info[k]
        if high_pri_step is None and info.get("high_pri_cleared", False):
            high_pri_step = info["step"]
        if terminated or truncated:
            break

    rec = {"total_reward": total, "episode_length": steps, "total_distance": distance,
           "high_pri_clear_step": high_pri_step if high_pri_step is not None else steps,
           "high_pri_ever_cleared": float(high_pri_step is not None)}
    for k in FINAL_KEYS:
        rec[f"final_{k}"] = info[k]
    for k in AVG_KEYS:
        rec[f"avg_{k}"] = avg[k] / max(steps, 1)
    for k, v in comp.items():
        rec[f"reward_{k}"] = v
    return rec


def aggregate(records: Sequence[Dict[str, float]]) -> Dict[str, float]:
    out: Dict[str, float] = {"n_episodes": len(records)}
    for key in records[0]:
        vals = np.array([r[key] for r in records], dtype=float)
        out[f"{key}_mean"] = float(vals.mean())
        out[f"{key}_std"] = float(vals.std())
    return out


def evaluate(bind_policy: Callable[[BuffaloSnowEnv], PolicyFn], cfg: Dict,
             episode_seeds: Iterable[int]) -> Dict:
    episode_seeds = list(episode_seeds)
    env = make_env(cfg, seed=episode_seeds[0] if episode_seeds else 0)
    policy = bind_policy(env)
    if getattr(bind_policy, "native_segments", False):
        policy.native_segments = True
    records = [run_episode(env, policy, s) for s in episode_seeds]
    return {"summary": aggregate(records), "episodes": records}


def across_models(per_model: List[Dict]) -> Dict[str, float]:
    """Mean ± std of per-model means (one model per training seed)."""
    keys = [k[:-5] for k in per_model[0]["summary"] if k.endswith("_mean")]
    out: Dict[str, float] = {"n_models": len(per_model)}
    for k in keys:
        vals = np.array([m["summary"][f"{k}_mean"] for m in per_model])
        out[f"{k}_mean"] = float(vals.mean())
        out[f"{k}_std"] = float(vals.std())
    return out


HEADLINE = (
    ("total_reward", "Total reward", 0),
    ("avg_passable_pct", "Avg passable %", 2),
    ("avg_high_pri_passable_pct", "Avg high-pri passable %", 2),
    ("final_passable_pct", "Final passable %", 2),
    ("final_clearance_pct", "Final clearance % (legacy)", 2),
    ("final_high_pri_cleared_pct", "Final high-pri cleared % (legacy)", 2),
    ("reward_clearance", "  reward: clearance", 0),
    ("reward_urgency", "  reward: urgency", 0),
    ("reward_revisit", "  reward: revisit", 0),
    ("reward_fuel", "  reward: fuel", 2),
    ("reward_high_pri_bonus", "  reward: high-pri bonus", 0),
)


def format_table(results: Dict[str, Dict[str, float]]) -> str:
    names = list(results)
    w = 22
    lines = [f"{'Metric':<34}" + "".join(f"{n:>{w}}" for n in names)]
    lines.append("-" * len(lines[0]))
    for key, label, dp in HEADLINE:
        row = f"{label:<34}"
        for n in names:
            s = results[n]
            if f"{key}_mean" not in s:
                row += f"{'-':>{w}}"
                continue
            cell = f"{s[f'{key}_mean']:.{dp}f} ± {s[f'{key}_std']:.{dp}f}"
            row += f"{cell:>{w}}"
        lines.append(row)
    return "\n".join(lines)
