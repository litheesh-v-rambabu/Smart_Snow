"""
bc_warmstart.py
===============
Warm-start a PPO policy from the greedy heuristic, then fine-tune with PPO.

Steps
-----
1. Roll out the heuristic and record (observation, heuristic action) pairs.
2. Behaviour cloning: maximise log pi(a_heuristic | s) with the PPO policy's
   own MultiDiscrete head (optionally also fit the value head to the
   heuristic's discounted returns so PPO does not start with a random critic).
3. Optional DAgger rounds: roll out the *cloned* policy, label the states it
   actually visits with the heuristic's action, and retrain on the union.
   This fixes the usual BC failure where small mistakes lead to states the
   heuristic never showed it.
4. Optional PPO fine-tuning from the cloned weights.
5. Score heuristic / BC / fine-tuned with eval/protocol.py in the training mode.

Weights are saved as a plain PyTorch state dict and loaded with
``weights_only=True``, which cannot run code when opened.

Example (short validation run on the synthetic 100-node graph)
--------------------------------------------------------------
python3 training/bc_warmstart.py --episodes 20 --dagger_rounds 2 \\
    --finetune_steps 20000 --eval_episodes 10 --out results/bc_warmstart.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from env.buffalo_snow_env import BuffaloSnowEnv  # noqa: E402
from agents.heuristic import GreedyHeuristicAgent  # noqa: E402
from eval import protocol  # noqa: E402


# ── Safe weight files ─────────────────────────────────────────────────

def save_policy_weights(policy, path: str) -> None:
    import torch
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(policy.state_dict(), path)


def load_policy_weights(policy, path: str) -> None:
    import torch
    state = torch.load(path, map_location="cpu", weights_only=True)
    policy.load_state_dict(state)


# ── Data collection ───────────────────────────────────────────────────

def _discounted(rewards: List[float], gamma: float) -> np.ndarray:
    out = np.zeros(len(rewards), dtype=np.float64)
    g = 0.0
    for i in range(len(rewards) - 1, -1, -1):
        g = rewards[i] + gamma * g
        out[i] = g
    return out


def collect(env_config: Dict, seeds, actor=None, gamma: float = 0.99
            ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Roll out ``actor`` (None = the heuristic itself) and label every visited
    state with the heuristic's action. Returns obs, heuristic actions and the
    discounted return of the trajectory that was actually followed.
    """
    env = BuffaloSnowEnv(seed=int(seeds[0]), **env_config)
    expert = GreedyHeuristicAgent(env)
    obs_buf, act_buf, ret_buf = [], [], []
    for s in seeds:
        obs, _ = env.reset(seed=int(s))
        rewards = []
        while True:
            seg_label = expert.select_action()
            zone_mode = env.action_mode == "zone"
            label = env.edge_zones[seg_label] if zone_mode else seg_label
            obs_buf.append(obs.copy())
            act_buf.append(np.asarray(label, dtype=np.int64))
            if actor is None:   # follow the expert's exact segment choice
                obs, r, term, trunc, _ = env.step_segments(seg_label)
            else:
                obs, r, term, trunc, _ = env.step(actor(obs))
            rewards.append(r)
            if term or trunc:
                break
        ret_buf.append(_discounted(rewards, gamma))
    return (np.asarray(obs_buf, dtype=np.float32),
            np.asarray(act_buf, dtype=np.int64),
            np.concatenate(ret_buf).astype(np.float32))


# ── Behaviour cloning ─────────────────────────────────────────────────

def bc_train(policy, obs: np.ndarray, acts: np.ndarray, returns: Optional[np.ndarray],
             epochs: int = 30, lr: float = 1e-3, batch_size: int = 256,
             value_coef: float = 0.5, seed: int = 0) -> Dict[str, float]:
    import torch
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = policy.device
    o = torch.as_tensor(obs, device=device)
    a = torch.as_tensor(acts, device=device)
    if returns is not None:
        # Scale-free value loss: returns are ~1e4-1e5 in magnitude.
        r = torch.as_tensor(returns, device=device)
        r_scale = float(r.std().clamp_min(1.0))
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    n = len(o)
    policy.set_training_mode(True)
    hist = {}
    for ep in range(epochs):
        perm = rng.permutation(n)
        tot_nll = tot_v = 0.0
        for start in range(0, n, batch_size):
            idx = torch.as_tensor(perm[start:start + batch_size], device=device)
            values, log_prob, _ = policy.evaluate_actions(o[idx], a[idx])
            nll = -log_prob.mean()
            loss = nll
            if returns is not None:
                v_loss = torch.mean(((values.flatten() - r[idx]) / r_scale) ** 2)
                loss = loss + value_coef * v_loss
                tot_v += float(v_loss.detach()) * len(idx)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
            tot_nll += float(nll.detach()) * len(idx)
        hist = {"epoch": ep + 1, "nll": tot_nll / n, "value_loss": tot_v / n}
    policy.set_training_mode(False)
    hist["per_truck_accuracy"] = action_accuracy(policy, obs, acts)
    return hist


def action_accuracy(policy, obs: np.ndarray, acts: np.ndarray) -> float:
    """Share of truck decisions where the policy's greedy action = heuristic's."""
    import torch
    with torch.no_grad():
        pred, _ = policy.predict(obs, deterministic=True)
    return float(np.mean(np.asarray(pred) == acts))


def make_actor(policy):
    def act(obs):
        a, _ = policy.predict(obs, deterministic=True)
        return np.asarray(a)
    return act


# ── Pipeline ──────────────────────────────────────────────────────────

def run(args) -> Dict:
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.monitor import Monitor

    env_config = {
        "n_trucks": args.n_trucks, "n_zones": 10, "max_steps": args.max_steps,
        "snowfall_intensity": args.intensity, "n_nodes": args.n_nodes,
        "extended_obs": args.extended_obs, "action_mode": args.action_mode,
    }
    if args.static_snow:
        env_config["static_snow"] = True

    def env_fn():
        return Monitor(BuffaloSnowEnv(seed=args.seed, **env_config))

    vec = make_vec_env(env_fn, n_envs=args.n_envs, seed=args.seed)
    model = PPO("MlpPolicy", vec, seed=args.seed, verbose=0, device="cpu",
                learning_rate=args.ft_lr, n_steps=args.n_steps, batch_size=64,
                ent_coef=args.ent_coef, clip_range=0.1, gamma=0.99, gae_lambda=0.95)

    report: Dict = {"env_config": env_config, "args": vars(args), "bc": []}
    t0 = time.time()

    # 1–2. Clone the heuristic on its own trajectories
    train_seeds = list(range(args.seed, args.seed + args.episodes))
    obs, acts, rets = collect(env_config, train_seeds)
    hist = bc_train(model.policy, obs, acts, rets if args.pretrain_value else None,
                    epochs=args.bc_epochs, lr=args.bc_lr, seed=args.seed)
    hist.update(round=0, n_samples=len(obs))
    report["bc"].append(hist)
    print(f"[bc] round 0: {len(obs)} samples, nll {hist['nll']:.3f}, "
          f"acc {hist['per_truck_accuracy']:.3f}")

    # 3. DAgger
    for k in range(1, args.dagger_rounds + 1):
        d_seeds = list(range(args.seed + 10_000 * k, args.seed + 10_000 * k + args.episodes))
        o2, a2, r2 = collect(env_config, d_seeds, actor=make_actor(model.policy))
        obs, acts, rets = (np.concatenate([obs, o2]), np.concatenate([acts, a2]),
                           np.concatenate([rets, r2]))
        hist = bc_train(model.policy, obs, acts, rets if args.pretrain_value else None,
                        epochs=args.bc_epochs, lr=args.bc_lr, seed=args.seed + k)
        hist.update(round=k, n_samples=len(obs))
        report["bc"].append(hist)
        print(f"[bc] dagger round {k}: {len(obs)} samples, nll {hist['nll']:.3f}, "
              f"acc {hist['per_truck_accuracy']:.3f}")

    os.makedirs(args.model_dir, exist_ok=True)
    bc_path = os.path.join(args.model_dir, f"bc_ppo_seed{args.seed}.pt")
    save_policy_weights(model.policy, bc_path)
    protocol.save_env_config(bc_path.replace(".pt", ".zip"), env_config,
                             {"agent": "ppo", "seed": args.seed, "kind": "bc_weights"})
    report["bc_weights"] = bc_path

    # 5a. Evaluate heuristic and BC policy in the training mode
    eval_seeds = range(args.eval_seed_offset, args.eval_seed_offset + args.eval_episodes)
    results = {
        "Heuristic": protocol.evaluate(protocol.heuristic_policy(), env_config, eval_seeds)["summary"],
        "BC": protocol.evaluate(protocol.sb3_policy(model), env_config, eval_seeds)["summary"],
    }
    if args.random_baseline:
        results["Random"] = protocol.evaluate(protocol.random_policy(), env_config, eval_seeds)["summary"]

    # 4. PPO fine-tune from the cloned weights
    if args.finetune_steps > 0:
        model.learn(total_timesteps=args.finetune_steps, progress_bar=False)
        ft_path = os.path.join(args.model_dir, f"bc_ppo_finetuned_seed{args.seed}")
        model.save(ft_path)
        protocol.save_env_config(ft_path, env_config, {
            "agent": "ppo", "seed": args.seed, "init_policy": bc_path,
            "total_timesteps": args.finetune_steps})
        results["BC+PPO"] = protocol.evaluate(protocol.sb3_policy(model), env_config, eval_seeds)["summary"]
        report["finetuned_model"] = ft_path + ".zip"

    # Optional: PPO from scratch with the same budget, as a control
    if args.scratch_control and args.finetune_steps > 0:
        scratch = PPO("MlpPolicy", make_vec_env(env_fn, n_envs=args.n_envs, seed=args.seed),
                      seed=args.seed, verbose=0, device="cpu", n_steps=args.n_steps,
                      batch_size=64, ent_coef=0.01)
        scratch.learn(total_timesteps=args.finetune_steps, progress_bar=False)
        results["PPO scratch"] = protocol.evaluate(protocol.sb3_policy(scratch), env_config, eval_seeds)["summary"]

    report["results"] = results
    report["wall_time_s"] = time.time() - t0
    print(f"\n=== BC warm start | intensity {args.intensity} | "
          f"{args.eval_episodes} eval episodes ===")
    print(protocol.format_table(results))
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2)
        print(f"[bc] saved {args.out}")
    return report


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--intensity", default="medium")
    ap.add_argument("--n_trucks", type=int, default=3)
    ap.add_argument("--max_steps", type=int, default=200)
    ap.add_argument("--n_nodes", type=int, default=100)
    ap.add_argument("--static_snow", action="store_true")
    ap.add_argument("--extended_obs", action=argparse.BooleanOptionalAction, default=True,
                    help="truck zones in the observation (the heuristic depends on them)")
    ap.add_argument("--action_mode", choices=["segment", "zone"], default="zone")
    ap.add_argument("--episodes", type=int, default=20, help="heuristic episodes per round")
    ap.add_argument("--dagger_rounds", type=int, default=2)
    ap.add_argument("--bc_epochs", type=int, default=30)
    ap.add_argument("--bc_lr", type=float, default=1e-3)
    ap.add_argument("--pretrain_value", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--finetune_steps", type=int, default=20_000)
    ap.add_argument("--ft_lr", type=float, default=1e-4)
    ap.add_argument("--ent_coef", type=float, default=0.001)
    ap.add_argument("--n_steps", type=int, default=1024)
    ap.add_argument("--n_envs", type=int, default=1)
    ap.add_argument("--scratch_control", action="store_true",
                    help="also train PPO from scratch with the same budget")
    ap.add_argument("--random_baseline", action="store_true")
    ap.add_argument("--eval_episodes", type=int, default=10)
    ap.add_argument("--eval_seed_offset", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model_dir", default="models")
    ap.add_argument("--out", default=None)
    return ap.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
