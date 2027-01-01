"""
evaluate_seeds.py
=================
Multi-seed evaluation in the same environment mode the agent was trained in.

Examples
--------
# Heuristic only, medium snow, 10 episodes
python3 eval/evaluate_seeds.py --episodes 10

# PPO trained with three seeds, scored in its own training mode and in the
# fully dynamic mode, next to the heuristic
python3 eval/evaluate_seeds.py \\
    --models models/ppo_seed42_final.zip models/ppo_seed43_final.zip \\
             models/ppo_seed44_final.zip \\
    --mode both --episodes 10 --out results/eval_ppo_seeds.json

The heuristic is always scored in the same config as the models, so the
comparison stays fair in every mode.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from eval import protocol  # noqa: E402


def load_sb3(path: str):
    from stable_baselines3 import A2C, DQN, PPO
    classes = {"ppo": PPO, "a2c": A2C, "dqn": DQN}
    try:
        from sb3_contrib import MaskablePPO
        classes["maskableppo"] = MaskablePPO
    except ImportError:
        pass
    meta_path = protocol.sidecar_path(path)
    algo = None
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            algo = json.load(f).get("agent")
    if algo is None:
        name = os.path.basename(path).lower()
        algo = next((k for k in ("maskableppo", "ppo", "a2c", "dqn") if name.startswith(k)), "ppo")
    return classes[algo].load(path, device="cpu"), algo


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="*", default=[], help="SB3 .zip files, one per training seed")
    ap.add_argument("--mode", choices=["train", "dynamic", "both"], default="train")
    ap.add_argument("--intensity", default=None, help="override snowfall intensity")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--seed_offset", type=int, default=1000,
                    help="episode seeds start here (kept apart from training seeds)")
    ap.add_argument("--no_heuristic", action="store_true")
    ap.add_argument("--random", action="store_true", help="also score a random policy")
    ap.add_argument("--urgency_heuristic", action="store_true",
                    help="also score the heuristic that ranks roads by the urgency penalty")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    models = []
    base_cfg = None
    for path in args.models:
        model, algo = load_sb3(path)
        cfg = protocol.load_env_config(path)
        if cfg is None:
            print(f"[eval] {path}: no .env.json sidecar, using the Phase 1 default config")
            cfg = dict(protocol.DEFAULT_ENV_CONFIG)
        if base_cfg is None:
            base_cfg = cfg
        elif cfg != base_cfg:
            print(f"[eval] WARNING {path} was trained with a different env config")
        models.append((path, algo, model, cfg))
    if base_cfg is None:
        base_cfg = dict(protocol.DEFAULT_ENV_CONFIG)

    seeds = range(args.seed_offset, args.seed_offset + args.episodes)
    modes = ["train", "dynamic"] if args.mode == "both" else [args.mode]
    report = {"episode_seeds": list(seeds), "modes": {}}

    for mode in modes:
        cfg = protocol.resolve_mode(base_cfg, mode, args.intensity)
        table = {}
        mode_out = {"env_config": cfg, "agents": {}}
        if not args.no_heuristic:
            r = protocol.evaluate(protocol.heuristic_policy(), cfg, seeds)
            table["Heuristic"] = r["summary"]
            mode_out["agents"]["Heuristic"] = r
        if args.urgency_heuristic:
            r = protocol.evaluate(protocol.heuristic_policy(score="urgency"), cfg, seeds)
            table["Heuristic (urgency)"] = r["summary"]
            mode_out["agents"]["Heuristic (urgency)"] = r
        if args.random:
            r = protocol.evaluate(protocol.random_policy(), cfg, seeds)
            table["Random"] = r["summary"]
            mode_out["agents"]["Random"] = r
        by_algo = {}
        for path, algo, model, mcfg in models:
            r = protocol.evaluate(protocol.sb3_policy(model), protocol.resolve_mode(mcfg, mode, args.intensity), seeds)
            mode_out["agents"][path] = r
            by_algo.setdefault(algo.upper(), []).append(r)
        for algo, runs in by_algo.items():
            label = f"{algo} (x{len(runs)} seeds)" if len(runs) > 1 else algo
            table[label] = protocol.across_models(runs) if len(runs) > 1 else runs[0]["summary"]
            mode_out["agents"][label + " [across seeds]"] = table[label]
        report["modes"][mode] = mode_out
        print(f"\n=== mode: {mode} | intensity: {cfg['snowfall_intensity']} | "
              f"static_snow: {cfg.get('static_snow', False)} | episodes: {len(seeds)} ===")
        print(protocol.format_table(table))

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2)
        print(f"\n[eval] saved {args.out}")
    return report


if __name__ == "__main__":
    main()
