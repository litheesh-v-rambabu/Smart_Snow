"""
fleet_sweep.py
==============
How many trucks does each snow intensity need? Sweeps fleet size with the
greedy heuristic (cheap, no training) and reports passable-road metrics.

Example
-------
python3 eval/fleet_sweep.py --intensities high blizzard \\
    --trucks 1 3 5 8 12 16 --episodes 5 --out results/fleet_sweep.json

"Trucks needed" for an intensity is the smallest fleet whose mean
episode-average high-priority passable % reaches --target (default 90).
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from eval import protocol  # noqa: E402


def sweep(intensities, trucks, episodes, max_steps=200, n_nodes=100,
          seed_offset=1000, policy="heuristic"):
    bind = protocol.heuristic_policy() if policy == "heuristic" else protocol.random_policy()
    rows = []
    for inten in intensities:
        for n in trucks:
            cfg = dict(protocol.DEFAULT_ENV_CONFIG, n_trucks=n, max_steps=max_steps,
                       n_nodes=n_nodes, snowfall_intensity=inten)
            s = protocol.evaluate(bind, cfg, range(seed_offset, seed_offset + episodes))["summary"]
            rows.append({"intensity": inten, "n_trucks": n, **s})
            print(f"{inten:>9} trucks={n:>3} | avg passable {s['avg_passable_pct_mean']:6.2f}% "
                  f"± {s['avg_passable_pct_std']:5.2f} | avg high-pri passable "
                  f"{s['avg_high_pri_passable_pct_mean']:6.2f}% | reward "
                  f"{s['total_reward_mean']:,.0f}")
    return rows


def trucks_needed(rows, target):
    out = {}
    for inten in sorted({r["intensity"] for r in rows}):
        ok = [r["n_trucks"] for r in rows
              if r["intensity"] == inten and r["avg_high_pri_passable_pct_mean"] >= target]
        out[inten] = min(ok) if ok else None
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--intensities", nargs="+", default=["high", "blizzard"])
    ap.add_argument("--trucks", nargs="+", type=int, default=[1, 3, 5, 8, 12, 16])
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--max_steps", type=int, default=200)
    ap.add_argument("--n_nodes", type=int, default=100)
    ap.add_argument("--target", type=float, default=90.0)
    ap.add_argument("--policy", choices=["heuristic", "random"], default="heuristic")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    rows = sweep(args.intensities, args.trucks, args.episodes, args.max_steps, args.n_nodes,
                 policy=args.policy)
    need = trucks_needed(rows, args.target)
    print(f"\nTrucks needed for >= {args.target:.0f}% avg high-priority passable: {need}")
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump({"args": vars(args), "rows": rows, "trucks_needed": need}, f, indent=2)
        print(f"[sweep] saved {args.out}")
    return rows, need


if __name__ == "__main__":
    main()
