"""
tests/test_next_steps.py
========================
Tests for the evaluation protocol, metric fixes, reward breakdown,
behaviour-cloning warm start and fleet sweep.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from env.buffalo_snow_env import BuffaloSnowEnv
from eval import protocol
from eval.fleet_sweep import trucks_needed

SMALL = dict(n_trucks=2, n_zones=5, max_steps=15, n_nodes=36)


def test_default_obs_shape_unchanged():
    # Phase 1 models were trained on a 32-dim observation; keep the default.
    env = BuffaloSnowEnv(n_trucks=3, n_zones=10, seed=0)
    assert env.observation_space.shape == (32,)


def test_extended_obs_shape_and_checker():
    env = BuffaloSnowEnv(extended_obs=True, seed=0, **SMALL)
    assert env.observation_space.shape == (5 * 3 + 2 + 1 + 2,)
    check_env(env, skip_render_check=True)
    obs, _ = env.reset(seed=3)
    for _ in range(10):
        obs, *_ = env.step(env.action_space.sample())
        assert env.observation_space.contains(obs)


def test_reward_components_sum_to_reward():
    env = BuffaloSnowEnv(seed=0, **SMALL)
    env.reset(seed=1)
    for _ in range(10):
        _, r, term, trunc, info = env.step(env.action_space.sample())
        comps = info["reward_components"]
        assert set(comps) == {"clearance", "revisit", "urgency", "fuel", "high_pri_bonus"}
        assert r == pytest.approx(sum(comps.values()), rel=1e-9, abs=1e-9)
        if term or trunc:
            break


def test_default_reward_unchanged_by_refactor():
    # The breakdown must not change the reward itself: recompute step 1 by hand.
    env = BuffaloSnowEnv(seed=0, snowfall_intensity="none", **SMALL)
    env.reset(seed=5)
    pri = env.edge_priorities.copy()
    snow = env.snow_depth.copy()
    action = np.array([0, 0])
    _, r, _, _, info = env.step(action)
    # truck 0 clears segment 0, truck 1 revisits it
    expected_clear = pri[0] * 2.0 if snow[0] > 0 else 0.0
    assert info["reward_components"]["clearance"] == pytest.approx(expected_clear)
    assert info["reward_components"]["revisit"] == pytest.approx(-0.5)


def test_metric_artifact_and_passable_metric():
    """
    The legacy clearance_pct counts only depth == 0. Snow is added to every
    segment after plowing, so one snowy step wipes it out even though the
    plowed segment is still nearly bare. passable_pct does not have that flaw.
    """
    env = BuffaloSnowEnv(seed=0, snowfall_intensity="none", **SMALL)
    env.reset(seed=2)
    # Plow many segments with no snow falling
    for i in range(0, env.n_segments, env.n_trucks):
        env.step(np.array([i, min(i + 1, env.n_segments - 1)]))
        if env.current_step >= env.max_steps - 1:
            break
    cleared_before = float(np.mean(env.snow_depth == 0)) * 100
    assert cleared_before > 0
    # Now a light snowfall lands on everything
    env.snow_model.sample = lambda *a, **k: 0.2
    env.intensity = "low"
    _, _, _, _, info = env.step(np.array([0, 0]))
    assert info["clearance_pct"] == 0.0          # legacy metric collapses
    assert info["passable_pct"] >= cleared_before  # 0.2 in is still passable


def test_high_pri_metrics_consistent():
    env = BuffaloSnowEnv(seed=0, **SMALL)
    _, info = env.reset(seed=0)
    for _ in range(5):
        _, _, _, _, info = env.step(env.action_space.sample())
    assert 0.0 <= info["high_pri_cleared_pct"] <= info["high_pri_passable_pct"] <= 100.0
    # If every high-priority segment is at zero, the fraction must be 100
    env.snow_depth[env.high_pri_mask] = 0.0
    assert env._get_info()["high_pri_cleared_pct"] == 100.0
    assert env._get_info()["high_pri_cleared"] is True


def test_static_snow_never_adds_snow():
    env = BuffaloSnowEnv(seed=0, snowfall_intensity="blizzard", static_snow=True, **SMALL)
    env.reset(seed=0)
    prev = env.snow_depth.sum()
    for _ in range(10):
        env.step(env.action_space.sample())
        assert env.snow_depth.sum() <= prev + 1e-6
        prev = env.snow_depth.sum()


def test_get_config_round_trip(tmp_path):
    env = BuffaloSnowEnv(seed=0, urgency_coef=0.001, static_snow=True,
                         extended_obs=True, **SMALL)
    cfg = env.get_config()
    model_path = str(tmp_path / "ppo_seed1_final.zip")
    protocol.save_env_config(model_path, cfg, {"agent": "ppo"})
    assert os.path.exists(str(tmp_path / "ppo_seed1_final.env.json"))
    loaded = protocol.load_env_config(model_path)
    assert loaded == cfg
    env2 = protocol.make_env(loaded, seed=0)
    assert env2.observation_space.shape == env.observation_space.shape
    assert env2.urgency_coef == 0.001 and env2.static_snow


def test_resolve_mode():
    train_cfg = dict(SMALL, static_snow=True, snowfall_intensity="medium")
    assert protocol.resolve_mode(train_cfg, "train") == train_cfg
    dyn = protocol.resolve_mode(train_cfg, "dynamic", "high")
    assert dyn["static_snow"] is False and dyn["snowfall_intensity"] == "high"
    with pytest.raises(ValueError):
        protocol.resolve_mode(train_cfg, "other")


def test_protocol_evaluate_heuristic_beats_random_on_passable():
    cfg = dict(SMALL, snowfall_intensity="none", max_steps=20)
    seeds = range(100, 103)
    h = protocol.evaluate(protocol.heuristic_policy(), cfg, seeds)["summary"]
    r = protocol.evaluate(protocol.random_policy(), cfg, seeds)["summary"]
    assert h["n_episodes"] == 3
    for key in ("total_reward", "avg_passable_pct", "reward_urgency", "final_clearance_pct"):
        assert f"{key}_mean" in h and f"{key}_std" in h
    assert h["avg_passable_pct_mean"] >= r["avg_passable_pct_mean"]


def test_evaluation_is_reproducible():
    cfg = dict(SMALL, max_steps=10)
    a = protocol.evaluate(protocol.random_policy(), cfg, range(3))["summary"]
    b = protocol.evaluate(protocol.random_policy(), cfg, range(3))["summary"]
    assert a == b


def test_across_models():
    runs = [{"summary": {"total_reward_mean": x, "total_reward_std": 0.0}} for x in (1.0, 3.0)]
    out = protocol.across_models(runs)
    assert out["total_reward_mean"] == 2.0 and out["total_reward_std"] == 1.0


def test_urgency_heuristic_option():
    from agents.heuristic import GreedyHeuristicAgent
    env = BuffaloSnowEnv(seed=0, **SMALL)
    env.reset(seed=0)
    a = GreedyHeuristicAgent(env, score="urgency").select_action()
    assert len(set(a.tolist())) == env.n_trucks
    with pytest.raises(ValueError):
        GreedyHeuristicAgent(env, score="nope")
    s = protocol.evaluate(protocol.heuristic_policy(score="urgency"), dict(SMALL), range(2))["summary"]
    assert "total_reward_mean" in s


def test_trucks_needed():
    rows = [
        {"intensity": "high", "n_trucks": 3, "avg_high_pri_passable_pct_mean": 50},
        {"intensity": "high", "n_trucks": 8, "avg_high_pri_passable_pct_mean": 95},
        {"intensity": "blizzard", "n_trucks": 8, "avg_high_pri_passable_pct_mean": 40},
    ]
    assert trucks_needed(rows, 90) == {"blizzard": None, "high": 8}


def test_bc_collect_shapes():
    from training.bc_warmstart import collect, _discounted
    cfg = dict(SMALL, extended_obs=True)
    obs, acts, rets = collect(cfg, [0, 1])
    assert obs.shape == (2 * SMALL["max_steps"], 5 * 3 + 2 + 1 + 2)
    assert acts.shape == (len(obs), SMALL["n_trucks"])
    assert rets.shape == (len(obs),)
    np.testing.assert_allclose(_discounted([1.0, 1.0], 0.5), [1.5, 1.0])


def test_bc_learns_heuristic_and_weights_round_trip(tmp_path):
    pytest.importorskip("stable_baselines3")
    from stable_baselines3 import PPO
    from training.bc_warmstart import (collect, bc_train, action_accuracy,
                                       save_policy_weights, load_policy_weights)
    cfg = dict(SMALL, extended_obs=True)
    env = BuffaloSnowEnv(seed=0, **cfg)
    model = PPO("MlpPolicy", env, seed=0, device="cpu", n_steps=64, batch_size=32)
    obs, acts, rets = collect(cfg, [0, 1, 2])
    before = action_accuracy(model.policy, obs, acts)
    hist = bc_train(model.policy, obs, acts, rets, epochs=40, lr=3e-3, seed=0)
    assert hist["per_truck_accuracy"] > before
    path = str(tmp_path / "bc.pt")
    save_policy_weights(model.policy, path)
    fresh = PPO("MlpPolicy", env, seed=1, device="cpu", n_steps=64, batch_size=32)
    load_policy_weights(fresh.policy, path)
    assert action_accuracy(fresh.policy, obs, acts) == pytest.approx(hist["per_truck_accuracy"])


def test_zone_action_mode():
    env = BuffaloSnowEnv(seed=0, action_mode="zone", extended_obs=True, **SMALL)
    assert list(env.action_space.nvec) == [env.n_zones] * env.n_trucks
    check_env(env, skip_render_check=True)
    env.reset(seed=4)
    segs = env.zones_to_segments(np.array([0, 0]))
    assert len(set(segs.tolist())) == 2                       # no two trucks on one segment
    assert all(env.snow_depth[s] > 0 for s in segs)           # always a snowy segment
    assert all(env.edge_zones[s] == 0 for s in segs if np.any(env.snow_depth[env.zone_segments[0]] > 0))
    mask = env.action_masks()
    assert mask.shape == (env.n_trucks * env.n_zones,) and mask.dtype == bool
    with pytest.raises(ValueError):
        BuffaloSnowEnv(seed=0, action_mode="bad", **SMALL)


def test_heuristic_scored_on_segments_in_zone_mode():
    cfg = dict(SMALL, action_mode="zone", max_steps=10)
    seg_cfg = dict(SMALL, max_steps=10)
    a = protocol.evaluate(protocol.heuristic_policy(), cfg, range(2))["summary"]
    b = protocol.evaluate(protocol.heuristic_policy(), seg_cfg, range(2))["summary"]
    assert a["total_reward_mean"] == pytest.approx(b["total_reward_mean"])
