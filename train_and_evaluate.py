"""
train_and_evaluate.py
---------------------
Train the ParticipantAgent for N episodes, then evaluate on held-out seeds.

Place in the same folder as participant_agent.py and environment.py.

Usage
-----
    python train_and_evaluate.py                        # 500 train, 100 eval
    python train_and_evaluate.py --train 1000 --eval 200
    python train_and_evaluate.py --train 500 --eval 100 --save
"""

import argparse
import json
import time
import numpy as np

from environment import MysteryControlEnv
from participant_agent import ParticipantAgent


# ─────────────────────────────────────────────────────────────────────────────

def run_episode(env, agent, seed, train=True):
    obs, _     = env.reset(seed=seed)
    agent.reset()

    total_reward = 0.0
    prev_state   = obs.copy()
    terminated   = False
    truncated    = False
    steps        = 0

    for _ in range(env.max_steps):
        action = agent.act(obs)
        next_obs, _, terminated, truncated, _ = env.step(action)

        if train:
            reward = agent.reward_function(
                prev_state, action, next_obs, terminated, truncated
            )
        else:
            # Frozen eval — no policy update
            _, _, tp, tt = prev_state
            p2, t2, _, _ = next_obs
            reward = -(abs(p2 - tp) + abs(t2 - tt))
            if terminated:
                reward -= 100.0

        agent.notify_done(terminated or truncated)

        total_reward += reward
        prev_state    = next_obs.copy()
        obs           = next_obs
        steps        += 1

        if terminated or truncated:
            break

    p, t, tp, tt = obs
    return {
        "total_reward": round(total_reward, 3),
        "steps":        steps,
        "terminated":   bool(terminated),
        "final_p_err":  round(abs(p - tp), 3),
        "final_t_err":  round(abs(t - tt), 3),
    }


def compute_stats(results):
    rewards = np.array([r["total_reward"] for r in results])
    finite  = rewards[np.isfinite(rewards)]
    if len(finite) == 0:
        return {"error": "all rewards are NaN"}
    return {
        "mean":      round(float(finite.mean()), 2),
        "std":       round(float(finite.std()),  2),
        "median":    round(float(np.median(finite)), 2),
        "min":       round(float(finite.min()), 2),
        "max":       round(float(finite.max()), 2),
        "p10":       round(float(np.percentile(finite, 10)), 2),
        "p90":       round(float(np.percentile(finite, 90)), 2),
        "term_rate": round(sum(r["terminated"] for r in results) / len(results), 4),
        "mean_steps":round(float(np.mean([r["steps"] for r in results])), 1),
        "mean_p_err":round(float(np.nanmean([r["final_p_err"] for r in results])), 3),
        "mean_t_err":round(float(np.nanmean([r["final_t_err"] for r in results])), 3),
        "nan_count": int(len(rewards) - len(finite)),
    }


def print_stats(label, s, n):
    if "error" in s:
        print(f"\n  {label}: {s['error']}")
        return
    W = 56
    print(f"\n{'═'*W}")
    print(f"  {label}  ({n} episodes)")
    print(f"{'═'*W}")
    print(f"  Mean reward      : {s['mean']:>10.2f}  ± {s['std']:.2f}")
    print(f"  Median           : {s['median']:>10.2f}")
    print(f"  Min  / Max       : {s['min']:>10.2f}  / {s['max']:.2f}")
    print(f"  P10  / P90       : {s['p10']:>10.2f}  / {s['p90']:.2f}")
    print(f"  Termination rate : {s['term_rate']:>10.1%}  (safety violations)")
    print(f"  Mean steps/ep    : {s['mean_steps']:>10.1f}")
    print(f"  Mean |p error|   : {s['mean_p_err']:>10.3f}")
    print(f"  Mean |t error|   : {s['mean_t_err']:>10.3f}")
    if s.get("nan_count", 0):
        print(f"  NaN episodes     : {s['nan_count']:>10d}  (skipped in stats)")
    print(f"{'═'*W}\n")


# ─────────────────────────────────────────────────────────────────────────────

def train(env, agent, n_episodes, base_seed):
    print(f"\n{'─'*56}")
    print(f"  TRAINING  ({n_episodes} episodes)")
    print(f"{'─'*56}")

    results = []
    window  = max(1, n_episodes // 10)
    t0      = time.time()

    for ep in range(n_episodes):
        r = run_episode(env, agent, seed=base_seed + ep, train=True)
        results.append(r)

        if (ep + 1) % window == 0:
            w_results = results[-window:]
            w_rewards = [x["total_reward"] for x in w_results
                         if np.isfinite(x["total_reward"])]
            avg    = np.mean(w_rewards) if w_rewards else float("nan")
            t_rate = np.mean([x["terminated"] for x in w_results])
            pct    = (ep + 1) / n_episodes
            bar    = "█" * int(pct * 20) + "░" * (20 - int(pct * 20))

            p_str = (f"{agent.p_params.round(1)}"
                     if np.all(np.isfinite(agent.p_params)) else "[NaN—reset]")
            t_str = (f"{agent.t_params.round(1)}"
                     if np.all(np.isfinite(agent.t_params)) else "[NaN—reset]")

            print(f"  [{bar}] ep {ep+1:5d}  "
                  f"avg={avg:8.2f}  "
                  f"term={t_rate:.0%}  "
                  f"p̂={p_str}  t̂={t_str}  "
                  f"({time.time()-t0:.1f}s)")

    print_stats("TRAINING RESULTS", compute_stats(results), n_episodes)
    return results


def evaluate(env, agent, n_episodes, base_seed):
    # Eval seeds offset by 100_000 — no overlap with training seeds
    print(f"{'─'*56}")
    print(f"  EVALUATION  ({n_episodes} episodes, held-out seeds)")
    print(f"{'─'*56}")

    results = []
    for ep in range(n_episodes):
        r = run_episode(env, agent, seed=100_000 + base_seed + ep, train=False)
        results.append(r)

    print_stats("EVALUATION RESULTS", compute_stats(results), n_episodes)
    return results


# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=int, default=1000)
    parser.add_argument("--eval",  type=int, default=100)
    parser.add_argument("--seed",  type=int, default=0)
    parser.add_argument("--save",  action="store_true")
    args = parser.parse_args()

    print(f"\nParticipantAgent — Train then Evaluate")
    print(f"  Training episodes  : {args.train}")
    print(f"  Evaluation episodes: {args.eval}")
    print(f"  Base seed          : {args.seed}")

    env   = MysteryControlEnv()
    agent = ParticipantAgent(env.action_space, env.observation_space)

    train_results = train(env,   agent, args.train, args.seed)
    eval_results  = evaluate(env, agent, args.eval,  args.seed)

    env.close()

    if args.save:
        ts  = time.strftime("%Y%m%d_%H%M%S")
        out = {
            "meta":           {"train_eps": args.train, "eval_eps": args.eval,
                               "seed": args.seed, "timestamp": ts},
            "train_stats":    compute_stats(train_results),
            "eval_stats":     compute_stats(eval_results),
            "train_episodes": train_results,
            "eval_episodes":  eval_results,
        }
        fname = f"train_eval_{ts}.json"
        with open(fname, "w") as f:
            json.dump(out, f, indent=2)
        print(f"  Saved → {fname}\n")


if __name__ == "__main__":
    main()
