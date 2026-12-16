"""
    @Description: Trains a neural-network pick-and-place policy for the UR3e by imitation
                  learning: behaviour cloning of the scripted expert (env.expert_action),
                  improved with DAgger.

                  1. Demonstrations: the expert runs N episodes with noise added to the
                     executed motion, so the data also covers slightly-off states; every
                     state is labelled with the expert's clean action.
                  2. Fit an MLP (mlp.py, NumPy only) from observation to action.
                  3. DAgger rounds: the network drives (mixed with the expert early on),
                     the expert labels the states the network actually visits, the data
                     grows and the network is retrained. This fixes the drift that plain
                     behaviour cloning suffers from.
                  4. Evaluate the network alone and save it to policies/.

                  Runs on CPU in a few minutes. The result is used by
                  `run_experiment.py --policy learned`.

    @Usage:  python learning/train_policy.py                          # all scenarios
             python learning/train_policy.py --scenario s1            # one start/target pair
             python learning/train_policy.py --demos 80 --rounds 12 --eval 100 --out learning/policies/my.npz
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root: ur3e_bench, learning, tools

import argparse
import time

import numpy as np

from ur3e_bench import scenario
from learning.env import ACT_DIM, FEATURE_DIM, PickPlaceEnv, expert_action, features
from learning.mlp import MLP

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE / "policies" / "ur3e_pick_place.npz"
ACTION_WEIGHTS = [1, 1, 1, 0.5, 2]  # dx dy dz dyaw grip: getting the gripper right matters most
DEMO_NOISE = 0.1                    # std of noise added to the expert's motion in demos


def rollout(env, seed, driver, label=True, noise=0.0, rng=None):
    """One episode. driver(obs) -> action that is executed. Returns (obs, expert actions,
    success, placement error, steps)."""
    obs, _ = env.reset(seed=seed)
    O, A = [], []
    rng = rng or np.random.default_rng(seed)
    for _ in range(10_000):
        if label:
            O.append(obs)
            A.append(expert_action(obs))
        act = np.array(driver(obs), float)
        if noise:
            act[:4] += rng.normal(0, noise, 4)
        obs, _, term, trunc, info = env.step(act)
        if term or trunc:
            break
    return np.array(O), np.array(A), bool(term), info["placement_error"], env.steps


def evaluate(env, policy, n, seed0=10_000):
    res = [rollout(env, seed0 + i, policy, label=False) for i in range(n)]
    ok = [r for r in res if r[2]]
    err = float(np.mean([r[3] for r in ok]) * 1e3) if ok else float("nan")
    return len(ok) / n, err, float(np.mean([r[4] for r in res]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", nargs="*", default=None,
                    help="scenario names/prefixes to train on (default: all in scenarios/)")
    ap.add_argument("--demos", type=int, default=60, help="noisy expert demonstrations")
    ap.add_argument("--rounds", type=int, default=10, help="DAgger rounds")
    ap.add_argument("--episodes", type=int, default=40, help="episodes per DAgger round")
    ap.add_argument("--eval", type=int, default=50, help="evaluation episodes at the end")
    ap.add_argument("--no-randomize", action="store_true",
                    help="exact scenario start positions only (default: +-2 cm, +-20 deg)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args()

    names = [scenario._resolve(n).stem for n in args.scenario] if args.scenario else scenario.available()
    env = PickPlaceEnv(names, randomize=not args.no_randomize)
    rng = np.random.default_rng(args.seed)
    print(f"Training on {', '.join(names)} ({'exact starts' if args.no_randomize else 'randomised starts'})")
    t0 = time.time()

    # 1. noisy expert demonstrations
    print(f"[1] {args.demos} expert demonstrations (motion noise {DEMO_NOISE})")
    data = [rollout(env, args.seed * 100_000 + i, expert_action, noise=DEMO_NOISE, rng=rng)
            for i in range(args.demos)]
    X = np.concatenate([d[0] for d in data])
    Y = np.concatenate([d[1] for d in data])
    print(f"    {len(X)} samples, expert success with noise {np.mean([d[2] for d in data]):.0%}")

    # 2. behaviour cloning
    net = MLP(FEATURE_DIM, ACT_DIM, seed=args.seed)
    net.set_normalization(features(X))
    print("[2] behaviour cloning")
    net.fit(features(X), Y, epochs=60, weights=ACTION_WEIGHTS, rng=rng, log=print)
    policy = lambda o: net(features(o))
    sr, err, steps = evaluate(env, policy, 20, seed0=50_000)
    print(f"    BC alone: success {sr:.0%}, placement error {err:.1f} mm, {steps:.0f} steps/episode")

    # 3. DAgger
    for k in range(1, args.rounds + 1):
        beta = 0.5 ** k  # chance per step that the expert acts instead of the network
        def mixed(o):
            return expert_action(o) if rng.random() < beta else policy(o)
        new = [rollout(env, args.seed * 100_000 + 1000 * k + i, mixed) for i in range(args.episodes)]
        X = np.concatenate([X] + [d[0] for d in new])
        Y = np.concatenate([Y] + [d[1] for d in new])
        print(f"[3.{k}] DAgger round {k} (expert share {beta:.0%}): {len(X)} samples, "
              f"rollout success {np.mean([d[2] for d in new]):.0%}")
        net.fit(features(X), Y, epochs=25, weights=ACTION_WEIGHTS, rng=rng, log=print)

    # 4. final fit on all data, evaluation and save
    print(f"[4] final fit on all {len(X)} samples")
    net.fit(features(X), Y, epochs=40, lr=5e-4, weights=ACTION_WEIGHTS, rng=rng, log=print)
    sr, err, steps = evaluate(env, policy, args.eval)
    print(f"    final policy on {args.eval} new episodes: success {sr:.0%}, "
          f"placement error {err:.1f} mm, {steps:.0f} steps/episode "
          f"(training took {time.time() - t0:.0f} s)")
    net.meta = {"scenarios": names, "randomize": not args.no_randomize, "samples": len(X),
                "success": sr, "placement_error_mm": err, "input": "env.features(obs)", "act_dim": ACT_DIM}
    net.save(args.out)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
