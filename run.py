from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from env import ApartmentEnv
from policies import OptimalPolicy, RandomPolicy, ThresholdPolicy


# These are the main assignment settings for Problem 3.
T = 4
K = 4
N = 10_000

# These are the noise levels used in part (d).
SIGMAS = (0.0, 0.5, 1.0, 2.0)


def run_episode(env: ApartmentEnv, policy) -> tuple[float, bool]:
    """Run one episode and return the total utility plus rejection status."""
    obs, _ = env.reset()
    done = False
    total_return = 0.0
    rejected_all = False

    while not done:
        # The policy only sees the observation, then chooses reject or accept.
        action = policy.act(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        total_return += reward
        done = terminated or truncated
        rejected_all = bool(info.get("rejected_all", False))

    return total_return, rejected_all


def evaluate(
    policy_factory: Callable[[int], object],
    *,
    noise_std: float,
    n_episodes: int,
    seed: int,
) -> dict[str, float | np.ndarray]:
    """Run many episodes and compute the statistics needed in the report."""
    returns = np.empty(n_episodes, dtype=np.float64)
    rejected_all = np.empty(n_episodes, dtype=bool)

    for episode_idx in range(n_episodes):
        # Changing the seed each episode keeps the experiment reproducible.
        env = ApartmentEnv(T=T, K=K, seed=seed + episode_idx, noise_std=noise_std)
        policy = policy_factory(seed + 100_000 + episode_idx)
        returns[episode_idx], rejected_all[episode_idx] = run_episode(env, policy)

    # Standard error is sample standard deviation divided by sqrt(N).
    mean = float(returns.mean())
    stderr = float(returns.std(ddof=1) / np.sqrt(n_episodes))
    reject_fraction = float(rejected_all.mean())
    return {
        "returns": returns,
        "mean": mean,
        "stderr": stderr,
        "reject_fraction": reject_fraction,
    }


def make_policy_factories(best_threshold: int) -> dict[str, Callable[[int], object]]:
    """Build the three policy constructors used in the comparison."""
    return {
        "Random": lambda seed: RandomPolicy(T=T, seed=seed),
        f"Threshold({best_threshold})": lambda seed: ThresholdPolicy(best_threshold),
        "Optimal": lambda seed: OptimalPolicy(),
    }


def print_result(name: str, result: dict[str, float | np.ndarray]) -> None:
    """Print one row of results in a readable format."""
    print(
        f"{name:14s} mean={result['mean']:.4f} "
        f"SE={result['stderr']:.4f} "
        f"reject_all={result['reject_fraction']:.4f}"
    )


def plot_histograms(
    clean_results: dict[str, dict[str, float | np.ndarray]], output_path: Path
) -> None:
    """Make the histogram figure for the three clean, no-noise policies."""
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    bins = np.arange(-0.5, K + 1.5, 1.0)

    for ax, (name, result) in zip(axes, clean_results.items()):
        ax.hist(result["returns"], bins=bins, color="#4C78A8", edgecolor="white")
        ax.set_title(name)
        ax.set_xlabel("Return")
        ax.set_xticks(range(K + 1))

    axes[0].set_ylabel("Episodes")
    fig.suptitle("Apartment-search returns, T=4, K=4, N=10,000")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def main() -> None:
    """Run the full experiment requested in Problem 3."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=N)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--figure", type=Path, default=Path("returns_histograms.png"))
    args = parser.parse_args()

    print("Threshold sweep, sigma=0")
    threshold_results = {}
    for umin in (1, 2, 3, 4):
        # Part (c): try every fixed threshold and keep its result.
        result = evaluate(
            lambda seed, umin=umin: ThresholdPolicy(umin),
            noise_std=0.0,
            n_episodes=args.episodes,
            seed=args.seed + 10_000 * umin,
        )
        threshold_results[umin] = result
        print_result(f"Threshold({umin})", result)

    best_threshold = max(threshold_results, key=lambda u: threshold_results[u]["mean"])
    print(f"\nBest fixed threshold: umin={best_threshold}\n")

    print("Three-policy comparison, sigma=0")
    clean_results = {}
    for name, factory in make_policy_factories(best_threshold).items():
        # Compare random, best threshold, and the hardcoded optimal policy.
        result = evaluate(
            factory,
            noise_std=0.0,
            n_episodes=args.episodes,
            seed=args.seed + 200_000 + len(clean_results) * 10_000,
        )
        clean_results[name] = result
        print_result(name, result)

    plot_histograms(clean_results, args.figure)
    print(f"\nSaved histogram figure to {args.figure}")

    print("\nRobustness to observation noise")
    for sigma in SIGMAS:
        print(f"\nsigma={sigma}")
        for idx, (name, factory) in enumerate(make_policy_factories(best_threshold).items()):
            # Part (d): rerun the same policies when observations are noisy.
            result = evaluate(
                factory,
                noise_std=sigma,
                n_episodes=args.episodes,
                seed=args.seed + 300_000 + int(sigma * 1_000) + idx * 10_000,
            )
            print_result(name, result)


if __name__ == "__main__":
    main()
