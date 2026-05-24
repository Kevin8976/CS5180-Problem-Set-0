from __future__ import annotations

from env import ApartmentEnv


def main() -> None:
    """Run one random episode to check that the environment behaves correctly."""
    env = ApartmentEnv(T=4, K=4, seed=7)
    obs, info = env.reset(seed=7)
    done = False

    while not done:
        # Pick a random action just for this quick sanity check.
        action = int(env.action_space.sample())
        t = obs["t"]
        u = float(obs["u"][0])
        next_obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        print(
            f"t={t}, U_t={u:.0f}, action={action}, "
            f"reward={reward:.1f}, done={done}"
        )
        obs = next_obs


if __name__ == "__main__":
    main()
