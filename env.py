from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class ApartmentEnv(gym.Env):
    """This is the apartment search MDP written as a Gymnasium environment."""

    # There is no visual renderer for this assignment.
    metadata = {"render_modes": []}

    def __init__(self, T: int, K: int, seed: int | None = None, noise_std: float = 0.0):
        """Save the problem settings and define Gymnasium spaces."""
        super().__init__()
        if T <= 0:
            raise ValueError("T must be positive.")
        if K <= 0:
            raise ValueError("K must be positive.")
        if noise_std < 0:
            raise ValueError("noise_std must be non-negative.")

        self.T = int(T)
        self.K = int(K)
        self.noise_std = float(noise_std)

        # Action 0 means reject the current apartment, and action 1 means accept it.
        self.action_space = spaces.Discrete(2)  # 0 = reject, 1 = accept

        # The observation is the current week t and the observed quality u.
        # In noisy mode, u is the noisy signal, not the true hidden quality.
        self.observation_space = spaces.Dict(
            {
                "t": spaces.Discrete(self.T + 1, start=1),
                "u": spaces.Box(
                    low=np.array([np.finfo(np.float32).min], dtype=np.float32),
                    high=np.array([np.finfo(np.float32).max], dtype=np.float32),
                    dtype=np.float32,
                ),
            }
        )

        self.np_random: np.random.Generator
        super().reset(seed=seed)

        # These are filled in when reset() starts a new episode.
        self.t: int | None = None
        self.true_u: int | None = None
        self._terminated = True

    def reset(
        self, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Start a new apartment search from week 1."""
        super().reset(seed=seed)
        self.t = 1
        self.true_u = self._sample_quality()
        self._terminated = False
        obs = self._make_obs()
        return obs, {"true_u": self.true_u}

    def step(
        self, action: int
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        """Apply accept/reject and move the MDP forward by one step."""
        if self._terminated:
            raise RuntimeError("Episode has terminated. Call reset() before step().")
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action {action}; expected 0=reject or 1=accept.")

        assert self.t is not None
        assert self.true_u is not None

        info = {"t": self.t, "true_u": self.true_u}
        terminated = False
        reward = 0.0

        if action == 1:
            # If the agent accepts, the episode ends and reward is the true quality.
            reward = float(self.true_u)
            terminated = True
            info["accepted"] = True
        elif self.t == self.T:
            # Rejecting in the last week means the student gets fallback utility 0.
            terminated = True
            info["accepted"] = False
            info["rejected_all"] = True
        else:
            # Otherwise, reject this apartment and sample the next week's apartment.
            self.t += 1
            self.true_u = self._sample_quality()
            info["accepted"] = False

        self._terminated = terminated
        obs = self._terminal_obs() if terminated else self._make_obs()
        truncated = False
        return obs, reward, terminated, truncated, info

    def _sample_quality(self) -> int:
        """Draw one apartment quality uniformly from 1 to K."""
        return int(self.np_random.integers(1, self.K + 1))

    def _make_obs(self) -> dict[str, Any]:
        """Create the observation that the policy is allowed to see."""
        assert self.t is not None
        assert self.true_u is not None

        observed_u = float(self.true_u)
        if self.noise_std > 0:
            # The real reward still uses true_u; only the observation gets noise.
            observed_u += float(self.np_random.normal(0.0, self.noise_std))

        return {
            "t": int(self.t),
            "u": np.array([observed_u], dtype=np.float32),
        }

    def _terminal_obs(self) -> dict[str, Any]:
        """Return a simple dummy observation after the episode is done."""
        return {
            "t": self.T + 1,
            "u": np.array([0.0], dtype=np.float32),
        }
