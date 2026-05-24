from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _obs_t_u(obs: dict) -> tuple[int, float]:
    """Pull t and u out of the Gymnasium observation dictionary."""
    return int(obs["t"]), float(np.asarray(obs["u"]).reshape(-1)[0])


class RandomPolicy:
    """A simple baseline that accepts randomly with probability 1/T."""

    def __init__(self, T: int, seed: int | None = None):
        """Store T and make a random generator for this policy."""
        self.T = int(T)
        self.rng = np.random.default_rng(seed)

    def act(self, obs: dict) -> int:
        """Return 1 with probability 1/T, otherwise return 0."""
        return int(self.rng.random() < 1.0 / self.T)


@dataclass(frozen=True)
class ThresholdPolicy:
    """Accepts any apartment whose observed quality reaches a fixed threshold."""

    # This is the minimum observed quality needed for acceptance.
    umin: float

    def act(self, obs: dict) -> int:
        """Accept if the current observed quality is high enough."""
        _, u = _obs_t_u(obs)
        return int(u >= self.umin)


class OptimalPolicy:
    """The dynamic-programming optimal policy for the no-noise T=4, K=4 case."""

    # This table uses 0 = reject and 1 = accept.
    TABLE = {
        (1, 1): 0,
        (1, 2): 0,
        (1, 3): 0,
        (1, 4): 1,
        (2, 1): 0,
        (2, 2): 0,
        (2, 3): 1,
        (2, 4): 1,
        (3, 1): 0,
        (3, 2): 0,
        (3, 3): 1,
        (3, 4): 1,
        (4, 1): 1,
        (4, 2): 1,
        (4, 3): 1,
        (4, 4): 1,
    }

    # These thresholds let the same policy react to noisy continuous observations.
    MIN_ACCEPT = {1: 4, 2: 3, 3: 3, 4: 1}

    def act(self, obs: dict) -> int:
        """Look up the exact action when possible, otherwise use the threshold."""
        t, u = _obs_t_u(obs)
        rounded_u = int(round(u))
        if abs(u - rounded_u) < 1e-6 and (t, rounded_u) in self.TABLE:
            return self.TABLE[(t, rounded_u)]
        return int(u >= self.MIN_ACCEPT[t])
