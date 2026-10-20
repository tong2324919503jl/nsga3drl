"""NumPy-only advantage estimation for complete on-policy episodes."""
from __future__ import annotations

import numpy as np


def generalized_advantages(
    rewards: np.ndarray, values: np.ndarray, dones: np.ndarray, gamma: float, gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    """GAE for complete episodes concatenated in stable episode order."""
    rewards, values, dones = np.asarray(rewards), np.asarray(values), np.asarray(dones)
    if any(array.ndim != 1 for array in (rewards, values, dones)):
        raise ValueError("rewards, values and dones must be one-dimensional")
    if not (len(rewards) == len(values) == len(dones)) or len(rewards) == 0:
        raise ValueError("rewards, values and dones must have equal nonzero length")
    if not (np.isfinite(rewards).all() and np.isfinite(values).all()):
        raise ValueError("rewards and values must be finite")
    if not np.isin(dones, (False, True)).all():
        raise ValueError("dones must contain only boolean terminal flags")
    if not (0 <= gamma <= 1 and 0 <= gae_lambda <= 1):
        raise ValueError("gamma and gae_lambda must be in [0, 1]")
    if not dones[-1]:
        raise ValueError("rollouts must end with a complete episode (no implicit zero bootstrap)")
    advantages = np.zeros_like(rewards, dtype=np.float32)
    following_advantage, following_value = 0.0, 0.0
    for index in range(len(rewards) - 1, -1, -1):
        nonterminal = 1.0 - float(dones[index])
        delta = rewards[index] + gamma * following_value * nonterminal - values[index]
        following_advantage = delta + gamma * gae_lambda * nonterminal * following_advantage
        advantages[index] = following_advantage
        following_value = values[index]
    return advantages, advantages + values
