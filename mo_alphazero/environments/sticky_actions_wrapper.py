import numpy as np
import gymnasium as gym

from typing import Any, Optional


class StickyActionsWrapper(gym.Wrapper):
    """Return one hot observations in environments with a discrete state space."""

    def __init__(self, env: gym.Env, sticky_action_probability: float = 0.25):
        gym.Wrapper.__init__(self, env)
        self.sticky_action_probability = sticky_action_probability
        self.last_action = None

    def step(self, action: int) -> tuple[np.ndarray, Any, bool, bool, dict]:
        """Step the environment. With probability `sticky_action_probability`, the previous action is repeated."""
        if self.last_action is not None and self.np_random.uniform() < self.sticky_action_probability:
            action = self.last_action
        self.last_action = action
        return self.env.step(action)

    def reset(self, seed: Optional[int] = None, **kwargs) -> tuple[Any, dict]:
        """Reset the environment."""
        self.last_action = None
        return super().reset(seed=seed, **kwargs)
