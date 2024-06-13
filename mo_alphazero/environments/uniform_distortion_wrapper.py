import numpy as np
import gymnasium as gym

from typing import Any, Optional


class UniformDistortionWrapper(gym.Wrapper):
    """Return one hot observations in environments with a discrete state space."""

    def __init__(self, env: gym.Env, random_action_prob: float = 0.25):
        gym.Wrapper.__init__(self, env)
        self.random_action_prob = random_action_prob
        assert isinstance(self.action_space, gym.spaces.Discrete), "Only discrete action spaces are supported."

    def step(self, action: int) -> tuple[np.ndarray, Any, bool, bool, dict]:
        """Step the environment. With probability `sticky_action_probability`, the previous action is repeated."""
        if self.np_random.uniform() < self.random_action_prob:
            action = self.np_random.integers(self.action_space.n)
        return self.env.step(action)
