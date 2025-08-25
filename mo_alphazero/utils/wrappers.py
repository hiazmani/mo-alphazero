import gymnasium as gym
import numpy as np

class StochasticActionWrapper(gym.Wrapper):
    """A wrapper that randomly distorts the action space of the environment."""
    def __init__(self, env, distortion_prob=0.25):
        super().__init__(env)
        self.distortion_prob = distortion_prob

    def step(self, action):
        """Steps through the environment, randomly distorting the action."""
        if np.random.rand() < self.distortion_prob:
            distorted_action = self.env.action_space.sample()
            return self.env.step(distorted_action)
        else:
            return self.env.step(action)

class TerminalUtilityWrapper(gym.Wrapper):
    """
    This wrapper enforces the SER criterion. It accumulates vector rewards internally,
    returns 0 for each step, and only returns the final scalar utility at the end
    of the episode.
    """
    def __init__(self, env, utility_function):
        super().__init__(env)
        # The environment now returns a scalar, so we change the reward space
        self.reward_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=())
        self.utility_function = utility_function
        self._vector_reward_space = env.reward_space

    def reset(self, **kwargs):
        self.accrued_reward = np.zeros(self._vector_reward_space.shape)
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, vector_reward, terminated, truncated, info = self.env.step(action)
        self.accrued_reward += vector_reward

        if terminated or truncated:
            # Only apply utility function at the very end
            scalar_reward = self.utility_function(self.accrued_reward)
            return obs, scalar_reward, terminated, truncated, info
        else:
            return obs, 0.0, terminated, truncated, info
