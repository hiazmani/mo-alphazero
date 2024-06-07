import gymnasium as gym
import numpy as np

from gymnasium import spaces

from typing import Any, Optional


class SamegameWrapper(gym.Wrapper):
    """A wrapper for samegame to correct the dict observation and reshape the observation."""
    def __init__(self, env: gym.Env):
        super().__init__(env)
        assert isinstance(env.observation_space, spaces.Dict)
        old_obs_space = env.observation_space.spaces['observation']
        old_obs_shape = old_obs_space.shape
        new_obs_shape = (old_obs_shape[-1], *old_obs_shape[:-1])
        new_obs_space = spaces.Box(0, 1, new_obs_shape, dtype=old_obs_space.dtype)
        self.env.observation_space = new_obs_space

    @staticmethod
    def _restructure_obs_and_info(dict_obs: dict, infos: dict) -> tuple[Any, dict]:
        obs = dict_obs.pop('observation')
        obs = np.moveaxis(obs, -1, 0)  # Move the channel axis to the front.
        infos.update(dict_obs)
        return obs, infos

    def step(self, action: int) -> tuple[Any, Any, bool, bool, dict]:
        dict_obs, rews, terminateds, truncateds, infos = self.env.step(action)
        obs, infos = self._restructure_obs_and_info(dict_obs, infos)
        return obs, rews, terminateds, truncateds, infos

    def reset(self, seed: Optional[int] = None, **kwargs) -> tuple[Any, dict]:
        obs, info = self.env.reset()
        return self._restructure_obs_and_info(obs, info)
