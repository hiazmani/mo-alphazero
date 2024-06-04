import gymnasium as gym
from gymnasium import spaces

from typing import Any, Optional


class ToInfoWrapper(gym.Wrapper):
    def __init__(self, env: gym.Env):
        assert isinstance(env.observation_space, spaces.Dict), "Only supports environments with Dict observation space."
        super().__init__(env)

        self.env.observation_space = env.observation_space.spaces['observation']

    @staticmethod
    def _restructure_obs_and_info(dict_obs: dict, infos: dict) -> tuple[Any, dict]:
        obs = dict_obs.pop('observation')
        infos.update(dict_obs)
        return obs, infos

    def step(self, action: int) -> tuple[Any, Any, bool, bool, dict]:
        dict_obs, rews, terminateds, truncateds, infos = self.env.step(action)
        obs, infos = self._restructure_obs_and_info(dict_obs, infos)
        return obs, rews, terminateds, truncateds, infos

    def reset(self, seed: Optional[int] = None, **kwargs) -> tuple[Any, dict]:
        obs, info = self.env.reset()
        return self._restructure_obs_and_info(obs, info)
