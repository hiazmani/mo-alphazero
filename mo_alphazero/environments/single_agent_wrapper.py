import numpy as np
import gymnasium as gym
import momaland as mml

from typing import Any, Optional

from momaland.utils.env import MOAECEnv, MOParallelEnv
from pettingzoo.utils.wrappers.base_parallel import BaseParallelWrapper


class SingleAgentWrapper(BaseParallelWrapper, gym.Wrapper):
    def __init__(self, env: MOAECEnv | MOParallelEnv):
        assert len(env.agents) == 1, "SingleAgentWrapper only supports environments with a single agent."
        if isinstance(env, MOAECEnv):
            env = mml.utils.conversions.mo_aec_to_parallel_wrapper(env)

        super(BaseParallelWrapper, self).__init__(env)

        self.agent = env.possible_agents[0]
        self.reward_space = self.reward_spaces[self.agent]
        self.env.unwrapped.reward_space = self.reward_space
        self.observation_space = self.observation_spaces[self.agent]
        self.action_space = self.action_spaces[self.agent]

    def step(self, action: int) -> tuple[Any, Any, bool, bool, dict]:
        action = {self.agent: action}
        obs, rews, terminateds, truncateds, infos = self.env.step(action)
        return obs[self.agent], rews[self.agent], terminateds[self.agent], truncateds[self.agent], infos[self.agent]

    def reset(self, seed: Optional[int] = None, **kwargs) -> tuple[Any, dict]:
        obs, info = self.env.reset()
        return obs[self.agent], info[self.agent]
